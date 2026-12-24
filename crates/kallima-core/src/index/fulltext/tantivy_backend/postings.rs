//! Query-only access to body postings. Merge term cursors on the internal
//! document address, then resolve the primary key through the FAST column.
//! Visibility, corpus statistics and ranking belong to the caller.
use super::*;
use crate::index::fulltext::{
    scorer::count_positions,
    sparse_terms::{self, Lookup},
};
use crate::index::spi::BodyPostingVisitor;
use crate::runtime::{check_current_interrupt, check_current_interrupt_now};
use tantivy::{postings::Postings, DocSet, TERMINATED};

fn damaged() -> KallimaError {
    KallimaError::CorruptArtifact("inconsistent body postings or FAST document ID".into())
}

impl TantivyReader {
    pub(super) fn has_body_postings_schema(&self, schema: &Schema) -> bool {
        let id = schema.get_field_entry(self.fields.doc_id).field_type();
        let body = schema.get_field_entry(self.fields.body).field_type();
        matches!(id, tantivy::schema::FieldType::Str(opts) if opts.is_fast() && opts.get_fast_field_tokenizer_name().is_none())
            && body.get_index_record_option() == Some(IndexRecordOption::WithFreqsAndPositions)
    }

    pub(super) fn visit_body(
        &self,
        tokens: &[String],
        slop: Option<u32>,
        emit: &mut BodyPostingVisitor<'_>,
    ) -> Result<()> {
        check_current_interrupt_now()?;
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens
            .iter()
            .any(|token| token.len() > tantivy::tokenizer::MAX_TOKEN_LEN)
        {
            return Err(KallimaError::UnsupportedManifest(
                "token exceeds full-text index limit".into(),
            ));
        }
        let shared = self.reader.searcher();
        if !self.has_body_postings_schema(shared.schema()) {
            return Err(KallimaError::UnsupportedManifest(
                "body frequencies, positions and raw FAST IDs required".into(),
            ));
        }
        let projected = match &self.range_fetcher {
            Some(fetcher) if self.large_terms => {
                if shared.segment_readers().len() > 1
                    && sparse_terms::eligible(fetcher.as_ref(), tokens)
                {
                    // Searcher-wide posting prefetch would reopen skipped dictionaries.
                    return sparse_terms::walk_segments(
                        &shared,
                        self.fields.body,
                        fetcher,
                        tokens,
                        |segment| self.walk_body(std::slice::from_ref(segment), tokens, slop, emit),
                    );
                }
                sparse_terms::open(&shared, self.fields.body, fetcher, tokens, true)?
            }
            _ => Lookup::Full,
        };
        let searcher = match &projected {
            Lookup::Empty | Lookup::BodyEmpty => return Ok(()),
            Lookup::Full => &shared,
            Lookup::Projected { searcher, .. } => searcher,
        };
        let batch = Batch::new(self.range_fetcher.as_ref());
        if let Some(batch) = &batch {
            let mode = slop.map_or(TextMatchMode::Standard, |slop| TextMatchMode::Phrase {
                slop,
            });
            if let Some(query) =
                self.build_field_text_query(searcher, self.fields.body, None, tokens, mode)?
            {
                batch.postings(searcher, &*query)?;
            }
        }
        let mut visit = || self.walk_body(searcher.segment_readers(), tokens, slop, emit);
        let result = match batch {
            Some(batch) => batch.replay(visit),
            None => visit(),
        };
        check_current_interrupt_now()?;
        result
    }

    fn walk_body(
        &self,
        segments: &[tantivy::SegmentReader],
        tokens: &[String],
        slop: Option<u32>,
        emit: &mut BodyPostingVisitor<'_>,
    ) -> Result<()> {
        let mut ordinals = HashMap::new();
        let mut terms = Vec::new();
        let slots: Vec<_> = tokens
            .iter()
            .map(|token| {
                *ordinals.entry(token).or_insert_with(|| {
                    terms.push(Term::from_field_text(self.fields.body, token));
                    terms.len() - 1
                })
            })
            .collect();
        let phrase = slop.filter(|_| tokens.len() > 1);
        let option = if phrase.is_some() {
            IndexRecordOption::WithFreqsAndPositions
        } else {
            IndexRecordOption::WithFreqs
        };
        let backend = |e: tantivy::TantivyError| KallimaError::Backend {
            engine: self.engine_id,
            message: e.to_string(),
        };
        for segment in segments {
            check_current_interrupt_now()?;
            let index = segment.inverted_index(self.fields.body).map_err(backend)?;
            let infos = terms
                .iter()
                .map(|term| index.get_term_info(term))
                .collect::<std::io::Result<Vec<_>>>()?;
            if phrase.is_some() && infos.iter().any(Option::is_none) {
                continue;
            }
            let mut cursors = Vec::new();
            for (i, info) in infos.iter().enumerate() {
                if let Some(info) = info {
                    cursors.push((i, index.read_postings_from_terminfo(info, option)?));
                }
            }
            if cursors.is_empty() {
                continue;
            }
            let mut ids = self.cached_ids.clone();
            let mut id = String::new();
            let mut tf = vec![0; terms.len()];
            let mut positions = vec![Vec::<usize>::new(); terms.len()];
            let mut raw = Vec::new();
            let mut counts = vec![0; tokens.len()];
            let mut visited = 0;
            loop {
                check_current_interrupt(visited)?;
                visited += 1;
                // Sloppy phrases also require every distinct term, regardless
                // of order. Skip directly to possible intersections.
                let doc = if phrase.is_some() {
                    let target = cursors
                        .iter()
                        .map(|(_, p)| p.doc())
                        .max()
                        .unwrap_or(TERMINATED);
                    if target == TERMINATED {
                        break;
                    }
                    if cursors
                        .iter_mut()
                        .any(|(_, p)| p.doc() < target && p.seek(target) != target)
                    {
                        continue;
                    }
                    target
                } else {
                    cursors
                        .iter()
                        .map(|(_, p)| p.doc())
                        .min()
                        .unwrap_or(TERMINATED)
                };
                if doc == TERMINATED {
                    break;
                }
                if doc >= segment.max_doc() {
                    return Err(damaged());
                }
                tf.fill(0);
                for (i, p) in &mut cursors {
                    if p.doc() != doc {
                        continue;
                    }
                    tf[*i] = p.term_freq();
                    if tf[*i] == 0 {
                        return Err(damaged());
                    }
                    if phrase.is_some() {
                        p.positions(&mut raw);
                        if raw.len() != tf[*i] as usize || raw.windows(2).any(|w| w[0] >= w[1]) {
                            return Err(damaged());
                        }
                        positions[*i].clear();
                        positions[*i].extend(raw.iter().map(|&v| v as usize));
                    }
                    p.advance();
                }
                if segment.is_deleted(doc) {
                    continue;
                }
                let frequencies = if let Some(slop) = phrase {
                    let lists: Vec<_> = slots.iter().map(|&i| positions[i].as_slice()).collect();
                    let matches = count_positions(&lists, slop);
                    if matches == 0 {
                        continue;
                    }
                    counts[0] = u32::try_from(matches).map_err(|_| damaged())?;
                    &counts[..1]
                } else {
                    for (out, &i) in counts.iter_mut().zip(&slots) {
                        *out = tf[i];
                    }
                    &counts[..]
                };
                if ids.is_none() {
                    ids = segment.fast_fields().str("doc_id").map_err(backend)?;
                }
                let column = ids
                    .as_ref()
                    .filter(|c| {
                        c.num_rows() == segment.max_doc()
                            && c.num_terms() == segment.max_doc() as usize
                    })
                    .ok_or_else(damaged)?;
                let mut ords = column.term_ords(doc);
                let ord = ords.next().ok_or_else(damaged)?;
                if ords.next().is_some() || !column.ord_to_str(ord, &mut id)? {
                    return Err(damaged());
                }
                emit(&id, frequencies)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::fulltext::scorer::count_phrase_matches;
    use crate::index::fulltext::tantivy_hotcache::{
        open_lazy_tantivy_split_v2, Ksp2HotcacheBundle, FT_RANGE_BLOCK_SIZE,
    };
    use crate::types::TOKENIZER_EN_STEM;

    #[derive(Debug)]
    pub(super) struct Split(pub(super) Vec<u8>);

    impl Ksp2BlockFetcher for Split {
        fn total_len(&self) -> u64 {
            self.0.len() as u64
        }
        fn prefetch_budget(&self) -> u64 {
            1 << 20
        }
        fn fetch_blocks(&self, start: u64, end: u64) -> Result<Vec<Arc<[u8]>>> {
            Ok((start..=end)
                .map(|i| {
                    let lo = i * FT_RANGE_BLOCK_SIZE;
                    let hi = (lo + FT_RANGE_BLOCK_SIZE).min(self.total_len());
                    Arc::from(&self.0[lo as usize..hi as usize])
                })
                .collect())
        }
    }

    pub(super) fn compare(
        reader: &dyn FullTextReader,
        docs: &[Document],
        query: &str,
        slop: Option<u32>,
    ) -> Result<()> {
        let tokens = tokenize_with(DEFAULT_TOKENIZER_ID, query);
        let mut expected = BTreeMap::new();
        for doc in docs {
            let body = tokenize_with(
                DEFAULT_TOKENIZER_ID,
                doc.text.as_deref().unwrap_or_default(),
            );
            let counts = match slop {
                Some(s) => vec![count_phrase_matches(&body, &tokens, s) as u32],
                None => tokens
                    .iter()
                    .map(|t| body.iter().filter(|x| *x == t).count() as u32)
                    .collect(),
            };
            if counts.iter().any(|&n| n > 0) {
                expected.insert(doc.id.clone(), counts);
            }
        }
        let mut actual = BTreeMap::new();
        reader.body_postings(&tokens, slop, &mut |id, freq| {
            assert!(actual.insert(id.to_owned(), freq.to_vec()).is_none());
            Ok(())
        })?;
        assert_eq!(actual, expected, "{query:?} {slop:?}");
        Ok(())
    }

    #[test]
    fn summary_requires_matching_embedded_tokenizer_and_split_v2() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("ft.idx");
        let backend = TantivyBackend::new(TantivyPackaging::SingleFileSplitV2);
        backend.build_with_tokenizer(
            &[Document {
                id: "one".into(),
                text: Some("running tests".into()),
                ..Default::default()
            }],
            &path,
            &BuildBudget::default(),
            TOKENIZER_EN_STEM,
        )?;
        let split = Arc::new(Split(fs::read(&path)?));
        let mut bundle = Ksp2HotcacheBundle::from_bundle_bytes(&split.0)?;
        let lazy = open_lazy_tantivy_split_v2(bundle.clone(), split.clone(), DEFAULT_TOKENIZER_ID)?;
        for reader in [backend.open(&path)?, lazy] {
            assert!(reader.supports_body_summary(TOKENIZER_EN_STEM));
            assert!(!reader.supports_body_summary(DEFAULT_TOKENIZER_ID));
        }
        let v1 = TantivyBackend::new(TantivyPackaging::SingleFileSplit).open(&path)?;
        assert!(!v1.supports_body_summary(TOKENIZER_EN_STEM));

        bundle.footer.tokenizer_id.clear();
        let fallback =
            open_lazy_tantivy_split_v2(bundle.clone(), split.clone(), DEFAULT_TOKENIZER_ID)?;
        assert!(!fallback.supports_body_summary(DEFAULT_TOKENIZER_ID));
        bundle.footer.tokenizer_id = DEFAULT_TOKENIZER_ID.into();
        let conflict = open_lazy_tantivy_split_v2(bundle, split, DEFAULT_TOKENIZER_ID)?;
        assert!(!conflict.supports_body_summary(DEFAULT_TOKENIZER_ID));
        Ok(())
    }

    #[test]
    fn summary_requires_raw_fast_ids_and_pretokenized_body_with_positions() -> Result<()> {
        use IndexRecordOption::{WithFreqs, WithFreqsAndPositions};
        for (fast, tokenizer, record) in [
            (false, TOKENIZER_NAME, WithFreqsAndPositions),
            (true, TOKENIZER_NAME, WithFreqs),
            (true, "raw", WithFreqsAndPositions),
        ] {
            let mut schema = Schema::builder();
            if fast {
                schema.add_text_field("doc_id", STRING | STORED | FAST);
            } else {
                schema.add_text_field("doc_id", STRING | STORED);
            }
            let indexing = TextFieldIndexing::default()
                .set_tokenizer(tokenizer)
                .set_index_option(record);
            schema.add_text_field(
                "body",
                TextOptions::default().set_indexing_options(indexing),
            );
            schema.add_i64_field("expires_at_ms", INDEXED | FAST);
            schema.add_json_field("attrs", JsonObjectOptions::default());
            let reader = TantivyReader::from_opened_index(
                "tantivy-split-v2",
                Index::create_in_ram(schema.build()),
                DEFAULT_TOKENIZER_ID.into(),
                true,
                None,
                None,
            )?;
            assert!(!reader.supports_body_summary(DEFAULT_TOKENIZER_ID));
            if tokenizer == TOKENIZER_NAME {
                let result = reader.body_postings(&["one".into()], None, &mut |_, _| Ok(()));
                assert!(matches!(result, Err(KallimaError::UnsupportedManifest(_))));
            }
        }
        Ok(())
    }

    #[test]
    fn immutable_body_postings_match_tokens_and_phrase_counts() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("ft.idx");
        let backend = TantivyBackend::new(TantivyPackaging::SingleFileSplitV2);
        let docs = [
            ("z", "rust rust rust search"),
            ("a", "search rust rust"),
            ("雪", "搜索 引擎 搜索 引擎"),
            ("b", "rust 世界 search rust"),
            ("六", "搜索 世界 引擎"),
            ("empty", ""),
        ]
        .into_iter()
        .map(|(id, text)| Document {
            id: id.into(),
            text: Some(text.into()),
            ..Default::default()
        })
        .collect::<Vec<_>>();
        backend.build(&docs, &path, &BuildBudget::default())?;
        let data = fs::read(&path)?;
        let bundle = Ksp2HotcacheBundle::from_bundle_bytes(&data)?;
        let lazy = open_lazy_tantivy_split_v2(bundle, Arc::new(Split(data)), DEFAULT_TOKENIZER_ID)?;
        for reader in [backend.open(&path)?, lazy] {
            assert!(reader.supports_body_summary(DEFAULT_TOKENIZER_ID));
            for query in [
                "",
                "absent",
                "search absent rust",
                "世界 搜索 引擎",
                "rust 搜索",
            ] {
                compare(&*reader, &docs, query, None)?;
            }
            for query in [
                "rust",
                "rust rust",
                "rust rust rust",
                "search rust",
                "搜索 引擎",
                "世界 search",
                "rust absent",
            ] {
                for slop in 0..=3 {
                    compare(&*reader, &docs, query, Some(slop))?;
                }
            }
            let interrupted = reader.body_postings(&["rust".into()], None, &mut |_, _| {
                Err(KallimaError::Storage("stop visiting".into()))
            });
            assert!(matches!(interrupted,Err(KallimaError::Storage(msg)) if msg=="stop visiting"));
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "postings/tests.rs"]
mod multi_tests;
