//! Regression for a single KSP2 object containing multiple Tantivy segments.
use super::tests::{compare, Split};
use super::*;
use crate::index::fulltext::tantivy_hotcache::{
    open_lazy_tantivy_split_v2, pack_dir_split_v2_file, Ksp2HotcacheBundle,
};
use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use tantivy::merge_policy::NoMergePolicy;

// Count every aligned read, including retries. No block cache can hide a
// dictionary reopened by the posting walk after a successful sparse probe.
#[derive(Debug)]
struct Meter {
    split: Split,
    bytes: AtomicU64,
    disable_prefetch: AtomicBool,
    fail_next: AtomicBool,
}

impl Ksp2BlockFetcher for Meter {
    fn total_len(&self) -> u64 {
        self.split.total_len()
    }

    fn prefetch_budget(&self) -> u64 {
        if self.disable_prefetch.load(Ordering::Relaxed) {
            0
        } else {
            self.split.prefetch_budget()
        }
    }

    fn fetch_blocks(&self, start: u64, end: u64) -> Result<Vec<Arc<[u8]>>> {
        if self.fail_next.swap(false, Ordering::Relaxed) {
            return Err(KallimaError::Storage("injected block failure".into()));
        }
        let blocks = self.split.fetch_blocks(start, end)?;
        let bytes = blocks.iter().map(|b| b.len() as u64).sum();
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
        Ok(blocks)
    }
}

#[test]
fn multi_segment_sparse_postings_are_query_local(
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    let src = dir.path().join("index");
    fs::create_dir(&src)?;
    let (schema, fields) = build_schema();
    let index = Index::create_in_dir(&src, schema)?;
    index
        .tokenizers()
        .register(TOKENIZER_NAME, WhitespaceTokenizer::default());
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 48 << 20)?;
    writer.set_merge_policy(Box::new(NoMergePolicy));
    let docs = [
        ("左", "quartz ivory ivory quartz"),
        ("右", "saffron ivory saffron ivory"),
    ]
    .map(|(id, text)| Document {
        id: id.into(),
        text: Some(text.into()),
        ..Default::default()
    });
    // Distinct long hex terms force a real large body FST per segment.
    // These filler documents cannot match any of the marker queries.
    let mut seed = 17u64;
    let mut cold_key = String::new();
    for (i, doc) in docs.iter().enumerate() {
        // A predictable inline ordinal (zero) in both stores. Keep one
        // store small and force the other past the 256 KiB threshold.
        let mut filler = String::from("000000 ");
        for _ in 0..3072 {
            for _ in 0..20 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                write!(filler, "{seed:016x}")?;
            }
            filler.push(' ');
        }
        if i == 0 {
            for ordinal in 0..110_000 {
                write!(filler, "x{ordinal:06} ")?;
            }
        }
        cold_key = filler
            .split_whitespace()
            .nth(1234)
            .ok_or("missing cold term")?
            .to_owned();
        for (id, text) in [
            (format!("filler{i}"), filler.as_str()),
            (doc.id.clone(), doc.text.as_deref().ok_or("missing marker")?),
        ] {
            let mut row = TantivyDocument::new();
            if id == doc.id {
                row.add_object(
                    fields.attrs,
                    BTreeMap::from([("keep".into(), tantivy::schema::OwnedValue::Bool(i == 0))]),
                );
                row.add_text(
                    fields.attr_body.ok_or("missing attribute field")?,
                    format!("{}titleonly", attr_field_prefix("title")),
                );
            }
            row.add_text(fields.doc_id, id);
            row.add_text(fields.body, text);
            row.add_i64(fields.expires_at_ms, i64::MAX);
            writer.add_document(row)?;
        }
        writer.commit()?;
    }
    writer.wait_merging_threads()?;
    // Do not assume UUID order or commit order is the searcher's order.
    let searcher = index.reader()?.searcher();
    let segments = searcher.segment_readers();
    assert_eq!(segments.len(), 2);
    let quartz = Term::from_field_text(fields.body, "quartz");
    let (early, late) = if segments[0]
        .inverted_index(fields.body)?
        .get_term_info(&quartz)?
        .is_some()
    {
        ("quartz", "saffron")
    } else {
        ("saffron", "quartz")
    };
    let path = dir.path().join("ft.idx");
    // Simulate files still present while Tantivy releases pre-merge readers.
    let obsolete = "00000000000000000000000000000000.fast";
    fs::write(src.join(obsolete), b"obsolete fast field")?;
    pack_dir_split_v2_file(&src, || fs::File::create(&path), DEFAULT_TOKENIZER_ID)?;
    let data = fs::read(path)?;
    let bundle = Ksp2HotcacheBundle::from_bundle_bytes(&data)?;
    assert!(!bundle.footer.entries.contains_key(obsolete));
    let sizes: Vec<_> = bundle
        .footer
        .entries
        .iter()
        .filter(|(name, _)| name.ends_with(".term"))
        .map(|(_, &(_, len))| len)
        .collect();
    assert_eq!(sizes.len(), 2);
    let smallest = *sizes.iter().min().ok_or("missing term file")?;
    assert!(smallest > 512 << 10);
    check_corruption(bundle.clone(), &src, &data)?;
    let oracle = open_lazy_tantivy_split_v2(
        bundle.clone(),
        Arc::new(Meter {
            split: Split(data.clone()),
            bytes: AtomicU64::new(0),
            disable_prefetch: AtomicBool::new(true),
            fail_next: AtomicBool::new(false),
        }),
        DEFAULT_TOKENIZER_ID,
    )?;
    let meter = Arc::new(Meter {
        split: Split(data),
        bytes: AtomicU64::new(0),
        disable_prefetch: AtomicBool::new(false),
        fail_next: AtomicBool::new(false),
    });
    let reader = open_lazy_tantivy_split_v2(bundle, meter.clone(), DEFAULT_TOKENIZER_ID)?;
    meter.fail_next.store(true, Ordering::Relaxed);
    let failed = reader.body_postings(&[cold_key], None, &mut |_, _| Ok(()));
    assert!(failed.is_err());
    meter.bytes.store(0, Ordering::Relaxed);
    for query in ["unseen", late, early, "unseen", late] {
        compare(reader.as_ref(), &docs, query, None)?;
        let fetched = meter.bytes.swap(0, Ordering::Relaxed);
        assert!(
            fetched < smallest / 2,
            "{query}: read {fetched} B, dictionary sizes {sizes:?}"
        );
    }
    // A multi-term prefetch must not reopen a skipped segment's dictionary.
    compare(reader.as_ref(), &docs, &format!("{late} unseen"), None)?;
    assert!(meter.bytes.swap(0, Ordering::Relaxed) < smallest / 2);
    compare(reader.as_ref(), &docs, "quartz saffron ivory", None)?;
    for query in [
        "ivory ivory",
        "saffron ivory",
        "quartz ivory",
        "quartz saffron",
    ] {
        for slop in [0, 1] {
            compare(reader.as_ref(), &docs, query, Some(slop))?;
        }
    }
    // The normal BM25 path must also project both segments while keeping
    // the original Searcher's document frequencies and field lengths.
    let filter = Filter::Eq {
        field: "keep".into(),
        value: AttrValue::Bool(true),
    };
    let phrase = TextMatchMode::Phrase { slop: 0 };
    let standard = TextMatchMode::Standard;
    for (query, mode, gate, boost, count) in [
        ("unseen", standard, None, false, 0),
        ("000000", standard, None, false, 2),
        ("x109999", standard, None, false, 1),
        (late, standard, None, false, 1),
        ("ivory", standard, None, false, 2),
        ("quartz saffron", standard, None, false, 2),
        ("quartz ivory", phrase, None, false, 1),
        ("quartz saffron", phrase, None, false, 0),
        ("ivory", standard, Some(&filter), false, 1),
        ("titleonly", standard, None, true, 2),
        ("quartz titleonly", standard, None, true, 2),
        (late, standard, None, false, 1),
    ] {
        let mut opts = FullTextOptions {
            mode,
            ..Default::default()
        };
        if boost {
            opts.field_boosts.insert("title".into(), 2.0);
        }
        let expected = oracle.search_bm25_with_options(query, &opts, gate, 100, 10)?;
        assert_eq!(expected.len(), count, "{query}");
        meter.bytes.store(0, Ordering::Relaxed);
        let got = reader.search_bm25_with_options(query, &opts, gate, 100, 10)?;
        assert_eq!(got, expected, "{query}");
        let bytes = meter.bytes.load(Ordering::Relaxed);
        assert!(bytes < smallest, "{query} read {bytes} vs {smallest}");
    }
    // The ordinary reader must still see the full dictionaries.
    meter.disable_prefetch.store(true, Ordering::Relaxed);
    compare(reader.as_ref(), &docs, "quartz saffron", None)?;
    Ok(())
}

fn check_corruption(
    mut bundle: Ksp2HotcacheBundle,
    src: &Path,
    raw: &[u8],
) -> std::result::Result<(), Box<dyn std::error::Error>> {
    let fields = bundle.cold_body_fields(src)?;
    assert_eq!(fields.len(), 2);
    let open = |data| {
        open_lazy_tantivy_split_v2(bundle.clone(), Arc::new(Split(data)), DEFAULT_TOKENIZER_ID)
    };
    let intact = open(raw.to_vec())?;
    assert_eq!(intact.search_bm25("000000", None, 100, 10)?.len(), 2);
    let mut large = 0;
    for field in fields {
        let footer = field.end - 16;
        let len = u64::from_le_bytes(raw[footer..footer + 8].try_into()?) as usize;
        large += usize::from(len > 256 << 10);
        let info = footer - len;
        assert!(info - field.start > 256 << 10);
        // This length fits the KSP2 object but would underflow the
        // current field in FileSlice::split_from_end before any FST read.
        let overflow = (field.len() - 16 + 1) as u64;
        assert!(overflow < footer as u64);
        let record = info + 16;
        assert_eq!(&raw[record + 8..record + 12], &1u32.to_le_bytes());
        for (offset, bytes) in [
            (footer, overflow.to_le_bytes().to_vec()),
            (record, 1u64.to_le_bytes().to_vec()), // bad packed offset
            (record + 8, 0u32.to_le_bytes().to_vec()), // zero doc frequency
            (record + 20, u32::MAX.to_le_bytes().to_vec()), // postings past field
            (record + 32, 0u32.to_le_bytes().to_vec()), // empty positions
            (record + 32, u32::MAX.to_le_bytes().to_vec()), // positions past field
        ] {
            let mut damaged = raw.to_vec();
            damaged[offset..offset + bytes.len()].copy_from_slice(&bytes);
            let reader = open(damaged)?;
            assert!(
                reader.search_bm25("000000", None, 100, 10).is_err(),
                "{offset}"
            );
            assert!(
                reader
                    .body_postings(&["000000".into()], None, &mut |_, _| Ok(()))
                    .is_err(),
                "{offset}"
            );
        }
    }
    assert_eq!(large, 1);
    Ok(())
}
