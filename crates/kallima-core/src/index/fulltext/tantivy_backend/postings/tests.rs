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
    let mut writer: IndexWriter = index.writer_with_num_threads(1, 15 << 20)?;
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
    for (i, doc) in docs.iter().enumerate() {
        let mut filler = String::new();
        for _ in 0..3072 {
            for _ in 0..20 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                write!(filler, "{seed:016x}")?;
            }
            filler.push(' ');
        }
        for (id, text) in [
            (format!("filler{i}"), filler.as_str()),
            (doc.id.clone(), doc.text.as_deref().ok_or("missing marker")?),
        ] {
            let mut row = TantivyDocument::new();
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
    pack_dir_split_v2_file(&src, &path, DEFAULT_TOKENIZER_ID)?;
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
    let meter = Arc::new(Meter {
        split: Split(data),
        bytes: AtomicU64::new(0),
        disable_prefetch: AtomicBool::new(false),
        fail_next: AtomicBool::new(false),
    });
    let reader = open_lazy_tantivy_split_v2(bundle, meter.clone(), DEFAULT_TOKENIZER_ID)?;
    meter.fail_next.store(true, Ordering::Relaxed);
    let failed = reader.body_postings(&["unseen".into()], None, &mut |_, _| Ok(()));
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
    // The ordinary reader must still see the full dictionaries.
    meter.disable_prefetch.store(true, Ordering::Relaxed);
    compare(reader.as_ref(), &docs, "quartz saffron", None)?;
    Ok(())
}
