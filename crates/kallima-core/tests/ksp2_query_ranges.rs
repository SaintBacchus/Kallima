#![cfg(feature = "ft-tantivy")]

use std::collections::BTreeSet;
use std::fmt::Write;
use std::sync::{Arc, Mutex};

use kallima_core::clock::ManualClock;
use kallima_core::config::QueryGuardrailsConfig;
use kallima_core::error::{KallimaError, Result};
use kallima_core::index::default_registry;
use kallima_core::index::fulltext::tantivy_hotcache::{
    open_lazy_tantivy_split_v2, parse_ksp2_trailer, Ksp2BlockFetcher, Ksp2HotcacheBundle,
    Ksp2Trailer, FT_RANGE_BLOCK_SIZE as BLOCK,
};
use kallima_core::index::spi::FullTextReader;
use kallima_core::runtime::context::SyncExecContextGuard;
use kallima_core::runtime::{ExecutionContext, QueryGuardrailTracker};
use kallima_core::types::{
    AttrValue, Document, Filter, FullTextOptions, TextMatchMode, DEFAULT_TOKENIZER_ID,
};

#[derive(Debug, Default)]
struct Trace {
    blocks: BTreeSet<u64>,
    requests: Vec<std::ops::Range<u64>>,
    batches: Vec<Vec<u64>>,
    truncate_next: bool,
}

// Exercise the trait's default zero budget without a RAM or disk cache.
#[derive(Debug)]
struct Recording {
    split: Arc<[u8]>,
    trace: Mutex<Trace>,
}

impl Ksp2BlockFetcher for Recording {
    fn total_len(&self) -> u64 {
        self.split.len() as u64
    }

    fn fetch_blocks(&self, first: u64, last: u64) -> Result<Vec<Arc<[u8]>>> {
        let mut trace = self.trace.lock().unwrap();
        trace
            .requests
            .push(first * BLOCK..((last + 1) * BLOCK).min(self.total_len()));
        Ok((first..=last)
            .map(|b| {
                trace.blocks.insert(b);
                let end = ((b + 1) * BLOCK).min(self.total_len());
                Arc::from(&self.split[(b * BLOCK) as usize..end as usize])
            })
            .collect())
    }
}

#[derive(Debug)]
struct Batched(Arc<Recording>, Option<u64>);

impl Ksp2BlockFetcher for Batched {
    fn total_len(&self) -> u64 {
        self.0.total_len()
    }

    fn fetch_blocks(&self, first: u64, last: u64) -> Result<Vec<Arc<[u8]>>> {
        self.0.fetch_blocks(first, last)
    }

    fn prefetch_budget(&self) -> u64 {
        1024 * 1024
    }

    fn fetch_block_set(&self, blocks: &[u64]) -> Result<Vec<Arc<[u8]>>> {
        assert!(blocks.windows(2).all(|w| w[0] < w[1]));
        assert!(blocks.len() as u64 * BLOCK <= self.prefetch_budget());
        if self.1.is_some_and(|b| blocks.contains(&b)) {
            return Err(KallimaError::Storage("injected batch failure".into()));
        }
        self.0.trace.lock().unwrap().batches.push(blocks.to_vec());
        let mut out = Vec::new();
        for &block in blocks {
            out.extend(self.fetch_blocks(block, block)?);
        }
        if std::mem::take(&mut self.0.trace.lock().unwrap().truncate_next) {
            out[0] = Arc::from(&out[0][..out[0].len() - 1]);
        }
        Ok(out)
    }
}

#[test]
fn query_batches_sparse_postings_and_adjacent_store_blocks() -> Result<()> {
    // Spread 64 hits over many store pages. Filler terms sort between alpha
    // and zulu so their postings require widely separated blocks of .idx.
    let mut seed = 19u64;
    let mut next = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        seed
    };
    let mut docs = vec![Document::default(); 1024];
    for (i, doc) in docs.iter_mut().enumerate() {
        for _ in 0..8 {
            write!(doc.id, "{:016x}", next()).unwrap();
        }
        let text = doc.text.get_or_insert_default();
        for _ in 0..64 {
            write!(text, "m{:04} ", next() >> 52).unwrap();
        }
        if i % 16 == 0 {
            text.push_str(&"alpha zulu ".repeat(1 + i % 3));
        }
    }
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("ft.idx");
    let backend = default_registry().get_fulltext("tantivy-split-v2")?;
    backend.build(&docs, &path, &Default::default())?;
    let split: Arc<[u8]> = std::fs::read(path)?.into();
    let tail = parse_ksp2_trailer(&split).unwrap().bundle_len().unwrap() as usize;
    let bundle = Ksp2HotcacheBundle::from_bundle_bytes(&split[split.len() - tail..])?;
    // Keep this fixture on the ordinary batched store path.
    assert!(bundle
        .footer
        .entries
        .iter()
        .any(|(name, &(_, len))| { name.ends_with(".fast") && len > 64 * 1024 }));
    let run = |batched: bool, reject, mode| -> Result<_> {
        let rec = Arc::new(Recording {
            split: split.clone(),
            trace: Mutex::default(),
        });
        let source: Arc<dyn Ksp2BlockFetcher> = if batched {
            Arc::new(Batched(rec.clone(), reject))
        } else {
            rec.clone()
        };
        let reader = open_lazy_tantivy_split_v2(bundle.clone(), source, DEFAULT_TOKENIZER_ID)?;
        assert!(rec.trace.lock().unwrap().blocks.is_empty());
        let hits = reader.search_bm25_with_options(
            "alpha zulu",
            &FullTextOptions {
                mode,
                ..Default::default()
            },
            None,
            0,
            64,
        )?;
        let trace = std::mem::take(&mut *rec.trace.lock().unwrap());
        Ok((hits, trace))
    };
    let (expected, plain) = run(false, None, TextMatchMode::Standard)?;
    let (actual, grouped) = run(true, None, TextMatchMode::Standard)?;
    assert_eq!(expected.len(), 64);
    assert_eq!(actual, expected);
    assert_eq!(grouped.blocks, plain.blocks);

    let range = |suffix: &str| {
        let mut entries = bundle.footer.entries.iter();
        let (_, &(start, len)) = entries.find(|(name, _)| name.ends_with(suffix)).unwrap();
        start / BLOCK..=(start + len - 1) / BLOCK
    };
    let idx = range(".idx");
    let store = range(".store");
    let batches = &grouped.batches;
    let sparse = batches
        .iter()
        .flat_map(|b| b.windows(2))
        .find(|w| w.iter().all(|id| idx.contains(id)) && w[1] > w[0] + 1)
        .unwrap_or_else(|| panic!("missing sparse postings batch: {batches:?}"));
    let contiguous = batches
        .iter()
        .flat_map(|b| b.windows(4))
        .find(|w| w.iter().all(|id| store.contains(id)) && w[3] == w[0] + 3)
        .unwrap_or_else(|| panic!("missing contiguous store batch: {batches:?}"));
    for block in [sparse[0], contiguous[1]] {
        let err = run(true, Some(block), TextMatchMode::Standard).unwrap_err();
        assert!(err.to_string().contains("injected batch failure"), "{err}");
    }
    let phrase = TextMatchMode::Phrase { slop: 0 };
    let (reference, plain) = run(false, None, phrase)?;
    let (prefetched, grouped) = run(true, None, phrase)?;
    assert_eq!(reference, prefetched);
    assert_eq!(plain.blocks, grouped.blocks);
    let pos = range(".pos");
    assert!(grouped.batches.iter().flatten().any(|id| pos.contains(id)));

    // Two blocks fit the query memory cap. Larger windows must fall back
    // to demand reads, with no retained query memory or change in results.
    let tracker = QueryGuardrailTracker::new(
        QueryGuardrailsConfig {
            max_memory_per_query: 4 * BLOCK,
            ..Default::default()
        },
        None,
    );
    let ctx = ExecutionContext::builder(Arc::new(ManualClock::new(1)))
        .guardrails(Some(tracker.clone()))
        .build();
    let _guard = SyncExecContextGuard::enter(Some(ctx));
    let (limited, trace) = run(true, None, TextMatchMode::Standard)?;
    assert_eq!(expected, limited);
    assert!(trace.batches.iter().all(|b| b.len() <= 2));
    assert_eq!(tracker.usage().memory_bytes, 0);
    assert!(tracker.usage().peak_memory_bytes <= 4 * BLOCK);
    Ok(())
}

// Keep all physical file offsets and rebuild only the checksummed KHOT bundle.
fn with_hot_slices(
    bundle: &Ksp2HotcacheBundle,
    raw: &[u8],
    size: u64,
) -> Result<Ksp2HotcacheBundle> {
    let mut footer = bundle.footer.clone();
    footer.raw_hotcache_bytes = size;
    let mut payload = serde_json::to_vec(&footer).unwrap();
    let footer_len = payload.len() as u64;
    let compressed = zstd::bulk::compress(raw, 3)?;
    payload.extend_from_slice(&compressed);
    let trailer = Ksp2Trailer {
        footer_len,
        hotcache_len: compressed.len() as u64,
        payload_crc32: crc32fast::hash(&payload),
        version: 2,
    };
    payload.extend_from_slice(&trailer.to_bytes());
    Ksp2HotcacheBundle::from_bundle_bytes(&payload)
}

enum Omit {
    TermInfo,
    Postings,
    ResidentIds,
}

// The body's 16-byte field footer locates the TermInfoStore
// regardless of where Tantivy placed other dictionaries in the composite file.
fn without_hints(
    split: &[u8],
    bundle: &Ksp2HotcacheBundle,
    omit: Omit,
) -> Result<Ksp2HotcacheBundle> {
    use bytes::Buf;

    let trailer = parse_ksp2_trailer(split).unwrap();
    let end = split.len() - trailer.to_bytes().len();
    let raw = zstd::stream::decode_all(&split[end - trailer.hotcache_len as usize..end])?;
    let mut remaining = &raw[12..];
    let mut records = Vec::new();
    let mut info = 0..0;
    while !remaining.is_empty() {
        let record = remaining;
        let name_len = remaining.get_u16_le() as usize;
        let name = std::str::from_utf8(&remaining[..name_len]).unwrap();
        remaining.advance(name_len);
        let offset = remaining.get_u64_le();
        let len = remaining.get_u32_le() as usize;
        if name.ends_with(".term") && len == 16 && &remaining[8..16] == b"\x01\0\0\0\x01\0\0\0" {
            info = offset - (&remaining[..8]).get_u64_le()..offset;
        }
        remaining.advance(len);
        records.push((name, offset, len, &record[..record.len() - remaining.len()]));
    }
    assert!(!info.is_empty());
    let mut kept = raw[..12].to_vec();
    let mut count = 0u32;
    let mut size = 0u64;
    for (name, offset, len, record) in records {
        let remove = match omit {
            Omit::TermInfo => name.ends_with(".term") && info.contains(&offset),
            Omit::ResidentIds => {
                name.ends_with(".fast")
                    && offset == 0
                    && len as u64 == bundle.footer.entries[name].1
            }
            // Drop interior postings slices, preserving 8-byte token counts
            // and the composite footer so opening the index stays free.
            Omit::Postings => {
                name.ends_with(".idx")
                    && len != 8
                    && offset + (len as u64) < bundle.footer.entries[name].1
            }
        };
        if remove {
            continue;
        }
        kept.extend_from_slice(record);
        count += 1;
        size += len as u64;
    }
    assert!(size < bundle.footer.raw_hotcache_bytes);
    kept[8..12].copy_from_slice(&count.to_le_bytes());
    with_hot_slices(bundle, &kept, size)
}

#[test]
fn large_ksp2_dictionary_is_sparse_and_query_local() -> Result<()> {
    use TextMatchMode::{Phrase, Prefix, Standard};

    // Each 320-byte hex string is a single whitespace-delimited body token.
    // Stream the corpus into the ordinary KSP2 writer, with no extra index.
    let word = |row: u64| {
        let mut state = row + 17;
        let mut token = String::with_capacity(320);
        for _ in 0..20 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            write!(token, "{state:016x}").unwrap();
        }
        token
    };
    // The dictionary ordinal of a Unicode ID must not be mistaken for the
    // Tantivy document number. This odd multiplier permutes all 4096 rows.
    let id = |i: u64| format!("文档🦋-{:04}", i * 1777 % 4096);
    let mut docs = (0..4096).map(|i| {
        let suffix = match i {
            0..=2 => "alpha beta",
            3 => "beta alpha",
            20 => "filler middlekey", // Unique term on a short, unbranched path.
            _ => "filler",
        };
        let mut attributes = std::collections::BTreeMap::new();
        attributes.insert("even".into(), AttrValue::Bool(i % 2 == 0));
        if i == 20 {
            attributes.insert("title".into(), AttrValue::String("onlytitle".into()));
        }
        Ok(Document {
            id: id(i),
            // Give the TermInfoStore several aligned blocks without enlarging the long keys.
            text: Some(format!(
                "{} 87rapidfrequency {suffix} p{i} q{i} r{i} s{i}",
                word(i)
            )),
            expires_at_ms: (i == 0).then_some(100),
            attributes,
            ..Default::default()
        })
    });
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("ft.idx");
    let backend = default_registry().get_fulltext("tantivy-split-v2")?;
    backend.build_streaming_with_tokenizer(
        4096,
        &mut docs,
        &path,
        &Default::default(),
        DEFAULT_TOKENIZER_ID,
    )?;
    let local = backend.open(&path)?;
    let split: Arc<[u8]> = std::fs::read(&path)?.into();
    let bundle = Ksp2HotcacheBundle::from_bundle_bytes(&split)?;
    let (_, &(offset, len)) = bundle
        .footer
        .entries
        .iter()
        .find(|(name, _)| name.ends_with(".term"))
        .unwrap();
    assert!(len > 1024 * 1024);
    let terms = offset / BLOCK..(offset + len).div_ceil(BLOCK);
    let rec = Arc::new(Recording {
        split,
        trace: Mutex::default(),
    });
    let open_bundle = |metadata| {
        open_lazy_tantivy_split_v2(
            metadata,
            Arc::new(Batched(rec.clone(), None)),
            DEFAULT_TOKENIZER_ID,
        )
    };
    let open = || open_bundle(bundle.clone());
    let term_reads = || {
        let mut trace = std::mem::take(&mut *rec.trace.lock().unwrap());
        trace.blocks.retain(|b| terms.contains(b));
        trace.blocks
    };
    let check = |reader: &dyn FullTextReader, q: &str, mode, filter, count: usize| -> Result<()> {
        let opts = FullTextOptions {
            mode,
            ..Default::default()
        };
        let expected = local.search_bm25_with_options(q, &opts, filter, 100, 10)?;
        assert_eq!(expected.len(), count, "{q}");
        let actual = reader.search_bm25_with_options(q, &opts, filter, 100, 10)?;
        assert_eq!(actual, expected, "{q}");
        Ok(())
    };
    let a = word(987);
    let b = word(2049);
    let near_miss = format!("{}z", &a[..319]);
    // With no cached slices, even a root miss needs the header and root.
    // Infer the body header's block from that probe, independent of the
    // physical offsets of the other fields in the composite .term file.
    let legacy = open_bundle(with_hot_slices(&bundle, b"KHOT\x01\0\0\0\0\0\0\0", 0)?)?;
    check(legacy.as_ref(), "zz", Standard, None, 0)?;
    let header = {
        let trace = std::mem::take(&mut *rec.trace.lock().unwrap());
        let mut probe = trace
            .batches
            .iter()
            .flatten()
            .copied()
            .filter(|b| terms.contains(b));
        let first = probe.next().expect("missing cold FST header read");
        assert!(probe.any(|b| b > first), "missing cold FST root read");
        first
    };
    check(legacy.as_ref(), &a, Standard, None, 1)?;
    let old_reads = term_reads();
    assert!(old_reads.contains(&header));
    assert!(old_reads.len() * 2 < terms.clone().count());

    // With only the navigation hints, a hot FST path still reads all term
    // information. Ignore the boundary block potentially shared with .store.
    let old = without_hints(&rec.split, &bundle, Omit::TermInfo)?;
    let cold_reads = |metadata, q: &str, count| -> Result<_> {
        check(open_bundle(metadata)?.as_ref(), q, Standard, None, count)?;
        let mut blocks = term_reads();
        blocks.remove(&terms.start);
        Ok(blocks)
    };
    let info = cold_reads(old.clone(), "87rapidfrequency", 10)?;
    assert!(info.len() >= 3, "expected a multi-block store: {info:?}");
    assert!(cold_reads(bundle.clone(), "87rapidfrequency", 10)?.is_empty());
    let before = cold_reads(old, &a, 1)?;
    let after = cold_reads(bundle.clone(), &a, 1)?;
    assert!(after.is_subset(&before) && after.len() < before.len());
    assert!((1..=2).contains(&after.intersection(&info).count()));

    // Measure real aligned postings requests on the same physical split.
    // Each single-term query takes the direct (non-batched) postings path.
    let old = without_hints(&rec.split, &bundle, Omit::Postings)?;
    let (_, &(start, size)) = bundle
        .footer
        .entries
        .iter()
        .find(|(name, _)| name.ends_with(".idx"))
        .unwrap();
    let postings = |metadata, q: &str, count| -> Result<_> {
        let reader = open_bundle(metadata)?;
        assert!(rec.trace.lock().unwrap().requests.is_empty());
        check(reader.as_ref(), q, Standard, None, count)?;
        let trace = std::mem::take(&mut *rec.trace.lock().unwrap());
        let mut stats = (0, 0);
        for span in trace.requests {
            if span.start < start + size && span.end > start {
                stats.0 += 1;
                stats.1 += span.end - span.start;
            }
        }
        Ok(stats)
    };
    for (key, count) in [("87rapidfrequency", 10), ("middlekey", 1)] {
        let (calls, bytes) = postings(old.clone(), key, count)?;
        assert!(calls > 0 && bytes >= BLOCK, "{key}");
        assert_eq!(postings(bundle.clone(), key, count)?, (0, 0), "{key}");
    }
    let cold = postings(old.clone(), &a, 1)?;
    assert!(cold.0 > 0);
    assert_eq!(postings(bundle.clone(), &a, 1)?, cold);
    check(
        open_bundle(old)?.as_ref(),
        "87rapidfrequency alpha",
        Phrase { slop: 0 },
        None,
        2,
    )?;
    term_reads();

    // Same postings and scores, with and without a complete resident .fast.
    // Exercise many 64-hit windows and exclude row zero at the TTL boundary.
    let (_, &(store, size)) = bundle
        .footer
        .entries
        .iter()
        .find(|(name, _)| name.ends_with(".store"))
        .unwrap();
    let old = without_hints(&rec.split, &bundle, Omit::ResidentIds)?;
    let expected = local.search_bm25("87rapidfrequency", None, 100, 4096)?;
    assert_eq!(expected.len(), 4095);
    let expired = id(0);
    assert!(expected.iter().all(|hit| hit.doc_id != expired));
    let even = Filter::Eq {
        field: "even".into(),
        value: AttrValue::Bool(true),
    };
    for (metadata, resident) in [(old, false), (bundle.clone(), true)] {
        let reader = open_bundle(metadata)?;
        let opened = std::mem::take(&mut *rec.trace.lock().unwrap());
        if resident {
            assert!(opened.requests.is_empty());
        }
        assert_eq!(
            reader.search_bm25("87rapidfrequency", None, 100, 4096)?,
            expected
        );
        let trace = std::mem::take(&mut *rec.trace.lock().unwrap());
        if resident {
            assert!(
                trace.requests.is_empty(),
                "unexpected reads: {:?}",
                trace.requests
            );
        } else {
            assert!(trace
                .requests
                .iter()
                .any(|r| r.start < store + size && r.end > store));
        }
        check(
            reader.as_ref(),
            "alpha beta",
            Phrase { slop: 0 },
            Some(&even),
            1,
        )?;
        term_reads();

        let kallima_core::index::spi::DocFilterSet::Allow(expected_filter) =
            local.evaluate_filter(Some(&even), 100)?
        else {
            panic!("expected Allow filter set");
        };
        let kallima_core::index::spi::DocFilterSet::Allow(actual_filter) =
            reader.evaluate_filter(Some(&even), 100)?
        else {
            panic!("expected Allow filter set");
        };
        assert_eq!(actual_filter, expected_filter);
        let filter_trace = std::mem::take(&mut *rec.trace.lock().unwrap());
        if resident {
            assert!(
                !filter_trace
                    .requests
                    .iter()
                    .any(|r| r.start < store + size && r.end > store),
                "evaluate_filter unexpectedly read .store: {:?}",
                filter_trace.requests
            );
        } else {
            assert!(filter_trace
                .requests
                .iter()
                .any(|r| r.start < store + size && r.end > store));
        }
    }

    // Reject at the root, a high-fanout hex branch, and a deep node on a
    // high-document-frequency path in the middle of the dictionary.
    for q in ["zz", "8z", "87rapidfrequencz"] {
        check(open()?.as_ref(), q, Standard, None, 0)?;
        let read = term_reads();
        assert!(read.is_empty(), "cold .term reads for {q}: {read:?}");
    }

    // Filtered misses and text-only boosts must still skip .term completely,
    // while invalid filters still fail validation before sparse skipping.
    let bad_regex = Filter::Regex {
        field: "title".into(),
        pattern: "[unclosed".into(),
    };
    assert!(open()?
        .search_bm25("87rapidfrequencz", Some(&bad_regex), 100, 10)
        .is_err());
    check(
        open()?.as_ref(),
        "87rapidfrequencz",
        Standard,
        Some(&even),
        0,
    )?;
    let filtered_miss = term_reads();
    assert!(
        filtered_miss.is_empty(),
        "filtered hot miss read .term: {filtered_miss:?}"
    );
    let text_boost = FullTextOptions {
        field_boosts: [("text".into(), 2.0)].into(),
        ..Default::default()
    };
    assert!(open()?
        .search_bm25_with_options("87rapidfrequencz", &text_boost, Some(&even), 100, 10)?
        .is_empty());
    let boosted_miss = term_reads();
    assert!(
        boosted_miss.is_empty(),
        "text-boosted hot miss read .term: {boosted_miss:?}"
    );

    // Reopen for each measurement so no warmed dictionary can hide a full read.
    for (q, count) in [("alpha", 3), (a.as_str(), 1), (near_miss.as_str(), 0)] {
        check(open()?.as_ref(), q, Standard, None, count)?;
        let read = term_reads();
        // The first aligned block can overlap a .store read on a hit.
        if count == 0 || header > terms.start {
            assert!(!read.contains(&header), "refetched the FST header for {q}");
        }
        if q != "alpha" {
            assert!(!read.is_empty(), "missing cold path for {q}");
        }
        assert!(
            read.len() * 2 < terms.clone().count(),
            "too many .term blocks for {q}: {read:?}"
        );
    }

    // Alternate keys and modes on one reader. The first query must not leave
    // a partial dictionary in the shared segment's inverted-index cache.
    let lazy = open()?;
    let shared = lazy.as_ref();
    check(shared, &a, Standard, None, 1)?;
    check(shared, &near_miss, Standard, None, 0)?;
    check(shared, &b, Standard, None, 1)?;
    check(shared, &format!("{a} {b}"), Standard, None, 2)?;
    check(shared, &format!("middlekey {a}"), Standard, None, 2)?;
    check(shared, "alpha beta", Phrase { slop: 0 }, None, 2)?;
    check(
        shared,
        "87rapidfrequency alpha",
        Phrase { slop: 0 },
        None,
        2,
    )?;
    check(
        shared,
        &format!("{b} 87rapidfrequency filler"),
        Phrase { slop: 0 },
        None,
        1,
    )?;
    check(shared, "alpha", Standard, Some(&even), 1)?;
    check(shared, &a, Standard, None, 1)?;
    check(shared, &format!("alpha {near_miss}"), Standard, None, 3)?;
    check(shared, "alpha missing", Phrase { slop: 0 }, None, 0)?;
    check(shared, "onlytitle", Standard, None, 0)?;
    let weighted = FullTextOptions {
        field_boosts: [("title".into(), 2.)].into(),
        ..Default::default()
    };
    let by_title =
        |r: &dyn FullTextReader| r.search_bm25_with_options("onlytitle", &weighted, None, 100, 10);
    let expected = by_title(local.as_ref())?;
    assert_eq!(expected.len(), 1);
    // Body miss with an active attribute boost must not fall back to loading
    // the full body .term dictionary into the shared reader.
    term_reads();
    let fresh_weighted = open()?;
    assert_eq!(by_title(fresh_weighted.as_ref())?, expected);
    let weighted_term_reads = term_reads();
    assert!(
        weighted_term_reads.len() * 2 < terms.clone().count(),
        "attr-boosted body miss downloaded full .term: {weighted_term_reads:?}"
    );
    assert!(fresh_weighted
        .search_bm25_with_options("87rapidfrequencz", &weighted, None, 100, 10)?
        .is_empty());
    let weighted_hot_miss = term_reads();
    assert!(
        weighted_hot_miss.is_empty(),
        "attr-boosted hot miss read .term: {weighted_hot_miss:?}"
    );
    assert_eq!(by_title(shared)?, expected);

    // A failed block lookup must not become a cached miss. The same reader
    // can retry immediately and all query-local reservations must be freed.
    {
        let tracker = QueryGuardrailTracker::new(Default::default(), None);
        let ctx = ExecutionContext::builder(Arc::new(ManualClock::new(100)))
            .guardrails(Some(tracker.clone()))
            .build();
        let _guard = SyncExecContextGuard::enter(Some(ctx));
        rec.trace.lock().unwrap().truncate_next = true;
        // A hot rejection must leave the failure armed for the cold path.
        check(shared, "87rapidfrequencz", Standard, None, 0)?;
        assert!(rec.trace.lock().unwrap().truncate_next);
        let err = shared.search_bm25(&a, None, 100, 10).unwrap_err();
        assert!(err.to_string().contains("invalid KSP2 field FST"), "{err}");
        assert_eq!(tracker.usage().memory_bytes, 0);
        check(shared, &a, Standard, None, 1)?;
        assert!(tracker.usage().peak_memory_bytes > 1024 * 1024);
        assert_eq!(tracker.usage().memory_bytes, 0);
    }

    let gate = std::sync::Barrier::new(2);
    let search = |q: &str| {
        gate.wait();
        for _ in 0..4 {
            check(shared, q, Standard, None, 1).unwrap();
        }
    };
    std::thread::scope(|s| {
        s.spawn(|| search(&a));
        s.spawn(|| search(&b));
    });
    check(shared, "alph", Prefix, None, 3)?;
    check(shared, &b, Standard, None, 1)?;

    // Too little room for a private dictionary. The ordinary Tantivy path
    // reads the full dictionary but must produce the same ranking.
    term_reads();
    let tracker = QueryGuardrailTracker::new(
        QueryGuardrailsConfig {
            max_memory_per_query: BLOCK,
            ..Default::default()
        },
        None,
    );
    let ctx = ExecutionContext::builder(Arc::new(ManualClock::new(100)))
        .guardrails(Some(tracker.clone()))
        .build();
    let _guard = SyncExecContextGuard::enter(Some(ctx));
    check(open()?.as_ref(), &a, Standard, None, 1)?;
    assert!(term_reads().len() * 2 >= terms.count());
    assert_eq!(tracker.usage().memory_bytes, 0);
    assert!(tracker.usage().peak_memory_bytes <= BLOCK);
    Ok(())
}
