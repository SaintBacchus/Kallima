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
    FT_RANGE_BLOCK_SIZE as BLOCK,
};
use kallima_core::runtime::context::SyncExecContextGuard;
use kallima_core::runtime::{ExecutionContext, QueryGuardrailTracker};
use kallima_core::types::{Document, FullTextOptions, TextMatchMode, DEFAULT_TOKENIZER_ID};

#[derive(Debug, Default)]
struct Trace {
    blocks: BTreeSet<u64>,
    batches: Vec<Vec<u64>>,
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
