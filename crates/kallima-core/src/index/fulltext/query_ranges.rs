//! Batch the independent reads that Tantivy's synchronous API issues one at a time.
//! Ask the real postings and store readers for their ranges. This avoids duplicating
//! Tantivy's private composite offsets, skip index or compression format.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::rc::Rc;
use std::sync::Arc;

use tantivy::query::Query;
use tantivy::schema::IndexRecordOption;
use tantivy::{DocAddress, Searcher, TantivyDocument, TantivyError};

use super::tantivy_hotcache::{Ksp2BlockFetcher, FT_RANGE_BLOCK_SIZE};
use crate::error::{KallimaError, Result};
use crate::runtime::{
    check_current_interrupt_now, current_guardrails, reserve_current_query_memory, QueryMemoryGuard,
};

const WINDOW: usize = 64;
type Block = bytes::Bytes;

fn backend(err: impl std::fmt::Display) -> KallimaError {
    // Demand reads cross Tantivy's io::Error boundary. Preserve the active
    // query's cancellation, deadline or byte guardrail on either path.
    if let Err(interrupt) = check_current_interrupt_now() {
        return interrupt;
    }
    KallimaError::Backend {
        engine: "tantivy-split-v2",
        message: err.to_string(),
    }
}

// An internal control signal only. A real WouldBlock from storage is still an error.
#[derive(Debug, thiserror::Error)]
#[error("deferred KSP2 block read")]
struct Deferred;

fn deferred(error: &io::Error) -> bool {
    error.get_ref().is_some_and(|err| err.is::<Deferred>())
}

struct Window {
    fetcher: Arc<dyn Ksp2BlockFetcher>,
    capacity: usize,
    pending: BTreeSet<u64>,
    pinned: BTreeMap<u64, Block>,
    reservations: Vec<QueryMemoryGuard>,
    overflow: bool,
}

struct Active {
    window: Rc<RefCell<Window>>,
    probing: bool,
}

thread_local! {
    // Only synchronous calls on this query worker see the probe. Other threads
    // sharing the reader, and other splits on this thread, use normal reads.
    static ACTIVE: RefCell<Option<Active>> = const { RefCell::new(None) };
}

pub(super) fn intercept(
    fetcher: &Arc<dyn Ksp2BlockFetcher>,
    name: &str,
    first: u64,
    last: u64,
) -> io::Result<Option<Vec<Block>>> {
    ACTIVE.with_borrow(|active| {
        let Some(active) = active else {
            return Ok(None);
        };
        let mut w = active.window.borrow_mut();
        if !Arc::ptr_eq(fetcher, &w.fetcher)
            || !(name.ends_with(".idx") || name.ends_with(".pos") || name.ends_with(".store"))
        {
            return Ok(None);
        }
        if last - first < w.capacity as u64 {
            if let Some(blocks) = (first..=last)
                .map(|b| w.pinned.get(&b).cloned())
                .collect::<Option<Vec<_>>>()
            {
                return Ok(Some(blocks));
            }
        }
        if !active.probing {
            return Ok(None);
        }
        for block in first..=last {
            if w.pinned.contains_key(&block) || w.pending.contains(&block) {
                continue;
            }
            if w.pinned.len() + w.pending.len() == w.capacity {
                w.overflow = true;
                break;
            }
            w.pending.insert(block);
        }
        Err(io::Error::new(io::ErrorKind::WouldBlock, Deferred))
    })
}

pub(super) struct Batch(Rc<RefCell<Window>>);

impl Batch {
    pub(super) fn new(fetcher: Option<&Arc<dyn Ksp2BlockFetcher>>) -> Option<Self> {
        let fetcher = fetcher?;
        let mut bytes = fetcher.prefetch_budget();
        if let Some(g) = current_guardrails() {
            let limit = g.limits().max_memory_per_query;
            if limit > 0 {
                bytes = bytes.min(limit.saturating_sub(g.usage().memory_bytes) / 2);
            }
        }
        let capacity = (bytes / FT_RANGE_BLOCK_SIZE).min(WINDOW as u64) as usize;
        if capacity < 2 {
            return None;
        }
        Some(Self(Rc::new(RefCell::new(Window {
            fetcher: fetcher.clone(),
            capacity,
            pinned: BTreeMap::new(),
            pending: BTreeSet::new(),
            reservations: Vec::new(),
            overflow: false,
        }))))
    }

    fn scoped<T>(&self, probing: bool, op: impl FnOnce() -> T) -> T {
        struct Restore(Option<Active>);
        impl Drop for Restore {
            fn drop(&mut self) {
                ACTIVE.set(self.0.take());
            }
        }
        let _restore = Restore(ACTIVE.replace(Some(Active {
            window: self.0.clone(),
            probing,
        })));
        op()
    }

    pub(super) fn replay<T>(&self, op: impl FnOnce() -> T) -> T {
        self.scoped(false, op)
    }

    // Pin these blocks until replay even if RAM admission fails or the disk
    // evicts a block mid-batch. Oversized windows use ordinary demand reads.
    fn fetch(&self) -> Result<bool> {
        check_current_interrupt_now()?;
        let mut w = self.0.borrow_mut();
        if w.overflow || w.pending.is_empty() {
            return Ok(false);
        }
        let ids: Vec<_> = std::mem::take(&mut w.pending).into_iter().collect();
        let bytes = FT_RANGE_BLOCK_SIZE * ids.len() as u64;
        if bytes > w.fetcher.prefetch_budget() {
            return Ok(false);
        }
        // A merged HTTP response and its individual cache blocks briefly coexist.
        let Ok(reservation) = reserve_current_query_memory(2 * bytes) else {
            return Ok(false);
        };
        let blocks = match w.fetcher.fetch_leased_block_set(&ids) {
            // Other queries may consume the available memory while we wait.
            // Retry smaller demand reads for transport or block pressure.
            Err(KallimaError::ResourceExhausted { pool, .. })
                if pool == crate::runtime::MemoryPoolKind::InflightIo.as_str()
                    || pool == crate::runtime::MemoryPoolKind::BlockAndPartitionCache.as_str() =>
            {
                return Ok(false)
            }
            result => result?,
        };
        check_current_interrupt_now()?;
        if blocks.len() != ids.len()
            || ids.iter().zip(&blocks).any(|(&id, block)| {
                let start = id * FT_RANGE_BLOCK_SIZE;
                block.len() as u64
                    != FT_RANGE_BLOCK_SIZE.min(w.fetcher.total_len().saturating_sub(start))
            })
        {
            return Err(KallimaError::CorruptArtifact(
                "incomplete KSP2 query batch".into(),
            ));
        }
        w.pinned.extend(ids.into_iter().zip(blocks));
        w.reservations.push(reservation);
        Ok(true)
    }

    pub(super) fn postings(&self, searcher: &Searcher, text: &dyn Query) -> Result<()> {
        let mut terms = BTreeMap::new();
        text.query_terms(&mut |term, positions| {
            if terms.len() <= WINDOW {
                *terms.entry(term).or_insert(false) |= positions;
            }
        });
        if terms.len() < 2 || terms.len().saturating_mul(searcher.segment_readers().len()) > WINDOW
        {
            return Ok(());
        }
        let mut reads = Vec::new();
        for segment in searcher.segment_readers() {
            for (&term, &positions) in &terms {
                check_current_interrupt_now()?;
                let index = segment.inverted_index(term.field()).map_err(backend)?;
                match index.get_term_info(term).map_err(backend)? {
                    Some(info) => reads.push((index, info, positions)),
                    // A missing term can short-circuit phrase scoring.
                    None if positions => return Ok(()),
                    None => {}
                }
            }
        }
        // Tantivy resolves positions after the postings slice. Once postings
        // are pinned, a second pass discovers the remaining phrase reads.
        for second in [false, true] {
            self.scoped(true, || {
                for (index, info, positions) in &reads {
                    if second && !positions {
                        continue;
                    }
                    let option = if *positions {
                        IndexRecordOption::WithFreqsAndPositions
                    } else {
                        IndexRecordOption::WithFreqs
                    };
                    if let Err(e) = index.read_postings_from_terminfo(info, option) {
                        if !deferred(&e) {
                            return Err(backend(e));
                        }
                    }
                }
                Ok(())
            })?;
            if !self.fetch()? || !terms.values().any(|pos| *pos) {
                break;
            }
        }
        Ok(())
    }

    pub(super) fn documents(
        fetcher: &Arc<dyn Ksp2BlockFetcher>,
        searcher: &Searcher,
        top: &[(f32, DocAddress)],
        mut emit: impl FnMut(f32, TantivyDocument),
    ) -> Result<()> {
        for chunk in top.chunks(WINDOW) {
            check_current_interrupt_now()?;
            let Some(batch) = Self::new(Some(fetcher)).filter(|_| chunk.len() > 1) else {
                for &(score, address) in chunk {
                    emit(score, searcher.doc(address).map_err(backend)?);
                }
                continue;
            };
            // Keep decoded hot hits in rank order. Only deferred lookups are retried.
            let mut docs = Vec::with_capacity(chunk.len());
            batch.scoped(true, || {
                for &(_, address) in chunk {
                    docs.push(match searcher.doc(address) {
                        Ok(doc) => Some(doc),
                        Err(TantivyError::IoError(e)) if deferred(&e) => None,
                        Err(e) => return Err(backend(e)),
                    });
                }
                Ok(())
            })?;
            batch.fetch()?;
            batch.replay(|| -> Result<()> {
                for (&(score, address), doc) in chunk.iter().zip(docs) {
                    let doc = match doc {
                        Some(doc) => doc,
                        None => searcher.doc(address).map_err(backend)?,
                    };
                    emit(score, doc);
                }
                Ok(())
            })?;
        }
        Ok(())
    }
}
