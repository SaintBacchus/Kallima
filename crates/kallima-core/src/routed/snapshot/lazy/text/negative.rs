//! Negative evidence belongs to exactly one immutable, fixed-time cut.
//! Keep no IDs, scores, readers or per-document arrays. Each entry is
//! bounded to 4096 segment summaries and one short normalized token.
use super::*;
use std::{collections::VecDeque, sync::Mutex};

const MAX_SEGMENTS: usize = 4096;
const MAX_TERMS: usize = 16;

#[derive(Default, Clone, Copy)]
pub(super) struct Summary {
    pub rows: usize,
    pub docs: u64,
    pub length: u64,
}

impl TryFrom<crate::storage::root_chain::points::Totals> for Summary {
    type Error = KallimaError;

    fn try_from(totals: crate::storage::root_chain::points::Totals) -> Result<Self> {
        Ok(Self {
            rows: usize::try_from(totals.rows).map_err(|_| damaged())?,
            docs: totals.docs,
            length: totals.length,
        })
    }
}

pub(super) struct Evidence {
    token: String,
    segments: Vec<Option<Summary>>,
}

#[derive(Default)]
pub(in crate::routed::snapshot::lazy) struct Negatives(Mutex<VecDeque<Arc<Evidence>>>);

impl Negatives {
    pub(super) fn plan(
        &self,
        terms: &Terms,
        q: &RoutedQuery,
        count: usize,
        record: &mut Option<Evidence>,
    ) -> Plan {
        if crate::runtime::current_bypass_cache()
            || q.filter.is_some()
            || count > MAX_SEGMENTS
            || terms.tokens.len() > 64
            || terms.tokens.iter().any(|t| t.len() > 256)
        {
            return Plan::default();
        }
        let cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let known: Vec<_> = terms
            .tokens
            .iter()
            .filter_map(|token| cache.iter().find(|v| &v.token == token).cloned())
            .collect();
        // A single term's complete posting walk can prove its absence.
        // Neither a failed phrase nor a filtered miss establishes this.
        if let [token] = terms.tokens.as_slice() {
            if terms.slop.is_none() && known.is_empty() {
                *record = Some(Evidence {
                    token: token.clone(),
                    segments: vec![None; count],
                });
            }
        }
        // Partial phrase evidence can eliminate every segment, but
        // must not suppress a persistent probe for an unknown term.
        if known.len() != terms.tokens.len()
            && (terms.slop.is_none()
                || known.is_empty()
                || !(0..count).all(|i| known.iter().any(|entry| entry.segments[i].is_some())))
        {
            return Plan::default();
        }
        Plan {
            known,
            phrase: terms.slop.is_some(),
        }
    }

    pub(super) fn publish(&self, entry: Evidence) {
        if entry.segments.iter().all(Option::is_none) {
            return;
        }
        let mut cache = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if cache.iter().any(|e| e.token == entry.token) {
            return;
        }
        if cache.len() == MAX_TERMS {
            cache.pop_front();
        }
        cache.push_back(Arc::new(entry));
    }
}

#[derive(Default)]
pub(super) struct Plan {
    known: Vec<Arc<Evidence>>,
    phrase: bool,
}

impl Plan {
    pub(super) fn has_evidence(&self) -> bool {
        !self.known.is_empty()
    }

    pub(super) fn absent(&self, object: usize) -> Option<Summary> {
        // OR requires all terms absent. A phrase needs every token, so
        // any absent token suffices, regardless of order or slop.
        let mut it = self.known.iter().map(|e| e.segments[object]);
        if self.phrase {
            it.flatten().next()
        } else {
            let first = it.next()??;
            it.all(|s| s.is_some()).then_some(first)
        }
    }
}

impl Evidence {
    pub(super) fn mark(&mut self, object: usize, summary: Summary) {
        self.segments[object] = Some(summary);
    }
}
