//! Primary vector partition statistics. A missing count in any live IVF
//! segment makes the maximum unknown. Never substitute a planning estimate.
use super::{SegmentRef, TableStats};
use crate::cache::{lazy_rabitq::VEC_HEADER_CACHE_FILE, OpenedSegment};
use crate::index::vector::{artifact_nlist, rabitq_nlist};
use crate::storage::kseg::{read_cached_kseg_v2_footer, VEC_ARTIFACT_FILE};
use std::path::Path;

pub(super) fn merge(
    stats: &mut TableStats,
    segment: &SegmentRef,
    opened: Option<&OpenedSegment>,
    dir: Option<&Path>,
) {
    let engine = &segment.vector_engine;
    if !stats.vector_nlist_known || segment.live_docs() == 0 || !engine.starts_with("ivf-") {
        return;
    }
    let count = opened
        .and_then(|reader| {
            if let Some(lazy) = &reader.lazy_rabitq {
                Some(lazy.nlist())
            } else {
                // Without a footer has_remote_vec falls back to a file
                // existence check. Missing cache data cannot prove zero.
                reader.vec_reader.as_ref()?.partition_count()
            }
        })
        .or(segment.vector_nlist)
        .or_else(|| (stats.vector_dim == 0).then_some(0))
        .or_else(|| local_count(segment, dir?));

    match count {
        Some(n) if n <= segment.doc_count => stats.vector_nlist = stats.vector_nlist.max(n),
        _ => {
            stats.vector_nlist = 0;
            stats.vector_nlist_known = false;
        }
    }
}

fn local_count(segment: &SegmentRef, dir: &Path) -> Option<usize> {
    let engine = &segment.vector_engine;
    if let Some(n) = artifact_nlist(engine, &dir.join(VEC_ARTIFACT_FILE))
        .ok()
        .flatten()
    {
        return Some(n);
    }
    if engine.starts_with("ivf-rabitq") {
        if let Ok(n) = rabitq_nlist(engine, &dir.join(VEC_HEADER_CACHE_FILE), true) {
            return Some(n);
        }
    }
    // Older segments can lack a primary vector column in a namespace that
    // gained one later. A missing local file by itself cannot prove absence.
    let footer = read_cached_kseg_v2_footer(dir).ok()??;
    (footer.meta.seg_id == segment.seg_id
        && footer.meta.vector_engine == segment.vector_engine
        && footer.meta.doc_count == segment.doc_count
        && footer.meta.vector_count == 0
        && !footer.has_entry(VEC_ARTIFACT_FILE))
    .then_some(0)
}

#[cfg(test)]
mod tests;
