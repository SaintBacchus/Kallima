//! Optional KHOT slices and cold pages of Tantivy 0.22's body TermInfoStore. Only its block
//! boundaries are needed here. Tantivy still interprets every TermInfo and
//! reads the original postings and positions at the original ordinals.
use std::collections::BTreeSet;
use std::ops::Range;

use super::term_hotcache::{Slice, Window};

pub(super) const MAX_STORE: usize = 256 * 1024;
// A query may page a larger store than we are prepared to copy at pack time.
// The complete metadata is bounded separately from the packed payload.
pub(super) const MAX_PAGED_STORE: usize = 8 << 20;
const MAX_DIRECTORY: usize = 1 << 20;
const MAX_HINTS: usize = 16 * 1024;
const MAX_PAYLOAD: usize = 8 * 1024;
const TERMS: usize = 256;
const HEADER: usize = 16;
// Packed byte offset (u64), reference TermInfo (28 B), three bit widths.
const RECORD: usize = 8 + 28 + 3;

fn word(bytes: &[u8]) -> Option<usize> {
    usize::try_from(u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?)).ok()
}

pub(super) fn directory_len(terms: usize) -> Option<usize> {
    let len = HEADER.checked_add(terms.div_ceil(TERMS).checked_mul(RECORD)?)?;
    (terms != 0 && len <= MAX_DIRECTORY).then_some(len)
}

/// Check the entire directory before using any offsets. The first term of a
/// block is inline. Subsequent terms have three packed values each, followed
/// by the final postings and positions offsets and byte alignment.
fn blocks(directory: &[u8], terms: usize, total: usize) -> Option<Vec<Range<usize>>> {
    let base = directory_len(terms)?;
    if directory.len() != base
        || word(directory)? != base - HEADER
        || word(&directory[8..])? != terms
        || total > MAX_PAGED_STORE
    {
        return None;
    }
    let mut spans = Vec::with_capacity(terms.div_ceil(TERMS));
    let mut pos = base;
    for (i, record) in directory[HEADER..]
        .as_chunks::<RECORD>()
        .0
        .iter()
        .enumerate()
    {
        if word(record)? != pos - base {
            return None;
        }
        let [freq, postings, positions] = record[RECORD - 3..] else {
            return None;
        };
        if freq > 32 || postings == 0 || postings > 56 || positions > 56 {
            return None;
        }
        let count = (terms - i * TERMS).min(TERMS);
        let offsets = usize::from(postings) + usize::from(positions);
        let bits = (count - 1) * (offsets + usize::from(freq)) + offsets;
        let end = pos.checked_add(bits.div_ceil(8))?;
        if end > total {
            return None;
        }
        spans.push(pos..end);
        pos = end;
    }
    (pos == total).then_some(spans)
}

/// Unlike the small hot-store fallback, distant ordinals should not pull in
/// every intervening page. The caller coalesces and deduplicates block IDs.
pub(super) fn packed_ranges(
    directory: &[u8],
    terms: usize,
    total: usize,
    ordinals: impl Iterator<Item = u64>,
) -> Option<Vec<Range<usize>>> {
    let spans = blocks(directory, terms, total)?;
    let mut ranges = Vec::new();
    for ord in ordinals {
        let ord = usize::try_from(ord).ok()?;
        if ord >= terms {
            return None;
        }
        if !ord.is_multiple_of(TERMS) {
            ranges.push(spans.get(ord / TERMS)?.clone());
        }
    }
    Some(ranges)
}

pub(super) fn collect(
    name: &str,
    start: usize,
    store: &[u8],
    terms: usize,
    ordinals: impl Iterator<Item = u64>,
) -> Option<Vec<Slice>> {
    let len = directory_len(terms).filter(|&n| n <= MAX_HINTS)?;
    let directory = store.get(..len)?;
    let spans = blocks(directory, terms, store.len())?;
    let mut out = vec![(name.to_owned(), start as u64, directory.to_vec())];
    let mut budget = (MAX_HINTS - directory.len()).min(MAX_PAYLOAD);
    let mut seen = BTreeSet::new();
    for ord in ordinals {
        let ord = usize::try_from(ord).ok()?;
        if ord >= terms {
            return None;
        }
        if ord.is_multiple_of(TERMS) {
            continue; // The directory already holds this term's full metadata.
        }
        let block = ord / TERMS;
        let span = spans.get(block)?;
        if seen.insert(block) && !span.is_empty() && span.len() <= budget {
            budget -= span.len();
            out.push((
                name.to_owned(),
                start.checked_add(span.start)? as u64,
                store[span.clone()].to_vec(),
            ));
        }
    }
    Some(out)
}

/// Fill the query-private store with the checked directory and complete hot
/// blocks. Only ordinals reachable through the projected FST can be read.
/// Return the minimal contiguous span of missing packed blocks, or an
/// empty range for a complete hit. Many distant terms must not turn one
/// cold store GET into one GET per term. None selects the original read.
pub(super) fn project(
    hot: Window<'_>,
    start: usize,
    store: &mut [u8],
    terms: usize,
    ordinals: impl Iterator<Item = u64>,
) -> Option<Range<usize>> {
    let directory = hot.get(start..start.checked_add(directory_len(terms)?)?)?;
    let spans = blocks(directory, terms, store.len())?;
    store[..directory.len()].copy_from_slice(directory);
    let mut missing = start..start;
    for ord in ordinals {
        let ord = usize::try_from(ord).ok()?;
        if ord >= terms {
            return None;
        }
        if ord.is_multiple_of(TERMS) {
            continue; // Inline reference TermInfo.
        }
        let span = spans.get(ord / TERMS)?;
        let range = start.checked_add(span.start)?..start.checked_add(span.end)?;
        if let Some(data) = hot.get(range.clone()) {
            store[span.clone()].copy_from_slice(data);
        } else if missing.is_empty() {
            missing = range;
        } else {
            missing.start = missing.start.min(range.start);
            missing.end = missing.end.max(range.end);
        }
    }
    Some(missing)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    // Two full blocks and a two-term final block. Each has 1-bit frequencies
    // and 2-bit offsets for both postings and positions.
    fn fixture() -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend((3 * RECORD as u64).to_le_bytes());
        bytes.extend(514u64.to_le_bytes());
        for offset in [0u64, 160, 320] {
            bytes.extend(offset.to_le_bytes());
            bytes.extend([0; 28]);
            bytes.extend([1, 2, 2]);
        }
        bytes.extend([0x55; 322]);
        bytes
    }

    #[test]
    fn term_info_ranges_require_a_consistent_directory() {
        let original = fixture();
        let len = directory_len(514).unwrap();
        let good = &original[..len];
        assert_eq!(
            blocks(good, 514, original.len()).unwrap().last(),
            Some(&(len + 320..len + 322))
        );
        for bad in [0, 8, HEADER, HEADER + RECORD, len - 3, len - 2, len - 1] {
            let mut bytes = good.to_vec();
            bytes[bad] = 0xff;
            assert!(blocks(&bytes, 514, original.len()).is_none(), "{bad}");
        }
        assert!(blocks(&good[..len - 1], 514, original.len()).is_none());
        assert!(blocks(good, 514, original.len() + 1).is_none());
        assert!(blocks(good, 514, original.len() - 1).is_none());
        assert!(directory_len(usize::MAX).is_none());
        assert!(directory_len(0).is_none());
    }

    #[test]
    fn only_complete_blocks_can_satisfy_non_reference_ordinals() {
        let data = fixture();
        let refs = collect("body.term", 120, &data, 514, [0, 256, 512].into_iter()).unwrap();
        assert_eq!(refs.len(), 1);
        let len = directory_len(514).unwrap();
        let hints = collect(
            "body.term",
            120,
            &data,
            514,
            [256, 257, 258, 257].into_iter(),
        )
        .unwrap();
        assert_eq!(hints.len(), 2);
        let mut slices: Vec<(usize, Arc<[u8]>)> = hints
            .into_iter()
            .map(|(_, start, bytes)| (start as usize, bytes.into()))
            .collect();
        let mut out = vec![0; data.len()];
        let hot = Window {
            start: 20,
            slices: &slices,
        };
        let missing = project(hot, 100, &mut out, 514, [0, 257, 512].into_iter()).unwrap();
        assert!(missing.is_empty());
        assert_eq!(&out[..len], &data[..len]);
        assert_eq!(&out[len + 160..len + 320], &data[len + 160..len + 320]);
        assert_eq!(&out[len..len + 160], &[0; 160]);
        assert_eq!(
            project(hot, 100, &mut out, 514, [513, 255].into_iter()),
            Some(100 + len..100 + data.len())
        );
        assert!(project(hot, 100, &mut out, 514, [514].into_iter()).is_none());
        slices[1].1 = Arc::from(&slices[1].1[..159]);
        let partial = Window {
            start: 20,
            slices: &slices,
        };
        assert_eq!(
            project(partial, 100, &mut out, 514, [257].into_iter()),
            Some(100 + len + 160..100 + len + 320)
        );
        slices[0].1 = Arc::from(&data[..len - 1]);
        let truncated = Window {
            start: 20,
            slices: &slices,
        };
        assert!(project(truncated, 100, &mut out, 514, [257].into_iter()).is_none());
    }
}
