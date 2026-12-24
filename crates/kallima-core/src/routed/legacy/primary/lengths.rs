//! Compute exact field lengths once, using the same tokenizer as the body
//! postings. Retain lazy frame addresses for the covering primary index.
use super::*;
use crate::types::{tokenize_with, DEFAULT_TOKENIZER_ID};

// The split-v2 backend omits terms larger than this wire-format limit.
const MAX_TERM_BYTES: usize = u16::MAX as usize - 5;
const MERGE_BYTES: u64 = 4 << 20;

fn body_tokens(text: Option<&str>) -> Result<Vec<String>> {
    let tokens = tokenize_with(DEFAULT_TOKENIZER_ID, text.unwrap_or_default());
    if tokens.iter().any(|term| term.len() > MAX_TERM_BYTES) {
        return Err(KallimaError::UnsupportedManifest(
            "body term exceeds the split-v2 posting limit".into(),
        ));
    }
    u32::try_from(tokens.len()).map_err(|_| invalid())?;
    Ok(tokens)
}

pub(super) async fn collect(
    store: &StorageClient,
    physical: &str,
    reference: &SegmentRef,
    seg: &ActiveSegment,
    mut filter: Option<(&mut BodyFilter, &mut Impacts)>,
) -> Result<Vec<u32>> {
    if reference.tokenizer_id != DEFAULT_TOKENIZER_ID {
        return Err(KallimaError::UnsupportedManifest(
            "text lengths require the default body tokenizer".into(),
        ));
    }
    let docs = &seg.reader.docs;
    let kcol = docs.kcol().ok_or_else(|| {
        KallimaError::UnsupportedManifest("text lengths require KCOL documents".into())
    })?;
    let mut result = Vec::with_capacity(docs.len());
    visit(store, physical, reference, seg, 1, |row, value| {
        crate::runtime::check_current_interrupt(row as usize)?;
        if row as usize != result.len() {
            return Err(invalid());
        }
        result.push(if seg.is_idx_deleted(row) {
            0
        } else {
            let tokens = body_tokens(value.as_deref())?;
            if let Some((filter, impacts)) = &mut filter {
                impacts.row(kcol.doc_id(row), &tokens);
                let (from, until, _) = kcol.bitemporal(row);
                filter.row(&tokens, kcol.timestamps(row).2, from, until);
            }
            tokens.len() as u32
        });
        Ok(())
    })
    .await?;
    if result.len() != reference.doc_count {
        return Err(invalid());
    }
    Ok(result)
}

// Sample at most 32 frames spread across the first segment. No sampled
// frequency or document ID is used in scoring.
pub(super) async fn sample(
    store: &StorageClient,
    physical: &str,
    reference: &SegmentRef,
    seg: &ActiveSegment,
) -> Result<Impacts> {
    let stride = seg.reader.docs.len().div_ceil(BLOCK * 32).max(1);
    let mut sample = Sample::default();
    visit(store, physical, reference, seg, stride, |row, value| {
        crate::runtime::check_current_interrupt(row as usize)?;
        if !seg.is_idx_deleted(row) {
            sample.observe(body_tokens(value.as_deref())?);
        }
        Ok(())
    })
    .await?;
    Ok(sample.select())
}

async fn visit(
    store: &StorageClient,
    physical: &str,
    reference: &SegmentRef,
    seg: &ActiveSegment,
    stride: usize,
    mut record: impl FnMut(u32, Option<String>) -> Result<()>,
) -> Result<()> {
    let docs = &seg.reader.docs;
    let kcol = docs.kcol().ok_or_else(invalid)?;
    if !docs.is_lazy() {
        kcol.scan_text(|row, _, text| {
            if (row as usize / BLOCK).is_multiple_of(stride) {
                record(row, text)?;
            }
            Ok(())
        })?;
    } else {
        let path = store.segment_key(physical, &reference.seg_id);
        let mut next = 0;
        let pages = docs.len().div_ceil(BLOCK);
        while next < pages {
            let first = next;
            let mut range = docs.text_frame(first).ok_or_else(invalid)?.range;
            next += 1;
            while stride == 1 && next < pages {
                let frame = docs.text_frame(next).ok_or_else(invalid)?;
                if frame.range.start != range.end || frame.range.end - range.start > MERGE_BYTES {
                    break;
                }
                range.end = frame.range.end;
                next += 1;
            }
            let end_page = next;
            next += stride - 1;
            let bytes = store
                .get_range(&path, range.clone())
                .await?
                .filter(|b| b.len() as u64 == range.end - range.start)
                .ok_or_else(invalid)?;
            for page in first..end_page {
                let frame = docs.text_frame(page).ok_or_else(invalid)?;
                let start = (frame.range.start - range.start) as usize;
                let end = (frame.range.end - range.start) as usize;
                let raw = frame.decode(bytes.get(start..end).ok_or_else(invalid)?)?;
                let from = page * BLOCK;
                let count = (docs.len() - from).min(BLOCK);
                let rows: Vec<_> = (0..count).map(|i| (i, (from + i) as u32)).collect();
                let mut text = vec![None; count];
                kcol.text_rows(page, &raw, &rows, &mut text)?;
                for ((_, row), value) in rows.into_iter().zip(text) {
                    record(row, value)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token_count(text: Option<&str>) -> Result<usize> {
        body_tokens(text).map(|tokens| tokens.len())
    }

    #[test]
    fn length_uses_body_tokens_and_rejects_dropped_terms() -> Result<()> {
        assert_eq!(token_count(None)?, 0);
        assert_eq!(token_count(Some("..."))?, 0);
        assert_eq!(token_count(Some("the star star 灵芝"))?, 3);
        assert_eq!(token_count(Some(&"z".repeat(MAX_TERM_BYTES)))?, 1);
        assert!(matches!(
            token_count(Some(&"z".repeat(MAX_TERM_BYTES + 1))),
            Err(KallimaError::UnsupportedManifest(_))
        ));
        Ok(())
    }
}
