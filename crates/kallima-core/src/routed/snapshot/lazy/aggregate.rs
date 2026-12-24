//! Group a fixed scan without retaining one accumulator per distinct value.
//! Keys admitted to the resident map never spill. Other keys are reduced in
//! scan order, then both sources enter the same external count ranking.
use super::LazySnapshot;
use crate::plan::{lookup_doc_field, AggAccumulator};
use crate::runtime::{
    check_current_interrupt, check_current_interrupt_now, check_current_result_rows,
};
use crate::storage::root_chain::{with_scratch_limit, Spool};
use crate::{AggMetric, AggOp, AggregateGroup, AttrValue, KallimaError, Result, ScalarValue};
use std::collections::BTreeMap;

fn damaged() -> KallimaError {
    KallimaError::CorruptArtifact("invalid aggregate spill row".into())
}

// Avoid rounding through JSON, including when a running integer sum is
// promoted to float. Non-numeric, non-null inputs all affect SUM identically.
fn encode_term(value: ScalarValue) -> Vec<u8> {
    let (tag, bytes) = match value {
        ScalarValue::Null => return Vec::new(),
        ScalarValue::I64(n) => (0, n.to_le_bytes()),
        ScalarValue::F64(n) => (1, n.to_le_bytes()),
        _ => return vec![2],
    };
    let mut out = Vec::with_capacity(9);
    out.push(tag);
    out.extend_from_slice(&bytes);
    out
}

fn decode_term(data: &[u8]) -> Result<ScalarValue> {
    match data {
        [] => Ok(ScalarValue::Null),
        [0, n @ ..] => Ok(ScalarValue::I64(i64::from_le_bytes(
            n.try_into().map_err(|_| damaged())?,
        ))),
        [1, n @ ..] => Ok(ScalarValue::F64(f64::from_le_bytes(
            n.try_into().map_err(|_| damaged())?,
        ))),
        [2] => Ok(ScalarValue::Bool(false)),
        _ => Err(damaged()),
    }
}

fn decode_key(key: &str) -> Result<Option<AttrValue>> {
    let token = key.strip_suffix('}').ok_or_else(damaged)?;
    if matches!(token.as_bytes().first(), Some(b'-' | b'0'..=b'9'))
        && token.contains(['.', 'e', 'E'])
    {
        // Parse the shortest round-tripping decimal without a JSON intermediate.
        return Ok(Some(AttrValue::F64(token.parse().map_err(|_| damaged())?)));
    }
    serde_json::from_str(token).map_err(|_| damaged())
}

struct Bucket {
    count: usize,
    sum: AggAccumulator,
}

impl Default for Bucket {
    fn default() -> Self {
        Self {
            count: 0,
            sum: AggAccumulator::new(AggOp::Sum),
        }
    }
}

impl Bucket {
    fn observe(&mut self, value: &ScalarValue) {
        self.count += 1;
        self.sum.observe(value);
    }

    fn rank(self, key: &str, output: &mut Spool) -> Result<()> {
        output.insert(
            &format!("{:016x}{key}", !self.count),
            encode_term(self.sum.finalize()),
        )
    }
}

impl LazySnapshot {
    /// Group by one scalar attribute. Missing keys form a single null group.
    /// Each output carries the row count and, if requested, a `sum_<field>`
    /// metric using the query planner's numeric promotion and null rules.
    /// Order matches the engine's count descending, JSON key ascending.
    ///
    /// The scan uses at most 51,200 rows per batch. Each of the two active
    /// sort buffers is limited by run_rows and run_bytes (encoded payload,
    /// excluding map overhead and bounded merge cursors). scratch_bytes is
    /// shared across all temporary runs. Return false to stop emitting.
    pub async fn aggregate_by(
        &self,
        group_field: &str,
        sum_field: Option<&str>,
        run_rows: usize,
        run_bytes: u64,
        scratch_bytes: u64,
        mut emit: impl FnMut(AggregateGroup) -> Result<bool>,
    ) -> Result<()> {
        check_current_interrupt_now()?;
        if group_field.trim().is_empty() || sum_field.is_some_and(|f| f.trim().is_empty()) {
            return Err(KallimaError::InvalidArgument(
                "empty aggregate field".into(),
            ));
        }
        let metric = sum_field.map(|f| AggMetric::sum(f).output_name());
        with_scratch_limit(scratch_bytes, async {
            let mut resident = BTreeMap::<String, Bucket>::new();
            let mut remaining = run_bytes;
            let mut overflow = Spool::new(run_rows, run_bytes)?;
            let mut ordinal = 0usize;
            Box::pin(self.scan_inner(None, 51_200, |doc| {
                check_current_interrupt(ordinal)?;
                let attr = doc.attributes.get(group_field);
                if matches!(attr, Some(AttrValue::StringList(_))) {
                    return Err(KallimaError::InvalidArgument(
                        "group key must be scalar".into(),
                    ));
                }
                let mut key = serde_json::to_string(&attr)
                    .map_err(|e| KallimaError::Serialization(e.to_string()))?;
                // All single-key JSON maps share a prefix. Keep the closing
                // brace so numeric prefixes (1 and 10) sort as full maps do.
                key.push('}');
                let term = sum_field.map_or(ScalarValue::Null, |f| lookup_doc_field(doc, f));
                let charge = (key.len() + std::mem::size_of::<Bucket>()) as u64;
                if let Some(bucket) = resident.get_mut(&key) {
                    bucket.observe(&term);
                } else if resident.len() < run_rows && charge <= remaining {
                    remaining -= charge;
                    resident.entry(key).or_default().observe(&term);
                } else {
                    // Spool coalesces equal keys. Preserve every contribution
                    // and the exact evaluation order even across merge levels.
                    overflow.insert(&format!("{key}{ordinal:016x}"), encode_term(term))?;
                }
                ordinal += 1;
                Ok(true)
            }))
            .await?;
            check_current_interrupt_now()?;
            let mut ranked = Spool::new(run_rows, run_bytes)?;
            for (i, (key, bucket)) in resident.into_iter().enumerate() {
                check_current_interrupt(i)?;
                bucket.rank(&key, &mut ranked)?;
            }
            let mut active: Option<(String, Bucket)> = None;
            for (i, row) in overflow.sorted()?.enumerate() {
                check_current_interrupt(i)?;
                let (mut key, data) = row?;
                let end = key.len().checked_sub(16).ok_or_else(damaged)?;
                if !key.is_char_boundary(end) {
                    return Err(damaged());
                }
                key.truncate(end);
                if let Some((previous, bucket)) = active.take_if(|(k, _)| *k != key) {
                    bucket.rank(&previous, &mut ranked)?;
                }
                active
                    .get_or_insert_with(|| (key, Bucket::default()))
                    .1
                    .observe(&decode_term(&data)?);
            }
            if let Some((key, bucket)) = active {
                bucket.rank(&key, &mut ranked)?;
            }
            for (i, row) in ranked.sorted()?.enumerate() {
                check_current_interrupt_now()?;
                check_current_result_rows(i + 1)?;
                let (key, data) = row?;
                let (count, key) = key.split_at_checked(16).ok_or_else(damaged)?;
                let count = !usize::from_str_radix(count, 16).map_err(|_| damaged())?;
                let mut metrics = BTreeMap::new();
                if let Some(name) = &metric {
                    metrics.insert(name.clone(), decode_term(&data)?);
                }
                if !emit(AggregateGroup {
                    key: BTreeMap::from([(group_field.to_owned(), decode_key(key)?)]),
                    count,
                    metrics,
                })? {
                    break;
                }
            }
            check_current_interrupt_now()
        })
        .await
    }
}
