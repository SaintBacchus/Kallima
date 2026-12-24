//! Evaluate one atomic request in caller order on a private copy of the pinned root.
//! Only materialized replacements and deletes reach partition WALs.
use super::*;
use crate::error::KallimaError::{InvalidArgument, PreconditionFailed};
use crate::types::{
    validate_validity_window, validate_vector_space_name, AttrValue, MAX_NAMED_VECTOR_SPACES,
};

fn check_fields(
    id: &str,
    importance: Option<f32>,
    attrs: &BTreeMap<String, AttrValue>,
) -> Result<()> {
    if id.is_empty()
        || importance.is_some_and(|x| !x.is_finite())
        || attrs
            .values()
            .any(|v| matches!(v, AttrValue::F64(x) if !x.is_finite()))
    {
        return Err(InvalidArgument(
            "empty document ID or non-finite scalar".into(),
        ));
    }
    Ok(())
}

fn check_vector(v: &[f32], expected: usize) -> Result<()> {
    if v.is_empty() || !v.iter().all(|x| x.is_finite()) {
        return Err(InvalidArgument("empty or non-finite vector".into()));
    }
    if v.len() != expected {
        return Err(KallimaError::DimensionMismatch {
            expected,
            actual: v.len(),
        });
    }
    Ok(())
}

fn replacement(mut d: Document, state: &mut WriteState) -> Result<Document> {
    if let Some(schema) = &state.schema {
        schema.apply_to_upsert_attrs(&mut d.attributes)?;
    }
    check_fields(&d.id, d.importance, &d.attributes)?;
    validate_validity_window(d.valid_from_ms, d.valid_until_ms)?;
    if let Some(v) = &d.vector {
        check_vector(v, *state.vector_dim.get_or_insert(v.len()))?;
    }
    for (name, v) in &d.named_vectors {
        validate_vector_space_name(name)?;
        check_vector(v, *state.named_dims.entry(name.clone()).or_insert(v.len()))?;
        if state.named_dims.len() > MAX_NAMED_VECTOR_SPACES {
            return Err(InvalidArgument("too many named vector spaces".into()));
        }
    }
    // A user upsert cannot forge lineage or reinforcement metadata.
    d.superseded_by = None;
    d.access_count = 0;
    d.last_accessed_at_ms = None;
    Ok(d)
}

pub(super) fn normalize(
    changes: &[Change],
    epoch: u64,
    now: i64,
    docs: &mut BTreeMap<String, Document>,
    state: &mut WriteState,
) -> Result<(Vec<WalOp>, Vec<SupersedeResult>)> {
    if changes.is_empty() {
        return Err(InvalidArgument("empty write batch".into()));
    }
    let mut ops = Vec::with_capacity(changes.len());
    let mut results = Vec::new();
    let mut batch_ts = now;
    // Remove the complete touched set once. Normalize repeated keys in caller
    // order, then put only their final versions back into the expiry summary.
    let mut live = docs.values().filter(|d| d.is_alive(now)).count() as u64;
    if let Some(summary) = &mut state.live {
        for doc in docs.values() {
            summary.remove(doc.expires_at_ms)?;
        }
        live = live
            .checked_add(summary.count())
            .ok_or_else(|| KallimaError::CorruptArtifact("live count overflow".into()))?;
    }
    for Change { op, condition } in changes {
        // An acknowledged revision can invalidate its own precondition.
        if let WalOp::Supersede {
            idempotency_key: Some(key),
            old_id,
            new_document,
            effective_at_ms,
        } = op
        {
            if key.is_empty() {
                return Err(InvalidArgument("empty idempotency key".into()));
            }
            if let Some(id) = state.legacy_keys.get(key) {
                // Compacted v3 receipts retain only (key, new_id). Require
                // evidence of the same transition before recognizing a retry.
                if id != &new_document.id
                    || !docs.get(old_id).is_some_and(|d| {
                        d.superseded_by.as_ref() == Some(id)
                            && d.valid_until_ms == Some(*effective_at_ms)
                    })
                {
                    return Err(PreconditionFailed(
                        "cannot verify compacted revision".into(),
                    ));
                }
                results.push(SupersedeResult {
                    namespace: state.namespace.clone(),
                    wal_seq: state.wal_seq,
                    old_id: old_id.clone(),
                    new_id: id.clone(),
                    effective_at_ms: *effective_at_ms,
                    deduplicated: true,
                });
                continue;
            }
            if let Some(previous) = state.keys.get(key) {
                if &previous.old_id != old_id
                    || previous.new_id != new_document.id
                    || previous.effective_at_ms != *effective_at_ms
                {
                    return Err(PreconditionFailed(
                        "revision key belongs to a different transition".into(),
                    ));
                }
                results.push(SupersedeResult {
                    deduplicated: true,
                    ..previous.clone()
                });
                continue;
            }
        }
        match condition {
            WriteCondition::IfManifestEpochEq { epoch: expected } if *expected != epoch => {
                return Err(PreconditionFailed("root epoch mismatch".into()));
            }
            WriteCondition::IfDocUpdatedAtEq {
                id,
                expected_updated_at_ms,
            } => {
                let actual = docs
                    .get(id)
                    .filter(|d| d.is_alive(now))
                    .map(|d| d.updated_at_ms);
                if actual != *expected_updated_at_ms {
                    return Err(PreconditionFailed(format!(
                        "updated_at_ms mismatch for '{id}'"
                    )));
                }
                if let Some(t) = actual {
                    let next = t
                        .checked_add(1)
                        .ok_or_else(|| PreconditionFailed("document timestamp exhausted".into()))?;
                    batch_ts = batch_ts.max(next);
                }
            }
            WriteCondition::None | WriteCondition::IfManifestEpochEq { .. } => {}
        }
        // A later unconditional write must not lower a version advanced by CAS
        // under a frozen or backward-moving clock.
        let mut ts = batch_ts;
        let mut advance = |id: &str| -> Result<()> {
            if let Some(old) = docs.get(id).filter(|d| d.is_alive(now)) {
                ts =
                    ts.max(old.updated_at_ms.checked_add(1).ok_or_else(|| {
                        PreconditionFailed("document timestamp exhausted".into())
                    })?);
            }
            Ok(())
        };
        match op {
            WalOp::Upsert { document } => advance(&document.id)?,
            WalOp::Patch { patch } => advance(&patch.id)?,
            WalOp::Supersede {
                old_id,
                new_document,
                ..
            } => {
                advance(old_id)?;
                advance(&new_document.id)?;
            }
            _ => {}
        }
        let document = match op {
            WalOp::Delete { id } => {
                if id.is_empty() {
                    return Err(InvalidArgument("empty delete ID".into()));
                }
                live -= u64::from(docs.remove(id).is_some_and(|d| d.is_alive(now)));
                ops.push(WalOp::Delete { id: id.clone() });
                continue;
            }
            WalOp::Patch { patch } => {
                let mut p = patch.clone();
                if let Some(schema) = &state.schema {
                    schema.apply_to_patch(&mut p)?;
                }
                check_fields(&p.id, p.importance, &p.set_attributes)?;
                validate_validity_window(p.valid_from_ms, p.valid_until_ms)?;
                let Some(d) = docs.get_mut(&p.id).filter(|d| d.is_alive(now)) else {
                    continue;
                };
                // Only a matched CAS advances the transaction clock. A local
                // version bump must not extend TTL or date unrelated writes.
                p.apply_to(d, batch_ts);
                d.updated_at_ms = ts;
                validate_validity_window(d.valid_from_ms, d.valid_until_ms)?;
                live -= u64::from(!d.is_alive(now));
                ops.push(WalOp::Upsert {
                    document: d.clone(),
                });
                continue;
            }
            WalOp::Upsert { document } => {
                let mut d = replacement(document.clone(), state)?;
                let previous = docs.get(&d.id).filter(|old| old.is_alive(now));
                // Zero denotes an omitted creation timestamp on this input surface.
                d.updated_at_ms = if previous.is_none() && d.created_at_ms != 0 {
                    d.created_at_ms
                } else {
                    ts
                };
                if d.created_at_ms == 0 {
                    d.created_at_ms = previous.map_or(ts, |old| old.created_at_ms);
                }
                d
            }
            WalOp::Supersede {
                old_id,
                new_document,
                effective_at_ms,
                idempotency_key,
            } => {
                if old_id.is_empty() || old_id == &new_document.id {
                    return Err(InvalidArgument("invalid supersede IDs".into()));
                }
                let old = docs
                    .get_mut(old_id)
                    .filter(|d| d.is_alive(now))
                    .ok_or_else(|| {
                        InvalidArgument(format!("missing or expired target '{old_id}'"))
                    })?;
                if old.superseded_by.is_some() {
                    return Err(PreconditionFailed(format!("'{old_id}' already superseded")));
                }
                validate_validity_window(old.valid_from_ms, Some(*effective_at_ms))?;
                old.valid_until_ms = Some(*effective_at_ms);
                old.superseded_by = Some(new_document.id.clone());
                old.updated_at_ms = ts;
                ops.push(WalOp::Upsert {
                    document: old.clone(),
                });

                let mut d = new_document.clone();
                d.valid_from_ms.get_or_insert(*effective_at_ms);
                if d.created_at_ms == 0 {
                    d.created_at_ms = ts;
                }
                d.updated_at_ms = ts;
                let result = SupersedeResult {
                    namespace: state.namespace.clone(),
                    wal_seq: state
                        .wal_seq
                        .checked_add(1)
                        .ok_or_else(|| InvalidArgument("WAL sequence exhausted".into()))?,
                    old_id: old_id.clone(),
                    new_id: d.id.clone(),
                    effective_at_ms: *effective_at_ms,
                    deduplicated: false,
                };
                if let Some(key) = idempotency_key {
                    state.keys.insert(key.clone(), result.clone());
                }
                results.push(result);
                replacement(d, state)?
            }
            _ => return Err(InvalidArgument("unsupported routed WAL operation".into())),
        };
        let old = docs.insert(document.id.clone(), document.clone());
        live -= u64::from(old.is_some_and(|d| d.is_alive(now)));
        live += u64::from(document.is_alive(now));
        if let Some(limit) = state.quota.max_docs.filter(|&limit| live > limit) {
            return Err(KallimaError::QuotaExceeded {
                namespace: state.namespace.clone(),
                resource: "max_docs",
                current: live,
                limit,
            });
        }
        ops.push(WalOp::Upsert { document });
    }
    if let Some(summary) = &mut state.live {
        for doc in docs.values() {
            summary.add(doc.expires_at_ms)?;
        }
        if summary.count() != live {
            return Err(KallimaError::CorruptArtifact(
                "inconsistent live count".into(),
            ));
        }
    }
    Ok((ops, results))
}
