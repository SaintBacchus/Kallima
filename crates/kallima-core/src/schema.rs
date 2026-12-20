use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::error::{KallimaError, Result};
use crate::types::{AttrValue, PatchDoc};

fn default_true() -> bool {
    true
}

/// Named immutable snapshot pin stored inside `Manifest.pinned_snapshots`.
/// Any manifest epoch, `.kseg`, or `.del` reachable from an unexpired `PinnedSnapshot`
/// is protected from Compactor GC and orphan sweeping.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedSnapshot {
    pub name: String,
    pub epoch: u64,
    pub created_at_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub expires_at_ms: Option<i64>,
}

impl PinnedSnapshot {
    #[inline]
    pub fn is_active(&self, now_ms: i64) -> bool {
        self.expires_at_ms.is_none_or(|exp| exp > now_ms)
    }
}

/// Reference to a historical point-in-time snapshot for read-only `as_of` queries
/// and zero-rebuild `restore_namespace`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SnapshotRef {
    Epoch(u64),
    TimestampMs(i64),
    Tag(String),
}

/// Summary metadata for a retained historical manifest epoch returned by `list_snapshots`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotInfo {
    pub epoch: u64,
    pub updated_at_ms: i64,
    pub live_docs: usize,
    pub segment_count: usize,
    pub total_segment_bytes: u64,
    #[serde(default)]
    pub pinned_names: Vec<String>,
}

/// Fine-grained optimistic concurrency precondition evaluated atomically inside
/// the serialized namespace write critical section after syncing latest remote state.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WriteCondition {
    #[default]
    None,
    /// Succeeds only if the namespace's latest Manifest epoch equals `epoch`.
    IfManifestEpochEq { epoch: u64 },
    /// Succeeds only if document `id` currently has `updated_at_ms == expected_updated_at_ms`
    /// (`Some(ts)` requires the doc to be live with that exact timestamp; `None` requires the doc
    /// to be absent / deleted / expired).
    IfDocUpdatedAtEq {
        id: String,
        expected_updated_at_ms: Option<i64>,
    },
}

impl WriteCondition {
    #[inline]
    pub fn is_none(&self) -> bool {
        matches!(self, WriteCondition::None)
    }
}

/// Schema enforcement mode persisted inside `Manifest.schema`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SchemaMode {
    /// Schemaless by default; declared `default_value` and `I64 -> F64` widening still apply.
    #[default]
    Flexible,
    /// Rejects unknown attribute fields, type mismatches (except safe `I64 -> F64` widening),
    /// and missing non-nullable fields without a `default_value`.
    Strict,
}

/// Supported scalar/list attribute types for `NamespaceSchema`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FieldType {
    Bool,
    I64,
    F64,
    String,
    StringList,
}

impl FieldType {
    pub fn of_value(val: &AttrValue) -> Self {
        match val {
            AttrValue::Bool(_) => FieldType::Bool,
            AttrValue::I64(_) => FieldType::I64,
            AttrValue::F64(_) => FieldType::F64,
            AttrValue::String(_) => FieldType::String,
            AttrValue::StringList(_) => FieldType::StringList,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            FieldType::Bool => "bool",
            FieldType::I64 => "i64",
            FieldType::F64 => "f64",
            FieldType::String => "string",
            FieldType::StringList => "string_list",
        }
    }

    /// Coerces `val` to match `self` if identical or safely widenable (`I64 -> F64`).
    pub fn coerce_value(self, val: AttrValue) -> std::result::Result<AttrValue, FieldType> {
        let actual = FieldType::of_value(&val);
        if actual == self {
            return Ok(val);
        }
        match (self, val) {
            (FieldType::F64, AttrValue::I64(i)) => Ok(AttrValue::F64(i as f64)),
            _ => Err(actual),
        }
    }
}

/// Per-field type, nullability, and zero-rewrite default specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldSpec {
    pub field_type: FieldType,
    #[serde(default = "default_true")]
    pub nullable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_value: Option<AttrValue>,
}

/// Optional per-namespace attribute schema enabling strict write validation and
/// zero-rewrite read-time default projection over legacy segments.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct NamespaceSchema {
    #[serde(default)]
    pub mode: SchemaMode,
    #[serde(default)]
    pub fields: BTreeMap<String, FieldSpec>,
}

impl NamespaceSchema {
    /// Validates field names and default values, normalizing any `I64` default for an `F64` field.
    pub fn validate_and_normalize(&mut self) -> Result<()> {
        for (name, spec) in &mut self.fields {
            if name.trim().is_empty() {
                return Err(KallimaError::InvalidArgument(
                    "schema field name cannot be empty".into(),
                ));
            }
            if let Some(def) = spec.default_value.take() {
                match spec.field_type.coerce_value(def) {
                    Ok(coerced) => spec.default_value = Some(coerced),
                    Err(actual) => {
                        return Err(KallimaError::InvalidArgument(format!(
                            "schema default_value for field '{name}' has type '{}', expected '{}'",
                            actual.name(),
                            spec.field_type.name()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Validates that evolving from `prev` (with optional existing live docs) to `self`
    /// performs no destructive type narrowing when `self.mode == SchemaMode::Strict`.
    pub fn validate_evolution_from(
        &self,
        prev: Option<&NamespaceSchema>,
        has_existing_docs: bool,
    ) -> Result<()> {
        if self.mode != SchemaMode::Strict {
            return Ok(());
        }
        if let Some(old) = prev {
            for (field, old_spec) in &old.fields {
                match self.fields.get(field) {
                    None => {
                        if old.mode == SchemaMode::Strict && has_existing_docs {
                            return Err(KallimaError::InvalidArgument(format!(
                                "incompatible strict schema evolution: cannot drop field '{field}' while namespace has live documents"
                            )));
                        }
                    }
                    Some(new_spec) => {
                        let compatible_type = old_spec.field_type == new_spec.field_type
                            || (old_spec.field_type == FieldType::I64
                                && new_spec.field_type == FieldType::F64);
                        if !compatible_type {
                            return Err(KallimaError::InvalidArgument(format!(
                                "incompatible strict schema evolution: cannot change field '{field}' from '{}' to '{}'",
                                old_spec.field_type.name(),
                                new_spec.field_type.name()
                            )));
                        }
                        if old_spec.nullable
                            && !new_spec.nullable
                            && new_spec.default_value.is_none()
                            && has_existing_docs
                        {
                            return Err(KallimaError::InvalidArgument(format!(
                                "incompatible strict schema evolution: field '{field}' cannot become non-nullable without a default_value"
                            )));
                        }
                    }
                }
            }
        }
        if has_existing_docs {
            for (field, new_spec) in &self.fields {
                let is_new = prev.is_none_or(|old| !old.fields.contains_key(field));
                if is_new && !new_spec.nullable && new_spec.default_value.is_none() {
                    return Err(KallimaError::InvalidArgument(format!(
                        "incompatible strict schema evolution: new non-nullable field '{field}' requires a default_value when live documents exist"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validates and normalizes attributes for an `Upsert` document:
    /// - In `Strict` mode: rejects unknown keys, type mismatches (allowing `I64 -> F64` widening),
    ///   and missing non-nullable fields without `default_value`.
    /// - In both modes: widens `I64 -> F64` for declared `F64` fields and fills `default_value`
    ///   for absent declared fields.
    pub fn apply_to_upsert_attrs(&self, attrs: &mut BTreeMap<String, AttrValue>) -> Result<()> {
        let keys: Vec<String> = attrs.keys().cloned().collect();
        for key in keys {
            match self.fields.get(&key) {
                None => {
                    if self.mode == SchemaMode::Strict {
                        let hint = crate::error::format_did_you_mean(
                            &key,
                            self.fields.keys().map(String::as_str),
                        );
                        return Err(KallimaError::InvalidArgument(format!(
                            "strict schema violation: unknown attribute field '{key}'{hint}"
                        )));
                    }
                }
                Some(spec) => {
                    if let Some(val) = attrs.remove(&key) {
                        match spec.field_type.coerce_value(val.clone()) {
                            Ok(coerced) => {
                                attrs.insert(key, coerced);
                            }
                            Err(actual) => {
                                if self.mode == SchemaMode::Strict {
                                    return Err(KallimaError::InvalidArgument(format!(
                                        "strict schema violation: field '{key}' expected '{}', got '{}'",
                                        spec.field_type.name(),
                                        actual.name()
                                    )));
                                }
                                // In Flexible mode, preserve dynamic value as-is.
                                attrs.insert(key, val);
                            }
                        }
                    }
                }
            }
        }

        for (field, spec) in &self.fields {
            if !attrs.contains_key(field) {
                if let Some(ref def) = spec.default_value {
                    attrs.insert(field.clone(), def.clone());
                } else if self.mode == SchemaMode::Strict && !spec.nullable {
                    return Err(KallimaError::InvalidArgument(format!(
                        "strict schema violation: missing required non-nullable field '{field}'"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validates and normalizes a `PatchDoc` against `self`.
    pub fn apply_to_patch(&self, patch: &mut PatchDoc) -> Result<()> {
        let keys: Vec<String> = patch.set_attributes.keys().cloned().collect();
        for key in keys {
            match self.fields.get(&key) {
                None => {
                    if self.mode == SchemaMode::Strict {
                        let hint = crate::error::format_did_you_mean(
                            &key,
                            self.fields.keys().map(String::as_str),
                        );
                        return Err(KallimaError::InvalidArgument(format!(
                            "strict schema violation: unknown attribute field '{key}' in patch{hint}"
                        )));
                    }
                }
                Some(spec) => {
                    if let Some(val) = patch.set_attributes.remove(&key) {
                        match spec.field_type.coerce_value(val.clone()) {
                            Ok(coerced) => {
                                patch.set_attributes.insert(key, coerced);
                            }
                            Err(actual) => {
                                if self.mode == SchemaMode::Strict {
                                    return Err(KallimaError::InvalidArgument(format!(
                                        "strict schema violation: field '{key}' expected '{}', got '{}'",
                                        spec.field_type.name(),
                                        actual.name()
                                    )));
                                }
                                patch.set_attributes.insert(key, val);
                            }
                        }
                    }
                }
            }
        }

        if self.mode == SchemaMode::Strict {
            for key in &patch.unset_attributes {
                if let Some(spec) = self.fields.get(key) {
                    if !spec.nullable && spec.default_value.is_none() {
                        return Err(KallimaError::InvalidArgument(format!(
                            "strict schema violation: cannot unset non-nullable field '{key}' without default_value"
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Applies read-time `default_value` projection and `I64 -> F64` widening onto documents
    /// loaded from older segments without rewriting those segments.
    pub fn apply_read_defaults(
        &self,
        attrs: &mut BTreeMap<String, AttrValue>,
        attr_projection: Option<&HashSet<&str>>,
    ) {
        for (field, spec) in &self.fields {
            if let Some(proj) = attr_projection {
                if !proj.contains(field.as_str()) {
                    continue;
                }
            }
            if let Some(val) = attrs.get_mut(field) {
                if spec.field_type == FieldType::F64 {
                    if let AttrValue::I64(i) = *val {
                        *val = AttrValue::F64(i as f64);
                    }
                }
            } else if let Some(ref def) = spec.default_value {
                attrs.insert(field.clone(), def.clone());
            }
        }
    }
}

/// Validates a named snapshot tag (`1..=128` ASCII/UTF-8 printable chars without whitespace/control chars).
pub fn validate_snapshot_name(name: &str) -> Result<()> {
    if name.is_empty() || name.len() > 128 {
        return Err(KallimaError::InvalidArgument(
            "snapshot name must be between 1 and 128 bytes".into(),
        ));
    }
    if name
        .chars()
        .any(|c| c.is_control() || c.is_whitespace() || c == '/')
    {
        return Err(KallimaError::InvalidArgument(format!(
            "invalid snapshot name '{name}': whitespace, control chars, and '/' are disallowed"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_schema_strict_widening_and_defaults() {
        let mut schema = NamespaceSchema {
            mode: SchemaMode::Strict,
            fields: BTreeMap::from([
                (
                    "score".into(),
                    FieldSpec {
                        field_type: FieldType::F64,
                        nullable: false,
                        default_value: Some(AttrValue::I64(1)),
                    },
                ),
                (
                    "tier".into(),
                    FieldSpec {
                        field_type: FieldType::String,
                        nullable: true,
                        default_value: Some(AttrValue::String("free".into())),
                    },
                ),
            ]),
        };
        schema.validate_and_normalize().expect("valid schema");
        assert_eq!(
            schema.fields["score"].default_value,
            Some(AttrValue::F64(1.0))
        );

        let mut attrs = BTreeMap::from([("score".into(), AttrValue::I64(42))]);
        schema
            .apply_to_upsert_attrs(&mut attrs)
            .expect("widens I64->F64");
        assert_eq!(attrs["score"], AttrValue::F64(42.0));
        assert_eq!(attrs["tier"], AttrValue::String("free".into()));

        let mut bad_type = BTreeMap::from([("score".into(), AttrValue::String("nope".into()))]);
        assert!(schema.apply_to_upsert_attrs(&mut bad_type).is_err());

        let mut unknown = BTreeMap::from([("extra".into(), AttrValue::Bool(true))]);
        assert!(schema.apply_to_upsert_attrs(&mut unknown).is_err());

        // Narrowing F64 -> I64 rejected in Strict mode
        let narrowed = NamespaceSchema {
            mode: SchemaMode::Strict,
            fields: BTreeMap::from([(
                "score".into(),
                FieldSpec {
                    field_type: FieldType::I64,
                    nullable: false,
                    default_value: Some(AttrValue::I64(1)),
                },
            )]),
        };
        assert!(narrowed
            .validate_evolution_from(Some(&schema), true)
            .is_err());
    }
}
