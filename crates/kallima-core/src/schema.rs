use std::collections::{BTreeMap, BTreeSet, HashSet};

use serde::{Deserialize, Serialize};

use crate::dtype::{common_supertype, DType};
use crate::error::{format_did_you_mean, KallimaError, Result};
use crate::types::{AttrValue, Document, PatchDoc};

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

    /// Maps a [`FieldType`] to its Layer 0 logical [`DType`].
    pub fn to_dtype(self) -> DType {
        match self {
            FieldType::Bool => DType::Bool,
            FieldType::I64 => DType::I64,
            FieldType::F64 => DType::F64,
            FieldType::String => DType::Utf8,
            FieldType::StringList => DType::List {
                elem: Box::new(DType::Utf8),
            },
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
    /// Creates an empty [`NamespaceSchema`] with the given [`SchemaMode`].
    pub fn new(mode: SchemaMode) -> Self {
        Self {
            mode,
            fields: BTreeMap::new(),
        }
    }

    /// Builder helper attaching one declared field to this [`NamespaceSchema`].
    pub fn with_field(mut self, name: impl Into<String>, spec: FieldSpec) -> Self {
        self.fields.insert(name.into(), spec);
        self
    }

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

// =============================================================================
// Slice 15: Immutable `ColumnId: u32` & Online Safe Schema Evolution (`ColumnCatalog`)
// =============================================================================

/// Reserved physical `ColumnId` (`0`) for the dynamic `_overflow` column storing unbounded
/// long-tail schemaless attribute keys beyond `max_promoted_columns`.
pub const OVERFLOW_COLUMN_ID: u32 = 0;

/// Reserved physical column name for dynamic long-tail overflow storage.
pub const OVERFLOW_COLUMN_NAME: &str = "_overflow";

/// Default upper bound on promoted dynamic (non-schema-declared) schemaless columns that
/// receive dedicated `ColumnId`s. Additional ad-hoc keys pack cleanly into `_overflow` (`id = 0`).
pub const DEFAULT_MAX_PROMOTED_COLUMNS: usize = 256;

/// Built-in / reserved field names disallowed in user column DDL (`add_column` / `rename_column` / `drop_column`).
pub const RESERVED_COLUMN_NAMES: [&str; 8] = [
    OVERFLOW_COLUMN_NAME,
    "id",
    "_id",
    "text",
    "_text",
    "created_at_ms",
    "updated_at_ms",
    "expires_at_ms",
];

fn default_next_column_id() -> u32 {
    1
}

fn default_max_promoted_columns() -> usize {
    DEFAULT_MAX_PROMOTED_COLUMNS
}

/// Validates a user attribute column name for DDL (`add_column`, `rename_column`, `drop_column`).
pub fn validate_column_name(name: &str) -> Result<()> {
    if name.trim().is_empty() || name.len() > 256 {
        return Err(KallimaError::InvalidArgument(
            "column name must be between 1 and 256 bytes and non-whitespace".into(),
        ));
    }
    if name.chars().any(char::is_control) {
        return Err(KallimaError::InvalidArgument(format!(
            "invalid column name '{name}': control characters are disallowed"
        )));
    }
    if RESERVED_COLUMN_NAMES.contains(&name) {
        return Err(KallimaError::InvalidArgument(format!(
            "column name '{name}' is reserved"
        )));
    }
    Ok(())
}

/// Infers a Layer 0 [`DType`] from a dynamic [`AttrValue`].
pub fn infer_dtype_from_attr(val: &AttrValue) -> DType {
    match val {
        AttrValue::Bool(_) => DType::Bool,
        AttrValue::I64(_) => DType::I64,
        AttrValue::F64(_) => DType::F64,
        AttrValue::String(_) => DType::Utf8,
        AttrValue::StringList(_) => DType::List {
            elem: Box::new(DType::Utf8),
        },
    }
}

/// Metadata for one active promoted or schema-declared column inside [`ColumnCatalog`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnEntry {
    /// Immutable monotonically assigned physical `ColumnId` (`>= 1`; `0` is reserved for `_overflow`).
    pub id: u32,
    /// Logical column [`DType`].
    pub dtype: DType,
    /// `false` for active columns in [`ColumnCatalog::columns`].
    #[serde(default)]
    pub dropped: bool,
    /// `true` when explicitly declared via [`NamespaceSchema`] or `add_column` (exempt from dynamic cap).
    #[serde(default)]
    pub schema_declared: bool,
    /// Manifest epoch when this `ColumnId` was allocated.
    #[serde(default)]
    pub created_epoch: u64,
    /// Manifest epoch when dropped (`None` while active).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dropped_epoch: Option<u64>,
    /// Optional legacy physical column name for binding pre-Slice-15 untagged segments (`column_id == None`).
    /// Always `None` for freshly added columns so they NEVER bind to stale untagged columns of the same name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_name: Option<String>,
    /// Optional read-time default value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_value: Option<AttrValue>,
}

/// Audit & safety record for a permanently retired `ColumnId` (never reused; masked out on older segments).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DroppedColumnInfo {
    pub id: u32,
    pub last_name: String,
    pub dtype: DType,
    #[serde(default)]
    pub created_epoch: u64,
    pub dropped_epoch: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_name: Option<String>,
}

/// Conflict-free per-namespace immutable `ColumnId: u32` registry persisted inside `Manifest.column_catalog`.
///
/// - **WAL Never Allocates IDs**: `KWAL` records always store human-readable column names for 100%
///   lock-free multi-writer compatibility with zero central coordinator.
/// - **Manifest CAS Allocation**: IDs are allocated monotonically only during explicit DDL
///   (`add_column` / `rename_column` / `drop_column` / `set_namespace_schema`) or Compaction.
/// - **Dynamic Key Explosion Guard**: schema-declared columns + up to `max_promoted_columns` (`256`)
///   most frequent schemaless columns receive dedicated `ColumnId >= 1`; long-tail ad-hoc keys pack
///   into reserved `_overflow` (`ColumnId = 0`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColumnCatalog {
    #[serde(default = "default_next_column_id")]
    pub next_column_id: u32,
    #[serde(default = "default_max_promoted_columns")]
    pub max_promoted_columns: usize,
    /// Active logical column name -> immutable [`ColumnEntry`].
    #[serde(default)]
    pub columns: BTreeMap<String, ColumnEntry>,
    /// Permanently retired `ColumnId`s (never reused; masked out when reading historical segments).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub dropped_columns: BTreeMap<u32, DroppedColumnInfo>,
    /// Explicitly dropped long-tail `_overflow` key names (masked when reading older `_overflow` blobs).
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub dropped_overflow_names: BTreeSet<String>,
}

impl Default for ColumnCatalog {
    fn default() -> Self {
        Self {
            next_column_id: default_next_column_id(),
            max_promoted_columns: default_max_promoted_columns(),
            columns: BTreeMap::new(),
            dropped_columns: BTreeMap::new(),
            dropped_overflow_names: BTreeSet::new(),
        }
    }
}

/// Global counts across all output chunks retain the same deterministic
/// frequency and type decisions as a single large segment.
#[derive(Default)]
pub(crate) struct PromotionCounts(BTreeMap<String, (usize, DType)>);

impl PromotionCounts {
    pub(crate) fn observe(&mut self, doc: &Document) {
        for (k, v) in &doc.attributes {
            if RESERVED_COLUMN_NAMES.contains(&k.as_str()) {
                continue;
            }
            let vdt = infer_dtype_from_attr(v);
            self.0
                .entry(k.clone())
                .and_modify(|(cnt, dt)| {
                    *cnt += 1;
                    if *dt != vdt {
                        *dt = common_supertype(dt, &vdt).unwrap_or(DType::Utf8);
                    }
                })
                .or_insert((1, vdt));
        }
    }
}

impl ColumnCatalog {
    /// Returns `true` when no columns have been allocated, promoted, or dropped yet.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
            && self.dropped_columns.is_empty()
            && self.dropped_overflow_names.is_empty()
    }

    /// Returns the active [`ColumnEntry`] for logical column `name`.
    #[inline]
    pub fn active_entry(&self, name: &str) -> Option<&ColumnEntry> {
        self.columns.get(name).filter(|e| !e.dropped)
    }

    /// Returns the immutable active `ColumnId` for logical column `name`, if promoted/declared.
    #[inline]
    pub fn active_id_for_name(&self, name: &str) -> Option<u32> {
        self.active_entry(name).map(|e| e.id)
    }

    /// Resolves a physical `ColumnId` (`>= 1`) back to its current logical column name,
    /// returning `None` if `id` was dropped or never allocated in this Manifest's view.
    #[inline]
    pub fn active_name_for_id(&self, id: u32) -> Option<&str> {
        if id == OVERFLOW_COLUMN_ID {
            return None;
        }
        self.columns
            .iter()
            .find(|(_, e)| !e.dropped && e.id == id)
            .map(|(name, _)| name.as_str())
    }

    /// Returns `true` if `id` is in the permanently retired `dropped_columns` set.
    #[inline]
    pub fn is_id_dropped(&self, id: u32) -> bool {
        self.dropped_columns.contains_key(&id)
    }

    /// Returns `true` if `name` was explicitly dropped as a long-tail `_overflow` key.
    #[inline]
    pub fn is_overflow_name_dropped(&self, name: &str) -> bool {
        self.dropped_overflow_names.contains(name)
    }

    /// Resolves a pre-Slice-15 untagged physical column name (`column_id == None`) to its current
    /// active logical name if it was explicitly adopted into this catalog (possibly renamed).
    pub fn active_name_for_legacy(&self, phys_name: &str) -> Option<&str> {
        self.columns
            .iter()
            .find(|(_, e)| !e.dropped && e.legacy_name.as_deref() == Some(phys_name))
            .map(|(name, _)| name.as_str())
    }

    /// Returns `true` if a pre-Slice-15 untagged physical column name (`column_id == None`) has been
    /// retired (either dropped, or replaced by a newly added column with a distinct `ColumnId`,
    /// or renamed away via `legacy_name`).
    pub fn is_legacy_name_retired(&self, phys_name: &str) -> bool {
        if self
            .dropped_columns
            .values()
            .any(|d| d.legacy_name.as_deref() == Some(phys_name) || d.last_name == phys_name)
        {
            return true;
        }
        if self.dropped_overflow_names.contains(phys_name) {
            return true;
        }
        // If an active column currently has name `phys_name` with `legacy_name == None`,
        // it was newly allocated (e.g. after DROP+ADD or RENAME+ADD) and must NOT bind to old untagged bytes!
        if let Some(entry) = self.columns.get(phys_name) {
            if entry.legacy_name.is_none() {
                return true;
            }
        }
        false
    }

    /// Count of active non-schema-declared (dynamically promoted) columns.
    pub fn dynamic_promoted_count(&self) -> usize {
        self.columns
            .values()
            .filter(|e| !e.dropped && !e.schema_declared)
            .count()
    }

    fn allocate_next_id(&mut self) -> Result<u32> {
        let mut id = self.next_column_id.max(1);
        while self.dropped_columns.contains_key(&id) || self.columns.values().any(|e| e.id == id) {
            id = id.checked_add(1).ok_or_else(|| {
                KallimaError::InvalidArgument("column_id u32 space exhausted".into())
            })?;
        }
        self.next_column_id = id.saturating_add(1);
        Ok(id)
    }

    /// Adopts a pre-Slice-15 untagged physical column (`column_id == None`) into the catalog so
    /// subsequent online `RENAME` / `DROP` safely bind/mask legacy segments without rewriting them.
    pub fn adopt_legacy_column(&mut self, name: &str, dtype: DType, epoch: u64) -> Result<u32> {
        if let Some(existing) = self.columns.get(name) {
            return Ok(existing.id);
        }
        let id = self.allocate_next_id()?;
        self.columns.insert(
            name.to_string(),
            ColumnEntry {
                id,
                dtype,
                dropped: false,
                schema_declared: false,
                created_epoch: epoch,
                dropped_epoch: None,
                legacy_name: Some(name.to_string()),
                default_value: None,
            },
        );
        Ok(id)
    }

    /// Synchronizes declared fields from a [`NamespaceSchema`] into this catalog, guaranteeing
    /// every schema-declared field holds an immutable `ColumnId >= 1` (`schema_declared = true`).
    pub fn sync_schema(&mut self, schema: &NamespaceSchema, epoch: u64) -> Result<()> {
        for (name, spec) in &schema.fields {
            if RESERVED_COLUMN_NAMES.contains(&name.as_str()) {
                continue;
            }
            let dt = spec.field_type.to_dtype();
            if let Some(existing) = self.columns.get_mut(name) {
                existing.dtype = dt;
                existing.schema_declared = true;
                existing.default_value = spec.default_value.clone();
            } else {
                let id = self.allocate_next_id()?;
                self.dropped_overflow_names.remove(name);
                self.columns.insert(
                    name.clone(),
                    ColumnEntry {
                        id,
                        dtype: dt,
                        dropped: false,
                        schema_declared: true,
                        created_epoch: epoch,
                        dropped_epoch: None,
                        legacy_name: None,
                        default_value: spec.default_value.clone(),
                    },
                );
            }
        }
        Ok(())
    }

    /// Promotes frequent schemaless attribute keys from `docs` into dedicated `ColumnId >= 1`
    /// entries up to `self.max_promoted_columns` (default `256` non-schema-declared columns).
    /// Long-tail keys beyond the cap remain unpromoted and pack automatically into `_overflow` (`id = 0`).
    ///
    /// Deterministic ranking: highest document frequency first, ties broken lexicographically by name.
    pub fn promote_from_docs(&mut self, docs: &[Document], epoch: u64) -> Result<()> {
        let mut counts = PromotionCounts::default();
        for doc in docs {
            counts.observe(doc);
        }
        self.promote_counts(counts, epoch)
    }

    pub(crate) fn promote_counts(&mut self, counts: PromotionCounts, epoch: u64) -> Result<()> {
        let counts = counts.0;
        // Update inferred dtype on existing non-schema-declared columns if widened.
        let mut candidates: Vec<(&str, usize, DType)> = Vec::new();
        for (name, (cnt, dt)) in &counts {
            if let Some(existing) = self.columns.get_mut(name) {
                if !existing.schema_declared && &existing.dtype != dt {
                    existing.dtype = common_supertype(&existing.dtype, dt).unwrap_or(DType::Utf8);
                }
            } else {
                candidates.push((name, *cnt, dt.clone()));
            }
        }

        let remaining = self
            .max_promoted_columns
            .saturating_sub(self.dynamic_promoted_count());
        if remaining == 0 || candidates.is_empty() {
            return Ok(());
        }

        // Frequency descending, then column name ascending for 100% determinism across runs.
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

        for (name, _cnt, dt) in candidates.into_iter().take(remaining) {
            let id = self.allocate_next_id()?;
            self.dropped_overflow_names.remove(name);
            self.columns.insert(
                name.to_string(),
                ColumnEntry {
                    id,
                    dtype: dt,
                    dropped: false,
                    schema_declared: false,
                    created_epoch: epoch,
                    dropped_epoch: None,
                    legacy_name: None,
                    default_value: None,
                },
            );
        }
        Ok(())
    }

    /// Online DDL: adds a brand-new active column with a freshly allocated immutable `ColumnId >= 1`
    /// (NEVER reuses a previously dropped `ColumnId`).
    pub fn add_column(
        &mut self,
        name: &str,
        dtype: DType,
        default_value: Option<AttrValue>,
        epoch: u64,
    ) -> Result<ColumnEntry> {
        validate_column_name(name)?;
        if self.columns.contains_key(name) {
            return Err(KallimaError::AlreadyExists(format!(
                "column '{name}' already exists"
            )));
        }
        let id = self.allocate_next_id()?;
        self.dropped_overflow_names.remove(name);
        let entry = ColumnEntry {
            id,
            dtype,
            dropped: false,
            schema_declared: true,
            created_epoch: epoch,
            dropped_epoch: None,
            legacy_name: None,
            default_value,
        };
        self.columns.insert(name.to_string(), entry.clone());
        Ok(entry)
    }

    /// Online DDL: renames an active column `old_name -> new_name` preserving its immutable `ColumnId`
    /// with zero segment rewrites. Emits DuckDB-style `"Did you mean '...'?"` on unknown `old_name`.
    pub fn rename_column(&mut self, old_name: &str, new_name: &str) -> Result<ColumnEntry> {
        validate_column_name(old_name)?;
        validate_column_name(new_name)?;
        if old_name == new_name {
            return Err(KallimaError::InvalidArgument(format!(
                "rename_column source and target are identical ('{old_name}')"
            )));
        }
        if self.columns.contains_key(new_name) {
            return Err(KallimaError::AlreadyExists(format!(
                "cannot rename '{old_name}' to '{new_name}': target column already exists"
            )));
        }
        let Some(entry) = self.columns.remove(old_name) else {
            let hint = format_did_you_mean(old_name, self.columns.keys().map(String::as_str));
            return Err(KallimaError::InvalidArgument(format!(
                "cannot rename unknown column '{old_name}'{hint}"
            )));
        };
        self.dropped_overflow_names.remove(new_name);
        self.columns.insert(new_name.to_string(), entry.clone());
        Ok(entry)
    }

    /// Online DDL: drops an active column and permanently retires its `ColumnId` into `dropped_columns`
    /// so older segments never bleed stale values into future reads or re-added columns of the same name.
    pub fn drop_column(&mut self, name: &str, epoch: u64) -> Result<DroppedColumnInfo> {
        validate_column_name(name)?;
        let Some(entry) = self.columns.remove(name) else {
            let hint = format_did_you_mean(name, self.columns.keys().map(String::as_str));
            return Err(KallimaError::InvalidArgument(format!(
                "cannot drop unknown column '{name}'{hint}"
            )));
        };
        let info = DroppedColumnInfo {
            id: entry.id,
            last_name: name.to_string(),
            dtype: entry.dtype,
            created_epoch: entry.created_epoch,
            dropped_epoch: epoch,
            legacy_name: entry.legacy_name,
        };
        self.dropped_columns.insert(entry.id, info.clone());
        Ok(info)
    }

    /// Marks an unpromoted dynamic `_overflow` key name as dropped.
    pub fn drop_overflow_key(&mut self, name: &str) -> Result<()> {
        validate_column_name(name)?;
        self.dropped_overflow_names.insert(name.to_string());
        Ok(())
    }

    /// Returns all active column names and their `DType`s (useful for Stage 1 `Binder`).
    pub fn active_dtypes(&self) -> BTreeMap<String, DType> {
        self.columns
            .iter()
            .filter(|(_, e)| !e.dropped)
            .map(|(k, e)| (k.clone(), e.dtype.clone()))
            .collect()
    }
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

    #[test]
    fn test_column_catalog_rename_drop_add_and_overflow_cap() {
        let mut cat = ColumnCatalog::default();
        assert!(cat.is_empty());

        let c1 = cat.add_column("score", DType::I64, None, 1).unwrap();
        assert_eq!(c1.id, 1);
        let c2 = cat.add_column("tier", DType::Utf8, None, 1).unwrap();
        assert_eq!(c2.id, 2);

        // RENAME preserves immutable ColumnId!
        let renamed = cat.rename_column("tier", "plan_tier").unwrap();
        assert_eq!(renamed.id, 2);
        assert_eq!(cat.active_id_for_name("tier"), None);
        assert_eq!(cat.active_id_for_name("plan_tier"), Some(2));
        assert_eq!(cat.active_name_for_id(2), Some("plan_tier"));

        // Typo rename emits "Did you mean?"
        let err = cat.rename_column("scor", "points").unwrap_err();
        assert!(err.to_string().contains("Did you mean 'score'?"), "{err}");

        // DROP + ADD same name allocates brand-new ID (NEVER reuses 1!)
        let dropped = cat.drop_column("score", 2).unwrap();
        assert_eq!(dropped.id, 1);
        assert!(cat.is_id_dropped(1));
        assert_eq!(cat.active_name_for_id(1), None);

        let readded = cat
            .add_column("score", DType::Utf8, Some(AttrValue::String("A".into())), 3)
            .unwrap();
        assert_eq!(readded.id, 3);
        assert_ne!(readded.id, dropped.id);
        assert_eq!(cat.active_id_for_name("score"), Some(3));
        assert_eq!(cat.active_name_for_id(1), None);
        assert_eq!(cat.active_name_for_id(3), Some("score"));

        // Dynamic promotion cap: max_promoted_columns = 256, schema_declared exempt!
        let mut docs = Vec::new();
        for i in 0..300usize {
            let mut attrs = BTreeMap::new();
            attrs.insert(format!("k_{i:03}"), AttrValue::I64(i as i64));
            // Give first 10 keys extra frequency so they deterministically rank highest.
            if i < 10 {
                attrs.insert(format!("hot_{i:02}"), AttrValue::I64(1));
            }
            docs.push(Document {
                id: format!("d_{i}"),
                text: None,
                vector: None,
                attributes: attrs,
                created_at_ms: 0,
                updated_at_ms: 0,
                expires_at_ms: None,
                ..Document::default()
            });
        }
        cat.promote_from_docs(&docs, 4).unwrap();
        assert_eq!(cat.dynamic_promoted_count(), DEFAULT_MAX_PROMOTED_COLUMNS);
        // 2 schema-declared ("plan_tier", "score") + 256 dynamic promoted = 258 total active columns!
        assert_eq!(cat.columns.len(), 2 + DEFAULT_MAX_PROMOTED_COLUMNS);
        // Excess long-tail keys stay unpromoted -> will route into `_overflow` (id=0)!
        assert_eq!(cat.active_id_for_name("k_299"), None);
    }
}
