//! Layer 0 Decoupled Logical `DType`, Typed `ScalarValue`, Kleene Three-Valued Logic,
//! Checked Arithmetic, Canonical Ordering, and Forward-Compatible `TableId`.
//!
//! Pure domain types (zero storage/index/async dependencies) bridging Kallima's schemaless
//! [`AttrValue`] documents with Arrow-C-ABI-compatible typed columnar storage (`KCOL v2`)
//! and frontend-agnostic query plans (`plan/`).

use std::cmp::Ordering;
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{KallimaError, Result};
use crate::schema::FieldType;
use crate::types::AttrValue;

/// Signed integer bit widths supported by [`DType::Int`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IntWidth {
    I8,
    I16,
    I32,
    I64,
}

/// Unsigned integer bit widths supported by [`DType::UInt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UIntWidth {
    U8,
    U16,
    U32,
    U64,
}

/// Floating-point bit widths supported by [`DType::Float`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FloatWidth {
    F16,
    F32,
    F64,
}

/// Timestamp precision units matching Arrow C Data Interface (`tss`/`tsm`/`tsu`/`tsn`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeUnit {
    Second,
    Millisecond,
    Microsecond,
    Nanosecond,
}

impl TimeUnit {
    #[inline]
    pub const fn arrow_code(self) -> char {
        match self {
            TimeUnit::Second => 's',
            TimeUnit::Millisecond => 'm',
            TimeUnit::Microsecond => 'u',
            TimeUnit::Nanosecond => 'n',
        }
    }
}

/// Named field inside [`DType::Struct`].
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct StructField {
    pub name: String,
    pub dtype: DType,
    #[serde(default = "default_true")]
    pub nullable: bool,
}

fn default_true() -> bool {
    true
}

/// Arrow-C-ABI-compatible logical type tree, cleanly decoupled from physical encodings.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DType {
    Null,
    Bool,
    Int {
        width: IntWidth,
    },
    UInt {
        width: UIntWidth,
    },
    Float {
        width: FloatWidth,
    },
    Decimal {
        precision: u8,
        scale: i8,
    },
    Utf8,
    Binary,
    Date32,
    Timestamp {
        unit: TimeUnit,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tz: Option<String>,
    },
    List {
        elem: Box<DType>,
    },
    FixedSizeList {
        elem: Box<DType>,
        len: u32,
    },
    Struct {
        fields: Vec<StructField>,
    },
    Extension {
        id: String,
        storage: Box<DType>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        metadata: Option<String>,
    },
}

impl DType {
    pub const I64: Self = Self::Int {
        width: IntWidth::I64,
    };
    pub const U64: Self = Self::UInt {
        width: UIntWidth::U64,
    };
    pub const F32: Self = Self::Float {
        width: FloatWidth::F32,
    };
    pub const F64: Self = Self::Float {
        width: FloatWidth::F64,
    };

    pub fn string_list() -> Self {
        Self::List {
            elem: Box::new(Self::Utf8),
        }
    }

    pub fn vector_f32(dim: u32) -> Self {
        Self::FixedSizeList {
            elem: Box::new(Self::F32),
            len: dim,
        }
    }

    pub fn timestamp_ms_utc() -> Self {
        Self::Timestamp {
            unit: TimeUnit::Millisecond,
            tz: Some("UTC".to_string()),
        }
    }

    /// Arrow C Data Interface format string for zero-copy ABI interoperability.
    pub fn arrow_format_string(&self) -> String {
        match self {
            DType::Null => "n".into(),
            DType::Bool => "b".into(),
            DType::Int { width } => match width {
                IntWidth::I8 => "c",
                IntWidth::I16 => "s",
                IntWidth::I32 => "i",
                IntWidth::I64 => "l",
            }
            .into(),
            DType::UInt { width } => match width {
                UIntWidth::U8 => "C",
                UIntWidth::U16 => "S",
                UIntWidth::U32 => "I",
                UIntWidth::U64 => "L",
            }
            .into(),
            DType::Float { width } => match width {
                FloatWidth::F16 => "e",
                FloatWidth::F32 => "f",
                FloatWidth::F64 => "g",
            }
            .into(),
            DType::Decimal { precision, scale } => format!("d:{precision},{scale}"),
            DType::Utf8 => "u".into(),
            DType::Binary => "z".into(),
            DType::Date32 => "tdD".into(),
            DType::Timestamp { unit, tz } => {
                format!("ts{}:{}", unit.arrow_code(), tz.as_deref().unwrap_or(""))
            }
            DType::List { .. } => "+l".into(),
            DType::FixedSizeList { len, .. } => format!("+w:{len}"),
            DType::Struct { .. } => "+s".into(),
            DType::Extension { storage, .. } => storage.arrow_format_string(),
        }
    }

    #[inline]
    pub fn is_numeric(&self) -> bool {
        matches!(
            self,
            DType::Int { .. } | DType::UInt { .. } | DType::Float { .. } | DType::Decimal { .. }
        )
    }

    pub fn from_field_type(ft: FieldType) -> Self {
        match ft {
            FieldType::Bool => DType::Bool,
            FieldType::I64 => DType::I64,
            FieldType::F64 => DType::F64,
            FieldType::String => DType::Utf8,
            FieldType::StringList => DType::string_list(),
        }
    }

    pub fn to_field_type(&self) -> Option<FieldType> {
        match self {
            DType::Bool => Some(FieldType::Bool),
            DType::Int { .. } => Some(FieldType::I64),
            DType::Float { .. } => Some(FieldType::F64),
            DType::Utf8 => Some(FieldType::String),
            DType::List { elem } if matches!(elem.as_ref(), DType::Utf8) => {
                Some(FieldType::StringList)
            }
            _ => None,
        }
    }

    /// Validates invariants such as Decimal precision `1..=38` and positive FixedSizeList length.
    pub fn validate(&self) -> Result<()> {
        match self {
            DType::Decimal { precision, scale } => {
                if *precision == 0 || *precision > 38 {
                    return Err(KallimaError::InvalidArgument(format!(
                        "decimal precision must be in 1..=38, got {precision}"
                    )));
                }
                if i16::from(*scale) > i16::from(*precision) {
                    return Err(KallimaError::InvalidArgument(format!(
                        "decimal scale {scale} exceeds precision {precision}"
                    )));
                }
                Ok(())
            }
            DType::List { elem } => elem.validate(),
            DType::FixedSizeList { elem, len } => {
                if *len == 0 {
                    return Err(KallimaError::InvalidArgument(
                        "fixed_size_list length must be >= 1".into(),
                    ));
                }
                elem.validate()
            }
            DType::Struct { fields } => {
                for f in fields {
                    if f.name.trim().is_empty() {
                        return Err(KallimaError::InvalidArgument(
                            "struct field name cannot be empty".into(),
                        ));
                    }
                    f.dtype.validate()?;
                }
                Ok(())
            }
            DType::Extension { id, storage, .. } => {
                if id.trim().is_empty() {
                    return Err(KallimaError::InvalidArgument(
                        "extension type id cannot be empty".into(),
                    ));
                }
                storage.validate()
            }
            _ => Ok(()),
        }
    }
}

/// Forward-compatible catalog + namespace table identifier.
///
/// `"agent_alice"` parses as `TableId { catalog: None, namespace: "agent_alice" }` with
/// **zero storage key changes**. `"prod.agent_alice"` parses as `catalog = Some("prod")`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TableId {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog: Option<String>,
    pub namespace: String,
}

impl TableId {
    pub fn new(catalog: Option<String>, namespace: impl Into<String>) -> Self {
        Self {
            catalog: catalog.filter(|c| !c.trim().is_empty()),
            namespace: namespace.into(),
        }
    }

    pub fn from_namespace(namespace: impl Into<String>) -> Self {
        Self {
            catalog: None,
            namespace: namespace.into(),
        }
    }

    /// Parses `"namespace"` or `"catalog.namespace"` without breaking legacy namespace names
    /// containing hyphens or underscores.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(KallimaError::InvalidArgument(
                "table identifier cannot be empty".into(),
            ));
        }
        if let Some((cat, ns)) = trimmed.split_once('.') {
            if cat.is_empty() || ns.is_empty() || ns.contains('.') {
                return Err(KallimaError::InvalidArgument(format!(
                    "invalid qualified table identifier '{raw}' (expected 'namespace' or 'catalog.namespace')"
                )));
            }
            Ok(Self {
                catalog: Some(cat.to_string()),
                namespace: ns.to_string(),
            })
        } else {
            Ok(Self {
                catalog: None,
                namespace: trimmed.to_string(),
            })
        }
    }

    /// Maps to the underlying storage namespace key. Unqualified names map 1:1 with zero change.
    pub fn storage_namespace(&self) -> String {
        match &self.catalog {
            None => self.namespace.clone(),
            Some(cat) => format!("{cat}__{}", self.namespace),
        }
    }
}

impl From<&str> for TableId {
    fn from(ns: &str) -> Self {
        Self::from_namespace(ns)
    }
}

impl From<String> for TableId {
    fn from(ns: String) -> Self {
        Self::from_namespace(ns)
    }
}

impl std::fmt::Display for TableId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.catalog {
            Some(c) => write!(f, "{c}.{}", self.namespace),
            None => f.write_str(&self.namespace),
        }
    }
}

/// SQL Kleene Three-Valued Logic truth value (`TRUE / FALSE / UNKNOWN`).
///
/// Crucially: `NOT (NULL == 1)` evaluates to `Unknown` (never `True`), and a `WHERE` filter
/// passes ONLY rows evaluating to [`KleeneBool::True`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KleeneBool {
    True,
    False,
    Unknown,
}

impl KleeneBool {
    #[inline]
    pub const fn from_bool(b: bool) -> Self {
        if b {
            KleeneBool::True
        } else {
            KleeneBool::False
        }
    }

    #[inline]
    pub const fn is_true(self) -> bool {
        matches!(self, KleeneBool::True)
    }

    #[inline]
    pub const fn not(self) -> Self {
        match self {
            KleeneBool::True => KleeneBool::False,
            KleeneBool::False => KleeneBool::True,
            KleeneBool::Unknown => KleeneBool::Unknown,
        }
    }

    #[inline]
    pub const fn and(self, rhs: Self) -> Self {
        match (self, rhs) {
            (KleeneBool::False, _) | (_, KleeneBool::False) => KleeneBool::False,
            (KleeneBool::True, KleeneBool::True) => KleeneBool::True,
            _ => KleeneBool::Unknown,
        }
    }

    #[inline]
    pub const fn or(self, rhs: Self) -> Self {
        match (self, rhs) {
            (KleeneBool::True, _) | (_, KleeneBool::True) => KleeneBool::True,
            (KleeneBool::False, KleeneBool::False) => KleeneBool::False,
            _ => KleeneBool::Unknown,
        }
    }
}

mod serde_i128_str {
    use serde::{de, Deserializer, Serializer};

    pub fn serialize<S>(val: &i128, serializer: S) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_str(&val.to_string())
    }

    pub fn deserialize<'de, D>(deserializer: D) -> std::result::Result<i128, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct I128Visitor;
        impl<'de> de::Visitor<'de> for I128Visitor {
            type Value = i128;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a decimal integer or string representing i128")
            }

            fn visit_i64<E>(self, v: i64) -> std::result::Result<i128, E> {
                Ok(i128::from(v))
            }

            fn visit_u64<E>(self, v: u64) -> std::result::Result<i128, E> {
                Ok(i128::from(v))
            }

            fn visit_i128<E>(self, v: i128) -> std::result::Result<i128, E> {
                Ok(v)
            }

            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<i128, E> {
                v.parse::<i128>().map_err(E::custom)
            }
        }
        deserializer.deserialize_any(I128Visitor)
    }
}

/// Typed runtime value matching [`DType`], with lossless bidirectional bridging to [`AttrValue`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "t", content = "v", rename_all = "snake_case")]
pub enum ScalarValue {
    Null,
    Bool(bool),
    I8(i8),
    I16(i16),
    I32(i32),
    I64(i64),
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    /// IEEE-754 binary16 bit pattern.
    F16(u16),
    F32(f32),
    F64(f64),
    Decimal {
        #[serde(with = "serde_i128_str")]
        value: i128,
        precision: u8,
        scale: i8,
    },
    Utf8(String),
    Binary(Vec<u8>),
    /// Days since Unix epoch (1970-01-01).
    Date32(i32),
    Timestamp {
        value: i64,
        unit: TimeUnit,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tz: Option<String>,
    },
    List(Vec<ScalarValue>),
    FixedSizeList(Vec<ScalarValue>),
    Struct(BTreeMap<String, ScalarValue>),
    Extension {
        id: String,
        value: Box<ScalarValue>,
    },
}

impl ScalarValue {
    #[inline]
    pub fn is_null(&self) -> bool {
        matches!(self, ScalarValue::Null)
    }

    /// Infers the logical [`DType`] of this value.
    pub fn dtype(&self) -> DType {
        match self {
            ScalarValue::Null => DType::Null,
            ScalarValue::Bool(_) => DType::Bool,
            ScalarValue::I8(_) => DType::Int {
                width: IntWidth::I8,
            },
            ScalarValue::I16(_) => DType::Int {
                width: IntWidth::I16,
            },
            ScalarValue::I32(_) => DType::Int {
                width: IntWidth::I32,
            },
            ScalarValue::I64(_) => DType::I64,
            ScalarValue::U8(_) => DType::UInt {
                width: UIntWidth::U8,
            },
            ScalarValue::U16(_) => DType::UInt {
                width: UIntWidth::U16,
            },
            ScalarValue::U32(_) => DType::UInt {
                width: UIntWidth::U32,
            },
            ScalarValue::U64(_) => DType::UInt {
                width: UIntWidth::U64,
            },
            ScalarValue::F16(_) => DType::Float {
                width: FloatWidth::F16,
            },
            ScalarValue::F32(_) => DType::F32,
            ScalarValue::F64(_) => DType::F64,
            ScalarValue::Decimal {
                precision, scale, ..
            } => DType::Decimal {
                precision: *precision,
                scale: *scale,
            },
            ScalarValue::Utf8(_) => DType::Utf8,
            ScalarValue::Binary(_) => DType::Binary,
            ScalarValue::Date32(_) => DType::Date32,
            ScalarValue::Timestamp { unit, tz, .. } => DType::Timestamp {
                unit: *unit,
                tz: tz.clone(),
            },
            ScalarValue::List(items) => {
                let elem = items
                    .iter()
                    .find(|v| !v.is_null())
                    .map(ScalarValue::dtype)
                    .unwrap_or(DType::Null);
                DType::List {
                    elem: Box::new(elem),
                }
            }
            ScalarValue::FixedSizeList(items) => {
                let elem = items
                    .iter()
                    .find(|v| !v.is_null())
                    .map(ScalarValue::dtype)
                    .unwrap_or(DType::F32);
                DType::FixedSizeList {
                    elem: Box::new(elem),
                    len: items.len().max(1) as u32,
                }
            }
            ScalarValue::Struct(map) => DType::Struct {
                fields: map
                    .iter()
                    .map(|(k, v)| StructField {
                        name: k.clone(),
                        dtype: v.dtype(),
                        nullable: true,
                    })
                    .collect(),
            },
            ScalarValue::Extension { id, value } => DType::Extension {
                id: id.clone(),
                storage: Box::new(value.dtype()),
                metadata: None,
            },
        }
    }

    /// Losslessly converts an existing [`AttrValue`] into a [`ScalarValue`].
    pub fn from_attr(attr: &AttrValue) -> Self {
        match attr {
            AttrValue::Bool(b) => ScalarValue::Bool(*b),
            AttrValue::I64(i) => ScalarValue::I64(*i),
            AttrValue::F64(f) => ScalarValue::F64(*f),
            AttrValue::String(s) => ScalarValue::Utf8(s.clone()),
            AttrValue::StringList(xs) => {
                ScalarValue::List(xs.iter().cloned().map(ScalarValue::Utf8).collect())
            }
        }
    }

    /// Converts back to [`AttrValue`] when representable directly in the legacy attribute model.
    pub fn to_attr(&self) -> Option<AttrValue> {
        match self {
            ScalarValue::Null => None,
            ScalarValue::Bool(b) => Some(AttrValue::Bool(*b)),
            ScalarValue::I8(v) => Some(AttrValue::I64(i64::from(*v))),
            ScalarValue::I16(v) => Some(AttrValue::I64(i64::from(*v))),
            ScalarValue::I32(v) => Some(AttrValue::I64(i64::from(*v))),
            ScalarValue::I64(v) => Some(AttrValue::I64(*v)),
            ScalarValue::U8(v) => Some(AttrValue::I64(i64::from(*v))),
            ScalarValue::U16(v) => Some(AttrValue::I64(i64::from(*v))),
            ScalarValue::U32(v) => Some(AttrValue::I64(i64::from(*v))),
            ScalarValue::U64(v) => i64::try_from(*v)
                .ok()
                .map(AttrValue::I64)
                .or(Some(AttrValue::F64(*v as f64))),
            ScalarValue::F16(bits) => Some(AttrValue::F64(f64::from(f16_bits_to_f32(*bits)))),
            ScalarValue::F32(v) => Some(AttrValue::F64(f64::from(*v))),
            ScalarValue::F64(v) => Some(AttrValue::F64(*v)),
            ScalarValue::Decimal { value, scale, .. } => {
                Some(AttrValue::F64(decimal_to_f64(*value, *scale)))
            }
            ScalarValue::Utf8(s) => Some(AttrValue::String(s.clone())),
            ScalarValue::Date32(d) => Some(AttrValue::I64(i64::from(*d))),
            ScalarValue::Timestamp { value, .. } => Some(AttrValue::I64(*value)),
            ScalarValue::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        ScalarValue::Utf8(s) => out.push(s.clone()),
                        _ => return None,
                    }
                }
                Some(AttrValue::StringList(out))
            }
            ScalarValue::Extension { value, .. } => value.to_attr(),
            ScalarValue::Binary(_) | ScalarValue::FixedSizeList(_) | ScalarValue::Struct(_) => None,
        }
    }

    /// Converts numeric values to `i64` if exact integer.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            ScalarValue::I8(v) => Some(i64::from(*v)),
            ScalarValue::I16(v) => Some(i64::from(*v)),
            ScalarValue::I32(v) => Some(i64::from(*v)),
            ScalarValue::I64(v) => Some(*v),
            ScalarValue::U8(v) => Some(i64::from(*v)),
            ScalarValue::U16(v) => Some(i64::from(*v)),
            ScalarValue::U32(v) => Some(i64::from(*v)),
            ScalarValue::U64(v) => i64::try_from(*v).ok(),
            ScalarValue::Date32(d) => Some(i64::from(*d)),
            ScalarValue::Timestamp { value, .. } => Some(*value),
            _ => None,
        }
    }

    /// Converts any numeric/decimal/temporal value to `f64` for coercion & analytics.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            ScalarValue::I8(v) => Some(f64::from(*v)),
            ScalarValue::I16(v) => Some(f64::from(*v)),
            ScalarValue::I32(v) => Some(f64::from(*v)),
            ScalarValue::I64(v) => Some(*v as f64),
            ScalarValue::U8(v) => Some(f64::from(*v)),
            ScalarValue::U16(v) => Some(f64::from(*v)),
            ScalarValue::U32(v) => Some(f64::from(*v)),
            ScalarValue::U64(v) => Some(*v as f64),
            ScalarValue::F16(bits) => Some(f64::from(f16_bits_to_f32(*bits))),
            ScalarValue::F32(v) => Some(f64::from(*v)),
            ScalarValue::F64(v) => Some(*v),
            ScalarValue::Decimal { value, scale, .. } => Some(decimal_to_f64(*value, *scale)),
            ScalarValue::Date32(d) => Some(f64::from(*d)),
            ScalarValue::Timestamp { value, .. } => Some(*value as f64),
            _ => None,
        }
    }

    /// Explicit type cast following Kallima's single coercion truth table.
    pub fn cast_to(&self, target: &DType) -> Result<ScalarValue> {
        if self.is_null() || matches!(target, DType::Null) {
            return Ok(ScalarValue::Null);
        }
        match target {
            DType::Bool => match self {
                ScalarValue::Bool(b) => Ok(ScalarValue::Bool(*b)),
                ScalarValue::Utf8(s) => match s.to_ascii_lowercase().as_str() {
                    "true" | "1" => Ok(ScalarValue::Bool(true)),
                    "false" | "0" => Ok(ScalarValue::Bool(false)),
                    _ => Err(KallimaError::InvalidArgument(format!(
                        "cannot cast utf8 '{s}' to bool"
                    ))),
                },
                other => other
                    .as_i64()
                    .map(|v| ScalarValue::Bool(v != 0))
                    .ok_or_else(|| {
                        KallimaError::InvalidArgument(format!(
                            "cannot cast {:?} to bool",
                            self.dtype()
                        ))
                    }),
            },
            DType::Int { width } => {
                let raw = match self {
                    ScalarValue::Utf8(s) => s.trim().parse::<i128>().map_err(|e| {
                        KallimaError::InvalidArgument(format!("cannot cast '{s}' to int: {e}"))
                    })?,
                    ScalarValue::F32(f) if f.is_finite() => *f as i128,
                    ScalarValue::F64(f) if f.is_finite() => *f as i128,
                    ScalarValue::Decimal { value, scale, .. } => {
                        let factor = pow10_i128(*scale)?;
                        if *scale >= 0 {
                            *value / factor
                        } else {
                            value.checked_mul(factor).ok_or_else(|| {
                                KallimaError::InvalidArgument(
                                    "decimal cast integer overflow".into(),
                                )
                            })?
                        }
                    }
                    other => other.as_i64().map(i128::from).ok_or_else(|| {
                        KallimaError::InvalidArgument(format!(
                            "cannot cast {:?} to int",
                            self.dtype()
                        ))
                    })?,
                };
                match width {
                    IntWidth::I8 => i8::try_from(raw).map(ScalarValue::I8),
                    IntWidth::I16 => i16::try_from(raw).map(ScalarValue::I16),
                    IntWidth::I32 => i32::try_from(raw).map(ScalarValue::I32),
                    IntWidth::I64 => i64::try_from(raw).map(ScalarValue::I64),
                }
                .map_err(|_| {
                    KallimaError::InvalidArgument(format!(
                        "integer overflow casting {raw} to {width:?}"
                    ))
                })
            }
            DType::UInt { width } => {
                let raw = match self {
                    ScalarValue::U64(v) => u128::from(*v),
                    ScalarValue::Utf8(s) => s.trim().parse::<u128>().map_err(|e| {
                        KallimaError::InvalidArgument(format!("cannot cast '{s}' to uint: {e}"))
                    })?,
                    other => {
                        let i = other.as_i64().ok_or_else(|| {
                            KallimaError::InvalidArgument(format!(
                                "cannot cast {:?} to uint",
                                self.dtype()
                            ))
                        })?;
                        u128::try_from(i).map_err(|_| {
                            KallimaError::InvalidArgument(format!(
                                "cannot cast negative value {i} to uint"
                            ))
                        })?
                    }
                };
                match width {
                    UIntWidth::U8 => u8::try_from(raw).map(ScalarValue::U8),
                    UIntWidth::U16 => u16::try_from(raw).map(ScalarValue::U16),
                    UIntWidth::U32 => u32::try_from(raw).map(ScalarValue::U32),
                    UIntWidth::U64 => u64::try_from(raw).map(ScalarValue::U64),
                }
                .map_err(|_| {
                    KallimaError::InvalidArgument(format!(
                        "unsigned integer overflow casting {raw} to {width:?}"
                    ))
                })
            }
            DType::Float { width } => {
                let f = match self {
                    ScalarValue::Utf8(s) => s.trim().parse::<f64>().map_err(|e| {
                        KallimaError::InvalidArgument(format!("cannot cast '{s}' to float: {e}"))
                    })?,
                    other => other.as_f64().ok_or_else(|| {
                        KallimaError::InvalidArgument(format!(
                            "cannot cast {:?} to float",
                            self.dtype()
                        ))
                    })?,
                };
                Ok(match width {
                    FloatWidth::F16 => ScalarValue::F16(f32_to_f16_bits(f as f32)),
                    FloatWidth::F32 => ScalarValue::F32(f as f32),
                    FloatWidth::F64 => ScalarValue::F64(f),
                })
            }
            DType::Decimal { precision, scale } => {
                target.validate()?;
                let scaled = match self {
                    ScalarValue::Decimal {
                        value,
                        scale: src_scale,
                        ..
                    } => rescale_decimal(*value, *src_scale, *scale)?,
                    other => {
                        if let Some(i) = other.as_i64() {
                            rescale_decimal(i128::from(i), 0, *scale)?
                        } else if let Some(f) = other.as_f64() {
                            if !f.is_finite() {
                                return Err(KallimaError::InvalidArgument(
                                    "cannot cast non-finite float to decimal".into(),
                                ));
                            }
                            let factor = 10f64.powi(i32::from(*scale));
                            (f * factor).round() as i128
                        } else {
                            return Err(KallimaError::InvalidArgument(format!(
                                "cannot cast {:?} to decimal",
                                self.dtype()
                            )));
                        }
                    }
                };
                Ok(ScalarValue::Decimal {
                    value: scaled,
                    precision: *precision,
                    scale: *scale,
                })
            }
            DType::Utf8 => Ok(ScalarValue::Utf8(self.display_string())),
            DType::Binary => match self {
                ScalarValue::Binary(b) => Ok(ScalarValue::Binary(b.clone())),
                ScalarValue::Utf8(s) => Ok(ScalarValue::Binary(s.as_bytes().to_vec())),
                _ => Err(KallimaError::InvalidArgument(format!(
                    "cannot cast {:?} to binary",
                    self.dtype()
                ))),
            },
            DType::Date32 => {
                let d = self
                    .as_i64()
                    .and_then(|v| i32::try_from(v).ok())
                    .ok_or_else(|| {
                        KallimaError::InvalidArgument(format!(
                            "cannot cast {:?} to date32",
                            self.dtype()
                        ))
                    })?;
                Ok(ScalarValue::Date32(d))
            }
            DType::Timestamp { unit, tz } => {
                let v = self.as_i64().ok_or_else(|| {
                    KallimaError::InvalidArgument(format!(
                        "cannot cast {:?} to timestamp",
                        self.dtype()
                    ))
                })?;
                Ok(ScalarValue::Timestamp {
                    value: v,
                    unit: *unit,
                    tz: tz.clone(),
                })
            }
            _ => Err(KallimaError::InvalidArgument(format!(
                "unsupported cast from {:?} to {target:?}",
                self.dtype()
            ))),
        }
    }

    pub fn display_string(&self) -> String {
        match self {
            ScalarValue::Null => "NULL".into(),
            ScalarValue::Bool(b) => b.to_string(),
            ScalarValue::I8(v) => v.to_string(),
            ScalarValue::I16(v) => v.to_string(),
            ScalarValue::I32(v) => v.to_string(),
            ScalarValue::I64(v) => v.to_string(),
            ScalarValue::U8(v) => v.to_string(),
            ScalarValue::U16(v) => v.to_string(),
            ScalarValue::U32(v) => v.to_string(),
            ScalarValue::U64(v) => v.to_string(),
            ScalarValue::F16(bits) => f16_bits_to_f32(*bits).to_string(),
            ScalarValue::F32(v) => v.to_string(),
            ScalarValue::F64(v) => v.to_string(),
            ScalarValue::Decimal { value, scale, .. } => format_decimal(*value, *scale),
            ScalarValue::Utf8(s) => s.clone(),
            ScalarValue::Binary(b) => format!("0x{}", hex_encode(b)),
            ScalarValue::Date32(d) => format!("date32({d})"),
            ScalarValue::Timestamp { value, unit, tz } => {
                format!(
                    "ts({value},{}{})",
                    unit.arrow_code(),
                    tz.as_deref().map(|t| format!(",{t}")).unwrap_or_default()
                )
            }
            ScalarValue::List(items) | ScalarValue::FixedSizeList(items) => {
                let parts: Vec<String> = items.iter().map(ScalarValue::display_string).collect();
                format!("[{}]", parts.join(", "))
            }
            ScalarValue::Struct(map) => {
                let parts: Vec<String> = map
                    .iter()
                    .map(|(k, v)| format!("{k}: {}", v.display_string()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
            ScalarValue::Extension { id, value } => {
                format!("{id}({})", value.display_string())
            }
        }
    }

    /// SQL Kleene equality (`NULL == x` -> `Unknown`).
    pub fn kleene_eq(&self, rhs: &ScalarValue) -> KleeneBool {
        if self.is_null() || rhs.is_null() {
            return KleeneBool::Unknown;
        }
        match (self, rhs) {
            (ScalarValue::Bool(a), ScalarValue::Bool(b)) => KleeneBool::from_bool(a == b),
            (ScalarValue::Utf8(a), ScalarValue::Utf8(b)) => KleeneBool::from_bool(a == b),
            (ScalarValue::Binary(a), ScalarValue::Binary(b)) => KleeneBool::from_bool(a == b),
            (ScalarValue::Date32(a), ScalarValue::Date32(b)) => KleeneBool::from_bool(a == b),
            (
                ScalarValue::Timestamp {
                    value: a, unit: ua, ..
                },
                ScalarValue::Timestamp {
                    value: b, unit: ub, ..
                },
            ) if ua == ub => KleeneBool::from_bool(a == b),
            (
                ScalarValue::Decimal {
                    value: a,
                    scale: sa,
                    ..
                },
                ScalarValue::Decimal {
                    value: b,
                    scale: sb,
                    ..
                },
            ) => {
                let max_s = (*sa).max(*sb);
                match (
                    rescale_decimal(*a, *sa, max_s),
                    rescale_decimal(*b, *sb, max_s),
                ) {
                    (Ok(ra), Ok(rb)) => KleeneBool::from_bool(ra == rb),
                    _ => KleeneBool::from_bool(decimal_to_f64(*a, *sa) == decimal_to_f64(*b, *sb)),
                }
            }
            (ScalarValue::List(a), ScalarValue::List(b))
            | (ScalarValue::FixedSizeList(a), ScalarValue::FixedSizeList(b)) => {
                if a.len() != b.len() {
                    return KleeneBool::False;
                }
                let mut acc = KleeneBool::True;
                for (x, y) in a.iter().zip(b.iter()) {
                    acc = acc.and(x.kleene_eq(y));
                }
                acc
            }
            (ScalarValue::Struct(a), ScalarValue::Struct(b)) => {
                if a.len() != b.len() {
                    return KleeneBool::False;
                }
                let mut acc = KleeneBool::True;
                for (k, va) in a {
                    match b.get(k) {
                        Some(vb) => acc = acc.and(va.kleene_eq(vb)),
                        None => return KleeneBool::False,
                    }
                }
                acc
            }
            _ => match (self.as_i64(), rhs.as_i64()) {
                (Some(a), Some(b)) => KleeneBool::from_bool(a == b),
                _ => match (self.as_f64(), rhs.as_f64()) {
                    (Some(a), Some(b)) => {
                        if a.is_nan() || b.is_nan() {
                            KleeneBool::False
                        } else {
                            KleeneBool::from_bool((a - b).abs() <= f64::EPSILON)
                        }
                    }
                    _ => KleeneBool::False,
                },
            },
        }
    }

    /// SQL Kleene ordering comparison (`NULL` or `NaN` yields `None` -> `Unknown`).
    pub fn partial_cmp_sql(&self, rhs: &ScalarValue) -> Option<Ordering> {
        if self.is_null() || rhs.is_null() {
            return None;
        }
        match (self, rhs) {
            (ScalarValue::Bool(a), ScalarValue::Bool(b)) => Some(a.cmp(b)),
            (ScalarValue::Utf8(a), ScalarValue::Utf8(b)) => Some(a.cmp(b)),
            (ScalarValue::Binary(a), ScalarValue::Binary(b)) => Some(a.cmp(b)),
            (ScalarValue::Date32(a), ScalarValue::Date32(b)) => Some(a.cmp(b)),
            (
                ScalarValue::Timestamp {
                    value: a, unit: ua, ..
                },
                ScalarValue::Timestamp {
                    value: b, unit: ub, ..
                },
            ) if ua == ub => Some(a.cmp(b)),
            (
                ScalarValue::Decimal {
                    value: a,
                    scale: sa,
                    ..
                },
                ScalarValue::Decimal {
                    value: b,
                    scale: sb,
                    ..
                },
            ) => {
                let max_s = (*sa).max(*sb);
                match (
                    rescale_decimal(*a, *sa, max_s),
                    rescale_decimal(*b, *sb, max_s),
                ) {
                    (Ok(ra), Ok(rb)) => Some(ra.cmp(&rb)),
                    _ => decimal_to_f64(*a, *sa).partial_cmp(&decimal_to_f64(*b, *sb)),
                }
            }
            _ => match (self.as_i64(), rhs.as_i64()) {
                (Some(a), Some(b)) => Some(a.cmp(&b)),
                _ => match (self.as_f64(), rhs.as_f64()) {
                    (Some(a), Some(b)) => a.partial_cmp(&b),
                    _ => None,
                },
            },
        }
    }

    /// Canonical total ordering for `ORDER BY` & ZoneMaps:
    /// - `NaN` sorts strictly AFTER `+inf` (canonical DuckDB/ClickHouse NaN ordering).
    /// - `NULL` ordering is controlled explicitly by `nulls_first` (default `NULLS LAST`).
    pub fn cmp_canonical(
        &self,
        rhs: &ScalarValue,
        descending: bool,
        nulls_first: bool,
    ) -> Ordering {
        match (self.is_null(), rhs.is_null()) {
            (true, true) => return Ordering::Equal,
            (true, false) => {
                return if nulls_first {
                    Ordering::Less
                } else {
                    Ordering::Greater
                };
            }
            (false, true) => {
                return if nulls_first {
                    Ordering::Greater
                } else {
                    Ordering::Less
                };
            }
            (false, false) => {}
        }

        let asc = match (self, rhs) {
            (ScalarValue::Bool(a), ScalarValue::Bool(b)) => a.cmp(b),
            (ScalarValue::Utf8(a), ScalarValue::Utf8(b)) => a.cmp(b),
            (ScalarValue::Binary(a), ScalarValue::Binary(b)) => a.cmp(b),
            (ScalarValue::Date32(a), ScalarValue::Date32(b)) => a.cmp(b),
            (
                ScalarValue::Timestamp {
                    value: a, unit: ua, ..
                },
                ScalarValue::Timestamp {
                    value: b, unit: ub, ..
                },
            ) if ua == ub => a.cmp(b),
            (
                ScalarValue::Decimal {
                    value: a,
                    scale: sa,
                    ..
                },
                ScalarValue::Decimal {
                    value: b,
                    scale: sb,
                    ..
                },
            ) => {
                let max_s = (*sa).max(*sb);
                match (
                    rescale_decimal(*a, *sa, max_s),
                    rescale_decimal(*b, *sb, max_s),
                ) {
                    (Ok(ra), Ok(rb)) => ra.cmp(&rb),
                    _ => total_f64_cmp(decimal_to_f64(*a, *sa), decimal_to_f64(*b, *sb)),
                }
            }
            _ => match (self.as_i64(), rhs.as_i64()) {
                (Some(a), Some(b)) => a.cmp(&b),
                _ => match (self.as_f64(), rhs.as_f64()) {
                    (Some(a), Some(b)) => total_f64_cmp(a, b),
                    _ => self.display_string().cmp(&rhs.display_string()),
                },
            },
        };

        if descending {
            asc.reverse()
        } else {
            asc
        }
    }

    /// Checked addition (`NULL` propagates; integer overflow returns `KLM-1001` error).
    pub fn checked_add(&self, rhs: &ScalarValue) -> Result<ScalarValue> {
        if self.is_null() || rhs.is_null() {
            return Ok(ScalarValue::Null);
        }
        if let (Some(a), Some(b)) = (self.as_i64(), rhs.as_i64()) {
            if !matches!(self, ScalarValue::F32(_) | ScalarValue::F64(_))
                && !matches!(rhs, ScalarValue::F32(_) | ScalarValue::F64(_))
            {
                return a.checked_add(b).map(ScalarValue::I64).ok_or_else(|| {
                    KallimaError::InvalidArgument(format!("checked integer overflow: {a} + {b}"))
                });
            }
        }
        match (self.as_f64(), rhs.as_f64()) {
            (Some(a), Some(b)) => Ok(ScalarValue::F64(a + b)),
            _ => Err(KallimaError::InvalidArgument(format!(
                "cannot add {:?} and {:?}",
                self.dtype(),
                rhs.dtype()
            ))),
        }
    }

    /// Checked subtraction (`NULL` propagates; integer overflow returns `KLM-1001` error).
    pub fn checked_sub(&self, rhs: &ScalarValue) -> Result<ScalarValue> {
        if self.is_null() || rhs.is_null() {
            return Ok(ScalarValue::Null);
        }
        if let (Some(a), Some(b)) = (self.as_i64(), rhs.as_i64()) {
            return a.checked_sub(b).map(ScalarValue::I64).ok_or_else(|| {
                KallimaError::InvalidArgument(format!("checked integer overflow: {a} - {b}"))
            });
        }
        match (self.as_f64(), rhs.as_f64()) {
            (Some(a), Some(b)) => Ok(ScalarValue::F64(a - b)),
            _ => Err(KallimaError::InvalidArgument(format!(
                "cannot subtract {:?} and {:?}",
                self.dtype(),
                rhs.dtype()
            ))),
        }
    }

    /// Checked multiplication (`NULL` propagates; integer overflow returns `KLM-1001` error).
    pub fn checked_mul(&self, rhs: &ScalarValue) -> Result<ScalarValue> {
        if self.is_null() || rhs.is_null() {
            return Ok(ScalarValue::Null);
        }
        if let (Some(a), Some(b)) = (self.as_i64(), rhs.as_i64()) {
            return a.checked_mul(b).map(ScalarValue::I64).ok_or_else(|| {
                KallimaError::InvalidArgument(format!("checked integer overflow: {a} * {b}"))
            });
        }
        match (self.as_f64(), rhs.as_f64()) {
            (Some(a), Some(b)) => Ok(ScalarValue::F64(a * b)),
            _ => Err(KallimaError::InvalidArgument(format!(
                "cannot multiply {:?} and {:?}",
                self.dtype(),
                rhs.dtype()
            ))),
        }
    }

    /// Checked division (`NULL` propagates; division by zero returns `KLM-1001` error).
    pub fn checked_div(&self, rhs: &ScalarValue) -> Result<ScalarValue> {
        if self.is_null() || rhs.is_null() {
            return Ok(ScalarValue::Null);
        }
        if let (Some(a), Some(b)) = (self.as_i64(), rhs.as_i64()) {
            if b == 0 {
                return Err(KallimaError::InvalidArgument("division by zero".into()));
            }
            return a.checked_div(b).map(ScalarValue::I64).ok_or_else(|| {
                KallimaError::InvalidArgument(format!("checked integer overflow: {a} / {b}"))
            });
        }
        match (self.as_f64(), rhs.as_f64()) {
            (Some(a), Some(b)) => {
                if b == 0.0 {
                    return Err(KallimaError::InvalidArgument("division by zero".into()));
                }
                Ok(ScalarValue::F64(a / b))
            }
            _ => Err(KallimaError::InvalidArgument(format!(
                "cannot divide {:?} by {:?}",
                self.dtype(),
                rhs.dtype()
            ))),
        }
    }

    /// Checked unary negation.
    pub fn checked_neg(&self) -> Result<ScalarValue> {
        if self.is_null() {
            return Ok(ScalarValue::Null);
        }
        if let Some(a) = self.as_i64() {
            return a.checked_neg().map(ScalarValue::I64).ok_or_else(|| {
                KallimaError::InvalidArgument(format!("checked integer overflow: -{a}"))
            });
        }
        if let Some(f) = self.as_f64() {
            return Ok(ScalarValue::F64(-f));
        }
        Err(KallimaError::InvalidArgument(format!(
            "cannot negate {:?}",
            self.dtype()
        )))
    }
}

impl From<AttrValue> for ScalarValue {
    fn from(value: AttrValue) -> Self {
        Self::from_attr(&value)
    }
}

/// Canonical total float ordering: `-inf < finite < +inf < NaN` (`-0.0 == +0.0`).
#[inline]
pub fn total_f64_cmp(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            if a == 0.0 && b == 0.0 {
                Ordering::Equal
            } else {
                a.partial_cmp(&b).unwrap_or(Ordering::Equal)
            }
        }
    }
}

/// Single type-coercion truth table across DeltaOverlay, `kcol v2`, Query IR, and Python SDK.
pub fn common_supertype(a: &DType, b: &DType) -> Option<DType> {
    if a == b {
        return Some(a.clone());
    }
    if matches!(a, DType::Null) {
        return Some(b.clone());
    }
    if matches!(b, DType::Null) {
        return Some(a.clone());
    }
    match (a, b) {
        (DType::Int { .. }, DType::Int { .. }) => Some(DType::I64),
        (DType::UInt { .. }, DType::UInt { .. }) => Some(DType::UInt {
            width: UIntWidth::U64,
        }),
        (DType::Int { .. }, DType::UInt { .. }) | (DType::UInt { .. }, DType::Int { .. }) => {
            Some(DType::F64)
        }
        (DType::Int { .. } | DType::UInt { .. } | DType::Float { .. }, DType::Float { .. })
        | (DType::Float { .. }, DType::Int { .. } | DType::UInt { .. }) => Some(DType::F64),
        (DType::Decimal { .. }, DType::Float { .. })
        | (DType::Float { .. }, DType::Decimal { .. }) => Some(DType::F64),
        (
            DType::Decimal {
                precision: pa,
                scale: sa,
            },
            DType::Decimal {
                precision: pb,
                scale: sb,
            },
        ) => {
            let scale = (*sa).max(*sb);
            let precision = (*pa).max(*pb).min(38);
            Some(DType::Decimal { precision, scale })
        }
        (DType::Decimal { precision, scale }, DType::Int { .. } | DType::UInt { .. })
        | (DType::Int { .. } | DType::UInt { .. }, DType::Decimal { precision, scale }) => {
            Some(DType::Decimal {
                precision: (*precision).clamp(19, 38),
                scale: *scale,
            })
        }
        _ => None,
    }
}

fn pow10_i128(exp: i8) -> Result<i128> {
    let e = exp.unsigned_abs() as u32;
    10i128
        .checked_pow(e)
        .ok_or_else(|| KallimaError::InvalidArgument(format!("decimal scale overflow: 10^{exp}")))
}

pub fn rescale_decimal(value: i128, from_scale: i8, to_scale: i8) -> Result<i128> {
    if from_scale == to_scale {
        return Ok(value);
    }
    let diff = i16::from(to_scale) - i16::from(from_scale);
    if diff > 0 {
        let f = 10i128
            .checked_pow(diff as u32)
            .ok_or_else(|| KallimaError::InvalidArgument("decimal rescale overflow".into()))?;
        value
            .checked_mul(f)
            .ok_or_else(|| KallimaError::InvalidArgument("decimal rescale overflow".into()))
    } else {
        let f = 10i128
            .checked_pow((-diff) as u32)
            .ok_or_else(|| KallimaError::InvalidArgument("decimal rescale overflow".into()))?;
        Ok(value / f)
    }
}

#[inline]
pub fn decimal_to_f64(value: i128, scale: i8) -> f64 {
    (value as f64) / 10f64.powi(i32::from(scale))
}

fn format_decimal(value: i128, scale: i8) -> String {
    if scale <= 0 {
        return value.to_string();
    }
    let neg = value < 0;
    let abs = value.unsigned_abs();
    let div = 10u128.pow(scale as u32);
    let whole = abs / div;
    let frac = abs % div;
    let sign = if neg { "-" } else { "" };
    let width = scale as usize;
    format!("{sign}{whole}.{frac:0width$}")
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

/// Pure-std IEEE-754 binary16 -> f32 decoder (keeps Layer 0 free of extra crate deps).
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Pure-std f32 -> IEEE-754 binary16 encoder.
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }
    let unbiased = exp - 127 + 15;
    if unbiased >= 31 {
        return sign | 0x7C00;
    }
    if unbiased <= 0 {
        if unbiased < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - unbiased + 13);
        return sign | (m as u16);
    }
    sign | ((unbiased as u16) << 10) | ((mant >> 13) as u16)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtype_arrow_formats_and_attr_bridge() {
        assert_eq!(DType::I64.arrow_format_string(), "l");
        assert_eq!(DType::F64.arrow_format_string(), "g");
        assert_eq!(DType::Date32.arrow_format_string(), "tdD");
        assert_eq!(
            DType::Decimal {
                precision: 18,
                scale: 4
            }
            .arrow_format_string(),
            "d:18,4"
        );
        assert_eq!(DType::vector_f32(768).arrow_format_string(), "+w:768");
        assert_eq!(DType::timestamp_ms_utc().arrow_format_string(), "tsm:UTC");

        let a = AttrValue::StringList(vec!["rust".into(), "vortex".into()]);
        let sv = ScalarValue::from_attr(&a);
        assert_eq!(sv.to_attr(), Some(a));

        let t1 = TableId::parse("agent_alice").unwrap();
        assert_eq!(t1.catalog, None);
        assert_eq!(t1.storage_namespace(), "agent_alice");
        let t2 = TableId::parse("prod.agent_alice").unwrap();
        assert_eq!(t2.catalog.as_deref(), Some("prod"));
        assert_eq!(t2.storage_namespace(), "prod__agent_alice");
    }

    #[test]
    fn test_kleene_three_valued_logic_checked_arith_and_canonical_ordering() {
        assert_eq!(
            ScalarValue::Null.kleene_eq(&ScalarValue::I64(1)),
            KleeneBool::Unknown
        );
        assert_eq!(
            ScalarValue::Null.kleene_eq(&ScalarValue::I64(1)).not(),
            KleeneBool::Unknown
        );
        assert_eq!(
            KleeneBool::Unknown.and(KleeneBool::False),
            KleeneBool::False
        );
        assert_eq!(
            KleeneBool::Unknown.and(KleeneBool::True),
            KleeneBool::Unknown
        );
        assert_eq!(KleeneBool::Unknown.or(KleeneBool::True), KleeneBool::True);
        assert_eq!(
            KleeneBool::Unknown.or(KleeneBool::False),
            KleeneBool::Unknown
        );

        // Checked arithmetic rejects silent overflow
        let overflow = ScalarValue::I64(i64::MAX).checked_add(&ScalarValue::I64(1));
        assert!(matches!(overflow, Err(KallimaError::InvalidArgument(_))));
        assert!(ScalarValue::I64(5)
            .checked_div(&ScalarValue::I64(0))
            .is_err());

        // Canonical ordering: finite < +inf < NaN < NULL (when nulls_first = false)
        let mut vals = [
            ScalarValue::Null,
            ScalarValue::F64(f64::NAN),
            ScalarValue::F64(10.0),
            ScalarValue::F64(f64::INFINITY),
            ScalarValue::F64(-2.5),
        ];
        vals.sort_by(|a, b| a.cmp_canonical(b, false, false));
        assert_eq!(vals[0], ScalarValue::F64(-2.5));
        assert_eq!(vals[1], ScalarValue::F64(10.0));
        assert_eq!(vals[2], ScalarValue::F64(f64::INFINITY));
        assert!(matches!(vals[3], ScalarValue::F64(f) if f.is_nan()));
        assert_eq!(vals[4], ScalarValue::Null);
    }
}
