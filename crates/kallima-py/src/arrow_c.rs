//! Zero-dependency Apache Arrow C Data Interface & C Stream Interface (`PyCapsule`)
//! plus CPython `Py_buffer` zero-copy `f32`/`f64` matrix extraction for `kallima-py`.
//!
//! Enables direct in-process interchange with **NumPy, PyArrow, Polars, Pandas, and DuckDB SQL**
//! without adding `arrow-*` or `datafusion` crates to the 2C2G Cargo build!

use std::alloc::{self, Layout};
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::Arc;

use kallima_core::{
    AttrValue, ColumnBatch, ConsistencyLevel, DType, Document, Filter, FloatWidth, IntWidth,
    KallimaEngine, ScalarValue, ScanRequest, ScanResponse, ScoredDoc, UIntWidth, UpsertDoc,
};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use tokio::runtime::Runtime;

const ARROW_FLAG_NULLABLE: i64 = 2;

#[repr(align(64))]
struct EmptyAligned64([u8; 64]);
static EMPTY_64: EmptyAligned64 = EmptyAligned64([0u8; 64]);

#[inline]
fn empty_nonnull_ptr() -> *const c_void {
    EMPTY_64.0.as_ptr() as *const c_void
}

/// 64-byte-aligned owned byte buffer matching Apache Arrow's recommended SIMD buffer alignment.
pub struct AlignedBuf {
    ptr: *mut u8,
    len: usize,
    cap: usize,
}

unsafe impl Send for AlignedBuf {}
unsafe impl Sync for AlignedBuf {}

impl AlignedBuf {
    pub fn with_capacity(min_bytes: usize) -> Self {
        if min_bytes == 0 {
            return Self {
                ptr: ptr::null_mut(),
                len: 0,
                cap: 0,
            };
        }
        let cap = min_bytes.next_multiple_of(64).max(64);
        let layout = Layout::from_size_align(cap, 64).expect("valid 64-byte layout");
        // SAFETY: `cap >= 64` is non-zero and power-of-two aligned.
        let ptr = unsafe { alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            alloc::handle_alloc_error(layout);
        }
        Self { ptr, len: 0, cap }
    }

    pub fn from_bytes(src: &[u8]) -> Self {
        let mut b = Self::with_capacity(src.len());
        if !src.is_empty() {
            // SAFETY: `b` has capacity >= `src.len()`.
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), b.ptr, src.len());
            }
            b.len = src.len();
        }
        b
    }

    pub fn from_pod_slice<T: Copy>(slice: &[T]) -> Self {
        let byte_len = std::mem::size_of_val(slice);
        let mut b = Self::with_capacity(byte_len);
        if byte_len > 0 {
            // SAFETY: `T: Copy` plain numeric arrays copied into 64-byte-aligned storage.
            unsafe {
                ptr::copy_nonoverlapping(slice.as_ptr() as *const u8, b.ptr, byte_len);
            }
            b.len = byte_len;
        }
        b
    }

    #[inline]
    pub fn as_void_ptr(&self) -> *const c_void {
        if self.cap == 0 {
            empty_nonnull_ptr()
        } else {
            self.ptr as *const c_void
        }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.cap > 0 {
            if let Ok(layout) = Layout::from_size_align(self.cap, 64) {
                // SAFETY: Allocated with exact same `layout` in `with_capacity`.
                unsafe { alloc::dealloc(self.ptr, layout) };
            }
        }
    }
}

// ============================================================================
// Apache Arrow C Data Interface & C Stream Interface ABI Definitions
// ============================================================================

#[repr(C)]
pub struct ArrowSchema {
    pub format: *const c_char,
    pub name: *const c_char,
    pub metadata: *const c_char,
    pub flags: i64,
    pub n_children: i64,
    pub children: *mut *mut ArrowSchema,
    pub dictionary: *mut ArrowSchema,
    pub release: Option<unsafe extern "C" fn(*mut ArrowSchema)>,
    pub private_data: *mut c_void,
}

#[repr(C)]
pub struct ArrowArray {
    pub length: i64,
    pub null_count: i64,
    pub offset: i64,
    pub n_buffers: i64,
    pub n_children: i64,
    pub buffers: *mut *const c_void,
    pub children: *mut *mut ArrowArray,
    pub dictionary: *mut ArrowArray,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArray)>,
    pub private_data: *mut c_void,
}

#[repr(C)]
pub struct ArrowArrayStream {
    pub get_schema: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowSchema) -> c_int>,
    pub get_next: Option<unsafe extern "C" fn(*mut ArrowArrayStream, *mut ArrowArray) -> c_int>,
    pub get_last_error: Option<unsafe extern "C" fn(*mut ArrowArrayStream) -> *const c_char>,
    pub release: Option<unsafe extern "C" fn(*mut ArrowArrayStream)>,
    pub private_data: *mut c_void,
}

struct SchemaPrivate {
    _format: CString,
    _name: CString,
    children_ptrs: Vec<*mut ArrowSchema>,
}

unsafe extern "C" fn release_arrow_schema(schema: *mut ArrowSchema) {
    if schema.is_null() {
        return;
    }
    unsafe {
        if (*schema).release.is_none() {
            return;
        }
        if !(*schema).private_data.is_null() {
            let priv_box = Box::from_raw((*schema).private_data as *mut SchemaPrivate);
            for &child_ptr in &priv_box.children_ptrs {
                if !child_ptr.is_null() {
                    if let Some(rel) = (*child_ptr).release {
                        rel(child_ptr);
                    }
                    drop(Box::from_raw(child_ptr));
                }
            }
        }
        (*schema).release = None;
        (*schema).private_data = ptr::null_mut();
    }
}

fn build_c_schema(
    format: &str,
    name: &str,
    nullable: bool,
    children: Vec<ArrowSchema>,
) -> ArrowSchema {
    let c_fmt = CString::new(format).unwrap_or_default();
    let c_name = CString::new(name).unwrap_or_default();
    let fmt_ptr = c_fmt.as_ptr();
    let name_ptr = c_name.as_ptr();

    let mut children_ptrs: Vec<*mut ArrowSchema> = children
        .into_iter()
        .map(|ch| Box::into_raw(Box::new(ch)))
        .collect();
    let n_children = children_ptrs.len() as i64;
    let children_arr_ptr = if children_ptrs.is_empty() {
        ptr::null_mut()
    } else {
        children_ptrs.as_mut_ptr()
    };

    let priv_data = Box::new(SchemaPrivate {
        _format: c_fmt,
        _name: c_name,
        children_ptrs,
    });

    ArrowSchema {
        format: fmt_ptr,
        name: name_ptr,
        metadata: ptr::null(),
        flags: if nullable { ARROW_FLAG_NULLABLE } else { 0 },
        n_children,
        children: children_arr_ptr,
        dictionary: ptr::null_mut(),
        release: Some(release_arrow_schema),
        private_data: Box::into_raw(priv_data) as *mut c_void,
    }
}

struct ArrayPrivate {
    _owned_bufs: Vec<AlignedBuf>,
    _buf_ptrs: Vec<*const c_void>,
    children_ptrs: Vec<*mut ArrowArray>,
}

unsafe extern "C" fn release_arrow_array(array: *mut ArrowArray) {
    if array.is_null() {
        return;
    }
    unsafe {
        if (*array).release.is_none() {
            return;
        }
        if !(*array).private_data.is_null() {
            let priv_box = Box::from_raw((*array).private_data as *mut ArrayPrivate);
            for &child_ptr in &priv_box.children_ptrs {
                if !child_ptr.is_null() {
                    if let Some(rel) = (*child_ptr).release {
                        rel(child_ptr);
                    }
                    drop(Box::from_raw(child_ptr));
                }
            }
        }
        (*array).release = None;
        (*array).private_data = ptr::null_mut();
    }
}

fn build_c_array(
    length: usize,
    null_count: usize,
    validity: Option<AlignedBuf>,
    data_bufs: Vec<AlignedBuf>,
    children: Vec<ArrowArray>,
) -> ArrowArray {
    let mut buf_ptrs: Vec<*const c_void> = Vec::with_capacity(1 + data_bufs.len());
    let mut owned_bufs: Vec<AlignedBuf> = Vec::with_capacity(1 + data_bufs.len());

    match validity {
        Some(v) if null_count > 0 => {
            buf_ptrs.push(v.as_void_ptr());
            owned_bufs.push(v);
        }
        _ => {
            buf_ptrs.push(ptr::null());
        }
    }
    for b in data_bufs {
        buf_ptrs.push(b.as_void_ptr());
        owned_bufs.push(b);
    }

    let mut children_ptrs: Vec<*mut ArrowArray> = children
        .into_iter()
        .map(|ch| Box::into_raw(Box::new(ch)))
        .collect();

    let n_buffers = buf_ptrs.len() as i64;
    let buffers_ptr = buf_ptrs.as_mut_ptr();
    let n_children = children_ptrs.len() as i64;
    let children_arr_ptr = if children_ptrs.is_empty() {
        ptr::null_mut()
    } else {
        children_ptrs.as_mut_ptr()
    };

    let priv_data = Box::new(ArrayPrivate {
        _owned_bufs: owned_bufs,
        _buf_ptrs: buf_ptrs,
        children_ptrs,
    });

    ArrowArray {
        length: length as i64,
        null_count: null_count as i64,
        offset: 0,
        n_buffers,
        n_children,
        buffers: buffers_ptr,
        children: children_arr_ptr,
        dictionary: ptr::null_mut(),
        release: Some(release_arrow_array),
        private_data: Box::into_raw(priv_data) as *mut c_void,
    }
}

// ============================================================================
// Column Encoders (Rust Domain -> Arrow C Array)
// ============================================================================

fn build_validity(valid_flags: &[bool]) -> (usize, Option<AlignedBuf>) {
    let mut null_count = 0usize;
    let n_bytes = valid_flags.len().div_ceil(8);
    let mut bitmap = vec![0u8; n_bytes];
    for (i, &ok) in valid_flags.iter().enumerate() {
        if ok {
            bitmap[i / 8] |= 1u8 << (i % 8);
        } else {
            null_count += 1;
        }
    }
    if null_count == 0 {
        (0, None)
    } else {
        (null_count, Some(AlignedBuf::from_bytes(&bitmap)))
    }
}

fn encode_utf8_col<'a, I>(rows: I, len: usize) -> ArrowArray
where
    I: IntoIterator<Item = Option<&'a str>>,
{
    let mut valid = Vec::with_capacity(len);
    let mut offsets = Vec::with_capacity(len + 1);
    let mut bytes = Vec::new();
    offsets.push(0i32);
    for item in rows {
        match item {
            Some(s) => {
                valid.push(true);
                bytes.extend_from_slice(s.as_bytes());
            }
            None => {
                valid.push(false);
            }
        }
        offsets.push(bytes.len() as i32);
    }
    let (null_count, validity) = build_validity(&valid);
    build_c_array(
        len,
        null_count,
        validity,
        vec![
            AlignedBuf::from_pod_slice(&offsets),
            AlignedBuf::from_bytes(&bytes),
        ],
        Vec::new(),
    )
}

fn encode_i64_col<I>(rows: I, len: usize) -> ArrowArray
where
    I: IntoIterator<Item = Option<i64>>,
{
    let mut valid = Vec::with_capacity(len);
    let mut vals = Vec::with_capacity(len);
    for item in rows {
        match item {
            Some(v) => {
                valid.push(true);
                vals.push(v);
            }
            None => {
                valid.push(false);
                vals.push(0);
            }
        }
    }
    let (null_count, validity) = build_validity(&valid);
    build_c_array(
        len,
        null_count,
        validity,
        vec![AlignedBuf::from_pod_slice(&vals)],
        Vec::new(),
    )
}

fn encode_f32_col<I>(rows: I, len: usize) -> ArrowArray
where
    I: IntoIterator<Item = Option<f32>>,
{
    let mut valid = Vec::with_capacity(len);
    let mut vals = Vec::with_capacity(len);
    for item in rows {
        match item {
            Some(v) => {
                valid.push(true);
                vals.push(v);
            }
            None => {
                valid.push(false);
                vals.push(0.0);
            }
        }
    }
    let (null_count, validity) = build_validity(&valid);
    build_c_array(
        len,
        null_count,
        validity,
        vec![AlignedBuf::from_pod_slice(&vals)],
        Vec::new(),
    )
}

fn encode_u64_col<I>(rows: I, len: usize) -> ArrowArray
where
    I: IntoIterator<Item = Option<u64>>,
{
    let mut valid = Vec::with_capacity(len);
    let mut vals = Vec::with_capacity(len);
    for item in rows {
        match item {
            Some(v) => {
                valid.push(true);
                vals.push(v);
            }
            None => {
                valid.push(false);
                vals.push(0u64);
            }
        }
    }
    let (null_count, validity) = build_validity(&valid);
    build_c_array(
        len,
        null_count,
        validity,
        vec![AlignedBuf::from_pod_slice(&vals)],
        Vec::new(),
    )
}

fn batch_dtype_to_arrow_format(dtype: &DType) -> &'static str {
    match dtype {
        DType::Bool => "b",
        DType::Int {
            width: IntWidth::I8 | IntWidth::I16 | IntWidth::I32 | IntWidth::I64,
        }
        | DType::Date32
        | DType::Timestamp { .. } => "l",
        DType::UInt {
            width: UIntWidth::U8 | UIntWidth::U16 | UIntWidth::U32 | UIntWidth::U64,
        } => "L",
        DType::Float {
            width: FloatWidth::F16 | FloatWidth::F32 | FloatWidth::F64,
        } => "g",
        _ => "u",
    }
}

fn encode_batch_column(batch: &ColumnBatch, col_idx: usize) -> ArrowArray {
    let len = batch.num_rows();
    let dtype = &batch.schema[col_idx].1;
    let col = &batch.columns[col_idx];
    let rows = batch.selection.iter_rows();
    match dtype {
        DType::Bool => encode_bool_col(
            rows.into_iter().map(|r| match col.get_scalar(r as usize) {
                ScalarValue::Bool(b) => Some(b),
                _ => None,
            }),
            len,
        ),
        DType::Int { .. } | DType::Date32 | DType::Timestamp { .. } => encode_i64_col(
            rows.into_iter()
                .map(|r| col.get_scalar(r as usize).as_i64()),
            len,
        ),
        DType::UInt { .. } => encode_u64_col(
            rows.into_iter().map(|r| match col.get_scalar(r as usize) {
                ScalarValue::U8(v) => Some(u64::from(v)),
                ScalarValue::U16(v) => Some(u64::from(v)),
                ScalarValue::U32(v) => Some(u64::from(v)),
                ScalarValue::U64(v) => Some(v),
                ScalarValue::I64(v) if v >= 0 => Some(v as u64),
                _ => None,
            }),
            len,
        ),
        DType::Float { .. } => encode_f64_col(
            rows.into_iter()
                .map(|r| col.get_scalar(r as usize).as_f64()),
            len,
        ),
        _ => {
            let owned: Vec<Option<String>> = rows
                .into_iter()
                .map(|r| match col.get_scalar(r as usize) {
                    ScalarValue::Null => None,
                    ScalarValue::Utf8(s) => Some(s),
                    other => serde_json::to_string(&other).ok(),
                })
                .collect();
            encode_utf8_col(owned.iter().map(|o| o.as_deref()), len)
        }
    }
}

fn encode_f64_col<I>(rows: I, len: usize) -> ArrowArray
where
    I: IntoIterator<Item = Option<f64>>,
{
    let mut valid = Vec::with_capacity(len);
    let mut vals = Vec::with_capacity(len);
    for item in rows {
        match item {
            Some(v) => {
                valid.push(true);
                vals.push(v);
            }
            None => {
                valid.push(false);
                vals.push(0.0);
            }
        }
    }
    let (null_count, validity) = build_validity(&valid);
    build_c_array(
        len,
        null_count,
        validity,
        vec![AlignedBuf::from_pod_slice(&vals)],
        Vec::new(),
    )
}

fn encode_bool_col<I>(rows: I, len: usize) -> ArrowArray
where
    I: IntoIterator<Item = Option<bool>>,
{
    let mut valid = Vec::with_capacity(len);
    let mut bits = vec![0u8; len.div_ceil(8)];
    for (i, item) in rows.into_iter().enumerate() {
        match item {
            Some(b) => {
                valid.push(true);
                if b {
                    bits[i / 8] |= 1u8 << (i % 8);
                }
            }
            None => {
                valid.push(false);
            }
        }
    }
    let (null_count, validity) = build_validity(&valid);
    build_c_array(
        len,
        null_count,
        validity,
        vec![AlignedBuf::from_bytes(&bits)],
        Vec::new(),
    )
}

fn encode_f32_list_col<'a, I>(rows: I, len: usize) -> ArrowArray
where
    I: IntoIterator<Item = Option<&'a [f32]>>,
{
    let mut valid = Vec::with_capacity(len);
    let mut offsets = Vec::with_capacity(len + 1);
    let mut flat_f32: Vec<f32> = Vec::new();
    offsets.push(0i32);
    for item in rows {
        match item {
            Some(slice) => {
                valid.push(true);
                flat_f32.extend_from_slice(slice);
            }
            None => {
                valid.push(false);
            }
        }
        offsets.push(flat_f32.len() as i32);
    }
    let child = build_c_array(
        flat_f32.len(),
        0,
        None,
        vec![AlignedBuf::from_pod_slice(&flat_f32)],
        Vec::new(),
    );
    let (null_count, validity) = build_validity(&valid);
    build_c_array(
        len,
        null_count,
        validity,
        vec![AlignedBuf::from_pod_slice(&offsets)],
        vec![child],
    )
}

fn encode_str_list_col<'a, I>(rows: I, len: usize) -> ArrowArray
where
    I: IntoIterator<Item = Option<&'a [String]>>,
{
    let mut valid = Vec::with_capacity(len);
    let mut offsets = Vec::with_capacity(len + 1);
    let mut flat_strs: Vec<&'a str> = Vec::new();
    offsets.push(0i32);
    for item in rows {
        match item {
            Some(items) => {
                valid.push(true);
                for s in items {
                    flat_strs.push(s.as_str());
                }
            }
            None => {
                valid.push(false);
            }
        }
        offsets.push(flat_strs.len() as i32);
    }
    let child = encode_utf8_col(flat_strs.iter().copied().map(Some), flat_strs.len());
    let (null_count, validity) = build_validity(&valid);
    build_c_array(
        len,
        null_count,
        validity,
        vec![AlignedBuf::from_pod_slice(&offsets)],
        vec![child],
    )
}

// ============================================================================
// Typed Attribute Schema Inference & Stream Exporter (`__arrow_c_stream__`)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportAttrKind {
    Bool,
    I64,
    F64,
    Utf8,
    StringList,
}

impl ExportAttrKind {
    fn from_attr(v: &AttrValue) -> Self {
        match v {
            AttrValue::Bool(_) => Self::Bool,
            AttrValue::I64(_) => Self::I64,
            AttrValue::F64(_) => Self::F64,
            AttrValue::String(_) => Self::Utf8,
            AttrValue::StringList(_) => Self::StringList,
        }
    }

    fn merge(self, other: Self) -> Self {
        if self == other {
            self
        } else if matches!(
            (self, other),
            (Self::I64, Self::F64) | (Self::F64, Self::I64)
        ) {
            Self::F64
        } else {
            Self::Utf8
        }
    }

    fn to_schema(self, name: &str) -> ArrowSchema {
        match self {
            Self::Bool => build_c_schema("b", name, true, Vec::new()),
            Self::I64 => build_c_schema("l", name, true, Vec::new()),
            Self::F64 => build_c_schema("g", name, true, Vec::new()),
            Self::Utf8 => build_c_schema("u", name, true, Vec::new()),
            Self::StringList => build_c_schema(
                "+l",
                name,
                true,
                vec![build_c_schema("u", "item", true, Vec::new())],
            ),
        }
    }
}

const RESERVED_COLUMNS: &[&str] = &[
    "id",
    "score",
    "bm25_score",
    "vector_score",
    "text",
    "vector",
    "created_at_ms",
    "updated_at_ms",
    "expires_at_ms",
];

fn collect_attr_columns<'a>(
    inferred: &mut BTreeMap<String, ExportAttrKind>,
    attr_maps: impl IntoIterator<Item = &'a BTreeMap<String, AttrValue>>,
) {
    for attrs in attr_maps {
        for (name, value) in attrs {
            if !RESERVED_COLUMNS.contains(&name.as_str()) {
                let kind = ExportAttrKind::from_attr(value);
                inferred
                    .entry(name.clone())
                    .and_modify(|prev| *prev = prev.merge(kind))
                    .or_insert(kind);
            }
        }
    }
}

/// Arrow fixes its schema before streaming rows. Inspect projected attributes
/// page by page using the same immutable snapshot as the data pass.
async fn scan_schema(
    engine: &KallimaEngine,
    namespace: &str,
    req: &ScanRequest,
) -> kallima_core::Result<(ScanResponse, Vec<(String, ExportAttrKind)>)> {
    let first = engine.scan(namespace, req.clone()).await?;
    let mut inferred = BTreeMap::new();
    collect_attr_columns(&mut inferred, first.documents.iter().map(|d| &d.attributes));
    let mut cursor = first.next_cursor.clone();
    if !req.attribute_projection.as_ref().is_some_and(Vec::is_empty) {
        while let Some(after_id) = cursor {
            let page = engine
                .scan(
                    namespace,
                    ScanRequest {
                        after_id: Some(after_id),
                        snapshot: first.snapshot.clone(),
                        include_text: false,
                        include_vectors: false,
                        ..req.clone()
                    },
                )
                .await?;
            collect_attr_columns(&mut inferred, page.documents.iter().map(|d| &d.attributes));
            cursor = page.next_cursor;
        }
    }
    // Delay the fallback until the last page so sparse numbers stay numeric.
    if let Some(columns) = &req.attribute_projection {
        for name in columns {
            if !RESERVED_COLUMNS.contains(&name.as_str()) {
                inferred.entry(name.clone()).or_insert(ExportAttrKind::Utf8);
            }
        }
    }
    Ok((first, inferred.into_iter().collect()))
}

fn encode_attr_column(
    maps: &[&BTreeMap<String, AttrValue>],
    key: &str,
    kind: ExportAttrKind,
) -> ArrowArray {
    let len = maps.len();
    match kind {
        ExportAttrKind::Bool => encode_bool_col(
            maps.iter().map(|m| match m.get(key) {
                Some(AttrValue::Bool(b)) => Some(*b),
                _ => None,
            }),
            len,
        ),
        ExportAttrKind::I64 => encode_i64_col(
            maps.iter().map(|m| match m.get(key) {
                Some(AttrValue::I64(i)) => Some(*i),
                _ => None,
            }),
            len,
        ),
        ExportAttrKind::F64 => encode_f64_col(
            maps.iter().map(|m| m.get(key).and_then(AttrValue::as_f64)),
            len,
        ),
        ExportAttrKind::Utf8 => {
            let owned_fallbacks: Vec<Option<String>> = maps
                .iter()
                .map(|m| match m.get(key) {
                    Some(AttrValue::String(s)) => Some(s.clone()),
                    Some(other) => serde_json::to_string(other).ok(),
                    None => None,
                })
                .collect();
            encode_utf8_col(owned_fallbacks.iter().map(|o| o.as_deref()), len)
        }
        ExportAttrKind::StringList => encode_str_list_col(
            maps.iter().map(|m| match m.get(key) {
                Some(AttrValue::StringList(items)) => Some(items.as_slice()),
                _ => None,
            }),
            len,
        ),
    }
}

enum StreamSource {
    QueryResults {
        docs: Vec<ScoredDoc>,
        include_vectors: bool,
        attr_cols: Vec<(String, ExportAttrKind)>,
        emitted: bool,
    },
    NamespaceScan {
        rt: Arc<Runtime>,
        engine: KallimaEngine,
        namespace: String,
        request: Box<ScanRequest>,
        attr_cols: Vec<(String, ExportAttrKind)>,
        first_batch: Option<Vec<Document>>,
        last_err: Option<CString>,
    },
    Batch {
        batch: ColumnBatch,
        emitted: bool,
    },
}

impl StreamSource {
    fn build_root_schema(&self) -> ArrowSchema {
        let mut children = Vec::new();
        match self {
            StreamSource::QueryResults {
                include_vectors,
                attr_cols,
                ..
            } => {
                children.push(build_c_schema("u", "id", false, Vec::new()));
                children.push(build_c_schema("f", "score", false, Vec::new()));
                children.push(build_c_schema("f", "bm25_score", true, Vec::new()));
                children.push(build_c_schema("f", "vector_score", true, Vec::new()));
                children.push(build_c_schema("u", "text", true, Vec::new()));
                if *include_vectors {
                    children.push(build_c_schema(
                        "+l",
                        "vector",
                        true,
                        vec![build_c_schema("f", "item", false, Vec::new())],
                    ));
                }
                children.push(build_c_schema("l", "created_at_ms", false, Vec::new()));
                children.push(build_c_schema("l", "updated_at_ms", false, Vec::new()));
                children.push(build_c_schema("l", "expires_at_ms", true, Vec::new()));
                for (name, kind) in attr_cols {
                    children.push(kind.to_schema(name));
                }
            }
            StreamSource::NamespaceScan {
                request, attr_cols, ..
            } => {
                children.push(build_c_schema("u", "id", false, Vec::new()));
                if request.include_text {
                    children.push(build_c_schema("u", "text", true, Vec::new()));
                }
                if request.include_vectors {
                    children.push(build_c_schema(
                        "+l",
                        "vector",
                        true,
                        vec![build_c_schema("f", "item", false, Vec::new())],
                    ));
                }
                children.push(build_c_schema("l", "created_at_ms", false, Vec::new()));
                children.push(build_c_schema("l", "updated_at_ms", false, Vec::new()));
                children.push(build_c_schema("l", "expires_at_ms", true, Vec::new()));
                for (name, kind) in attr_cols {
                    children.push(kind.to_schema(name));
                }
            }
            StreamSource::Batch { batch, .. } => {
                for (name, dtype) in &batch.schema {
                    let fmt = batch_dtype_to_arrow_format(dtype);
                    children.push(build_c_schema(fmt, name, true, Vec::new()));
                }
            }
        }
        build_c_schema("+s", "", false, children)
    }

    fn next_batch(&mut self) -> Result<Option<ArrowArray>, String> {
        match self {
            StreamSource::Batch { batch, emitted } => {
                if *emitted || batch.num_rows() == 0 {
                    *emitted = true;
                    return Ok(None);
                }
                *emitted = true;
                let len = batch.num_rows();
                let mut cols = Vec::with_capacity(batch.schema.len());
                for ci in 0..batch.schema.len() {
                    cols.push(encode_batch_column(batch, ci));
                }
                Ok(Some(build_c_array(len, 0, None, Vec::new(), cols)))
            }
            StreamSource::QueryResults {
                docs,
                include_vectors,
                attr_cols,
                emitted,
            } => {
                if *emitted || docs.is_empty() {
                    *emitted = true;
                    return Ok(None);
                }
                *emitted = true;
                let len = docs.len();
                let mut cols = vec![
                    encode_utf8_col(docs.iter().map(|d| Some(d.id.as_str())), len),
                    encode_f32_col(docs.iter().map(|d| Some(d.score)), len),
                    encode_f32_col(docs.iter().map(|d| d.bm25_score), len),
                    encode_f32_col(docs.iter().map(|d| d.vector_score), len),
                    encode_utf8_col(docs.iter().map(|d| d.text.as_deref()), len),
                ];
                if *include_vectors {
                    cols.push(encode_f32_list_col(
                        docs.iter().map(|d| d.vector.as_deref()),
                        len,
                    ));
                }
                cols.push(encode_i64_col(
                    docs.iter().map(|d| Some(d.created_at_ms)),
                    len,
                ));
                cols.push(encode_i64_col(
                    docs.iter().map(|d| Some(d.updated_at_ms)),
                    len,
                ));
                cols.push(encode_i64_col(docs.iter().map(|d| d.expires_at_ms), len));

                let maps: Vec<&BTreeMap<String, AttrValue>> =
                    docs.iter().map(|d| &d.attributes).collect();
                for (name, kind) in attr_cols.iter() {
                    cols.push(encode_attr_column(&maps, name, *kind));
                }
                Ok(Some(build_c_array(len, 0, None, Vec::new(), cols)))
            }
            StreamSource::NamespaceScan {
                rt,
                engine,
                namespace,
                request,
                attr_cols,
                first_batch,
                ..
            } => {
                let batch_docs = if let Some(prefetched) = first_batch.take() {
                    prefetched
                } else if request.after_id.is_some() {
                    let resp = rt
                        .block_on(engine.scan(namespace, (**request).clone()))
                        .map_err(|e| e.to_string())?;
                    request.after_id = resp.next_cursor;
                    resp.documents
                } else {
                    return Ok(None);
                };
                if batch_docs.is_empty() {
                    return Ok(None);
                }
                let len = batch_docs.len();
                let mut cols = Vec::new();
                cols.push(encode_utf8_col(
                    batch_docs.iter().map(|d| Some(d.id.as_str())),
                    len,
                ));
                if request.include_text {
                    cols.push(encode_utf8_col(
                        batch_docs.iter().map(|d| d.text.as_deref()),
                        len,
                    ));
                }
                if request.include_vectors {
                    cols.push(encode_f32_list_col(
                        batch_docs.iter().map(|d| d.vector.as_deref()),
                        len,
                    ));
                }
                cols.push(encode_i64_col(
                    batch_docs.iter().map(|d| Some(d.created_at_ms)),
                    len,
                ));
                cols.push(encode_i64_col(
                    batch_docs.iter().map(|d| Some(d.updated_at_ms)),
                    len,
                ));
                cols.push(encode_i64_col(
                    batch_docs.iter().map(|d| d.expires_at_ms),
                    len,
                ));

                let maps: Vec<&BTreeMap<String, AttrValue>> =
                    batch_docs.iter().map(|d| &d.attributes).collect();
                for (name, kind) in attr_cols.iter() {
                    cols.push(encode_attr_column(&maps, name, *kind));
                }
                Ok(Some(build_c_array(len, 0, None, Vec::new(), cols)))
            }
        }
    }
}

unsafe extern "C" fn stream_get_schema(
    stream: *mut ArrowArrayStream,
    out: *mut ArrowSchema,
) -> c_int {
    if stream.is_null() || out.is_null() {
        return libc_einval();
    }
    unsafe {
        if (*stream).private_data.is_null() {
            return libc_einval();
        }
        let src = &*((*stream).private_data as *const StreamSource);
        ptr::write(out, src.build_root_schema());
    }
    0
}

unsafe extern "C" fn stream_get_next(stream: *mut ArrowArrayStream, out: *mut ArrowArray) -> c_int {
    if stream.is_null() || out.is_null() {
        return libc_einval();
    }
    unsafe {
        if (*stream).private_data.is_null() {
            return libc_einval();
        }
        let src = &mut *((*stream).private_data as *mut StreamSource);
        match src.next_batch() {
            Ok(Some(arr)) => {
                ptr::write(out, arr);
                0
            }
            Ok(None) => {
                ptr::write_bytes(out, 0, 1);
                (*out).release = None;
                0
            }
            Err(msg) => {
                if let StreamSource::NamespaceScan { last_err, .. } = src {
                    *last_err = CString::new(msg).ok();
                }
                5 // EIO
            }
        }
    }
}

unsafe extern "C" fn stream_get_last_error(stream: *mut ArrowArrayStream) -> *const c_char {
    if stream.is_null() {
        return ptr::null();
    }
    unsafe {
        if (*stream).private_data.is_null() {
            return ptr::null();
        }
        let src = &*((*stream).private_data as *const StreamSource);
        if let StreamSource::NamespaceScan {
            last_err: Some(ref cstr),
            ..
        } = src
        {
            cstr.as_ptr()
        } else {
            ptr::null()
        }
    }
}

unsafe extern "C" fn stream_release(stream: *mut ArrowArrayStream) {
    if stream.is_null() {
        return;
    }
    unsafe {
        if (*stream).release.is_none() {
            return;
        }
        if !(*stream).private_data.is_null() {
            drop(Box::from_raw((*stream).private_data as *mut StreamSource));
            (*stream).private_data = ptr::null_mut();
        }
        (*stream).release = None;
    }
}

#[inline]
const fn libc_einval() -> c_int {
    22
}

unsafe extern "C" fn arrow_stream_capsule_destructor(capsule: *mut ffi::PyObject) {
    unsafe {
        let name = c"arrow_array_stream";
        let ptr = ffi::PyCapsule_GetPointer(capsule, name.as_ptr()) as *mut ArrowArrayStream;
        if !ptr.is_null() {
            if let Some(rel) = (*ptr).release {
                rel(ptr);
            }
            drop(Box::from_raw(ptr));
        }
    }
}

fn wrap_stream_in_pycapsule(py: Python<'_>, source: StreamSource) -> PyResult<PyObject> {
    let c_stream = Box::new(ArrowArrayStream {
        get_schema: Some(stream_get_schema),
        get_next: Some(stream_get_next),
        get_last_error: Some(stream_get_last_error),
        release: Some(stream_release),
        private_data: Box::into_raw(Box::new(source)) as *mut c_void,
    });
    let raw_ptr = Box::into_raw(c_stream) as *mut c_void;
    let name = c"arrow_array_stream";
    // SAFETY: `raw_ptr` is a valid heap-allocated `ArrowArrayStream` owned by the PyCapsule.
    unsafe {
        let cap_ptr = ffi::PyCapsule_New(
            raw_ptr,
            name.as_ptr(),
            Some(arrow_stream_capsule_destructor),
        );
        if cap_ptr.is_null() {
            let s = raw_ptr as *mut ArrowArrayStream;
            if let Some(rel) = (*s).release {
                rel(s);
            }
            drop(Box::from_raw(s));
            return Err(PyErr::fetch(py));
        }
        Ok(Bound::from_owned_ptr(py, cap_ptr).unbind())
    }
}

/// First-class Python object implementing `__arrow_c_stream__`.
/// Directly consumable by **DuckDB (`duckdb.sql("SELECT ... FROM stream")`)**,
/// **Polars (`pl.from_arrow(stream)`)**, **PyArrow (`pa.RecordBatchReader.from_stream(stream)`)**,
/// and **`db.upsert_df("target_ns", stream)`**!
#[pyclass(name = "ArrowStream")]
pub struct PyArrowStream {
    factory: MutexStreamFactory,
}

enum MutexStreamFactory {
    Query {
        docs: Vec<ScoredDoc>,
        include_vectors: bool,
    },
    Scan {
        rt: Arc<Runtime>,
        engine: KallimaEngine,
        namespace: String,
        filter: Option<Filter>,
        batch_size: usize,
        include_text: bool,
        include_vectors: bool,
        consistency: ConsistencyLevel,
        columns: Option<Vec<String>>,
    },
    Batch {
        batch: ColumnBatch,
    },
}

impl PyArrowStream {
    pub fn from_query_results(docs: Vec<ScoredDoc>, include_vectors: bool) -> Self {
        Self {
            factory: MutexStreamFactory::Query {
                docs,
                include_vectors,
            },
        }
    }

    pub fn from_column_batch(batch: ColumnBatch) -> Self {
        Self {
            factory: MutexStreamFactory::Batch { batch },
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_namespace_scan(
        rt: Arc<Runtime>,
        engine: KallimaEngine,
        namespace: String,
        filter: Option<Filter>,
        batch_size: usize,
        include_text: bool,
        include_vectors: bool,
        consistency: ConsistencyLevel,
        columns: Option<Vec<String>>,
    ) -> Self {
        Self {
            factory: MutexStreamFactory::Scan {
                rt,
                engine,
                namespace,
                filter,
                batch_size: batch_size.max(1),
                include_text,
                include_vectors,
                consistency,
                columns,
            },
        }
    }
}

#[pymethods]
impl PyArrowStream {
    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let _ = requested_schema;
        let source = match &self.factory {
            MutexStreamFactory::Query {
                docs,
                include_vectors,
            } => {
                let mut inferred = BTreeMap::new();
                collect_attr_columns(&mut inferred, docs.iter().map(|d| &d.attributes));
                let attr_cols = inferred.into_iter().collect();
                StreamSource::QueryResults {
                    docs: docs.clone(),
                    include_vectors: *include_vectors,
                    attr_cols,
                    emitted: false,
                }
            }
            MutexStreamFactory::Batch { batch } => StreamSource::Batch {
                batch: batch.clone(),
                emitted: false,
            },
            MutexStreamFactory::Scan {
                rt,
                engine,
                namespace,
                filter,
                batch_size,
                include_text,
                include_vectors,
                consistency,
                columns,
            } => {
                let mut request = ScanRequest {
                    filter: filter.clone(),
                    limit: *batch_size,
                    include_text: *include_text,
                    include_vectors: *include_vectors,
                    attribute_projection: columns.clone(),
                    consistency: *consistency,
                    ..ScanRequest::default()
                };
                let (first, attr_cols) = py
                    .allow_threads(|| rt.block_on(scan_schema(engine, namespace, &request)))
                    .map_err(crate::to_py_err)?;
                request.snapshot = first.snapshot;
                request.after_id = first.next_cursor;
                StreamSource::NamespaceScan {
                    rt: rt.clone(),
                    engine: engine.clone(),
                    namespace: namespace.clone(),
                    request: Box::new(request),
                    attr_cols,
                    first_batch: Some(first.documents),
                    last_err: None,
                }
            }
        };
        wrap_stream_in_pycapsule(py, source)
    }

    fn to_arrow(&self, py: Python<'_>) -> PyResult<PyObject> {
        let pa = py.import("pyarrow")?;
        let self_py = self.clone_stream();
        let reader = pa
            .getattr("RecordBatchReader")?
            .call_method1("from_stream", (self_py,))?;
        Ok(reader.call_method0("read_all")?.unbind())
    }

    fn to_polars(&self, py: Python<'_>) -> PyResult<PyObject> {
        let pl = py.import("polars")?;
        let obj = pl.call_method1("from_arrow", (self.clone_stream(),))?;
        let series_cls = pl.getattr("Series")?;
        if obj.is_instance(&series_cls)? {
            Ok(obj.getattr("struct")?.call_method0("unnest")?.unbind())
        } else {
            Ok(obj.unbind())
        }
    }

    fn to_pandas(&self, py: Python<'_>) -> PyResult<PyObject> {
        let tbl = self.to_arrow(py)?;
        Ok(tbl.bind(py).call_method0("to_pandas")?.unbind())
    }

    fn __repr__(&self) -> String {
        match &self.factory {
            MutexStreamFactory::Query { docs, .. } => {
                format!("ArrowStream(source='query', rows={})", docs.len())
            }
            MutexStreamFactory::Scan { namespace, .. } => {
                format!("ArrowStream(source='scan', namespace={namespace:?})")
            }
            MutexStreamFactory::Batch { batch } => {
                format!(
                    "ArrowStream(source='batch', rows={}, cols={})",
                    batch.num_rows(),
                    batch.schema.len()
                )
            }
        }
    }
}

impl PyArrowStream {
    fn clone_stream(&self) -> Self {
        let factory = match &self.factory {
            MutexStreamFactory::Query {
                docs,
                include_vectors,
            } => MutexStreamFactory::Query {
                docs: docs.clone(),
                include_vectors: *include_vectors,
            },
            MutexStreamFactory::Batch { batch } => MutexStreamFactory::Batch {
                batch: batch.clone(),
            },
            MutexStreamFactory::Scan {
                rt,
                engine,
                namespace,
                filter,
                batch_size,
                include_text,
                include_vectors,
                consistency,
                columns,
            } => MutexStreamFactory::Scan {
                rt: rt.clone(),
                engine: engine.clone(),
                namespace: namespace.clone(),
                filter: filter.clone(),
                batch_size: *batch_size,
                include_text: *include_text,
                include_vectors: *include_vectors,
                consistency: *consistency,
                columns: columns.clone(),
            },
        };
        Self { factory }
    }
}

// ============================================================================
// Zero-Copy Buffer Protocol Matrix Reader & Arrow C Stream Importer (`upsert_df`)
// ============================================================================

/// Zero-copy extraction of a contiguous `(n_rows, dim)` matrix from a `numpy.ndarray`,
/// `memoryview`, `array.array('f')`, or `bytes` object without creating any Python `float` objects!
pub fn try_extract_buffer_vectors(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    n_rows: usize,
) -> PyResult<Option<Vec<Option<Vec<f32>>>>> {
    if n_rows == 0 {
        return Ok(Some(Vec::new()));
    }
    if let Ok(buf_f32) = PyBuffer::<f32>::get(obj) {
        if buf_f32.is_c_contiguous() {
            let total = buf_f32.item_count();
            if total == 0 || total % n_rows != 0 {
                return Err(PyValueError::new_err(format!(
                    "contiguous float32 vector buffer has {total} elements, not divisible by {n_rows} rows"
                )));
            }
            let dim = total / n_rows;
            if dim == 0 {
                return Err(PyValueError::new_err("vector dimension cannot be 0"));
            }
            if let Some(cells) = buf_f32.as_slice(py) {
                let mut out = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let row_cells = &cells[r * dim..(r + 1) * dim];
                    let v: Vec<f32> = row_cells.iter().map(|c| c.get()).collect();
                    out.push(Some(v));
                }
                return Ok(Some(out));
            }
        }
    }
    if let Ok(buf_f64) = PyBuffer::<f64>::get(obj) {
        if buf_f64.is_c_contiguous() {
            let total = buf_f64.item_count();
            if total == 0 || total % n_rows != 0 {
                return Err(PyValueError::new_err(format!(
                    "contiguous float64 vector buffer has {total} elements, not divisible by {n_rows} rows"
                )));
            }
            let dim = total / n_rows;
            if dim == 0 {
                return Err(PyValueError::new_err("vector dimension cannot be 0"));
            }
            if let Some(cells) = buf_f64.as_slice(py) {
                let mut out = Vec::with_capacity(n_rows);
                for r in 0..n_rows {
                    let row_cells = &cells[r * dim..(r + 1) * dim];
                    let v: Vec<f32> = row_cells.iter().map(|c| c.get() as f32).collect();
                    out.push(Some(v));
                }
                return Ok(Some(out));
            }
        }
    }
    Ok(None)
}

struct ScopedImportedSchema(ArrowSchema);
impl Drop for ScopedImportedSchema {
    fn drop(&mut self) {
        if let Some(rel) = self.0.release {
            unsafe { rel(&mut self.0) };
        }
    }
}

struct ScopedImportedArray(ArrowArray);
impl Drop for ScopedImportedArray {
    fn drop(&mut self) {
        if let Some(rel) = self.0.release {
            unsafe { rel(&mut self.0) };
        }
    }
}

#[inline]
unsafe fn is_valid_at(arr: &ArrowArray, logical_row: usize) -> bool {
    if arr.null_count == 0 || arr.n_buffers == 0 || arr.buffers.is_null() {
        return true;
    }
    unsafe {
        let bmp = *arr.buffers as *const u8;
        if bmp.is_null() {
            return true;
        }
        let phys = (arr.offset as usize) + logical_row;
        let byte = *bmp.add(phys / 8);
        (byte & (1u8 << (phys % 8))) != 0
    }
}

/// Upper bound for estimated decoded bytes awaiting a single WAL submission.
/// The producer still owns its current Arrow record batch.
const MAX_ARROW_BATCH_BYTES: usize = 16 * 1024 * 1024;

fn check_field_size(bytes: usize) -> Result<(), String> {
    if bytes > MAX_ARROW_BATCH_BYTES {
        return Err("Arrow field exceeds the 16 MiB import limit".into());
    }
    Ok(())
}

unsafe fn read_arrow_str(
    arr: &ArrowArray,
    fmt: &str,
    row: usize,
) -> Result<Option<String>, String> {
    unsafe {
        if !is_valid_at(arr, row) {
            return Ok(None);
        }
        let phys = (arr.offset as usize) + row;
        match fmt {
            "u" => {
                let offsets = *arr.buffers.add(1) as *const i32;
                let data = *arr.buffers.add(2) as *const u8;
                let start = (*offsets.add(phys)) as usize;
                let end = (*offsets.add(phys + 1)) as usize;
                check_field_size(end.saturating_sub(start))?;
                let bytes = if end > start {
                    std::slice::from_raw_parts(data.add(start), end - start)
                } else {
                    &[]
                };
                std::str::from_utf8(bytes)
                    .map(|s| Some(s.to_string()))
                    .map_err(|e| format!("invalid UTF-8 in Arrow 'u' column: {e}"))
            }
            "U" => {
                let offsets = *arr.buffers.add(1) as *const i64;
                let data = *arr.buffers.add(2) as *const u8;
                let start = (*offsets.add(phys)) as usize;
                let end = (*offsets.add(phys + 1)) as usize;
                check_field_size(end.saturating_sub(start))?;
                let bytes = if end > start {
                    std::slice::from_raw_parts(data.add(start), end - start)
                } else {
                    &[]
                };
                std::str::from_utf8(bytes)
                    .map(|s| Some(s.to_string()))
                    .map_err(|e| format!("invalid UTF-8 in Arrow 'U' column: {e}"))
            }
            "vu" => {
                // Arrow Utf8View (Polars 1.x / DuckDB 1.1+ default string layout: 16-byte views)
                let views = *arr.buffers.add(1) as *const u8;
                let vptr = views.add(phys * 16);
                let slen = i32::from_le_bytes([*vptr, *vptr.add(1), *vptr.add(2), *vptr.add(3)]);
                if slen <= 0 {
                    return Ok(Some(String::new()));
                }
                let len = slen as usize;
                check_field_size(len)?;
                let bytes = if len <= 12 {
                    std::slice::from_raw_parts(vptr.add(4), len)
                } else {
                    let buf_idx = i32::from_le_bytes([
                        *vptr.add(8),
                        *vptr.add(9),
                        *vptr.add(10),
                        *vptr.add(11),
                    ]) as usize;
                    let byte_off = i32::from_le_bytes([
                        *vptr.add(12),
                        *vptr.add(13),
                        *vptr.add(14),
                        *vptr.add(15),
                    ]) as usize;
                    let data_buf = *arr.buffers.add(2 + buf_idx) as *const u8;
                    std::slice::from_raw_parts(data_buf.add(byte_off), len)
                };
                std::str::from_utf8(bytes)
                    .map(|s| Some(s.to_string()))
                    .map_err(|e| format!("invalid UTF-8 in Arrow 'vu' column: {e}"))
            }
            other => Err(format!("unsupported Arrow string format '{other}'")),
        }
    }
}

unsafe fn read_arrow_i64(arr: &ArrowArray, fmt: &str, row: usize) -> Result<Option<i64>, String> {
    unsafe {
        if !is_valid_at(arr, row) {
            return Ok(None);
        }
        let phys = (arr.offset as usize) + row;
        let data = *arr.buffers.add(1);
        let val = match fmt {
            "l" | "tsn:" | "tsu:" | "tsm:" | "tsd:" => *(data as *const i64).add(phys),
            "i" => (*(data as *const i32).add(phys)) as i64,
            "s" => (*(data as *const i16).add(phys)) as i64,
            "c" => (*(data as *const i8).add(phys)) as i64,
            "L" => (*(data as *const u64).add(phys)) as i64,
            "I" => (*(data as *const u32).add(phys)) as i64,
            "S" => (*(data as *const u16).add(phys)) as i64,
            "C" => (*(data as *const u8).add(phys)) as i64,
            other => return Err(format!("unsupported Arrow integer format '{other}'")),
        };
        Ok(Some(val))
    }
}

unsafe fn read_arrow_f64(arr: &ArrowArray, fmt: &str, row: usize) -> Result<Option<f64>, String> {
    unsafe {
        if !is_valid_at(arr, row) {
            return Ok(None);
        }
        let phys = (arr.offset as usize) + row;
        let data = *arr.buffers.add(1);
        let val = match fmt {
            "g" => *(data as *const f64).add(phys),
            "f" => (*(data as *const f32).add(phys)) as f64,
            other => return Err(format!("unsupported Arrow float format '{other}'")),
        };
        Ok(Some(val))
    }
}

unsafe fn read_arrow_bool(arr: &ArrowArray, row: usize) -> Option<bool> {
    unsafe {
        if !is_valid_at(arr, row) {
            return None;
        }
        let phys = (arr.offset as usize) + row;
        let bits = *arr.buffers.add(1) as *const u8;
        let byte = *bits.add(phys / 8);
        Some((byte & (1u8 << (phys % 8))) != 0)
    }
}

unsafe fn read_arrow_vector(
    arr: &ArrowArray,
    sch: &ArrowSchema,
    fmt: &str,
    row: usize,
) -> Result<Option<Vec<f32>>, String> {
    unsafe {
        if !is_valid_at(arr, row) {
            return Ok(None);
        }
        if arr.n_children < 1 || sch.n_children < 1 {
            return Err("Arrow list vector column missing child array".into());
        }
        let child_arr = &*(*arr.children);
        let child_sch = &*(*sch.children);
        let child_fmt = CStr::from_ptr(child_sch.format).to_string_lossy();

        let phys = (arr.offset as usize) + row;
        let (start, end) = if let Some(dim_str) = fmt.strip_prefix("+w:") {
            let dim: usize = dim_str
                .parse()
                .map_err(|_| format!("invalid FixedSizeList format '{fmt}'"))?;
            (phys * dim, (phys + 1) * dim)
        } else if fmt == "+l" {
            let offsets = *arr.buffers.add(1) as *const i32;
            (
                (*offsets.add(phys)) as usize,
                (*offsets.add(phys + 1)) as usize,
            )
        } else if fmt == "+L" {
            let offsets = *arr.buffers.add(1) as *const i64;
            (
                (*offsets.add(phys)) as usize,
                (*offsets.add(phys + 1)) as usize,
            )
        } else {
            return Err(format!("unsupported vector column Arrow format '{fmt}'"));
        };

        let len = end.saturating_sub(start);
        check_field_size(len.saturating_mul(std::mem::size_of::<f32>()))?;
        let mut out = Vec::with_capacity(len);
        let child_base = (child_arr.offset as usize) + start;
        let data_ptr = *child_arr.buffers.add(1);
        match child_fmt.as_ref() {
            "f" => {
                let slice =
                    std::slice::from_raw_parts((data_ptr as *const f32).add(child_base), len);
                out.extend_from_slice(slice);
            }
            "g" => {
                let slice =
                    std::slice::from_raw_parts((data_ptr as *const f64).add(child_base), len);
                out.extend(slice.iter().map(|&x| x as f32));
            }
            other => {
                return Err(format!(
                "vector list child element must be float32 ('f') or float64 ('g'), got '{other}'"
            ))
            }
        }
        Ok(Some(out))
    }
}

unsafe fn read_arrow_attr(
    arr: &ArrowArray,
    sch: &ArrowSchema,
    fmt: &str,
    row: usize,
) -> Result<Option<AttrValue>, String> {
    unsafe {
        if !is_valid_at(arr, row) {
            return Ok(None);
        }
        match fmt {
            "b" => Ok(read_arrow_bool(arr, row).map(AttrValue::Bool)),
            "c" | "s" | "i" | "l" | "C" | "S" | "I" | "L" => {
                Ok(read_arrow_i64(arr, fmt, row)?.map(AttrValue::I64))
            }
            "f" | "g" => Ok(read_arrow_f64(arr, fmt, row)?.map(AttrValue::F64)),
            "u" | "U" | "vu" => Ok(read_arrow_str(arr, fmt, row)?.map(AttrValue::String)),
            "+l" | "+L" => {
                if arr.n_children < 1 || sch.n_children < 1 {
                    return Ok(None);
                }
                let child_arr = &*(*arr.children);
                let child_sch = &*(*sch.children);
                let child_fmt = CStr::from_ptr(child_sch.format).to_string_lossy();
                let phys = (arr.offset as usize) + row;
                let (start, end) = if fmt == "+l" {
                    let offsets = *arr.buffers.add(1) as *const i32;
                    (
                        (*offsets.add(phys)) as usize,
                        (*offsets.add(phys + 1)) as usize,
                    )
                } else {
                    let offsets = *arr.buffers.add(1) as *const i64;
                    (
                        (*offsets.add(phys)) as usize,
                        (*offsets.add(phys + 1)) as usize,
                    )
                };
                let item_count = end.saturating_sub(start);
                let mut bytes = item_count.saturating_mul(std::mem::size_of::<String>());
                check_field_size(bytes)?;
                let mut items = Vec::with_capacity(item_count);
                for idx in start..end {
                    if let Some(s) = read_arrow_str(child_arr, child_fmt.as_ref(), idx)? {
                        bytes = bytes.saturating_add(s.len());
                        check_field_size(bytes)?;
                        items.push(s);
                    }
                }
                Ok(Some(AttrValue::StringList(items)))
            }
            _ => Ok(None),
        }
    }
}

/// Consumes any Python object implementing `__arrow_c_stream__` (`pyarrow.Table`, `polars.DataFrame`,
/// `pandas.DataFrame`, `duckdb.DuckDBPyRelation`, or `kallima.ArrowStream`) directly in C-ABI memory!
#[allow(clippy::too_many_arguments)]
pub fn import_arrow_c_stream(
    obj: &Bound<'_, PyAny>,
    id_col: &str,
    text_col: Option<&str>,
    vector_col: Option<&str>,
    ttl_col: Option<&str>,
    created_at_col: Option<&str>,
    chunk_size: Option<usize>,
    mut commit: impl FnMut(Vec<UpsertDoc>, Vec<Option<i64>>) -> PyResult<()>,
) -> PyResult<()> {
    if chunk_size == Some(0) {
        return Err(PyValueError::new_err("chunk_size must be positive"));
    }
    if !obj.hasattr("__arrow_c_stream__")? {
        return Err(PyTypeError::new_err(
            "object does not implement '__arrow_c_stream__'",
        ));
    }
    let capsule = match obj.call_method1("__arrow_c_stream__", (obj.py().None(),)) {
        Ok(c) => c,
        Err(_) => obj.call_method0("__arrow_c_stream__")?,
    };

    let name = c"arrow_array_stream";
    // SAFETY: Standard Arrow PyCapsule protocol (`arrow_array_stream`).
    unsafe {
        let stream_ptr =
            ffi::PyCapsule_GetPointer(capsule.as_ptr(), name.as_ptr()) as *mut ArrowArrayStream;
        if stream_ptr.is_null() {
            return Err(PyValueError::new_err(
                "invalid 'arrow_array_stream' PyCapsule pointer",
            ));
        }
        let get_schema = (*stream_ptr)
            .get_schema
            .ok_or_else(|| PyValueError::new_err("ArrowArrayStream missing get_schema"))?;
        let get_next = (*stream_ptr)
            .get_next
            .ok_or_else(|| PyValueError::new_err("ArrowArrayStream missing get_next"))?;

        let mut raw_schema: ArrowSchema = std::mem::zeroed();
        let rc = get_schema(stream_ptr, &mut raw_schema);
        if rc != 0 {
            return Err(PyRuntimeError::new_err(format!(
                "ArrowArrayStream.get_schema failed with code {rc}"
            )));
        }
        let schema_guard = ScopedImportedSchema(raw_schema);
        let root_fmt = CStr::from_ptr(schema_guard.0.format).to_string_lossy();
        if root_fmt != "+s" {
            return Err(PyValueError::new_err(format!(
                "expected Struct ('+s') root Arrow schema, got '{root_fmt}'"
            )));
        }

        let n_cols = schema_guard.0.n_children as usize;
        let mut col_specs: Vec<(String, String, *const ArrowSchema)> = Vec::with_capacity(n_cols);
        for c in 0..n_cols {
            let ch_ptr = *schema_guard.0.children.add(c);
            let cname = if (*ch_ptr).name.is_null() {
                String::new()
            } else {
                CStr::from_ptr((*ch_ptr).name)
                    .to_string_lossy()
                    .into_owned()
            };
            let cfmt = CStr::from_ptr((*ch_ptr).format)
                .to_string_lossy()
                .into_owned();
            col_specs.push((cname, cfmt, ch_ptr));
        }

        let id_idx = col_specs
            .iter()
            .position(|(n, _, _)| n == id_col)
            .ok_or_else(|| {
                PyValueError::new_err(format!(
                    "Arrow stream missing required id column '{id_col}'"
                ))
            })?;
        let text_idx = text_col.and_then(|tc| col_specs.iter().position(|(n, _, _)| n == tc));
        let vec_idx = vector_col.and_then(|vc| col_specs.iter().position(|(n, _, _)| n == vc));
        let ttl_idx = ttl_col.and_then(|tc| col_specs.iter().position(|(n, _, _)| n == tc));
        let created_idx =
            created_at_col.and_then(|cc| col_specs.iter().position(|(n, _, _)| n == cc));

        let expires_idx = col_specs.iter().position(|(n, _, _)| n == "expires_at_ms");
        let skip_attr_names = [
            "score",
            "bm25_score",
            "vector_score",
            "updated_at_ms",
            "expires_at_ms",
        ];

        let mut docs_out = Vec::new();
        let mut expirations = Vec::new();
        let mut pending_bytes = 0usize;
        loop {
            let mut raw_arr: ArrowArray = std::mem::zeroed();
            let rc = get_next(stream_ptr, &mut raw_arr);
            if rc != 0 {
                return Err(PyRuntimeError::new_err(format!(
                    "ArrowArrayStream.get_next failed with code {rc}"
                )));
            }
            if raw_arr.release.is_none() {
                break;
            }
            let arr_guard = ScopedImportedArray(raw_arr);
            let n_rows = arr_guard.0.length as usize;
            if n_rows == 0 {
                continue;
            }

            for r in 0..n_rows {
                let id_arr = &*(*arr_guard.0.children.add(id_idx));
                let id = match col_specs[id_idx].1.as_str() {
                    "u" | "U" | "vu" => read_arrow_str(id_arr, &col_specs[id_idx].1, r)
                        .map_err(PyValueError::new_err)?
                        .ok_or_else(|| PyValueError::new_err("null document 'id' in DataFrame"))?,
                    int_fmt => read_arrow_i64(id_arr, int_fmt, r)
                        .map_err(PyValueError::new_err)?
                        .map(|v| v.to_string())
                        .ok_or_else(|| PyValueError::new_err("null document 'id' in DataFrame"))?,
                };

                let text = match text_idx {
                    Some(ti) => {
                        let t_arr = &*(*arr_guard.0.children.add(ti));
                        read_arrow_str(t_arr, &col_specs[ti].1, r).map_err(PyValueError::new_err)?
                    }
                    None => None,
                };

                let vector = match vec_idx {
                    Some(vi) => {
                        let v_arr = &*(*arr_guard.0.children.add(vi));
                        read_arrow_vector(v_arr, &*col_specs[vi].2, &col_specs[vi].1, r)
                            .map_err(PyValueError::new_err)?
                    }
                    None => None,
                };

                let ttl_secs = match ttl_idx {
                    Some(ti) => {
                        let ttl_arr = &*(*arr_guard.0.children.add(ti));
                        read_arrow_i64(ttl_arr, &col_specs[ti].1, r)
                            .map_err(PyValueError::new_err)?
                            .and_then(|v| if v > 0 { Some(v as u64) } else { None })
                    }
                    None => None,
                };

                let created_at_ms = match created_idx {
                    Some(ci) => {
                        let c_arr = &*(*arr_guard.0.children.add(ci));
                        read_arrow_i64(c_arr, &col_specs[ci].1, r).map_err(PyValueError::new_err)?
                    }
                    None => None,
                };

                // Preserve absolute deadlines even if this row is already
                // expired. Recomputing seconds from now could resurrect it.
                let expires_at_ms = match expires_idx {
                    Some(i) => {
                        let arr = &*(*arr_guard.0.children.add(i));
                        read_arrow_i64(arr, &col_specs[i].1, r).map_err(PyValueError::new_err)?
                    }
                    None => None,
                };

                let mut row_bytes = std::mem::size_of::<UpsertDoc>()
                    + 128
                    + id.len()
                    + text.as_ref().map_or(0, String::len)
                    + vector
                        .as_ref()
                        .map_or(0, |v| v.len() * std::mem::size_of::<f32>());
                let mut attributes = BTreeMap::new();
                for (c_idx, (cname, cfmt, csch)) in col_specs.iter().enumerate() {
                    if c_idx == id_idx
                        || Some(c_idx) == text_idx
                        || Some(c_idx) == vec_idx
                        || Some(c_idx) == ttl_idx
                        || Some(c_idx) == created_idx
                        || skip_attr_names.contains(&cname.as_str())
                    {
                        continue;
                    }
                    let c_arr = &*(*arr_guard.0.children.add(c_idx));
                    if let Some(av) =
                        read_arrow_attr(c_arr, &**csch, cfmt, r).map_err(PyValueError::new_err)?
                    {
                        row_bytes += 96
                            + cname.len()
                            + kallima_core::cache::delta::estimate_attr_heap_bytes(&av);
                        check_field_size(row_bytes).map_err(PyValueError::new_err)?;
                        attributes.insert(cname.clone(), av);
                    }
                }

                check_field_size(row_bytes).map_err(PyValueError::new_err)?;
                if pending_bytes + row_bytes > MAX_ARROW_BATCH_BYTES {
                    if chunk_size.is_none() {
                        return Err(PyValueError::new_err(
                            "Atomic Arrow import exceeds 16 MiB. Set chunk_size to opt in to separate commits."
                        ));
                    }
                    commit(
                        std::mem::take(&mut docs_out),
                        std::mem::take(&mut expirations),
                    )?;
                    pending_bytes = 0;
                }
                pending_bytes += row_bytes;
                expirations.push(expires_at_ms);
                docs_out.push(UpsertDoc {
                    id,
                    text,
                    vector,
                    attributes,
                    ttl_secs,
                    created_at_ms,
                    ..Default::default()
                });
                if chunk_size == Some(docs_out.len()) {
                    commit(
                        std::mem::take(&mut docs_out),
                        std::mem::take(&mut expirations),
                    )?;
                    pending_bytes = 0;
                }
            }
        }
        if !docs_out.is_empty() {
            commit(docs_out, expirations)?;
        }
        Ok(())
    }
}
