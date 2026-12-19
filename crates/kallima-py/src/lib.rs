use std::collections::BTreeMap;
use std::sync::Arc;

use kallima_core::cache::CacheStatus;
use kallima_core::compact::CompactionReport;
use kallima_core::query::{RrfConfig, TimeDecayConfig};
use kallima_core::{
    AttrValue, ConsistencyLevel, EngineConfig, Filter, KallimaEngine, KallimaError, QueryRequest,
    QueryResponse, ScoredDoc, UpsertDoc, WriteResult,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use tokio::runtime::{Builder as RuntimeBuilder, Runtime};

fn to_py_err(err: KallimaError) -> PyErr {
    match err {
        KallimaError::InvalidArgument(msg) => PyValueError::new_err(msg),
        KallimaError::DimensionMismatch { expected, actual } => PyValueError::new_err(format!(
            "vector dimension mismatch: expected {expected}, got {actual}"
        )),
        other => PyRuntimeError::new_err(other.to_string()),
    }
}

fn cache_status_str(st: CacheStatus) -> &'static str {
    match st {
        CacheStatus::Hot => "hot",
        CacheStatus::Warm => "warm",
        CacheStatus::Cold => "cold",
    }
}

fn attrs_to_py_dict<'py>(
    py: Python<'py>,
    attrs: &BTreeMap<String, AttrValue>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in attrs {
        match v {
            AttrValue::Bool(b) => d.set_item(k, *b)?,
            AttrValue::I64(i) => d.set_item(k, *i)?,
            AttrValue::F64(f) => d.set_item(k, *f)?,
            AttrValue::String(s) => d.set_item(k, s.as_str())?,
        }
    }
    Ok(d)
}

fn extract_attr_value(val: &Bound<'_, PyAny>) -> PyResult<AttrValue> {
    if val.is_instance_of::<PyBool>() {
        Ok(AttrValue::Bool(val.extract::<bool>()?))
    } else if let Ok(i) = val.extract::<i64>() {
        Ok(AttrValue::I64(i))
    } else if let Ok(f) = val.extract::<f64>() {
        Ok(AttrValue::F64(f))
    } else if let Ok(s) = val.extract::<String>() {
        Ok(AttrValue::String(s))
    } else {
        Err(PyTypeError::new_err(
            "attribute value must be bool, int, float, or str",
        ))
    }
}

fn extract_upsert_doc(item: &Bound<'_, PyAny>) -> PyResult<UpsertDoc> {
    let d = item
        .downcast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("each document in upsert() must be a dict"))?;

    let id_any = d
        .get_item("id")?
        .ok_or_else(|| PyValueError::new_err("document dict missing required key 'id'"))?;
    let id: String = id_any.extract()?;

    let text: Option<String> = match d.get_item("text")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    let vector: Option<Vec<f32>> = match d.get_item("vector")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    let mut attributes = BTreeMap::new();
    if let Some(attrs_any) = d.get_item("attributes")? {
        if !attrs_any.is_none() {
            let ad = attrs_any.downcast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("document 'attributes' must be a dict[str, bool|int|float|str]")
            })?;
            for (k_any, v_any) in ad.iter() {
                if v_any.is_none() {
                    continue;
                }
                let k: String = k_any.extract()?;
                attributes.insert(k, extract_attr_value(&v_any)?);
            }
        }
    }

    let ttl_secs: Option<u64> = match d.get_item("ttl_secs")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    let created_at_ms: Option<i64> = match d.get_item("created_at_ms")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    Ok(UpsertDoc {
        id,
        text,
        vector,
        attributes,
        ttl_secs,
        created_at_ms,
    })
}

#[pyclass(name = "ScoredDoc")]
#[derive(Clone)]
pub struct PyScoredDoc {
    inner: ScoredDoc,
}

#[pymethods]
impl PyScoredDoc {
    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
    }

    #[getter]
    fn score(&self) -> f32 {
        self.inner.score
    }

    #[getter]
    fn bm25_score(&self) -> Option<f32> {
        self.inner.bm25_score
    }

    #[getter]
    fn vector_score(&self) -> Option<f32> {
        self.inner.vector_score
    }

    #[getter]
    fn text(&self) -> Option<&str> {
        self.inner.text.as_deref()
    }

    #[getter]
    fn vector(&self) -> Option<Vec<f32>> {
        self.inner.vector.clone()
    }

    #[getter]
    fn attributes<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        attrs_to_py_dict(py, &self.inner.attributes)
    }

    #[getter]
    fn created_at_ms(&self) -> i64 {
        self.inner.created_at_ms
    }

    #[getter]
    fn updated_at_ms(&self) -> i64 {
        self.inner.updated_at_ms
    }

    #[getter]
    fn expires_at_ms(&self) -> Option<i64> {
        self.inner.expires_at_ms
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("id", &self.inner.id)?;
        d.set_item("score", self.inner.score)?;
        d.set_item("bm25_score", self.inner.bm25_score)?;
        d.set_item("vector_score", self.inner.vector_score)?;
        d.set_item("text", &self.inner.text)?;
        if let Some(ref v) = self.inner.vector {
            d.set_item("vector", v.clone())?;
        } else {
            d.set_item("vector", py.None())?;
        }
        d.set_item("attributes", attrs_to_py_dict(py, &self.inner.attributes)?)?;
        d.set_item("created_at_ms", self.inner.created_at_ms)?;
        d.set_item("updated_at_ms", self.inner.updated_at_ms)?;
        d.set_item("expires_at_ms", self.inner.expires_at_ms)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "ScoredDoc(id={:?}, score={:.4}, text={:?})",
            self.inner.id, self.inner.score, self.inner.text
        )
    }
}

#[pyclass(name = "QueryResponse")]
#[derive(Clone)]
pub struct PyQueryResponse {
    inner: QueryResponse,
}

#[pymethods]
impl PyQueryResponse {
    #[getter]
    fn namespace(&self) -> &str {
        &self.inner.namespace
    }

    #[getter]
    fn took_ms(&self) -> f64 {
        self.inner.took_ms
    }

    #[getter]
    fn cache_status(&self) -> &'static str {
        cache_status_str(self.inner.cache_status)
    }

    #[getter]
    fn results(&self) -> Vec<PyScoredDoc> {
        self.inner
            .results
            .iter()
            .cloned()
            .map(|inner| PyScoredDoc { inner })
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.results.len()
    }

    fn __getitem__(&self, idx: isize) -> PyResult<PyScoredDoc> {
        let len = self.inner.results.len() as isize;
        let norm = if idx < 0 { len + idx } else { idx };
        if norm < 0 || norm >= len {
            return Err(PyIndexError::new_err("QueryResponse index out of range"));
        }
        Ok(PyScoredDoc {
            inner: self.inner.results[norm as usize].clone(),
        })
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("namespace", &self.inner.namespace)?;
        d.set_item("took_ms", self.inner.took_ms)?;
        d.set_item("cache_status", self.cache_status())?;
        let items = PyList::empty(py);
        for r in &self.inner.results {
            let sd = PyScoredDoc { inner: r.clone() };
            items.append(sd.to_dict(py)?)?;
        }
        d.set_item("results", items)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "QueryResponse(namespace={:?}, hits={}, cache_status={:?}, took_ms={:.2})",
            self.inner.namespace,
            self.inner.results.len(),
            self.cache_status(),
            self.inner.took_ms
        )
    }
}

#[pyclass(name = "WriteResult")]
#[derive(Clone)]
pub struct PyWriteResult {
    inner: WriteResult,
}

#[pymethods]
impl PyWriteResult {
    #[getter]
    fn namespace(&self) -> &str {
        &self.inner.namespace
    }

    #[getter]
    fn wal_seq(&self) -> u64 {
        self.inner.wal_seq
    }

    #[getter]
    fn affected_count(&self) -> usize {
        self.inner.affected_count
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("namespace", &self.inner.namespace)?;
        d.set_item("wal_seq", self.inner.wal_seq)?;
        d.set_item("affected_count", self.inner.affected_count)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "WriteResult(namespace={:?}, wal_seq={}, affected_count={})",
            self.inner.namespace, self.inner.wal_seq, self.inner.affected_count
        )
    }
}

#[pyclass(name = "CompactionReport")]
#[derive(Clone)]
pub struct PyCompactionReport {
    inner: CompactionReport,
}

#[pymethods]
impl PyCompactionReport {
    #[getter]
    fn performed(&self) -> bool {
        self.inner.performed
    }

    #[getter]
    fn new_epoch(&self) -> u64 {
        self.inner.new_epoch
    }

    #[getter]
    fn compacted_wal_seq(&self) -> u64 {
        self.inner.compacted_wal_seq
    }

    #[getter]
    fn live_docs(&self) -> usize {
        self.inner.live_docs
    }

    #[getter]
    fn ttl_purged_docs(&self) -> usize {
        self.inner.ttl_purged_docs
    }

    #[getter]
    fn gc_deleted_objects(&self) -> usize {
        self.inner.gc_deleted_objects
    }

    #[getter]
    fn segment_size_bytes(&self) -> u64 {
        self.inner.segment_size_bytes
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("performed", self.inner.performed)?;
        d.set_item("new_epoch", self.inner.new_epoch)?;
        d.set_item("compacted_wal_seq", self.inner.compacted_wal_seq)?;
        d.set_item("live_docs", self.inner.live_docs)?;
        d.set_item("ttl_purged_docs", self.inner.ttl_purged_docs)?;
        d.set_item("gc_deleted_objects", self.inner.gc_deleted_objects)?;
        d.set_item("segment_size_bytes", self.inner.segment_size_bytes)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "CompactionReport(performed={}, epoch={}, live_docs={}, size_bytes={})",
            self.inner.performed,
            self.inner.new_epoch,
            self.inner.live_docs,
            self.inner.segment_size_bytes
        )
    }
}

#[pyclass(name = "_NativeEngine")]
pub struct NativeEngine {
    rt: Arc<Runtime>,
    engine: KallimaEngine,
}

impl NativeEngine {
    fn from_engine_config(cfg: EngineConfig, worker_threads: usize) -> PyResult<Self> {
        let threads = worker_threads.clamp(1, 32);
        let rt = RuntimeBuilder::new_multi_thread()
            .worker_threads(threads)
            .enable_all()
            .build()
            .map_err(|e| PyRuntimeError::new_err(format!("failed to start tokio runtime: {e}")))?;
        // Enter runtime so `KallimaEngine::open` activates background idle-unload reaper cleanly.
        let engine = rt
            .block_on(async { KallimaEngine::open(cfg) })
            .map_err(to_py_err)?;
        Ok(Self {
            rt: Arc::new(rt),
            engine,
        })
    }
}

#[pymethods]
impl NativeEngine {
    #[staticmethod]
    #[pyo3(signature = (config_json, worker_threads = 2))]
    fn open_from_json(config_json: &str, worker_threads: usize) -> PyResult<Self> {
        let cfg: EngineConfig = serde_json::from_str(config_json)
            .map_err(|e| PyValueError::new_err(format!("invalid EngineConfig JSON: {e}")))?;
        Self::from_engine_config(cfg, worker_threads)
    }

    #[staticmethod]
    #[pyo3(signature = (toml_path, worker_threads = 2))]
    fn open_from_toml(toml_path: &str, worker_threads: usize) -> PyResult<Self> {
        let cfg = EngineConfig::from_toml_file(toml_path).map_err(to_py_err)?;
        Self::from_engine_config(cfg, worker_threads)
    }

    fn upsert(&self, py: Python<'_>, namespace: &str, docs: &Bound<'_, PyAny>) -> PyResult<PyWriteResult> {
        let seq = docs
            .try_iter()
            .map_err(|_| PyTypeError::new_err("docs must be an iterable of dicts"))?;
        let mut parsed_docs = Vec::new();
        for item_res in seq {
            let item = item_res?;
            parsed_docs.push(extract_upsert_doc(&item)?);
        }

        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let res = py
            .allow_threads(move || rt.block_on(eng.upsert(&ns, parsed_docs)))
            .map_err(to_py_err)?;
        Ok(PyWriteResult { inner: res })
    }

    fn delete(&self, py: Python<'_>, namespace: &str, ids: Vec<String>) -> PyResult<PyWriteResult> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let res = py
            .allow_threads(move || rt.block_on(eng.delete(&ns, ids)))
            .map_err(to_py_err)?;
        Ok(PyWriteResult { inner: res })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        text = None,
        vector = None,
        top_k = 10,
        filter_json = None,
        rrf_k = 60.0,
        bm25_weight = 1.0,
        vector_weight = 1.0,
        time_decay_half_life_secs = None,
        time_decay_weight = 0.35,
        consistency = "strong",
        include_attributes = true,
        include_vectors = false,
    ))]
    fn query(
        &self,
        py: Python<'_>,
        namespace: &str,
        text: Option<String>,
        vector: Option<Vec<f32>>,
        top_k: usize,
        filter_json: Option<&str>,
        rrf_k: f32,
        bm25_weight: f32,
        vector_weight: f32,
        time_decay_half_life_secs: Option<f64>,
        time_decay_weight: f64,
        consistency: &str,
        include_attributes: bool,
        include_vectors: bool,
    ) -> PyResult<PyQueryResponse> {
        let filter: Option<Filter> = match filter_json {
            Some(s) if !s.trim().is_empty() => Some(
                serde_json::from_str(s)
                    .map_err(|e| PyValueError::new_err(format!("invalid filter JSON: {e}")))?,
            ),
            _ => None,
        };

        let consistency_level = match consistency.to_ascii_lowercase().as_str() {
            "strong" => ConsistencyLevel::Strong,
            "eventual" => ConsistencyLevel::Eventual,
            other => {
                return Err(PyValueError::new_err(format!(
                    "consistency must be 'strong' or 'eventual', got '{other}'"
                )))
            }
        };

        let time_decay = time_decay_half_life_secs.map(|hl| TimeDecayConfig {
            half_life_secs: hl,
            weight: time_decay_weight,
        });

        let req = QueryRequest {
            text,
            vector,
            top_k,
            filter,
            rrf: RrfConfig {
                k: rrf_k,
                bm25_weight,
                vector_weight,
            },
            time_decay,
            consistency: consistency_level,
            include_attributes,
            include_vectors,
        };

        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let resp = py
            .allow_threads(move || rt.block_on(eng.query(&ns, req)))
            .map_err(to_py_err)?;
        Ok(PyQueryResponse { inner: resp })
    }

    fn compact(&self, py: Python<'_>, namespace: &str) -> PyResult<PyCompactionReport> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let rep = py
            .allow_threads(move || rt.block_on(eng.compact(&ns)))
            .map_err(to_py_err)?;
        Ok(PyCompactionReport { inner: rep })
    }

    #[pyo3(signature = (prefix = None))]
    fn list_namespaces(&self, py: Python<'_>, prefix: Option<String>) -> PyResult<Vec<String>> {
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.list_namespaces(prefix.as_deref())))
            .map_err(to_py_err)
    }

    fn delete_namespace(&self, py: Python<'_>, namespace: &str) -> PyResult<usize> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.delete_namespace(&ns)))
            .map_err(to_py_err)
    }

    fn evict_idle_hot_namespaces(&self) -> usize {
        self.engine.evict_idle_hot_namespaces()
    }

    fn unload_all_hot_namespaces(&self) -> usize {
        self.engine.unload_all_hot_namespaces()
    }

    fn metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = self.engine.metrics();
        let root = PyDict::new(py);

        let cache = PyDict::new(py);
        cache.set_item("hot_namespaces", m.cache.hot_namespaces)?;
        cache.set_item("warm_namespaces", m.cache.warm_namespaces)?;
        cache.set_item("disk_cache_bytes", m.cache.disk_cache_bytes)?;
        cache.set_item("hits_hot", m.cache.hits_hot)?;
        cache.set_item("hits_warm", m.cache.hits_warm)?;
        cache.set_item("hits_cold", m.cache.hits_cold)?;
        cache.set_item("hot_evictions", m.cache.hot_evictions)?;
        cache.set_item("disk_evictions", m.cache.disk_evictions)?;

        let storage = PyDict::new(py);
        storage.set_item("gets", m.storage.gets)?;
        storage.set_item("puts", m.storage.puts)?;
        storage.set_item("lists", m.storage.lists)?;
        storage.set_item("deletes", m.storage.deletes)?;
        storage.set_item("conditional_conflicts", m.storage.conditional_conflicts)?;

        root.set_item("cache", cache)?;
        root.set_item("storage", storage)?;
        root.set_item("compactions_completed", m.compactions_completed)?;
        root.set_item("compaction_conflicts", m.compaction_conflicts)?;
        root.set_item("ttl_purged_docs", m.ttl_purged_docs)?;
        Ok(root)
    }
}

#[pymodule]
fn _kallima(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeEngine>()?;
    m.add_class::<PyScoredDoc>()?;
    m.add_class::<PyQueryResponse>()?;
    m.add_class::<PyWriteResult>()?;
    m.add_class::<PyCompactionReport>()?;
    Ok(())
}
