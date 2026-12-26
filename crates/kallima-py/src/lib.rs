pub mod arrow_c;

use std::collections::BTreeMap;
use std::sync::Arc;

use arrow_c::{import_arrow_c_stream, try_extract_buffer_vectors, PyArrowStream};
use kallima_core::cache::CacheStatus;
use kallima_core::compact::{CompactionReport, OrphanSweepReport};
use kallima_core::query::{RrfConfig, TimeDecayConfig};
use kallima_core::{
    AggMetric, AggOp, AggregateRequest, AggregateResponse, AttrValue, BranchReport, ColumnBatch,
    ConsistencyLevel, DeleteWhereRequest, Document, EngineConfig, Expr, FieldSpec, FieldType,
    Filter, FullTextOptions, GraphExpandRequest, GraphQueryOptions, KallimaEngine, KallimaError,
    MultiQueryRequest, MultiQueryTarget, NamedVectorQuery, NamespaceQuota, NamespaceSchema,
    NamespaceUsageSnapshot, PatchDoc, PatchTtl, PatchWhereRequest, QueryGuardrailsOverride,
    QueryRequest, QueryResponse, ReadSnapshot, ScalarValue, ScanRequest, ScanResponse, SchemaMode,
    ScoredDoc, SnapshotRef, SortKey, SupersedeRequest, TextMatchMode, UpsertDoc, UpsertEdge,
    ValidityScope, VerifyOptions, WarmMode, WriteCondition, WriteResult,
};
use pyo3::create_exception;
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};
use tokio::runtime::{Builder as RuntimeBuilder, Runtime};

create_exception!(
    _kallima,
    QuotaExceededError,
    PyRuntimeError,
    "Raised when a namespace exceeds a configured multi-tenant quota."
);

create_exception!(
    _kallima,
    PreconditionFailedError,
    PyRuntimeError,
    "Raised when a conditional write OCC precondition (IfDocUpdatedAtEq / IfManifestEpochEq) fails."
);

create_exception!(
    _kallima,
    SnapshotExpiredError,
    PyRuntimeError,
    "Raised when the data for a read snapshot is no longer available. Start a fresh scan."
);

create_exception!(
    _kallima,
    ResourceExhaustedError,
    PyRuntimeError,
    "Raised when a unified MemoryManager pool or bounded CPU queue budget is exhausted."
);

create_exception!(
    _kallima,
    DeadlineExceededError,
    PyRuntimeError,
    "Raised when an operation exceeds its cooperative execution deadline (`timeout_ms`)."
);

create_exception!(
    _kallima,
    CircuitBreakerTrippedError,
    PyRuntimeError,
    "Raised when an ES-style pre-allocation circuit breaker or per-query guardrail trips (KLM-3010)."
);

fn to_py_err(err: KallimaError) -> PyErr {
    match &err {
        KallimaError::InvalidArgument(_) | KallimaError::DimensionMismatch { .. } => {
            PyValueError::new_err(err.to_string())
        }
        KallimaError::SnapshotExpired(_) => SnapshotExpiredError::new_err(err.to_string()),
        KallimaError::QuotaExceeded { .. } => QuotaExceededError::new_err(err.to_string()),
        KallimaError::PreconditionFailed(_) => PreconditionFailedError::new_err(err.to_string()),
        KallimaError::ResourceExhausted { .. } => ResourceExhaustedError::new_err(err.to_string()),
        KallimaError::DeadlineExceeded { .. } => DeadlineExceededError::new_err(err.to_string()),
        KallimaError::CircuitBreakerTripped { .. } => {
            CircuitBreakerTrippedError::new_err(err.to_string())
        }
        _ => PyRuntimeError::new_err(err.to_string()),
    }
}

fn parse_guardrails_override(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<QueryGuardrailsOverride>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let json_str: String = if let Ok(s) = val.extract::<String>() {
        s
    } else {
        let json_mod = py.import("json")?;
        json_mod.call_method1("dumps", (val,))?.extract()?
    };
    let ov: QueryGuardrailsOverride = serde_json::from_str(&json_str)
        .map_err(|e| PyValueError::new_err(format!("invalid guardrails override: {e}")))?;
    Ok(Some(ov))
}

fn parse_multi_vectors(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<NamedVectorQuery>> {
    let Some(val) = obj else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    if let Ok(d) = val.downcast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k_any, v_any) in d.iter() {
            let name: String = k_any.extract()?;
            if let Ok(sub) = v_any.downcast::<PyDict>() {
                let vec_any = sub.get_item("vector")?.ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "multi_vectors['{name}'] dict missing required key 'vector'"
                    ))
                })?;
                let vector: Vec<f32> = vec_any.extract()?;
                let weight: f32 = match sub.get_item("weight")? {
                    Some(w) if !w.is_none() => w.extract()?,
                    _ => 1.0,
                };
                out.push(NamedVectorQuery {
                    name,
                    vector,
                    weight,
                });
            } else {
                let vector: Vec<f32> = v_any.extract()?;
                out.push(NamedVectorQuery::new(name, vector));
            }
        }
        return Ok(out);
    }
    let list = val.downcast::<PyList>().map_err(|_| {
        PyTypeError::new_err(
            "multi_vectors must be a list of {'name', 'vector', 'weight'?} dicts or a dict[str, list[float]]",
        )
    })?;
    let mut out = Vec::with_capacity(list.len());
    for item in list.iter() {
        let d = item
            .downcast::<PyDict>()
            .map_err(|_| PyTypeError::new_err("each entry in multi_vectors list must be a dict"))?;
        let name: String = d
            .get_item("name")?
            .ok_or_else(|| {
                PyValueError::new_err("multi_vectors entry missing required key 'name'")
            })?
            .extract()?;
        let vector: Vec<f32> = d
            .get_item("vector")?
            .ok_or_else(|| {
                PyValueError::new_err("multi_vectors entry missing required key 'vector'")
            })?
            .extract()?;
        let weight: f32 = match d.get_item("weight")? {
            Some(w) if !w.is_none() => w.extract()?,
            _ => 1.0,
        };
        out.push(NamedVectorQuery {
            name,
            vector,
            weight,
        });
    }
    Ok(out)
}

fn parse_graph_options(
    py: Python<'_>,
    obj: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<GraphQueryOptions>> {
    let Some(val) = obj else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let json_str: String = if let Ok(s) = val.extract::<String>() {
        s
    } else {
        let json_mod = py.import("json")?;
        json_mod.call_method1("dumps", (val,))?.extract()?
    };
    let opts: GraphQueryOptions = serde_json::from_str(&json_str)
        .map_err(|e| PyValueError::new_err(format!("invalid graph query options: {e}")))?;
    Ok(Some(opts))
}

fn extract_upsert_edge(item: &Bound<'_, PyAny>) -> PyResult<UpsertEdge> {
    let d = item
        .downcast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("each edge in upsert_edges() must be a dict"))?;
    let id: String = d
        .get_item("id")?
        .ok_or_else(|| PyValueError::new_err("edge dict missing required key 'id'"))?
        .extract()?;
    let src: String = d
        .get_item("src")?
        .ok_or_else(|| PyValueError::new_err("edge dict missing required key 'src'"))?
        .extract()?;
    let rel: String = d
        .get_item("rel")?
        .ok_or_else(|| PyValueError::new_err("edge dict missing required key 'rel'"))?
        .extract()?;
    let dst: String = d
        .get_item("dst")?
        .ok_or_else(|| PyValueError::new_err("edge dict missing required key 'dst'"))?
        .extract()?;
    let doc_id: Option<String> = match d.get_item("doc_id")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let weight: f32 = match d.get_item("weight")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => 1.0,
    };
    let valid_from_ms: Option<i64> = match d.get_item("valid_from_ms")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    let valid_until_ms: Option<i64> = match d.get_item("valid_until_ms")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };
    Ok(UpsertEdge {
        id,
        src,
        rel,
        dst,
        doc_id,
        weight,
        valid_from_ms,
        valid_until_ms,
    })
}

fn scalar_to_py_obj(py: Python<'_>, val: &ScalarValue) -> PyResult<PyObject> {
    match val {
        ScalarValue::Null => Ok(py.None()),
        ScalarValue::Bool(b) => Ok(b.into_pyobject(py)?.to_owned().into_any().unbind()),
        ScalarValue::I8(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::I16(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::I32(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::I64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::U8(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::U16(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::U32(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::U64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::F32(v) => Ok(f64::from(*v).into_pyobject(py)?.into_any().unbind()),
        ScalarValue::F64(v) => Ok(v.into_pyobject(py)?.into_any().unbind()),
        ScalarValue::Utf8(s) => Ok(s.into_pyobject(py)?.into_any().unbind()),
        other => serde_to_py_obj(py, other),
    }
}

fn parse_agg_op(raw: &str) -> PyResult<AggOp> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "count" => Ok(AggOp::Count),
        "sum" => Ok(AggOp::Sum),
        "avg" | "mean" => Ok(AggOp::Avg),
        "min" => Ok(AggOp::Min),
        "max" => Ok(AggOp::Max),
        other => Err(PyValueError::new_err(format!(
            "unsupported aggregate metric op '{other}' (expected count, sum, avg, min, max)"
        ))),
    }
}

fn parse_agg_metrics(metrics: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<AggMetric>> {
    let Some(val) = metrics else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in val.try_iter()? {
        let item = item?;
        if let Ok(d) = item.downcast::<PyDict>() {
            let op_str: String = d
                .get_item("op")?
                .ok_or_else(|| PyValueError::new_err("metric dict requires 'op' key"))?
                .extract()?;
            let op = parse_agg_op(&op_str)?;
            let field: Option<String> = match d.get_item("field")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            };
            let alias: Option<String> = match d.get_item("alias")? {
                Some(v) if !v.is_none() => Some(v.extract()?),
                _ => None,
            };
            out.push(AggMetric { op, field, alias });
        } else if let Ok(tup) = item.extract::<Vec<String>>() {
            if tup.is_empty() {
                return Err(PyValueError::new_err("metric tuple cannot be empty"));
            }
            let op = parse_agg_op(&tup[0])?;
            let field = tup.get(1).cloned();
            let alias = tup.get(2).cloned();
            out.push(AggMetric { op, field, alias });
        } else if let Ok(s) = item.extract::<String>() {
            let op = parse_agg_op(&s)?;
            out.push(AggMetric {
                op,
                field: None,
                alias: None,
            });
        } else {
            return Err(PyTypeError::new_err(
                "each metric must be a dict ({'op', 'field', 'alias'}) or tuple (op, field[, alias])",
            ));
        }
    }
    Ok(out)
}

fn parse_order_by(order_by: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<SortKey>> {
    let Some(val) = order_by else {
        return Ok(Vec::new());
    };
    if val.is_none() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for item in val.try_iter()? {
        let item = item?;
        if let Ok(s) = item.extract::<String>() {
            if let Some(rest) = s.strip_prefix('-') {
                out.push(SortKey::desc(rest));
            } else {
                out.push(SortKey::asc(s.trim_start_matches('+')));
            }
        } else if let Ok(d) = item.downcast::<PyDict>() {
            let field: String = d
                .get_item("field")?
                .ok_or_else(|| PyValueError::new_err("order_by dict requires 'field'"))?
                .extract()?;
            let descending: bool = match d.get_item("descending")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => match d.get_item("dir")? {
                    Some(v) if !v.is_none() => v.extract::<String>()?.eq_ignore_ascii_case("desc"),
                    _ => false,
                },
            };
            let nulls_first: bool = match d.get_item("nulls_first")? {
                Some(v) if !v.is_none() => v.extract()?,
                _ => false,
            };
            out.push(SortKey {
                field,
                descending,
                nulls_first,
            });
        } else if let Ok((field, dir)) = item.extract::<(String, String)>() {
            let desc = match dir.trim().to_ascii_lowercase().as_str() {
                "asc" => false,
                "desc" => true,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "order_by direction must be 'asc' or 'desc', got '{other}'"
                    )));
                }
            };
            out.push(SortKey {
                field,
                descending: desc,
                nulls_first: false,
            });
        } else {
            return Err(PyTypeError::new_err(
                "order_by items must be str ('col' / '-col'), (field, 'asc'|'desc'), or dict",
            ));
        }
    }
    Ok(out)
}

fn parse_read_snapshot(snapshot: Option<&Bound<'_, PyAny>>) -> PyResult<Option<ReadSnapshot>> {
    let Some(val) = snapshot else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let d = val.downcast::<PyDict>().map_err(|_| {
        PyTypeError::new_err(
            "snapshot must be a dict returned by scan.snapshot or open_read_snapshot",
        )
    })?;
    let namespace: String = d
        .get_item("namespace")?
        .ok_or_else(|| PyValueError::new_err("snapshot missing 'namespace'"))?
        .extract()?;
    let epoch: u64 = d
        .get_item("epoch")?
        .ok_or_else(|| PyValueError::new_err("snapshot missing 'epoch'"))?
        .extract()?;
    let wal_seq: u64 = d
        .get_item("wal_seq")?
        .ok_or_else(|| PyValueError::new_err("snapshot missing 'wal_seq'"))?
        .extract()?;
    let eval_ts_ms: i64 = d
        .get_item("eval_ts_ms")?
        .ok_or_else(|| PyValueError::new_err("snapshot missing 'eval_ts_ms'"))?
        .extract()?;
    Ok(Some(ReadSnapshot {
        generation: d
            .get_item("generation")?
            .map(|v| v.extract::<String>())
            .transpose()?,
        namespace,
        epoch,
        wal_seq,
        eval_ts_ms,
    }))
}

fn parse_snapshot_ref(as_of: Option<&Bound<'_, PyAny>>) -> PyResult<Option<SnapshotRef>> {
    let Some(val) = as_of else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    if val.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "as_of must be an int (epoch), str (tag), or dict ({'epoch'|'timestamp_ms'|'tag': ...})",
        ));
    }
    if let Ok(ep) = val.extract::<u64>() {
        return Ok(Some(SnapshotRef::Epoch(ep)));
    }
    if let Ok(tag) = val.extract::<String>() {
        return Ok(Some(SnapshotRef::Tag(tag)));
    }
    if let Ok(d) = val.downcast::<PyDict>() {
        if let Some(v) = d.get_item("epoch")? {
            if !v.is_none() {
                return Ok(Some(SnapshotRef::Epoch(v.extract::<u64>()?)));
            }
        }
        if let Some(v) = d.get_item("timestamp_ms")? {
            if !v.is_none() {
                return Ok(Some(SnapshotRef::TimestampMs(v.extract::<i64>()?)));
            }
        }
        if let Some(v) = d.get_item("tag")? {
            if !v.is_none() {
                return Ok(Some(SnapshotRef::Tag(v.extract::<String>()?)));
            }
        }
        return Err(PyValueError::new_err(
            "as_of dict must contain one of 'epoch', 'timestamp_ms', or 'tag'",
        ));
    }
    Err(PyTypeError::new_err(
        "as_of must be an int (epoch), str (tag), or dict ({'epoch'|'timestamp_ms'|'tag': ...})",
    ))
}

fn parse_write_condition(
    if_manifest_epoch: Option<u64>,
    if_doc_id: Option<String>,
    if_updated_at_ms: Option<i64>,
    if_absent: bool,
    default_doc_id: Option<&str>,
) -> PyResult<WriteCondition> {
    if if_manifest_epoch.is_some() && (if_updated_at_ms.is_some() || if_absent) {
        return Err(PyValueError::new_err(
            "cannot combine if_manifest_epoch with if_updated_at_ms / if_absent",
        ));
    }
    if if_absent && if_updated_at_ms.is_some() {
        return Err(PyValueError::new_err(
            "cannot specify both if_absent=True and if_updated_at_ms",
        ));
    }
    if let Some(epoch) = if_manifest_epoch {
        return Ok(WriteCondition::IfManifestEpochEq { epoch });
    }
    if if_absent || if_updated_at_ms.is_some() {
        let id = if_doc_id
            .or_else(|| default_doc_id.map(str::to_string))
            .ok_or_else(|| {
                PyValueError::new_err(
                    "if_updated_at_ms / if_absent on a multi-doc batch requires explicit if_doc_id",
                )
            })?;
        return Ok(WriteCondition::IfDocUpdatedAtEq {
            id,
            expected_updated_at_ms: if if_absent { None } else { if_updated_at_ms },
        });
    }
    Ok(WriteCondition::None)
}

fn parse_field_type_str(s: &str) -> PyResult<FieldType> {
    match s.to_ascii_lowercase().as_str() {
        "bool" | "boolean" => Ok(FieldType::Bool),
        "i64" | "int" | "int64" | "integer" => Ok(FieldType::I64),
        "f64" | "float" | "float64" | "double" => Ok(FieldType::F64),
        "str" | "string" => Ok(FieldType::String),
        "string_list" | "list[str]" | "tags" => Ok(FieldType::StringList),
        other => Err(PyValueError::new_err(format!(
            "unsupported schema field type '{other}'; expected bool, i64, f64, string, or string_list"
        ))),
    }
}

fn parse_schema_dict(schema: Option<&Bound<'_, PyAny>>) -> PyResult<Option<NamespaceSchema>> {
    let Some(val) = schema else {
        return Ok(None);
    };
    if val.is_none() {
        return Ok(None);
    }
    let d = val
        .downcast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("schema must be a dict or None"))?;
    let mode = match d.get_item("mode")? {
        Some(v) if !v.is_none() => match v.extract::<String>()?.to_ascii_lowercase().as_str() {
            "flexible" => SchemaMode::Flexible,
            "strict" => SchemaMode::Strict,
            other => {
                return Err(PyValueError::new_err(format!(
                    "schema mode must be 'flexible' or 'strict', got '{other}'"
                )));
            }
        },
        _ => SchemaMode::Flexible,
    };
    let mut fields = BTreeMap::new();
    if let Some(fields_any) = d.get_item("fields")? {
        if !fields_any.is_none() {
            let fd = fields_any
                .downcast::<PyDict>()
                .map_err(|_| PyTypeError::new_err("schema 'fields' must be a dict"))?;
            for (k_any, spec_any) in fd.iter() {
                let fname: String = k_any.extract()?;
                if let Ok(type_str) = spec_any.extract::<String>() {
                    fields.insert(
                        fname,
                        FieldSpec {
                            field_type: parse_field_type_str(&type_str)?,
                            nullable: true,
                            default_value: None,
                        },
                    );
                } else if let Ok(sd) = spec_any.downcast::<PyDict>() {
                    let ft_any = sd
                        .get_item("field_type")?
                        .or(sd.get_item("type")?)
                        .ok_or_else(|| {
                            PyValueError::new_err(format!(
                                "schema field '{fname}' missing required key 'type' / 'field_type'"
                            ))
                        })?;
                    let ft_str: String = ft_any.extract()?;
                    let field_type = parse_field_type_str(&ft_str)?;
                    let nullable: bool = match sd.get_item("nullable")? {
                        Some(v) if !v.is_none() => v.extract()?,
                        _ => true,
                    };
                    let def_any = sd.get_item("default_value")?.or(sd.get_item("default")?);
                    let default_value = match def_any {
                        Some(v) if !v.is_none() => Some(extract_attr_value(&v)?),
                        _ => None,
                    };
                    fields.insert(
                        fname,
                        FieldSpec {
                            field_type,
                            nullable,
                            default_value,
                        },
                    );
                } else {
                    return Err(PyTypeError::new_err(format!(
                        "schema spec for field '{fname}' must be a type string or dict"
                    )));
                }
            }
        }
    }
    Ok(Some(NamespaceSchema { mode, fields }))
}

fn schema_to_py_dict<'py>(py: Python<'py>, s: &NamespaceSchema) -> PyResult<Bound<'py, PyDict>> {
    let root = PyDict::new(py);
    root.set_item(
        "mode",
        match s.mode {
            SchemaMode::Flexible => "flexible",
            SchemaMode::Strict => "strict",
        },
    )?;
    let fields = PyDict::new(py);
    for (k, spec) in &s.fields {
        let fd = PyDict::new(py);
        fd.set_item("field_type", spec.field_type.name())?;
        fd.set_item("nullable", spec.nullable)?;
        match &spec.default_value {
            Some(v) => fd.set_item("default_value", attr_to_py_obj(py, v)?)?,
            None => fd.set_item("default_value", py.None())?,
        }
        fields.set_item(k, fd)?;
    }
    root.set_item("fields", fields)?;
    Ok(root)
}

fn parse_consistency(consistency: &str) -> PyResult<ConsistencyLevel> {
    match consistency.to_ascii_lowercase().as_str() {
        "strong" => Ok(ConsistencyLevel::Strong),
        "eventual" => Ok(ConsistencyLevel::Eventual),
        other => Err(PyValueError::new_err(format!(
            "consistency must be 'strong' or 'eventual', got '{other}'"
        ))),
    }
}

fn parse_filter_json(filter_json: Option<&str>) -> PyResult<Option<Filter>> {
    match filter_json {
        Some(s) if !s.trim().is_empty() => {
            Ok(Some(serde_json::from_str(s).map_err(|e| {
                PyValueError::new_err(format!("invalid filter JSON: {e}"))
            })?))
        }
        _ => Ok(None),
    }
}

fn parse_validity_scope(validity: Option<&Bound<'_, PyAny>>) -> PyResult<ValidityScope> {
    let Some(v) = validity else {
        return Ok(ValidityScope::Current);
    };
    if v.is_none() {
        return Ok(ValidityScope::Current);
    }
    if v.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "validity must be None, 'current', 'all', an integer timestamp (ms), or a dict",
        ));
    }
    if let Ok(ts) = v.extract::<i64>() {
        return Ok(ValidityScope::AtMs(ts));
    }
    if let Ok(s) = v.extract::<String>() {
        return match s.trim().to_ascii_lowercase().as_str() {
            "current" => Ok(ValidityScope::Current),
            "all" => Ok(ValidityScope::All),
            other => Err(PyValueError::new_err(format!(
                "validity string must be 'current' or 'all', got '{other}'"
            ))),
        };
    }
    if let Ok(d) = v.downcast::<PyDict>() {
        if let Some(mode_any) = d.get_item("mode")? {
            if !mode_any.is_none() {
                let mode: String = mode_any.extract()?;
                return match mode.trim().to_ascii_lowercase().as_str() {
                    "current" => Ok(ValidityScope::Current),
                    "all" => Ok(ValidityScope::All),
                    "at_ms" => {
                        let ts_any = d.get_item("at_ms")?.ok_or_else(|| {
                            PyValueError::new_err(
                                "validity dict with mode='at_ms' requires integer 'at_ms'",
                            )
                        })?;
                        if ts_any.is_instance_of::<PyBool>() {
                            return Err(PyTypeError::new_err("validity 'at_ms' must be an int"));
                        }
                        let ts: i64 = ts_any.extract()?;
                        Ok(ValidityScope::AtMs(ts))
                    }
                    other => Err(PyValueError::new_err(format!(
                        "validity dict 'mode' must be 'current', 'all', or 'at_ms', got '{other}'"
                    ))),
                };
            }
        }
        if let Some(ts_any) = d.get_item("at_ms")? {
            if !ts_any.is_none() {
                if ts_any.is_instance_of::<PyBool>() {
                    return Err(PyTypeError::new_err("validity 'at_ms' must be an int"));
                }
                let ts: i64 = ts_any.extract()?;
                return Ok(ValidityScope::AtMs(ts));
            }
        }
        return Err(PyValueError::new_err(
            "validity dict must specify 'mode' ('current'|'all'|'at_ms') or 'at_ms'",
        ));
    }
    Err(PyTypeError::new_err(
        "validity must be None, 'current', 'all', an int timestamp (ms), or a dict",
    ))
}

fn parse_predicate_expr(filter_json: Option<&str>, expr_json: Option<&str>) -> PyResult<Expr> {
    let filter_expr = parse_filter_json(filter_json)?.map(|f| Expr::from_filter(&f));
    let raw_expr = match expr_json {
        Some(s) if !s.trim().is_empty() => Some(
            serde_json::from_str::<Expr>(s)
                .map_err(|e| PyValueError::new_err(format!("invalid expr JSON: {e}")))?,
        ),
        _ => None,
    };
    match (filter_expr, raw_expr) {
        (Some(f), Some(e)) => Ok(Expr::and(f, e)),
        (Some(f), None) => Ok(f),
        (None, Some(e)) => Ok(e),
        (None, None) => Err(PyValueError::new_err(
            "bulk DML requires at least one of 'filter' or 'expr'",
        )),
    }
}

fn cache_status_str(st: CacheStatus) -> &'static str {
    match st {
        CacheStatus::Hot => "hot",
        CacheStatus::Warm => "warm",
        CacheStatus::Cold => "cold",
    }
}

fn attr_to_py_obj(py: Python<'_>, val: &AttrValue) -> PyResult<PyObject> {
    Ok(match val {
        AttrValue::Bool(b) => b.into_pyobject(py)?.to_owned().into_any().unbind(),
        AttrValue::I64(i) => i.into_pyobject(py)?.into_any().unbind(),
        AttrValue::F64(f) => f.into_pyobject(py)?.into_any().unbind(),
        AttrValue::String(s) => s.as_str().into_pyobject(py)?.into_any().unbind(),
        AttrValue::StringList(items) => items.clone().into_pyobject(py)?.into_any().unbind(),
    })
}

fn attrs_to_py_dict<'py>(
    py: Python<'py>,
    attrs: &BTreeMap<String, AttrValue>,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in attrs {
        d.set_item(k, attr_to_py_obj(py, v)?)?;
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
    } else if let Ok(items) = val.extract::<Vec<String>>() {
        Ok(AttrValue::StringList(items))
    } else {
        Err(PyTypeError::new_err(
            "attribute value must be bool, int, float, str, or list[str]",
        ))
    }
}

fn extract_attr_dict(ad: &Bound<'_, PyDict>) -> PyResult<BTreeMap<String, AttrValue>> {
    let mut attributes = BTreeMap::new();
    for (k_any, v_any) in ad.iter() {
        if v_any.is_none() {
            continue;
        }
        let k: String = k_any.extract()?;
        attributes.insert(k, extract_attr_value(&v_any)?);
    }
    Ok(attributes)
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

    let named_vectors: BTreeMap<String, Vec<f32>> = match d.get_item("named_vectors")? {
        Some(nv_any) if !nv_any.is_none() => {
            let nvd = nv_any.downcast::<PyDict>().map_err(|_| {
                PyTypeError::new_err("document 'named_vectors' must be a dict[str, list[float]]")
            })?;
            let mut map = BTreeMap::new();
            for (k_any, v_any) in nvd.iter() {
                let k: String = k_any.extract()?;
                let v: Vec<f32> = v_any.extract()?;
                map.insert(k, v);
            }
            map
        }
        _ => BTreeMap::new(),
    };

    let attributes = match d.get_item("attributes")? {
        Some(attrs_any) if !attrs_any.is_none() => {
            let ad = attrs_any.downcast::<PyDict>().map_err(|_| {
                PyTypeError::new_err(
                    "document 'attributes' must be a dict[str, bool|int|float|str|list[str]]",
                )
            })?;
            extract_attr_dict(ad)?
        }
        _ => BTreeMap::new(),
    };

    let ttl_secs: Option<u64> = match d.get_item("ttl_secs")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    let created_at_ms: Option<i64> = match d.get_item("created_at_ms")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    let valid_from_ms: Option<i64> = match d.get_item("valid_from_ms")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    let valid_until_ms: Option<i64> = match d.get_item("valid_until_ms")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    let importance: Option<f32> = match d.get_item("importance")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    Ok(UpsertDoc {
        id,
        text,
        vector,
        named_vectors,
        attributes,
        ttl_secs,
        created_at_ms,
        valid_from_ms,
        valid_until_ms,
        importance,
    })
}

fn extract_patch_doc(item: &Bound<'_, PyAny>) -> PyResult<PatchDoc> {
    let d = item
        .downcast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("each patch in patch() must be a dict"))?;

    let id_any = d
        .get_item("id")?
        .ok_or_else(|| PyValueError::new_err("patch dict missing required key 'id'"))?;
    let id: String = id_any.extract()?;

    let text: Option<String> = match d.get_item("text")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    let mut set_attributes = BTreeMap::new();
    for key_name in ["attributes", "set", "set_attributes"] {
        if let Some(attrs_any) = d.get_item(key_name)? {
            if !attrs_any.is_none() {
                let ad = attrs_any.downcast::<PyDict>().map_err(|_| {
                    PyTypeError::new_err(format!("patch '{key_name}' must be a dict"))
                })?;
                for (k, v) in extract_attr_dict(ad)? {
                    set_attributes.insert(k, v);
                }
            }
        }
    }

    let mut unset_attributes: Vec<String> = Vec::new();
    for key_name in ["unset", "unset_attributes"] {
        if let Some(u_any) = d.get_item(key_name)? {
            if !u_any.is_none() {
                let extra: Vec<String> = u_any.extract()?;
                unset_attributes.extend(extra);
            }
        }
    }

    let clear_ttl: bool = match d.get_item("clear_ttl")? {
        Some(v) if !v.is_none() => v.extract()?,
        _ => false,
    };

    let ttl = if clear_ttl {
        PatchTtl::Clear
    } else if let Some(v) = d.get_item("ttl_secs")? {
        if v.is_none() {
            PatchTtl::Keep
        } else if let Ok(s) = v.extract::<String>() {
            if s.eq_ignore_ascii_case("clear") {
                PatchTtl::Clear
            } else {
                return Err(PyValueError::new_err(
                    "patch ttl_secs string must be 'clear' or an integer",
                ));
            }
        } else {
            let secs: u64 = v.extract()?;
            if secs == 0 {
                PatchTtl::Clear
            } else {
                PatchTtl::SetSecs(secs)
            }
        }
    } else {
        PatchTtl::Keep
    };

    let valid_from_ms: Option<i64> = match d.get_item("valid_from_ms")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    let valid_until_ms: Option<i64> = match d.get_item("valid_until_ms")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    let importance: Option<f32> = match d.get_item("importance")? {
        Some(v) if !v.is_none() => Some(v.extract()?),
        _ => None,
    };

    Ok(PatchDoc {
        id,
        text,
        set_attributes,
        unset_attributes,
        ttl,
        valid_from_ms,
        valid_until_ms,
        importance,
    })
}

#[pyclass(name = "Document")]
#[derive(Clone)]
pub struct PyDocument {
    inner: Document,
}

#[pymethods]
impl PyDocument {
    #[getter]
    fn id(&self) -> &str {
        &self.inner.id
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
    fn named_vectors(&self) -> BTreeMap<String, Vec<f32>> {
        self.inner.named_vectors.clone()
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

    #[getter]
    fn valid_from_ms(&self) -> Option<i64> {
        self.inner.valid_from_ms
    }

    #[getter]
    fn valid_until_ms(&self) -> Option<i64> {
        self.inner.valid_until_ms
    }

    #[getter]
    fn superseded_by(&self) -> Option<&str> {
        self.inner.superseded_by.as_deref()
    }

    #[getter]
    fn access_count(&self) -> u64 {
        self.inner.access_count
    }

    #[getter]
    fn last_accessed_at_ms(&self) -> Option<i64> {
        self.inner.last_accessed_at_ms
    }

    #[getter]
    fn importance(&self) -> Option<f32> {
        self.inner.importance
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("id", &self.inner.id)?;
        d.set_item("text", &self.inner.text)?;
        if let Some(ref v) = self.inner.vector {
            d.set_item("vector", v.clone())?;
        } else {
            d.set_item("vector", py.None())?;
        }
        d.set_item("named_vectors", self.inner.named_vectors.clone())?;
        d.set_item("attributes", attrs_to_py_dict(py, &self.inner.attributes)?)?;
        d.set_item("created_at_ms", self.inner.created_at_ms)?;
        d.set_item("updated_at_ms", self.inner.updated_at_ms)?;
        d.set_item("expires_at_ms", self.inner.expires_at_ms)?;
        d.set_item("valid_from_ms", self.inner.valid_from_ms)?;
        d.set_item("valid_until_ms", self.inner.valid_until_ms)?;
        d.set_item("superseded_by", &self.inner.superseded_by)?;
        d.set_item("access_count", self.inner.access_count)?;
        d.set_item("last_accessed_at_ms", self.inner.last_accessed_at_ms)?;
        d.set_item("importance", self.inner.importance)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "Document(id={:?}, text={:?}, has_vector={})",
            self.inner.id,
            self.inner.text,
            self.inner.vector.is_some()
        )
    }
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
    fn graph_score(&self) -> Option<f32> {
        self.inner.graph_score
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
    fn named_vectors(&self) -> BTreeMap<String, Vec<f32>> {
        self.inner.named_vectors.clone()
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

    #[getter]
    fn valid_from_ms(&self) -> Option<i64> {
        self.inner.valid_from_ms
    }

    #[getter]
    fn valid_until_ms(&self) -> Option<i64> {
        self.inner.valid_until_ms
    }

    #[getter]
    fn superseded_by(&self) -> Option<&str> {
        self.inner.superseded_by.as_deref()
    }

    #[getter]
    fn access_count(&self) -> u64 {
        self.inner.access_count
    }

    #[getter]
    fn last_accessed_at_ms(&self) -> Option<i64> {
        self.inner.last_accessed_at_ms
    }

    #[getter]
    fn importance(&self) -> Option<f32> {
        self.inner.importance
    }

    #[getter]
    fn snippet(&self) -> Option<&str> {
        self.inner.snippet.as_deref()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("id", &self.inner.id)?;
        d.set_item("score", self.inner.score)?;
        d.set_item("bm25_score", self.inner.bm25_score)?;
        d.set_item("vector_score", self.inner.vector_score)?;
        d.set_item("graph_score", self.inner.graph_score)?;
        d.set_item("text", &self.inner.text)?;
        if let Some(ref v) = self.inner.vector {
            d.set_item("vector", v.clone())?;
        } else {
            d.set_item("vector", py.None())?;
        }
        d.set_item("named_vectors", self.inner.named_vectors.clone())?;
        d.set_item("attributes", attrs_to_py_dict(py, &self.inner.attributes)?)?;
        d.set_item("created_at_ms", self.inner.created_at_ms)?;
        d.set_item("updated_at_ms", self.inner.updated_at_ms)?;
        d.set_item("expires_at_ms", self.inner.expires_at_ms)?;
        d.set_item("valid_from_ms", self.inner.valid_from_ms)?;
        d.set_item("valid_until_ms", self.inner.valid_until_ms)?;
        d.set_item("superseded_by", &self.inner.superseded_by)?;
        d.set_item("access_count", self.inner.access_count)?;
        d.set_item("last_accessed_at_ms", self.inner.last_accessed_at_ms)?;
        d.set_item("importance", self.inner.importance)?;
        d.set_item("snippet", &self.inner.snippet)?;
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

    #[getter]
    fn profile(&self, py: Python<'_>) -> PyResult<PyObject> {
        match &self.inner.profile {
            Some(p) => serde_to_py_obj(py, p),
            None => Ok(py.None()),
        }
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

    fn arrow_stream(&self) -> PyArrowStream {
        let has_vecs = self.inner.results.iter().any(|d| d.vector.is_some());
        PyArrowStream::from_query_results(self.inner.results.clone(), has_vecs)
    }

    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let stream = self.arrow_stream();
        stream
            .into_pyobject(py)?
            .call_method1(
                "__arrow_c_stream__",
                (requested_schema.map_or_else(|| py.None(), |s| s.clone().unbind()),),
            )
            .map(|b| b.unbind())
    }

    fn to_arrow(&self, py: Python<'_>) -> PyResult<PyObject> {
        let pa = py.import("pyarrow")?;
        let reader = pa
            .getattr("RecordBatchReader")?
            .call_method1("from_stream", (self.arrow_stream(),))?;
        Ok(reader.call_method0("read_all")?.unbind())
    }

    fn to_polars(&self, py: Python<'_>) -> PyResult<PyObject> {
        let pl = py.import("polars")?;
        let obj = pl.call_method1("from_arrow", (self.arrow_stream(),))?;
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
        d.set_item("profile", self.profile(py)?)?;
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

#[pyclass(name = "ScanResponse")]
#[derive(Clone)]
pub struct PyScanResponse {
    inner: ScanResponse,
}

#[pymethods]
impl PyScanResponse {
    #[getter]
    fn namespace(&self) -> &str {
        &self.inner.namespace
    }

    #[getter]
    fn next_cursor(&self) -> Option<&str> {
        self.inner.next_cursor.as_deref()
    }

    #[getter]
    fn snapshot(&self, py: Python<'_>) -> PyResult<PyObject> {
        match &self.inner.snapshot {
            None => Ok(py.None()),
            Some(snap) => serde_to_py_obj(py, snap),
        }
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
    fn documents(&self) -> Vec<PyDocument> {
        self.inner
            .documents
            .iter()
            .cloned()
            .map(|inner| PyDocument { inner })
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.documents.len()
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("namespace", &self.inner.namespace)?;
        d.set_item("next_cursor", &self.inner.next_cursor)?;
        d.set_item("snapshot", self.snapshot(py)?)?;
        d.set_item("cache_status", self.cache_status())?;
        d.set_item("took_ms", self.inner.took_ms)?;
        let items = PyList::empty(py);
        for doc in &self.inner.documents {
            items.append((PyDocument { inner: doc.clone() }).to_dict(py)?)?;
        }
        d.set_item("documents", items)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "ScanResponse(namespace={:?}, docs={}, next_cursor={:?}, took_ms={:.2})",
            self.inner.namespace,
            self.inner.documents.len(),
            self.inner.next_cursor,
            self.inner.took_ms
        )
    }
}

#[pyclass(name = "AggregateResponse")]
#[derive(Clone)]
pub struct PyAggregateResponse {
    inner: AggregateResponse,
}

#[pymethods]
impl PyAggregateResponse {
    #[getter]
    fn namespace(&self) -> &str {
        &self.inner.namespace
    }

    #[getter]
    fn total_matched(&self) -> usize {
        self.inner.total_matched
    }

    #[getter]
    fn cache_status(&self) -> &'static str {
        cache_status_str(self.inner.cache_status)
    }

    #[getter]
    fn took_ms(&self) -> f64 {
        self.inner.took_ms
    }

    #[getter]
    fn groups<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for g in &self.inner.groups {
            let gd = PyDict::new(py);
            let kd = PyDict::new(py);
            for (k, v_opt) in &g.key {
                match v_opt {
                    Some(av) => kd.set_item(k, attr_to_py_obj(py, av)?)?,
                    None => kd.set_item(k, py.None())?,
                }
            }
            gd.set_item("key", kd)?;
            gd.set_item("count", g.count)?;
            if !g.metrics.is_empty() {
                let md = PyDict::new(py);
                for (mk, sv) in &g.metrics {
                    md.set_item(mk, scalar_to_py_obj(py, sv)?)?;
                }
                gd.set_item("metrics", md)?;
            }
            out.append(gd)?;
        }
        Ok(out)
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("namespace", &self.inner.namespace)?;
        d.set_item("total_matched", self.inner.total_matched)?;
        d.set_item("groups", self.groups(py)?)?;
        d.set_item("cache_status", self.cache_status())?;
        d.set_item("took_ms", self.inner.took_ms)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "AggregateResponse(namespace={:?}, total_matched={}, groups={})",
            self.inner.namespace,
            self.inner.total_matched,
            self.inner.groups.len()
        )
    }
}

#[pyclass(name = "BranchReport")]
#[derive(Clone)]
pub struct PyBranchReport {
    inner: BranchReport,
}

#[pymethods]
impl PyBranchReport {
    #[getter]
    fn source_namespace(&self) -> &str {
        &self.inner.source_namespace
    }

    #[getter]
    fn target_namespace(&self) -> &str {
        &self.inner.target_namespace
    }

    #[getter]
    fn copied_segment_id(&self) -> Option<&str> {
        self.inner.copied_segment_id.as_deref()
    }

    #[getter]
    fn copied_segment_count(&self) -> usize {
        self.inner.copied_segment_count
    }

    #[getter]
    fn copied_wal_count(&self) -> usize {
        self.inner.copied_wal_count
    }

    #[getter]
    fn copied_bytes(&self) -> u64 {
        self.inner.copied_bytes
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("source_namespace", &self.inner.source_namespace)?;
        d.set_item("target_namespace", &self.inner.target_namespace)?;
        d.set_item("copied_segment_id", &self.inner.copied_segment_id)?;
        d.set_item("copied_segment_count", self.inner.copied_segment_count)?;
        d.set_item("copied_wal_count", self.inner.copied_wal_count)?;
        d.set_item("copied_bytes", self.inner.copied_bytes)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "BranchReport(source={:?}, target={:?}, segments={}, wals={}, bytes={})",
            self.inner.source_namespace,
            self.inner.target_namespace,
            self.inner.copied_segment_count,
            self.inner.copied_wal_count,
            self.inner.copied_bytes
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

    #[getter]
    fn written_bytes(&self) -> u64 {
        self.inner.written_bytes
    }

    #[getter]
    fn segments_before(&self) -> usize {
        self.inner.segments_before
    }

    #[getter]
    fn segments_after(&self) -> usize {
        self.inner.segments_after
    }

    #[getter]
    fn merged_segments(&self) -> usize {
        self.inner.merged_segments
    }

    #[getter]
    fn updated_del_bitmaps(&self) -> usize {
        self.inner.updated_del_bitmaps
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
        d.set_item("written_bytes", self.inner.written_bytes)?;
        d.set_item("segments_before", self.inner.segments_before)?;
        d.set_item("segments_after", self.inner.segments_after)?;
        d.set_item("merged_segments", self.inner.merged_segments)?;
        d.set_item("updated_del_bitmaps", self.inner.updated_del_bitmaps)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "CompactionReport(performed={}, epoch={}, live_docs={}, segments={}->{}, written_bytes={})",
            self.inner.performed,
            self.inner.new_epoch,
            self.inner.live_docs,
            self.inner.segments_before,
            self.inner.segments_after,
            self.inner.written_bytes
        )
    }
}

#[pyclass(name = "OrphanSweepReport")]
#[derive(Clone)]
pub struct PyOrphanSweepReport {
    inner: OrphanSweepReport,
}

#[pymethods]
impl PyOrphanSweepReport {
    #[getter]
    fn namespaces_scanned(&self) -> usize {
        self.inner.namespaces_scanned
    }

    #[getter]
    fn orphan_objects_deleted(&self) -> usize {
        self.inner.orphan_objects_deleted
    }

    #[getter]
    fn orphan_bytes_reclaimed(&self) -> u64 {
        self.inner.orphan_bytes_reclaimed
    }

    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        d.set_item("namespaces_scanned", self.inner.namespaces_scanned)?;
        d.set_item("orphan_objects_deleted", self.inner.orphan_objects_deleted)?;
        d.set_item("orphan_bytes_reclaimed", self.inner.orphan_bytes_reclaimed)?;
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "OrphanSweepReport(namespaces_scanned={}, deleted={}, bytes_reclaimed={})",
            self.inner.namespaces_scanned,
            self.inner.orphan_objects_deleted,
            self.inner.orphan_bytes_reclaimed
        )
    }
}

#[pyclass(name = "TableBatch")]
#[derive(Clone)]
pub struct PyTableBatch {
    inner: ColumnBatch,
}

#[pymethods]
impl PyTableBatch {
    #[getter]
    fn num_rows(&self) -> usize {
        self.inner.num_rows()
    }

    #[getter]
    fn columns(&self) -> Vec<String> {
        self.inner
            .schema
            .iter()
            .map(|(name, _)| name.clone())
            .collect()
    }

    #[getter]
    fn schema(&self) -> Vec<(String, String)> {
        self.inner
            .schema
            .iter()
            .map(|(name, dt)| (name.clone(), dt.arrow_format_string()))
            .collect()
    }

    fn __len__(&self) -> usize {
        self.inner.num_rows()
    }

    fn to_dicts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let out = PyList::empty(py);
        for row in self.inner.to_rows() {
            let d = PyDict::new(py);
            for (k, v) in row {
                d.set_item(k, scalar_to_py_obj(py, &v)?)?;
            }
            out.append(d)?;
        }
        Ok(out)
    }

    fn arrow_stream(&self) -> PyArrowStream {
        PyArrowStream::from_column_batch(self.inner.clone())
    }

    #[pyo3(signature = (requested_schema = None))]
    fn __arrow_c_stream__(
        &self,
        py: Python<'_>,
        requested_schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let stream = self.arrow_stream();
        stream
            .into_pyobject(py)?
            .call_method1(
                "__arrow_c_stream__",
                (requested_schema.map_or_else(|| py.None(), |s| s.clone().unbind()),),
            )
            .map(|b| b.unbind())
    }

    fn to_arrow(&self, py: Python<'_>) -> PyResult<PyObject> {
        let pa = py.import("pyarrow")?;
        let reader = pa
            .getattr("RecordBatchReader")?
            .call_method1("from_stream", (self.arrow_stream(),))?;
        Ok(reader.call_method0("read_all")?.unbind())
    }

    fn to_polars(&self, py: Python<'_>) -> PyResult<PyObject> {
        let pl = py.import("polars")?;
        let obj = pl.call_method1("from_arrow", (self.arrow_stream(),))?;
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
        format!(
            "TableBatch(rows={}, columns={:?})",
            self.inner.num_rows(),
            self.columns()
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

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        docs,
        if_manifest_epoch = None,
        if_doc_id = None,
        if_updated_at_ms = None,
        if_absent = false,
    ))]
    fn upsert(
        &self,
        py: Python<'_>,
        namespace: &str,
        docs: &Bound<'_, PyAny>,
        if_manifest_epoch: Option<u64>,
        if_doc_id: Option<String>,
        if_updated_at_ms: Option<i64>,
        if_absent: bool,
    ) -> PyResult<PyWriteResult> {
        let seq = docs
            .try_iter()
            .map_err(|_| PyTypeError::new_err("docs must be an iterable of dicts"))?;
        let mut parsed_docs = Vec::new();
        for item_res in seq {
            let item = item_res?;
            parsed_docs.push(extract_upsert_doc(&item)?);
        }
        let default_id = if parsed_docs.len() == 1 {
            Some(parsed_docs[0].id.as_str())
        } else {
            None
        };
        let cond = parse_write_condition(
            if_manifest_epoch,
            if_doc_id,
            if_updated_at_ms,
            if_absent,
            default_id,
        )?;

        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let res = py
            .allow_threads(move || rt.block_on(eng.upsert_if(&ns, parsed_docs, cond)))
            .map_err(to_py_err)?;
        Ok(PyWriteResult { inner: res })
    }

    /// Turbopuffer-style columnar batch write with zero-copy `Py_buffer` (`numpy.ndarray` / `memoryview`)
    /// extraction for `vectors` (zero Python float boxing!).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        ids,
        texts = None,
        vectors = None,
        attributes = None,
        ttl_secs = None,
        created_at_ms = None,
    ))]
    fn upsert_columns(
        &self,
        py: Python<'_>,
        namespace: &str,
        ids: Vec<String>,
        texts: Option<Vec<Option<String>>>,
        vectors: Option<&Bound<'_, PyAny>>,
        attributes: Option<&Bound<'_, PyAny>>,
        ttl_secs: Option<Vec<Option<u64>>>,
        created_at_ms: Option<Vec<Option<i64>>>,
    ) -> PyResult<PyWriteResult> {
        let n = ids.len();
        if n == 0 {
            return Err(PyValueError::new_err(
                "upsert_columns 'ids' cannot be empty",
            ));
        }
        if let Some(ref ts) = texts {
            if ts.len() != n {
                return Err(PyValueError::new_err(format!(
                    "'texts' length ({}) must match 'ids' length ({n})",
                    ts.len()
                )));
            }
        }
        if let Some(ref ttls) = ttl_secs {
            if ttls.len() != n {
                return Err(PyValueError::new_err(format!(
                    "'ttl_secs' length ({}) must match 'ids' length ({n})",
                    ttls.len()
                )));
            }
        }
        if let Some(ref cms) = created_at_ms {
            if cms.len() != n {
                return Err(PyValueError::new_err(format!(
                    "'created_at_ms' length ({}) must match 'ids' length ({n})",
                    cms.len()
                )));
            }
        }

        let extracted_vecs: Vec<Option<Vec<f32>>> = match vectors {
            None => vec![None; n],
            Some(v_obj) if v_obj.is_none() => vec![None; n],
            Some(v_obj) => {
                if let Some(zero_copy_vecs) = try_extract_buffer_vectors(py, v_obj, n)? {
                    zero_copy_vecs
                } else {
                    let v_list: Vec<Option<Vec<f32>>> = v_obj.extract()?;
                    if v_list.len() != n {
                        return Err(PyValueError::new_err(format!(
                            "'vectors' length ({}) must match 'ids' length ({n})",
                            v_list.len()
                        )));
                    }
                    v_list
                }
            }
        };

        let mut row_attrs: Vec<BTreeMap<String, AttrValue>> = vec![BTreeMap::new(); n];
        if let Some(attr_obj) = attributes {
            if !attr_obj.is_none() {
                if let Ok(col_dict) = attr_obj.downcast::<PyDict>() {
                    // Columnar dict: {"category": ["pref", "infra"], "importance": [5, 4], ...}
                    for (k_any, col_vals_any) in col_dict.iter() {
                        let col_name: String = k_any.extract()?;
                        let vals: Vec<Bound<'_, PyAny>> = col_vals_any
                            .try_iter()
                            .map_err(|_| {
                                PyTypeError::new_err(format!(
                                    "attribute column '{col_name}' must be a sequence of length {n}"
                                ))
                            })?
                            .collect::<PyResult<Vec<_>>>()?;
                        if vals.len() != n {
                            return Err(PyValueError::new_err(format!(
                                "attribute column '{col_name}' length ({}) must match 'ids' length ({n})",
                                vals.len()
                            )));
                        }
                        for (r, v_any) in vals.into_iter().enumerate() {
                            if !v_any.is_none() {
                                row_attrs[r].insert(col_name.clone(), extract_attr_value(&v_any)?);
                            }
                        }
                    }
                } else {
                    // Row-wise sequence of attribute dicts
                    let dicts: Vec<Bound<'_, PyAny>> = attr_obj
                        .try_iter()
                        .map_err(|_| {
                            PyTypeError::new_err(
                                "'attributes' must be a columnar dict[str, Sequence] or list[dict]",
                            )
                        })?
                        .collect::<PyResult<Vec<_>>>()?;
                    if dicts.len() != n {
                        return Err(PyValueError::new_err(format!(
                            "'attributes' list length ({}) must match 'ids' length ({n})",
                            dicts.len()
                        )));
                    }
                    for (r, d_any) in dicts.into_iter().enumerate() {
                        if !d_any.is_none() {
                            let ad = d_any.downcast::<PyDict>().map_err(|_| {
                                PyTypeError::new_err("each row in 'attributes' list must be a dict")
                            })?;
                            row_attrs[r] = extract_attr_dict(ad)?;
                        }
                    }
                }
            }
        }

        let mut parsed_docs = Vec::with_capacity(n);
        let mut texts_iter = texts.map(Vec::into_iter);
        let mut ttls_iter = ttl_secs.map(Vec::into_iter);
        let mut created_iter = created_at_ms.map(Vec::into_iter);

        for ((id, vec_opt), attrs) in ids.into_iter().zip(extracted_vecs).zip(row_attrs) {
            parsed_docs.push(UpsertDoc {
                id,
                text: texts_iter.as_mut().and_then(|it| it.next().flatten()),
                vector: vec_opt,
                attributes: attrs,
                ttl_secs: ttls_iter.as_mut().and_then(|it| it.next().flatten()),
                created_at_ms: created_iter.as_mut().and_then(|it| it.next().flatten()),
                ..Default::default()
            });
        }

        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let res = py
            .allow_threads(move || rt.block_on(eng.upsert(&ns, parsed_docs)))
            .map_err(to_py_err)?;
        Ok(PyWriteResult { inner: res })
    }

    /// Zero-copy Arrow C Stream DataFrame ingestion (`__arrow_c_stream__` PyCapsule):
    /// Consumes PyArrow Tables, Polars DataFrames, Pandas DataFrames, DuckDB relations, or `kallima.ArrowStream`.
    #[pyo3(signature = (
        namespace,
        stream_obj,
        id_col = "id",
        text_col = Some("text"),
        vector_col = Some("vector"),
        ttl_col = None,
        created_at_col = None,
        chunk_size = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn upsert_arrow(
        &self,
        py: Python<'_>,
        namespace: &str,
        stream_obj: &Bound<'_, PyAny>,
        id_col: &str,
        text_col: Option<&str>,
        vector_col: Option<&str>,
        ttl_col: Option<&str>,
        created_at_col: Option<&str>,
        chunk_size: Option<usize>,
    ) -> PyResult<PyWriteResult> {
        let mut committed = 0usize;
        let mut last_seq = None;
        let result = import_arrow_c_stream(
            stream_obj,
            id_col,
            text_col,
            vector_col,
            ttl_col,
            created_at_col,
            chunk_size,
            |docs, expirations| {
                let res = py
                    .allow_threads(|| {
                        self.rt.block_on(self.engine.upsert_with_expirations(
                            namespace,
                            docs,
                            expirations,
                        ))
                    })
                    .map_err(to_py_err)?;
                committed += res.affected_count;
                last_seq = Some(res.wal_seq);
                Ok(())
            },
        );
        if let Err(err) = result {
            if chunk_size.is_some() {
                // Preserve the original exception class and traceback.
                err.value(py).setattr("committed_rows", committed)?;
                err.value(py).setattr("last_wal_seq", last_seq)?;
            }
            return Err(err);
        }
        let wal_seq = last_seq.ok_or_else(|| PyValueError::new_err("empty Arrow input"))?;
        Ok(PyWriteResult {
            inner: WriteResult {
                namespace: namespace.to_owned(),
                wal_seq,
                affected_count: committed,
            },
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        patches,
        if_manifest_epoch = None,
        if_doc_id = None,
        if_updated_at_ms = None,
        if_absent = false,
    ))]
    fn patch(
        &self,
        py: Python<'_>,
        namespace: &str,
        patches: &Bound<'_, PyAny>,
        if_manifest_epoch: Option<u64>,
        if_doc_id: Option<String>,
        if_updated_at_ms: Option<i64>,
        if_absent: bool,
    ) -> PyResult<PyWriteResult> {
        let seq = patches
            .try_iter()
            .map_err(|_| PyTypeError::new_err("patches must be an iterable of dicts"))?;
        let mut parsed_patches = Vec::new();
        for item_res in seq {
            let item = item_res?;
            parsed_patches.push(extract_patch_doc(&item)?);
        }
        let default_id = if parsed_patches.len() == 1 {
            Some(parsed_patches[0].id.as_str())
        } else {
            None
        };
        let cond = parse_write_condition(
            if_manifest_epoch,
            if_doc_id,
            if_updated_at_ms,
            if_absent,
            default_id,
        )?;

        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let res = py
            .allow_threads(move || rt.block_on(eng.patch_if(&ns, parsed_patches, cond)))
            .map_err(to_py_err)?;
        Ok(PyWriteResult { inner: res })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        ids,
        if_manifest_epoch = None,
        if_doc_id = None,
        if_updated_at_ms = None,
        if_absent = false,
    ))]
    fn delete(
        &self,
        py: Python<'_>,
        namespace: &str,
        ids: Vec<String>,
        if_manifest_epoch: Option<u64>,
        if_doc_id: Option<String>,
        if_updated_at_ms: Option<i64>,
        if_absent: bool,
    ) -> PyResult<PyWriteResult> {
        let default_id = if ids.len() == 1 {
            Some(ids[0].as_str())
        } else {
            None
        };
        let cond = parse_write_condition(
            if_manifest_epoch,
            if_doc_id,
            if_updated_at_ms,
            if_absent,
            default_id,
        )?;
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let res = py
            .allow_threads(move || rt.block_on(eng.delete_if(&ns, ids, cond)))
            .map_err(to_py_err)?;
        Ok(PyWriteResult { inner: res })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        edges,
        if_manifest_epoch = None,
        if_doc_id = None,
        if_updated_at_ms = None,
        if_absent = false,
    ))]
    fn upsert_edges(
        &self,
        py: Python<'_>,
        namespace: &str,
        edges: &Bound<'_, PyList>,
        if_manifest_epoch: Option<u64>,
        if_doc_id: Option<String>,
        if_updated_at_ms: Option<i64>,
        if_absent: bool,
    ) -> PyResult<PyWriteResult> {
        let mut parsed = Vec::with_capacity(edges.len());
        for item in edges.iter() {
            parsed.push(extract_upsert_edge(&item)?);
        }
        let cond = parse_write_condition(
            if_manifest_epoch,
            if_doc_id,
            if_updated_at_ms,
            if_absent,
            None,
        )?;
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let res = py
            .allow_threads(move || rt.block_on(eng.upsert_edges_if(&ns, parsed, cond)))
            .map_err(to_py_err)?;
        Ok(PyWriteResult { inner: res })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        edge_ids,
        if_manifest_epoch = None,
        if_doc_id = None,
        if_updated_at_ms = None,
        if_absent = false,
    ))]
    fn delete_edges(
        &self,
        py: Python<'_>,
        namespace: &str,
        edge_ids: Vec<String>,
        if_manifest_epoch: Option<u64>,
        if_doc_id: Option<String>,
        if_updated_at_ms: Option<i64>,
        if_absent: bool,
    ) -> PyResult<PyWriteResult> {
        let cond = parse_write_condition(
            if_manifest_epoch,
            if_doc_id,
            if_updated_at_ms,
            if_absent,
            None,
        )?;
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let res = py
            .allow_threads(move || rt.block_on(eng.delete_edges_if(&ns, edge_ids, cond)))
            .map_err(to_py_err)?;
        Ok(PyWriteResult { inner: res })
    }

    #[pyo3(signature = (namespace, options, consistency = "strong", as_of = None, validity = None))]
    fn expand_graph(
        &self,
        py: Python<'_>,
        namespace: &str,
        options: &Bound<'_, PyAny>,
        consistency: &str,
        as_of: Option<&Bound<'_, PyAny>>,
        validity: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let graph_opts = parse_graph_options(py, Some(options))?.ok_or_else(|| {
            PyValueError::new_err("expand_graph requires a non-None options dict")
        })?;
        let req = GraphExpandRequest {
            options: graph_opts,
            consistency: parse_consistency(consistency)?,
            as_of: parse_snapshot_ref(as_of)?,
            validity: parse_validity_scope(validity)?,
        };
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let resp = py
            .allow_threads(move || rt.block_on(eng.expand_graph(&ns, req)))
            .map_err(to_py_err)?;
        serde_to_py_obj(py, &resp)
    }

    #[pyo3(signature = (namespace, ids, include_vectors = false, consistency = "strong", as_of = None))]
    fn get(
        &self,
        py: Python<'_>,
        namespace: &str,
        ids: Vec<String>,
        include_vectors: bool,
        consistency: &str,
        as_of: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Vec<PyDocument>> {
        let cons = parse_consistency(consistency)?;
        let snap = parse_snapshot_ref(as_of)?;
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let docs = py
            .allow_threads(move || rt.block_on(eng.get_at(&ns, &ids, snap, include_vectors, cons)))
            .map_err(to_py_err)?;
        Ok(docs.into_iter().map(|inner| PyDocument { inner }).collect())
    }

    #[pyo3(signature = (namespace, filter_json = None, consistency = "strong", as_of = None))]
    fn count(
        &self,
        py: Python<'_>,
        namespace: &str,
        filter_json: Option<&str>,
        consistency: &str,
        as_of: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<usize> {
        let filter = parse_filter_json(filter_json)?;
        let cons = parse_consistency(consistency)?;
        let snap = parse_snapshot_ref(as_of)?;
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.count_at(&ns, filter, snap, cons)))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (namespace, consistency = "strong"))]
    fn open_read_snapshot(
        &self,
        py: Python<'_>,
        namespace: &str,
        consistency: &str,
    ) -> PyResult<PyObject> {
        let cons = parse_consistency(consistency)?;
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let snap = py
            .allow_threads(move || rt.block_on(eng.open_read_snapshot(&ns, cons)))
            .map_err(to_py_err)?;
        serde_to_py_obj(py, &snap)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        filter_json = None,
        group_by = Vec::new(),
        metrics = None,
        unwind_list = false,
        limit = 100,
        consistency = "strong",
        as_of = None,
        validity = None,
        guardrails = None,
    ))]
    fn aggregate(
        &self,
        py: Python<'_>,
        namespace: &str,
        filter_json: Option<&str>,
        group_by: Vec<String>,
        metrics: Option<&Bound<'_, PyAny>>,
        unwind_list: bool,
        limit: usize,
        consistency: &str,
        as_of: Option<&Bound<'_, PyAny>>,
        validity: Option<&Bound<'_, PyAny>>,
        guardrails: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyAggregateResponse> {
        let filter = parse_filter_json(filter_json)?;
        let parsed_metrics = parse_agg_metrics(metrics)?;
        let cons = parse_consistency(consistency)?;
        let snap = parse_snapshot_ref(as_of)?;
        let validity_scope = parse_validity_scope(validity)?;
        let gr = parse_guardrails_override(py, guardrails)?;
        let req = AggregateRequest {
            filter,
            expr: None,
            group_by,
            metrics: parsed_metrics,
            unwind_list,
            limit,
            consistency: cons,
            as_of: snap,
            validity: validity_scope,
            guardrails: gr,
        };
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let resp = py
            .allow_threads(move || rt.block_on(eng.aggregate(&ns, req)))
            .map_err(to_py_err)?;
        Ok(PyAggregateResponse { inner: resp })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        filter_json = None,
        after_id = None,
        limit = 1024,
        include_text = true,
        include_vectors = false,
        include_attributes = true,
        columns = None,
        order_by = None,
        consistency = "strong",
        as_of = None,
        snapshot = None,
        validity = None,
        guardrails = None,
    ))]
    fn scan(
        &self,
        py: Python<'_>,
        namespace: &str,
        filter_json: Option<&str>,
        after_id: Option<String>,
        limit: usize,
        include_text: bool,
        include_vectors: bool,
        include_attributes: bool,
        columns: Option<Vec<String>>,
        order_by: Option<&Bound<'_, PyAny>>,
        consistency: &str,
        as_of: Option<&Bound<'_, PyAny>>,
        snapshot: Option<&Bound<'_, PyAny>>,
        validity: Option<&Bound<'_, PyAny>>,
        guardrails: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyScanResponse> {
        let filter = parse_filter_json(filter_json)?;
        let parsed_order = parse_order_by(order_by)?;
        let cons = parse_consistency(consistency)?;
        let snap = parse_snapshot_ref(as_of)?;
        let read_snap = parse_read_snapshot(snapshot)?;
        let validity_scope = parse_validity_scope(validity)?;
        let gr = parse_guardrails_override(py, guardrails)?;
        let req = ScanRequest {
            filter,
            expr: None,
            after_id,
            limit,
            include_text,
            include_vectors,
            include_attributes,
            attribute_projection: columns,
            order_by: parsed_order,
            consistency: cons,
            as_of: snap,
            snapshot: read_snap,
            validity: validity_scope,
            guardrails: gr,
        };
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let resp = py
            .allow_threads(move || rt.block_on(eng.scan(&ns, req)))
            .map_err(to_py_err)?;
        Ok(PyScanResponse { inner: resp })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        filter_json = None,
        batch_size = 2048,
        include_text = true,
        include_vectors = false,
        columns = None,
        consistency = "strong",
    ))]
    fn scan_arrow(
        &self,
        py: Python<'_>,
        namespace: &str,
        filter_json: Option<&str>,
        batch_size: usize,
        include_text: bool,
        include_vectors: bool,
        columns: Option<Vec<String>>,
        consistency: &str,
    ) -> PyResult<PyArrowStream> {
        let filter = parse_filter_json(filter_json)?;
        if kallima_core::is_sys_table_name(namespace) {
            let expr = filter.as_ref().map(Expr::from_filter);
            let tbl = namespace.to_string();
            let eng = self.engine.clone();
            let rt = self.rt.clone();
            let batch = py
                .allow_threads(move || {
                    rt.block_on(eng.query_sys_table(&tbl, expr, Vec::new(), columns, None))
                })
                .map_err(to_py_err)?;
            return Ok(PyArrowStream::from_column_batch(batch));
        }
        let cons = parse_consistency(consistency)?;
        Ok(PyArrowStream::from_namespace_scan(
            self.rt.clone(),
            self.engine.clone(),
            namespace.to_string(),
            filter,
            batch_size,
            include_text,
            include_vectors,
            cons,
            columns,
        ))
    }

    fn branch_namespace(
        &self,
        py: Python<'_>,
        source_namespace: &str,
        target_namespace: &str,
    ) -> PyResult<PyBranchReport> {
        let src = source_namespace.to_string();
        let dst = target_namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let rep = py
            .allow_threads(move || rt.block_on(eng.branch_namespace(&src, &dst)))
            .map_err(to_py_err)?;
        Ok(PyBranchReport { inner: rep })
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
        time_decay_access_boost_beta = 0.0,
        time_decay_importance_boost_gamma = 0.0,
        consistency = "strong",
        include_attributes = true,
        include_vectors = false,
        rerank_exact = true,
        fulltext_mode = "standard",
        phrase_slop = 0,
        fuzzy_distance = 1,
        field_boosts = None,
        include_snippets = false,
        snippet_max_chars = 160,
        as_of = None,
        validity = None,
        record_access = false,
        profile = false,
        timeout_ms = None,
        guardrails = None,
        multi_vectors = None,
        graph = None,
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
        time_decay_access_boost_beta: f64,
        time_decay_importance_boost_gamma: f64,
        consistency: &str,
        include_attributes: bool,
        include_vectors: bool,
        rerank_exact: bool,
        fulltext_mode: &str,
        phrase_slop: u32,
        fuzzy_distance: u8,
        field_boosts: Option<BTreeMap<String, f32>>,
        include_snippets: bool,
        snippet_max_chars: usize,
        as_of: Option<&Bound<'_, PyAny>>,
        validity: Option<&Bound<'_, PyAny>>,
        record_access: bool,
        profile: bool,
        timeout_ms: Option<u64>,
        guardrails: Option<&Bound<'_, PyAny>>,
        multi_vectors: Option<&Bound<'_, PyAny>>,
        graph: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyQueryResponse> {
        let filter = parse_filter_json(filter_json)?;
        let consistency_level = parse_consistency(consistency)?;
        let snap = parse_snapshot_ref(as_of)?;
        let validity_scope = parse_validity_scope(validity)?;
        let gr = parse_guardrails_override(py, guardrails)?;
        let parsed_multi_vectors = parse_multi_vectors(multi_vectors)?;
        let parsed_graph = parse_graph_options(py, graph)?;

        let ft_mode = match fulltext_mode.to_ascii_lowercase().as_str() {
            "standard" => TextMatchMode::Standard,
            "phrase" => TextMatchMode::Phrase { slop: phrase_slop },
            "prefix" => TextMatchMode::Prefix,
            "fuzzy" => TextMatchMode::Fuzzy {
                distance: fuzzy_distance,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "fulltext_mode must be 'standard', 'phrase', 'prefix', or 'fuzzy', got '{other}'"
                )));
            }
        };

        let time_decay = time_decay_half_life_secs.map(|hl| TimeDecayConfig {
            half_life_secs: hl,
            weight: time_decay_weight,
            access_boost_beta: time_decay_access_boost_beta,
            importance_boost_gamma: time_decay_importance_boost_gamma,
        });

        let req = QueryRequest {
            text,
            vector,
            multi_vectors: parsed_multi_vectors,
            graph: parsed_graph,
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
            rerank_exact,
            fulltext_options: FullTextOptions {
                mode: ft_mode,
                field_boosts: field_boosts.unwrap_or_default(),
                include_snippets,
                snippet_max_chars,
            },
            as_of: snap,
            validity: validity_scope,
            record_access,
            profile,
            timeout_ms,
            guardrails: gr,
        };

        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let resp = py
            .allow_threads(move || rt.block_on(eng.query(&ns, req)))
            .map_err(to_py_err)?;
        Ok(PyQueryResponse { inner: resp })
    }

    #[pyo3(signature = (namespace, force_full = false))]
    fn compact(
        &self,
        py: Python<'_>,
        namespace: &str,
        force_full: bool,
    ) -> PyResult<PyCompactionReport> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let rep = py
            .allow_threads(move || {
                if force_full {
                    rt.block_on(eng.compact_full(&ns))
                } else {
                    rt.block_on(eng.compact(&ns))
                }
            })
            .map_err(to_py_err)?;
        Ok(PyCompactionReport { inner: rep })
    }

    #[pyo3(signature = (namespace, *, max_rows, max_bytes))]
    fn compact_bounded(
        &self,
        py: Python<'_>,
        namespace: &str,
        max_rows: usize,
        max_bytes: u64,
    ) -> PyResult<PyCompactionReport> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let rep = py
            .allow_threads(move || rt.block_on(eng.compact_bounded(&ns, max_rows, max_bytes)))
            .map_err(to_py_err)?;
        Ok(PyCompactionReport { inner: rep })
    }

    #[pyo3(signature = (namespace, min_age_secs = 3600))]
    fn sweep_orphans(
        &self,
        py: Python<'_>,
        namespace: &str,
        min_age_secs: u64,
    ) -> PyResult<PyOrphanSweepReport> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let rep = py
            .allow_threads(move || rt.block_on(eng.sweep_orphans(&ns, min_age_secs)))
            .map_err(to_py_err)?;
        Ok(PyOrphanSweepReport { inner: rep })
    }

    #[pyo3(signature = (min_age_secs = 3600))]
    fn sweep_all_orphans(
        &self,
        py: Python<'_>,
        min_age_secs: u64,
    ) -> PyResult<PyOrphanSweepReport> {
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let rep = py
            .allow_threads(move || rt.block_on(eng.sweep_all_orphans(min_age_secs)))
            .map_err(to_py_err)?;
        Ok(PyOrphanSweepReport { inner: rep })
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

    /// Graceful shutdown: stops background tasks and drains queued group-commit writes.
    /// Idempotent; later writes raise `KallimaError` (`EngineClosed`).
    fn shutdown(&self, py: Python<'_>) {
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.shutdown()));
    }

    fn is_shutdown(&self) -> bool {
        self.engine.is_shutdown()
    }

    fn metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = self.engine.metrics();
        let root = PyDict::new(py);

        let cache = PyDict::new(py);
        cache.set_item("hot_namespaces", m.cache.hot_namespaces)?;
        cache.set_item("warm_namespaces", m.cache.warm_namespaces)?;
        cache.set_item("disk_cache_bytes", m.cache.disk_cache_bytes)?;
        cache.set_item("disk_reserved_bytes", m.cache.disk_reserved_bytes)?;
        cache.set_item("disk_peak_bytes", m.cache.disk_peak_bytes)?;
        cache.set_item("disk_rejections", m.cache.disk_rejections)?;
        cache.set_item("disk_recovered_temps", m.cache.disk_recovered_temps)?;
        cache.set_item("delta_heap_bytes", m.cache.delta_heap_bytes)?;
        cache.set_item("hits_hot", m.cache.hits_hot)?;
        cache.set_item("hits_warm", m.cache.hits_warm)?;
        cache.set_item("hits_cold", m.cache.hits_cold)?;
        cache.set_item("hot_evictions", m.cache.hot_evictions)?;
        cache.set_item("disk_evictions", m.cache.disk_evictions)?;
        cache.set_item("disk_block_evictions", m.cache.disk_block_evictions)?;

        let storage = PyDict::new(py);
        storage.set_item("gets", m.storage.gets)?;
        storage.set_item("range_gets", m.storage.range_gets)?;
        storage.set_item("bytes_downloaded", m.storage.bytes_downloaded)?;
        storage.set_item("puts", m.storage.puts)?;
        storage.set_item("lists", m.storage.lists)?;
        storage.set_item("deletes", m.storage.deletes)?;
        storage.set_item("conditional_conflicts", m.storage.conditional_conflicts)?;
        storage.set_item("retries", m.storage.retries)?;
        storage.set_item("bg_io_ops", m.storage.bg_io_ops)?;
        storage.set_item("range_dedup_hits", m.storage.range_dedup_hits)?;
        storage.set_item("peak_parallel_ranges", m.storage.peak_parallel_ranges)?;
        storage.set_item("hedged_reads", m.storage.hedged_reads)?;
        storage.set_item("bg_throttled_us", m.storage.bg_throttled_us)?;

        root.set_item("simd_isa", kallima_core::simd::active_simd_isa())?;
        root.set_item("cache", cache)?;
        root.set_item("storage", storage)?;
        root.set_item("compactions_completed", m.compactions_completed)?;
        root.set_item("compaction_conflicts", m.compaction_conflicts)?;
        root.set_item("ttl_purged_docs", m.ttl_purged_docs)?;
        root.set_item("group_commit_batches", m.group_commit_batches)?;
        root.set_item(
            "group_commit_coalesced_requests",
            m.group_commit_coalesced_requests,
        )?;
        root.set_item("backpressure_stalls", m.backpressure_stalls)?;
        root.set_item("auto_compactions_triggered", m.auto_compactions_triggered)?;
        root.set_item("auto_orphan_sweeps", m.auto_orphan_sweeps)?;
        root.set_item("io_retries", m.io_retries)?;
        root.set_item("pending_group_commit_writes", m.pending_group_commit_writes)?;
        root.set_item("quota_rejections", m.quota_rejections)?;
        root.set_item("usage_tracked_namespaces", m.usage_tracked_namespaces)?;
        root.set_item("io_range_dedup_hits", m.io_range_dedup_hits)?;
        root.set_item("io_hedged_reads", m.io_hedged_reads)?;
        root.set_item("memory_used_bytes", m.memory_used_bytes)?;
        root.set_item("memory_budget_bytes", m.memory_budget_bytes)?;
        root.set_item("memory_evictions", m.memory_evictions)?;
        root.set_item("block_cache_hits", m.block_cache_hits)?;
        root.set_item("block_cache_misses", m.block_cache_misses)?;
        root.set_item("disk_block_evictions", m.disk_block_evictions)?;
        Ok(root)
    }

    fn render_prometheus_text(&self) -> String {
        self.engine.render_prometheus_text()
    }

    fn memory_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let stats = self.engine.memory_stats();
        serde_to_py_obj(py, &stats)
    }

    fn executor_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let stats = self.engine.executor_stats();
        serde_to_py_obj(py, &stats)
    }

    fn block_cache_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        let stats = self.engine.block_cache_stats();
        serde_to_py_obj(py, &stats)
    }

    fn slow_queries(&self, py: Python<'_>) -> PyResult<PyObject> {
        let queries = self.engine.slow_queries();
        serde_to_py_obj(py, &queries)
    }

    fn heatmap_metrics(&self) -> Vec<String> {
        self.engine
            .heatmap_metrics()
            .into_iter()
            .map(str::to_string)
            .collect()
    }

    #[pyo3(signature = (metric = "query_e2e_hot", format = "json"))]
    fn latency_heatmap(&self, py: Python<'_>, metric: &str, format: &str) -> PyResult<PyObject> {
        match format.to_ascii_lowercase().as_str() {
            "json" | "dict" => {
                let snap = self.engine.latency_heatmap(metric).ok_or_else(|| {
                    PyValueError::new_err(format!("unknown latency heatmap metric '{metric}'"))
                })?;
                serde_to_py_obj(py, &snap)
            }
            "ascii" => {
                let s = self.engine.latency_heatmap_ascii(metric).ok_or_else(|| {
                    PyValueError::new_err(format!("unknown latency heatmap metric '{metric}'"))
                })?;
                Ok(s.into_pyobject(py)?.into_any().unbind())
            }
            "html" => {
                let s = self.engine.latency_heatmap_html(metric).ok_or_else(|| {
                    PyValueError::new_err(format!("unknown latency heatmap metric '{metric}'"))
                })?;
                Ok(s.into_pyobject(py)?.into_any().unbind())
            }
            other => Err(PyValueError::new_err(format!(
                "latency_heatmap format must be 'json', 'ascii', or 'html', got '{other}'"
            ))),
        }
    }

    #[pyo3(signature = (
        namespace,
        max_docs = None,
        max_storage_bytes = None,
        max_wal_pending_bytes = None,
        max_qps = None,
        max_egress_bytes_per_min = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn set_namespace_quota(
        &self,
        py: Python<'_>,
        namespace: &str,
        max_docs: Option<u64>,
        max_storage_bytes: Option<u64>,
        max_wal_pending_bytes: Option<u64>,
        max_qps: Option<u32>,
        max_egress_bytes_per_min: Option<u64>,
    ) -> PyResult<u64> {
        let q = NamespaceQuota {
            max_docs,
            max_storage_bytes,
            max_wal_pending_bytes,
            max_qps,
            max_egress_bytes_per_min,
        };
        let quota_opt = if q.is_empty() { None } else { Some(q) };
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.set_namespace_quota(&ns, quota_opt)))
            .map_err(to_py_err)
    }

    fn get_namespace_quota<'py>(
        &self,
        py: Python<'py>,
        namespace: &str,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let opt = py
            .allow_threads(move || rt.block_on(eng.get_namespace_quota(&ns)))
            .map_err(to_py_err)?;
        match opt {
            None => Ok(None),
            Some(q) => {
                let d = PyDict::new(py);
                d.set_item("max_docs", q.max_docs)?;
                d.set_item("max_storage_bytes", q.max_storage_bytes)?;
                d.set_item("max_wal_pending_bytes", q.max_wal_pending_bytes)?;
                d.set_item("max_qps", q.max_qps)?;
                d.set_item("max_egress_bytes_per_min", q.max_egress_bytes_per_min)?;
                Ok(Some(d))
            }
        }
    }

    fn namespace_usage<'py>(
        &self,
        py: Python<'py>,
        namespace: &str,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        match self.engine.namespace_usage(namespace) {
            None => Ok(None),
            Some(u) => Ok(Some(usage_to_py_dict(py, &u)?)),
        }
    }

    fn all_active_usage<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let snaps = self.engine.all_active_usage();
        let list = PyList::empty(py);
        for s in snaps {
            list.append(usage_to_py_dict(py, &s)?)?;
        }
        Ok(list)
    }

    fn drain_usage_events<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let snaps = self.engine.drain_usage_events();
        let list = PyList::empty(py);
        for s in snaps {
            list.append(usage_to_py_dict(py, &s)?)?;
        }
        Ok(list)
    }

    #[pyo3(signature = (namespace, verify_checksums = true, detect_orphans = true))]
    fn verify_namespace<'py>(
        &self,
        py: Python<'py>,
        namespace: &str,
        verify_checksums: bool,
        detect_orphans: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let opts = VerifyOptions {
            verify_checksums,
            detect_orphans,
        };
        let rep = py
            .allow_threads(move || rt.block_on(eng.verify_namespace(&ns, opts)))
            .map_err(to_py_err)?;

        let d = PyDict::new(py);
        d.set_item("namespace", &rep.namespace)?;
        d.set_item("healthy", rep.healthy)?;
        d.set_item("manifest_epoch", rep.manifest_epoch)?;
        d.set_item("checked_segments", rep.checked_segments)?;
        d.set_item("checked_wals", rep.checked_wals)?;
        d.set_item("checked_del_bitmaps", rep.checked_del_bitmaps)?;
        d.set_item("orphan_objects", &rep.orphan_objects)?;
        let issues_json = serde_json::to_string(&rep.issues)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        let json_mod = py.import("json")?;
        let issues_obj = json_mod.call_method1("loads", (issues_json,))?;
        d.set_item("issues", issues_obj)?;
        Ok(d)
    }

    #[pyo3(signature = (namespace, name, ttl_secs = None))]
    fn pin_snapshot<'py>(
        &self,
        py: Python<'py>,
        namespace: &str,
        name: &str,
        ttl_secs: Option<u64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ns = namespace.to_string();
        let tag = name.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let snap = py
            .allow_threads(move || rt.block_on(eng.pin_snapshot(&ns, &tag, ttl_secs)))
            .map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("name", &snap.name)?;
        d.set_item("epoch", snap.epoch)?;
        d.set_item("created_at_ms", snap.created_at_ms)?;
        d.set_item("expires_at_ms", snap.expires_at_ms)?;
        Ok(d)
    }

    fn unpin_snapshot(&self, py: Python<'_>, namespace: &str, name: &str) -> PyResult<bool> {
        let ns = namespace.to_string();
        let tag = name.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.unpin_snapshot(&ns, &tag)))
            .map_err(to_py_err)
    }

    fn list_snapshots<'py>(
        &self,
        py: Python<'py>,
        namespace: &str,
    ) -> PyResult<Bound<'py, PyList>> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let snaps = py
            .allow_threads(move || rt.block_on(eng.list_snapshots(&ns)))
            .map_err(to_py_err)?;
        let list = PyList::empty(py);
        for s in snaps {
            let d = PyDict::new(py);
            d.set_item("epoch", s.epoch)?;
            d.set_item("updated_at_ms", s.updated_at_ms)?;
            d.set_item("live_docs", s.live_docs)?;
            d.set_item("segment_count", s.segment_count)?;
            d.set_item("total_segment_bytes", s.total_segment_bytes)?;
            d.set_item("pinned_names", &s.pinned_names)?;
            list.append(d)?;
        }
        Ok(list)
    }

    fn restore_namespace<'py>(
        &self,
        py: Python<'py>,
        namespace: &str,
        target: &Bound<'_, PyAny>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let snap = parse_snapshot_ref(Some(target))?.ok_or_else(|| {
            PyValueError::new_err("restore target cannot be None; pass epoch int, tag str, or dict")
        })?;
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let m = py
            .allow_threads(move || rt.block_on(eng.restore_namespace(&ns, snap)))
            .map_err(to_py_err)?;
        let d = PyDict::new(py);
        d.set_item("namespace", &m.namespace_id)?;
        d.set_item("epoch", m.epoch)?;
        d.set_item("compacted_wal_seq", m.compacted_wal_seq)?;
        d.set_item("live_docs", m.total_live_docs())?;
        d.set_item("segment_count", m.segments.len())?;
        d.set_item("updated_at_ms", m.updated_at_ms)?;
        Ok(d)
    }

    #[pyo3(signature = (namespace, retention_ms = None))]
    fn set_namespace_retention(
        &self,
        py: Python<'_>,
        namespace: &str,
        retention_ms: Option<i64>,
    ) -> PyResult<u64> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.set_namespace_retention(&ns, retention_ms)))
            .map_err(to_py_err)
    }

    fn get_namespace_retention(&self, py: Python<'_>, namespace: &str) -> PyResult<Option<i64>> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.get_namespace_retention(&ns)))
            .map_err(to_py_err)
    }

    #[pyo3(signature = (namespace, schema = None))]
    fn set_namespace_schema(
        &self,
        py: Python<'_>,
        namespace: &str,
        schema: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<u64> {
        let parsed = parse_schema_dict(schema)?;
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.set_namespace_schema(&ns, parsed)))
            .map_err(to_py_err)
    }

    fn get_namespace_schema<'py>(
        &self,
        py: Python<'py>,
        namespace: &str,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let opt = py
            .allow_threads(move || rt.block_on(eng.get_namespace_schema(&ns)))
            .map_err(to_py_err)?;
        match opt {
            None => Ok(None),
            Some(s) => Ok(Some(schema_to_py_dict(py, &s)?)),
        }
    }

    #[pyo3(signature = (namespace, name, field_type, nullable = true, default_value = None))]
    fn add_column(
        &self,
        py: Python<'_>,
        namespace: &str,
        name: &str,
        field_type: &str,
        nullable: bool,
        default_value: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<u64> {
        let ft = parse_field_type_str(field_type)?;
        let def = match default_value {
            Some(v) if !v.is_none() => Some(extract_attr_value(v)?),
            _ => None,
        };
        let spec = FieldSpec {
            field_type: ft,
            nullable,
            default_value: def,
        };
        let ns = namespace.to_string();
        let col = name.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.add_column(&ns, &col, spec)))
            .map_err(to_py_err)
    }

    fn rename_column(
        &self,
        py: Python<'_>,
        namespace: &str,
        old_name: &str,
        new_name: &str,
    ) -> PyResult<u64> {
        let ns = namespace.to_string();
        let old_c = old_name.to_string();
        let new_c = new_name.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.rename_column(&ns, &old_c, &new_c)))
            .map_err(to_py_err)
    }

    fn drop_column(&self, py: Python<'_>, namespace: &str, name: &str) -> PyResult<u64> {
        let ns = namespace.to_string();
        let col = name.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.drop_column(&ns, &col)))
            .map_err(to_py_err)
    }

    fn column_catalog(&self, py: Python<'_>, namespace: &str) -> PyResult<PyObject> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let cat = py
            .allow_threads(move || rt.block_on(eng.get_column_catalog(&ns)))
            .map_err(to_py_err)?;
        serde_to_py_obj(py, &cat)
    }

    fn sys_tables(&self) -> Vec<String> {
        KallimaEngine::sys_table_names()
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    }

    #[pyo3(signature = (
        table,
        filter_json = None,
        order_by = None,
        columns = None,
        limit = None,
    ))]
    fn sys_table(
        &self,
        py: Python<'_>,
        table: &str,
        filter_json: Option<&str>,
        order_by: Option<&Bound<'_, PyAny>>,
        columns: Option<Vec<String>>,
        limit: Option<usize>,
    ) -> PyResult<PyTableBatch> {
        let filter = parse_filter_json(filter_json)?;
        let expr = filter.as_ref().map(Expr::from_filter);
        let parsed_order = parse_order_by(order_by)?;
        let tbl = table.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let batch = py
            .allow_threads(move || {
                rt.block_on(eng.query_sys_table(&tbl, expr, parsed_order, columns, limit))
            })
            .map_err(to_py_err)?;
        Ok(PyTableBatch { inner: batch })
    }

    fn circuit_breaker_stats(&self, py: Python<'_>) -> PyResult<PyObject> {
        serde_to_py_obj(py, &self.engine.circuit_breaker_stats())
    }

    #[pyo3(signature = (fanout, guardrails = None))]
    fn check_multi_query_fanout(
        &self,
        py: Python<'_>,
        fanout: usize,
        guardrails: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let gr = parse_guardrails_override(py, guardrails)?;
        self.engine
            .check_multi_query_fanout(fanout, gr.as_ref())
            .map_err(to_py_err)
    }

    fn table_stats(&self, py: Python<'_>, namespace: &str) -> PyResult<PyObject> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let stats = py
            .allow_threads(move || rt.block_on(eng.table_stats(&ns)))
            .map_err(to_py_err)?;
        serde_to_py_obj(py, &stats)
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
        time_decay_access_boost_beta = 0.0,
        time_decay_importance_boost_gamma = 0.0,
        consistency = "strong",
        include_attributes = true,
        include_vectors = false,
        rerank_exact = true,
        fulltext_mode = "standard",
        phrase_slop = 0,
        fuzzy_distance = 1,
        field_boosts = None,
        include_snippets = false,
        snippet_max_chars = 160,
        as_of = None,
        validity = None,
        record_access = false,
        timeout_ms = None,
        guardrails = None,
        analyze = false,
        multi_vectors = None,
        graph = None,
    ))]
    fn explain(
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
        time_decay_access_boost_beta: f64,
        time_decay_importance_boost_gamma: f64,
        consistency: &str,
        include_attributes: bool,
        include_vectors: bool,
        rerank_exact: bool,
        fulltext_mode: &str,
        phrase_slop: u32,
        fuzzy_distance: u8,
        field_boosts: Option<BTreeMap<String, f32>>,
        include_snippets: bool,
        snippet_max_chars: usize,
        as_of: Option<&Bound<'_, PyAny>>,
        validity: Option<&Bound<'_, PyAny>>,
        record_access: bool,
        timeout_ms: Option<u64>,
        guardrails: Option<&Bound<'_, PyAny>>,
        analyze: bool,
        multi_vectors: Option<&Bound<'_, PyAny>>,
        graph: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let filter = parse_filter_json(filter_json)?;
        let consistency_level = parse_consistency(consistency)?;
        let snap = parse_snapshot_ref(as_of)?;
        let validity_scope = parse_validity_scope(validity)?;
        let gr = parse_guardrails_override(py, guardrails)?;
        let parsed_multi_vectors = parse_multi_vectors(multi_vectors)?;
        let parsed_graph = parse_graph_options(py, graph)?;

        let ft_mode = match fulltext_mode.to_ascii_lowercase().as_str() {
            "standard" => TextMatchMode::Standard,
            "phrase" => TextMatchMode::Phrase { slop: phrase_slop },
            "prefix" => TextMatchMode::Prefix,
            "fuzzy" => TextMatchMode::Fuzzy {
                distance: fuzzy_distance,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "fulltext_mode must be 'standard', 'phrase', 'prefix', or 'fuzzy', got '{other}'"
                )));
            }
        };

        let time_decay = time_decay_half_life_secs.map(|hl| TimeDecayConfig {
            half_life_secs: hl,
            weight: time_decay_weight,
            access_boost_beta: time_decay_access_boost_beta,
            importance_boost_gamma: time_decay_importance_boost_gamma,
        });

        let req = QueryRequest {
            text,
            vector,
            multi_vectors: parsed_multi_vectors,
            graph: parsed_graph,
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
            rerank_exact,
            fulltext_options: FullTextOptions {
                mode: ft_mode,
                field_boosts: field_boosts.unwrap_or_default(),
                include_snippets,
                snippet_max_chars,
            },
            as_of: snap,
            validity: validity_scope,
            record_access,
            profile: analyze,
            timeout_ms,
            guardrails: gr,
        };

        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let report = py
            .allow_threads(move || rt.block_on(eng.explain(&ns, req, analyze)))
            .map_err(to_py_err)?;
        serde_to_py_obj(py, &report)
    }

    #[pyo3(signature = (namespace, mode = "vector_coarse"))]
    fn warm_namespace(&self, py: Python<'_>, namespace: &str, mode: &str) -> PyResult<PyObject> {
        let warm_mode = match mode.trim().to_ascii_lowercase().as_str() {
            "metadata_only" | "metadata" => WarmMode::MetadataOnly,
            "vector_coarse" | "coarse" => WarmMode::VectorCoarse,
            "full" => WarmMode::Full,
            other => {
                return Err(PyValueError::new_err(format!(
                    "warm mode must be 'metadata_only', 'vector_coarse', or 'full', got '{other}'"
                )));
            }
        };
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let report = py
            .allow_threads(move || rt.block_on(eng.warm_namespace(&ns, warm_mode)))
            .map_err(to_py_err)?;
        serde_to_py_obj(py, &report)
    }

    fn pin_namespace(&self, py: Python<'_>, namespace: &str) -> PyResult<bool> {
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        py.allow_threads(move || rt.block_on(eng.pin_namespace(&ns)))
            .map_err(to_py_err)
    }

    fn unpin_namespace(&self, namespace: &str) -> PyResult<bool> {
        self.engine.unpin_namespace(namespace).map_err(to_py_err)
    }

    fn pinned_namespaces(&self) -> Vec<String> {
        self.engine.pinned_namespaces()
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        targets_json,
        text = None,
        vector = None,
        top_k = 10,
        filter_json = None,
        per_namespace_top_k = None,
        rrf_k = 60.0,
        max_concurrency = 8,
        bm25_weight = 1.0,
        vector_weight = 1.0,
        time_decay_half_life_secs = None,
        time_decay_weight = 0.35,
        time_decay_access_boost_beta = 0.0,
        time_decay_importance_boost_gamma = 0.0,
        consistency = "strong",
        include_attributes = true,
        include_vectors = false,
        rerank_exact = true,
        fulltext_mode = "standard",
        phrase_slop = 0,
        fuzzy_distance = 1,
        field_boosts = None,
        include_snippets = false,
        snippet_max_chars = 160,
        validity = None,
        record_access = false,
        skip_missing = false,
        timeout_ms = None,
        guardrails = None,
        multi_vectors = None,
        graph = None,
    ))]
    fn multi_query(
        &self,
        py: Python<'_>,
        targets_json: &str,
        text: Option<String>,
        vector: Option<Vec<f32>>,
        top_k: usize,
        filter_json: Option<&str>,
        per_namespace_top_k: Option<usize>,
        rrf_k: f32,
        max_concurrency: usize,
        bm25_weight: f32,
        vector_weight: f32,
        time_decay_half_life_secs: Option<f64>,
        time_decay_weight: f64,
        time_decay_access_boost_beta: f64,
        time_decay_importance_boost_gamma: f64,
        consistency: &str,
        include_attributes: bool,
        include_vectors: bool,
        rerank_exact: bool,
        fulltext_mode: &str,
        phrase_slop: u32,
        fuzzy_distance: u8,
        field_boosts: Option<BTreeMap<String, f32>>,
        include_snippets: bool,
        snippet_max_chars: usize,
        validity: Option<&Bound<'_, PyAny>>,
        record_access: bool,
        skip_missing: bool,
        timeout_ms: Option<u64>,
        guardrails: Option<&Bound<'_, PyAny>>,
        multi_vectors: Option<&Bound<'_, PyAny>>,
        graph: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyObject> {
        let targets: Vec<MultiQueryTarget> = serde_json::from_str(targets_json)
            .map_err(|e| PyValueError::new_err(format!("invalid multi_query targets JSON: {e}")))?;
        let filter = parse_filter_json(filter_json)?;
        let consistency_level = parse_consistency(consistency)?;
        let validity_scope = parse_validity_scope(validity)?;
        let gr = parse_guardrails_override(py, guardrails)?;
        let parsed_multi_vectors = parse_multi_vectors(multi_vectors)?;
        let parsed_graph = parse_graph_options(py, graph)?;

        let ft_mode = match fulltext_mode.to_ascii_lowercase().as_str() {
            "standard" => TextMatchMode::Standard,
            "phrase" => TextMatchMode::Phrase { slop: phrase_slop },
            "prefix" => TextMatchMode::Prefix,
            "fuzzy" => TextMatchMode::Fuzzy {
                distance: fuzzy_distance,
            },
            other => {
                return Err(PyValueError::new_err(format!(
                    "fulltext_mode must be 'standard', 'phrase', 'prefix', or 'fuzzy', got '{other}'"
                )));
            }
        };

        let time_decay = time_decay_half_life_secs.map(|hl| TimeDecayConfig {
            half_life_secs: hl,
            weight: time_decay_weight,
            access_boost_beta: time_decay_access_boost_beta,
            importance_boost_gamma: time_decay_importance_boost_gamma,
        });

        let req = MultiQueryRequest {
            targets,
            text,
            vector,
            multi_vectors: parsed_multi_vectors,
            graph: parsed_graph,
            filter,
            top_k,
            per_namespace_top_k,
            rrf_k,
            max_concurrency,
            rrf: RrfConfig {
                k: rrf_k,
                bm25_weight,
                vector_weight,
            },
            time_decay,
            consistency: consistency_level,
            include_attributes,
            include_vectors,
            rerank_exact,
            fulltext_options: FullTextOptions {
                mode: ft_mode,
                field_boosts: field_boosts.unwrap_or_default(),
                include_snippets,
                snippet_max_chars,
            },
            validity: validity_scope,
            record_access,
            skip_missing,
            timeout_ms,
            guardrails: gr,
        };

        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let resp = py
            .allow_threads(move || rt.block_on(eng.multi_query(req)))
            .map_err(to_py_err)?;
        serde_to_py_obj(py, &resp)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        old_id,
        new_doc,
        effective_at_ms = None,
        idempotency_key = None,
        if_manifest_epoch = None,
        if_doc_id = None,
        if_updated_at_ms = None,
        if_absent = false,
    ))]
    fn supersede(
        &self,
        py: Python<'_>,
        namespace: &str,
        old_id: &str,
        new_doc: &Bound<'_, PyAny>,
        effective_at_ms: Option<i64>,
        idempotency_key: Option<String>,
        if_manifest_epoch: Option<u64>,
        if_doc_id: Option<String>,
        if_updated_at_ms: Option<i64>,
        if_absent: bool,
    ) -> PyResult<PyObject> {
        let parsed_new = extract_upsert_doc(new_doc)?;
        let cond = parse_write_condition(
            if_manifest_epoch,
            if_doc_id,
            if_updated_at_ms,
            if_absent,
            Some(old_id),
        )?;
        let req = SupersedeRequest {
            old_id: old_id.to_string(),
            new_doc: parsed_new,
            effective_at_ms,
            idempotency_key,
        };
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let res = py
            .allow_threads(move || rt.block_on(eng.supersede_if(&ns, req, cond)))
            .map_err(to_py_err)?;
        serde_to_py_obj(py, &res)
    }

    #[pyo3(signature = (namespace, doc_id, consistency = "strong"))]
    fn lineage<'py>(
        &self,
        py: Python<'py>,
        namespace: &str,
        doc_id: &str,
        consistency: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let cons = parse_consistency(consistency)?;
        let ns = namespace.to_string();
        let did = doc_id.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let chain = py
            .allow_threads(move || rt.block_on(eng.lineage(&ns, &did, cons)))
            .map_err(to_py_err)?;
        let root = PyDict::new(py);
        root.set_item("namespace", &chain.namespace)?;
        root.set_item("requested_id", &chain.requested_id)?;
        let entries = PyList::empty(py);
        for entry in chain.entries {
            let ed = PyDict::new(py);
            ed.set_item("doc", (PyDocument { inner: entry.doc }).to_dict(py)?)?;
            ed.set_item("is_head", entry.is_head)?;
            ed.set_item("depth_from_root", entry.depth_from_root)?;
            entries.append(ed)?;
        }
        root.set_item("entries", entries)?;
        Ok(root)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        filter_json = None,
        expr_json = None,
        validity = None,
        limit = 10_000,
        if_manifest_epoch = None,
        if_doc_id = None,
        if_updated_at_ms = None,
        if_absent = false,
        dry_run = false,
    ))]
    fn delete_where(
        &self,
        py: Python<'_>,
        namespace: &str,
        filter_json: Option<&str>,
        expr_json: Option<&str>,
        validity: Option<&Bound<'_, PyAny>>,
        limit: usize,
        if_manifest_epoch: Option<u64>,
        if_doc_id: Option<String>,
        if_updated_at_ms: Option<i64>,
        if_absent: bool,
        dry_run: bool,
    ) -> PyResult<PyObject> {
        let predicate = parse_predicate_expr(filter_json, expr_json)?;
        let validity_scope = parse_validity_scope(validity)?;
        let condition = parse_write_condition(
            if_manifest_epoch,
            if_doc_id,
            if_updated_at_ms,
            if_absent,
            None,
        )?;
        let req = DeleteWhereRequest {
            predicate,
            validity: validity_scope,
            limit,
            condition,
            dry_run,
        };
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let rep = py
            .allow_threads(move || rt.block_on(eng.delete_where(&ns, req)))
            .map_err(to_py_err)?;
        serde_to_py_obj(py, &rep)
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        namespace,
        filter_json = None,
        expr_json = None,
        text = None,
        attributes = None,
        unset = None,
        ttl_secs = None,
        clear_ttl = false,
        valid_from_ms = None,
        valid_until_ms = None,
        importance = None,
        validity = None,
        limit = 10_000,
        if_manifest_epoch = None,
        if_doc_id = None,
        if_updated_at_ms = None,
        if_absent = false,
        dry_run = false,
    ))]
    fn patch_where(
        &self,
        py: Python<'_>,
        namespace: &str,
        filter_json: Option<&str>,
        expr_json: Option<&str>,
        text: Option<String>,
        attributes: Option<&Bound<'_, PyAny>>,
        unset: Option<Vec<String>>,
        ttl_secs: Option<&Bound<'_, PyAny>>,
        clear_ttl: bool,
        valid_from_ms: Option<i64>,
        valid_until_ms: Option<i64>,
        importance: Option<f32>,
        validity: Option<&Bound<'_, PyAny>>,
        limit: usize,
        if_manifest_epoch: Option<u64>,
        if_doc_id: Option<String>,
        if_updated_at_ms: Option<i64>,
        if_absent: bool,
        dry_run: bool,
    ) -> PyResult<PyObject> {
        let predicate = parse_predicate_expr(filter_json, expr_json)?;
        let validity_scope = parse_validity_scope(validity)?;
        let condition = parse_write_condition(
            if_manifest_epoch,
            if_doc_id,
            if_updated_at_ms,
            if_absent,
            None,
        )?;
        let set_attributes = match attributes {
            Some(v) if !v.is_none() => {
                let ad = v
                    .downcast::<PyDict>()
                    .map_err(|_| PyTypeError::new_err("patch_where 'attributes' must be a dict"))?;
                extract_attr_dict(ad)?
            }
            _ => BTreeMap::new(),
        };
        let ttl = if clear_ttl {
            PatchTtl::Clear
        } else if let Some(v) = ttl_secs {
            if v.is_none() {
                PatchTtl::Keep
            } else if let Ok(s) = v.extract::<String>() {
                if s.eq_ignore_ascii_case("clear") {
                    PatchTtl::Clear
                } else {
                    return Err(PyValueError::new_err(
                        "patch_where ttl_secs string must be 'clear' or an integer",
                    ));
                }
            } else {
                let secs: u64 = v.extract()?;
                if secs == 0 {
                    PatchTtl::Clear
                } else {
                    PatchTtl::SetSecs(secs)
                }
            }
        } else {
            PatchTtl::Keep
        };
        let req = PatchWhereRequest {
            predicate,
            validity: validity_scope,
            text,
            set_attributes,
            unset_attributes: unset.unwrap_or_default(),
            ttl,
            valid_from_ms,
            valid_until_ms,
            importance,
            limit,
            condition,
            dry_run,
        };
        let ns = namespace.to_string();
        let eng = self.engine.clone();
        let rt = self.rt.clone();
        let rep = py
            .allow_threads(move || rt.block_on(eng.patch_where(&ns, req)))
            .map_err(to_py_err)?;
        serde_to_py_obj(py, &rep)
    }

    #[pyo3(signature = (namespace, key_id, key_hex))]
    fn set_tenant_key(&self, namespace: &str, key_id: &str, key_hex: &str) -> PyResult<u32> {
        let key = kallima_core::parse_hex_key_32(key_hex).map_err(to_py_err)?;
        self.engine
            .set_tenant_key(namespace, key_id, key)
            .map_err(to_py_err)
    }

    #[pyo3(signature = (namespace))]
    fn revoke_tenant_key(&self, namespace: &str) -> PyResult<bool> {
        self.engine.revoke_tenant_key(namespace).map_err(to_py_err)
    }
}

fn serde_to_py_obj<T: serde::Serialize>(py: Python<'_>, value: &T) -> PyResult<PyObject> {
    let raw = serde_json::to_string(value).map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let json_mod = py.import("json")?;
    Ok(json_mod.call_method1("loads", (raw,))?.unbind())
}

fn usage_to_py_dict<'py>(
    py: Python<'py>,
    u: &NamespaceUsageSnapshot,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("namespace", &u.namespace)?;
    d.set_item("read_queries", u.read_queries)?;
    d.set_item("write_ops", u.write_ops)?;
    d.set_item("rows_scanned", u.rows_scanned)?;
    d.set_item("storage_bytes", u.storage_bytes)?;
    d.set_item("oss_egress_bytes", u.oss_egress_bytes)?;
    d.set_item("hot_hits", u.hot_hits)?;
    d.set_item("warm_hits", u.warm_hits)?;
    d.set_item("cold_hits", u.cold_hits)?;
    Ok(d)
}

#[pymodule]
fn _kallima(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add(
        "QuotaExceededError",
        m.py().get_type::<QuotaExceededError>(),
    )?;
    m.add(
        "PreconditionFailedError",
        m.py().get_type::<PreconditionFailedError>(),
    )?;
    m.add(
        "SnapshotExpiredError",
        m.py().get_type::<SnapshotExpiredError>(),
    )?;
    m.add(
        "ResourceExhaustedError",
        m.py().get_type::<ResourceExhaustedError>(),
    )?;
    m.add(
        "DeadlineExceededError",
        m.py().get_type::<DeadlineExceededError>(),
    )?;
    m.add(
        "CircuitBreakerTrippedError",
        m.py().get_type::<CircuitBreakerTrippedError>(),
    )?;
    m.add_class::<NativeEngine>()?;
    m.add_class::<PyDocument>()?;
    m.add_class::<PyScoredDoc>()?;
    m.add_class::<PyQueryResponse>()?;
    m.add_class::<PyScanResponse>()?;
    m.add_class::<PyAggregateResponse>()?;
    m.add_class::<PyTableBatch>()?;
    m.add_class::<PyBranchReport>()?;
    m.add_class::<PyWriteResult>()?;
    m.add_class::<PyCompactionReport>()?;
    m.add_class::<PyOrphanSweepReport>()?;
    m.add_class::<PyArrowStream>()?;
    Ok(())
}
