"""Kallima — Embedded, Object-Storage-Native Serverless Hybrid Search & Agent Memory Engine.

Quickstart::

    import kallima

    # Local zero-config embedded DB (or "oss://your-bucket", "s3://your-bucket", "memory://")
    db = kallima.open("./my_memory_db")

    db.upsert("agent_alice", [
        {
            "id": "mem_1",
            "text": "Alice prefers oat milk cortado in the morning 爱丽丝早上喝燕麦奶拿铁",
            "vector": [0.1, 0.9, 0.0, 0.0],
            "attributes": {"category": "preference", "importance": 5},
            "ttl_secs": 30 * 86400,
        }
    ])

    hits = db.query(
        "agent_alice",
        text="早上喝什么咖啡",
        vector=[0.1, 0.9, 0.0, 0.0],
        filter={"category": "preference", "importance": {"$gte": 4}},
        top_k=5,
    )
    for doc in hits:
        print(doc.id, doc.score, doc.text)
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

from ._kallima import (
    AggregateResponse,
    ArrowStream,
    BranchReport,
    CircuitBreakerTrippedError,
    CompactionReport,
    DeadlineExceededError,
    Document,
    OrphanSweepReport,
    PreconditionFailedError,
    QueryResponse,
    QuotaExceededError,
    ResourceExhaustedError,
    ScanResponse,
    SnapshotExpiredError,
    ScoredDoc,
    TableBatch,
    WriteResult,
    _NativeEngine,
)

__all__ = [
    "open",
    "KallimaClient",
    "OpenAIEmbedder",
    "BailianEmbedder",
    "parse_filter",
    "QuotaExceededError",
    "PreconditionFailedError",
    "SnapshotExpiredError",
    "ResourceExhaustedError",
    "DeadlineExceededError",
    "CircuitBreakerTrippedError",
    "Document",
    "ScoredDoc",
    "QueryResponse",
    "ScanResponse",
    "AggregateResponse",
    "BranchReport",
    "ArrowStream",
    "TableBatch",
    "WriteResult",
    "CompactionReport",
    "OrphanSweepReport",
]

__version__ = "0.1.0"

EmbedFn = Callable[[Sequence[str]], Sequence[Sequence[float]]]

_RAW_FILTER_OPS = {
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
    "in",
    "exists",
    "is_null",
    "prefix",
    "regex",
    "contains",
    "contains_any",
    "contains_all",
    "and",
    "or",
    "not",
}
_FIELD_OP_MAP = {
    "$eq": "eq",
    "$ne": "ne",
    "$gt": "gt",
    "$gte": "gte",
    "$lt": "lt",
    "$lte": "lte",
    "$in": "in",
    "$exists": "exists",
    "$is_null": "is_null",
    "$prefix": "prefix",
    "$regex": "regex",
    "$contains": "contains",
    "$contains_any": "contains_any",
    "$any": "contains_any",
    "$contains_all": "contains_all",
    "$all": "contains_all",
}


def _check_attr_val(val: Any) -> Any:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float, str)):
        return val
    if isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
        out = []
        for item in val:
            if not isinstance(item, str):
                raise TypeError(f"List attribute items must be str; got {type(item).__name__}")
            out.append(item)
        return out
    raise TypeError(
        f"Filter attribute value must be bool, int, float, str, or list[str]; got {type(val).__name__}"
    )


def parse_filter(spec: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Compiles a MongoDB/Chroma/Turbopuffer-style Python dict filter into Kallima's Filter AST.

    Supported syntax examples::

        {"category": "preference", "verified": True}
        {"importance": {"$gte": 4}, "category": {"$in": ["preference", "fact"]}}
        {"code": {"$exists": True}, "category": {"$prefix": "infra-"}}
        {"code": {"$regex": r"^ERR-[45]\\d{3}$"}}
        {"tags": {"$contains": "rust"}}
        {"tags": {"$contains_any": ["rust", "python"]}}
        {"tags": {"$contains_all": ["rust", "oss"]}}
        {"$or": [{"category": "preference"}, {"importance": {"$gt": 3}}]}
        {"$not": {"category": "archived"}}
    """
    if spec is None:
        return None
    if not isinstance(spec, Mapping):
        raise TypeError("filter must be a dict or None")
    if not spec:
        return None

    # Pass through if already in canonical kallima-core externally-tagged serde AST format.
    if (
        len(spec) == 1
        and next(iter(spec)) in _RAW_FILTER_OPS
        and isinstance(next(iter(spec.values())), (Mapping, list))
    ):
        only_key = next(iter(spec))
        only_val = spec[only_key]
        if only_key in {"and", "or", "not"} or (
            isinstance(only_val, Mapping)
            and "field" in only_val
            and not any(str(k).startswith("$") for k in only_val)
        ):
            return dict(spec)

    clauses: list[dict[str, Any]] = []
    for key, val in spec.items():
        if key == "$and":
            if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
                raise ValueError("$and requires a list of filter dicts")
            sub = [c for item in val if (c := parse_filter(item)) is not None]
            if sub:
                clauses.append(sub[0] if len(sub) == 1 else {"and": sub})
        elif key == "$or":
            if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
                raise ValueError("$or requires a list of filter dicts")
            sub = [c for item in val if (c := parse_filter(item)) is not None]
            if sub:
                clauses.append(sub[0] if len(sub) == 1 else {"or": sub})
        elif key == "$not":
            inner = parse_filter(val)
            if inner is None:
                raise ValueError("$not requires a non-empty filter dict")
            clauses.append({"not": inner})
        elif str(key).startswith("$"):
            raise ValueError(f"Unsupported top-level filter operator: {key!r}")
        elif isinstance(val, Mapping):
            if not val:
                raise ValueError(f"Empty operator dict for field {key!r}")
            for op_key, op_val in val.items():
                mapped = _FIELD_OP_MAP.get(op_key)
                if mapped is None:
                    raise ValueError(f"Unsupported field operator {op_key!r} on field {key!r}")
                if mapped == "in":
                    if not isinstance(op_val, Sequence) or isinstance(op_val, (str, bytes)):
                        raise ValueError(f"$in on field {key!r} requires a list of values")
                    clauses.append(
                        {
                            "in": {
                                "field": str(key),
                                "values": [_check_attr_val(x) for x in op_val],
                            }
                        }
                    )
                elif mapped == "exists":
                    if not isinstance(op_val, bool):
                        raise TypeError(f"$exists on field {key!r} requires a bool")
                    clauses.append(
                        {"exists": {"field": str(key)}}
                        if op_val
                        else {"is_null": {"field": str(key)}}
                    )
                elif mapped == "is_null":
                    if not isinstance(op_val, bool):
                        raise TypeError(f"$is_null on field {key!r} requires a bool")
                    clauses.append(
                        {"is_null": {"field": str(key)}}
                        if op_val
                        else {"exists": {"field": str(key)}}
                    )
                elif mapped == "prefix":
                    if not isinstance(op_val, str):
                        raise TypeError(f"$prefix on field {key!r} requires a str")
                    clauses.append({"prefix": {"field": str(key), "prefix": op_val}})
                elif mapped == "regex":
                    if not isinstance(op_val, str):
                        raise TypeError(f"$regex on field {key!r} requires a str pattern")
                    clauses.append({"regex": {"field": str(key), "pattern": op_val}})
                elif mapped == "contains":
                    if not isinstance(op_val, str):
                        raise TypeError(f"$contains on field {key!r} requires a str value")
                    clauses.append({"contains": {"field": str(key), "value": op_val}})
                elif mapped in ("contains_any", "contains_all"):
                    if not isinstance(op_val, Sequence) or isinstance(op_val, (str, bytes)):
                        raise ValueError(f"{op_key} on field {key!r} requires a list[str]")
                    str_list: list[str] = []
                    for item in op_val:
                        if not isinstance(item, str):
                            raise TypeError(f"{op_key} items must be str; got {type(item).__name__}")
                        str_list.append(item)
                    clauses.append({mapped: {"field": str(key), "values": str_list}})
                else:
                    clauses.append(
                        {mapped: {"field": str(key), "value": _check_attr_val(op_val)}}
                    )
        else:
            clauses.append({"eq": {"field": str(key), "value": _check_attr_val(val)}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"and": clauses}


class OpenAIEmbedder:
    """Zero-extra-dependency OpenAI-compatible text embedder (works with OpenAI, Aliyun Bailian, vLLM, Ollama).

    Includes automatic chunk batching (default `batch_size=10` for Aliyun Bailian `text-embedding-v4`
    compatibility), L2 normalization, retry backoff on HTTP 429/5xx, and a strict cumulative budget cap.
    Only the default provider URL reads its environment key. Pass an explicit
    `api_key` for a custom OpenAI-compatible service.
    """

    _provider_urls = frozenset({"https://api.openai.com/v1"})
    _provider_key = "OPENAI_API_KEY"

    def __init__(
        self,
        *,
        model: str = "text-embedding-3-small",
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        dimensions: int | None = None,
        batch_size: int = 10,
        timeout_secs: float = 30.0,
        normalize: bool = True,
        price_rmb_per_million_tokens: float = 0.52,
        max_budget_rmb: float | None = 10.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or ""
        if api_key is None and self.base_url in self._provider_urls:
            self.api_key = os.environ.get(self._provider_key, "")
        self.dimensions = dimensions
        self.batch_size = max(1, int(batch_size))
        self.timeout_secs = timeout_secs
        self.normalize = normalize
        self.price_rmb_per_million_tokens = price_rmb_per_million_tokens
        self.max_budget_rmb = max_budget_rmb
        self.total_tokens: int = 0

    @property
    def estimated_cost_rmb(self) -> float:
        return (self.total_tokens * self.price_rmb_per_million_tokens) / 1_000_000.0

    def estimate_batch_tokens(self, texts: Sequence[str]) -> int:
        est = 0.0
        for t in texts:
            for ch in t:
                est += 0.35 if ord(ch) < 128 else 1.5
        return max(1, math.ceil(est))

    def __call__(self, texts: Sequence[str]) -> list[list[float]]:
        return self.embed(texts)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.api_key:
            hint = f" or set {self._provider_key}" if self.base_url in self._provider_urls else ""
            raise ValueError(f"Embedding API key is missing. Pass api_key=...{hint}")

        if self.max_budget_rmb is not None:
            est_next_tokens = self.total_tokens + self.estimate_batch_tokens(texts)
            est_next_rmb = (est_next_tokens * self.price_rmb_per_million_tokens) / 1_000_000.0
            if est_next_rmb > self.max_budget_rmb:
                raise RuntimeError(
                    f"Embedding budget cap exceeded: projected ¥{est_next_rmb:.4f} > max_budget_rmb ¥{self.max_budget_rmb:.2f}"
                )

        url = f"{self.base_url}/embeddings"
        out_vectors: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            chunk = list(texts[start : start + self.batch_size])
            payload: dict[str, Any] = {
                "model": self.model,
                "input": chunk,
                "encoding_format": "float",
            }
            if self.dimensions is not None:
                payload["dimensions"] = int(self.dimensions)

            raw_body = json.dumps(payload).encode("utf-8")
            last_err: Exception | None = None
            parsed_body: dict[str, Any] | None = None

            for attempt in range(4):
                req = urllib.request.Request(
                    url,
                    data=raw_body,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_secs) as resp:
                        parsed_body = json.loads(resp.read().decode("utf-8"))
                        break
                except urllib.error.HTTPError as e:
                    detail = e.read().decode("utf-8", errors="replace")
                    last_err = RuntimeError(f"Embedding HTTP {e.code}: {detail}")
                    if e.code == 429 or e.code >= 500:
                        time.sleep(0.25 * (2**attempt))
                        continue
                    raise last_err from None
                except Exception as e:
                    last_err = e
                    time.sleep(0.25 * (2**attempt))

            if parsed_body is None:
                raise RuntimeError(f"Embedding request failed: {last_err}")

            usage = parsed_body.get("usage") or {}
            used = max(int(usage.get("total_tokens", 0)), int(usage.get("prompt_tokens", 0)))
            self.total_tokens += used

            if self.max_budget_rmb is not None and self.estimated_cost_rmb > self.max_budget_rmb:
                raise RuntimeError(
                    f"Embedding budget cap exceeded mid-batch: ¥{self.estimated_cost_rmb:.4f} > ¥{self.max_budget_rmb:.2f}"
                )

            items = sorted(parsed_body["data"], key=lambda d: int(d["index"]))
            for item in items:
                vec = [float(x) for x in item["embedding"]]
                if self.normalize:
                    norm = math.sqrt(sum(x * x for x in vec))
                    if norm > 0.0:
                        vec = [x / norm for x in vec]
                out_vectors.append(vec)

        return out_vectors


class BailianEmbedder(OpenAIEmbedder):
    """Pre-configured Alibaba Cloud Bailian (Model Studio / DashScope) OpenAI-compatible embedder.

    Supports `region="intl"` / `"ap-southeast-1"` (Singapore), `"cn-beijing"` (China Mainland),
    and `"cn-hongkong"`, or an explicit workspace `base_url`.
    """

    _provider_urls = frozenset({
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        "https://cn-hongkong.dashscope.aliyuncs.com/compatible-mode/v1",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    })
    _provider_key = "DASHSCOPE_API_KEY"

    def __init__(
        self,
        *,
        model: str = "text-embedding-v4",
        dimensions: int = 1024,
        region: str = "intl",
        base_url: str | None = None,
        api_key: str | None = None,
        batch_size: int = 10,
        max_budget_rmb: float | None = 10.0,
    ) -> None:
        if base_url is None:
            r = region.lower().strip()
            if r in ("intl", "singapore", "sg", "ap-southeast-1", "oss-ap-southeast-1"):
                resolved_url = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
            elif r in ("hk", "hongkong", "cn-hongkong", "oss-cn-hongkong"):
                resolved_url = "https://cn-hongkong.dashscope.aliyuncs.com/compatible-mode/v1"
            else:
                resolved_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
        else:
            resolved_url = base_url

        super().__init__(
            model=model,
            base_url=resolved_url,
            api_key=api_key,
            dimensions=dimensions,
            batch_size=min(10, max(1, batch_size)),
            price_rmb_per_million_tokens=0.52,
            max_budget_rmb=max_budget_rmb,
        )


def _normalize_named_vectors(raw: Any) -> dict[str, list[float]] | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        return raw
    return {str(k): [float(x) for x in v] for k, v in raw.items()}


def _normalize_multi_vectors(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        out: dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, Mapping):
                entry = dict(v)
                if "vector" in entry and entry["vector"] is not None:
                    entry["vector"] = [float(x) for x in entry["vector"]]
                out[str(k)] = entry
            else:
                out[str(k)] = [float(x) for x in v]
        return out
    out_list: list[dict[str, Any]] = []
    for item in raw:
        if isinstance(item, Mapping):
            entry = dict(item)
            if "vector" in entry and entry["vector"] is not None:
                entry["vector"] = [float(x) for x in entry["vector"]]
            out_list.append(entry)
        else:
            out_list.append(item)
    return out_list


class KallimaClient:
    """Ergonomic in-process Python handle to an embedded `KallimaEngine`."""

    def __init__(
        self,
        native: _NativeEngine,
        *,
        embedder: EmbedFn | None = None,
        temp_cache_dir: tempfile.TemporaryDirectory[str] | None = None,
    ) -> None:
        self._native = native
        self.embedder = embedder
        self._temp_cache_dir = temp_cache_dir

    def upsert(
        self,
        namespace: str,
        docs: Iterable[Mapping[str, Any]],
        *,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> WriteResult:
        """Upserts a batch of memory documents into `namespace` via lock-free Conditional Put WAL.

        If an `embedder` was provided to `kallima.open(...)`, any document containing `"text"`
        without an explicit `"vector"` is automatically embedded in batch!
        Documents may also carry `"named_vectors": {"title": [...], "body": [...]}` (up to 8 spaces).
        Optional OCC guards (`if_manifest_epoch`, `if_updated_at_ms`, `if_absent`, `if_doc_id`)
        fail atomically with `PreconditionFailedError` if violated.
        """
        doc_list = [dict(d) for d in docs]
        for d in doc_list:
            if d.get("vector") is not None:
                d["vector"] = [float(x) for x in d["vector"]]
            if d.get("named_vectors") is not None:
                d["named_vectors"] = _normalize_named_vectors(d["named_vectors"])
        if self.embedder is not None:
            need_idx: list[int] = []
            need_texts: list[str] = []
            for i, d in enumerate(doc_list):
                if d.get("vector") is None and d.get("text"):
                    need_idx.append(i)
                    need_texts.append(str(d["text"]))
            if need_texts:
                vectors = self.embedder(need_texts)
                for idx, vec in zip(need_idx, vectors):
                    doc_list[idx]["vector"] = list(vec)

        return self._native.upsert(
            namespace,
            doc_list,
            if_manifest_epoch=if_manifest_epoch,
            if_doc_id=if_doc_id,
            if_updated_at_ms=if_updated_at_ms,
            if_absent=bool(if_absent),
        )

    def upsert_columns(
        self,
        namespace: str,
        *,
        ids: Sequence[str],
        texts: Sequence[str | None] | None = None,
        vectors: Any = None,
        attributes: Mapping[str, Sequence[Any]] | Sequence[Mapping[str, Any]] | None = None,
        ttl_secs: Sequence[int | None] | None = None,
        created_at_ms: Sequence[int | None] | None = None,
        auto_embed: bool = True,
    ) -> WriteResult:
        """Turbopuffer-style columnar batch write with zero-copy `numpy.ndarray` / `memoryview` vector ingestion.

        `vectors` may be a C-contiguous 2D `float32`/`float64` `numpy.ndarray` of shape `(N, D)`,
        a 1D `array.array('f')` / `memoryview` of length `N * D`, or a Python `Sequence[Sequence[float] | None]`.
        """
        id_list = [str(x) for x in ids]
        text_list = [None if t is None else str(t) for t in texts] if texts is not None else None
        vec_arg = vectors

        if vec_arg is None and auto_embed and self.embedder is not None and text_list is not None:
            need_idx = [i for i, t in enumerate(text_list) if t]
            if need_idx:
                embedded = self.embedder([text_list[i] for i in need_idx])  # type: ignore[misc]
                out_vecs: list[list[float] | None] = [None] * len(id_list)
                for idx, v in zip(need_idx, embedded):
                    out_vecs[idx] = list(v)
                vec_arg = out_vecs

        ttl_list = [None if x is None else int(x) for x in ttl_secs] if ttl_secs is not None else None
        created_list = (
            [None if x is None else int(x) for x in created_at_ms]
            if created_at_ms is not None
            else None
        )

        return self._native.upsert_columns(
            namespace,
            id_list,
            texts=text_list,
            vectors=vec_arg,
            attributes=attributes,
            ttl_secs=ttl_list,
            created_at_ms=created_list,
        )

    def upsert_df(
        self,
        namespace: str,
        df: Any,
        *,
        id_col: str = "id",
        text_col: str | None = "text",
        vector_col: str | None = "vector",
        ttl_col: str | None = "ttl_secs",
        created_at_col: str | None = "created_at_ms",
        chunk_size: int | None = None,
    ) -> WriteResult:
        """Arrow C Stream DataFrame ingestion (`__arrow_c_stream__` PyCapsule).

        By default Arrow inputs use one atomic write up to 16 MiB of estimated
        decoded data. Set `chunk_size` to opt into separate commits after that
        many rows or at the byte limit, whichever comes first. The result gives
        the total affected rows and last WAL sequence. On a chunked import error,
        `committed_rows` and `last_wal_seq` identify confirmed progress.
        An `expires_at_ms` column takes precedence over relative `ttl_secs`.

        Directly accepts:
        - `polars.DataFrame`
        - `pyarrow.Table` / `pyarrow.RecordBatch` / `pyarrow.RecordBatchReader`
        - `pandas.DataFrame`
        - `duckdb.DuckDBPyRelation`
        - `kallima.ArrowStream` (e.g. `db.upsert_df("copy_ns", db.scan_arrow("src_ns", include_vectors=True))`)
        - Columnar `dict[str, Sequence | np.ndarray]`
        """
        if hasattr(df, "__arrow_c_stream__"):
            return self._native.upsert_arrow(
                namespace,
                df,
                id_col=id_col,
                text_col=text_col,
                vector_col=vector_col,
                ttl_col=ttl_col,
                created_at_col=created_at_col,
                chunk_size=chunk_size,
            )

        # Fallback for older Pandas DataFrames without `__arrow_c_stream__`
        if hasattr(df, "columns") and hasattr(df, "to_dict"):
            try:
                import pyarrow as pa  # type: ignore[import-not-found]

                tbl = pa.Table.from_pandas(df, preserve_index=False)
                return self._native.upsert_arrow(
                    namespace,
                    tbl,
                    id_col=id_col,
                    text_col=text_col,
                    vector_col=vector_col,
                    ttl_col=ttl_col,
                    created_at_col=created_at_col,
                    chunk_size=chunk_size,
                )
            except ImportError:
                col_map = {str(c): df[c].tolist() for c in df.columns}
                df = col_map

        if isinstance(df, Mapping):
            if chunk_size is not None:
                raise ValueError("chunk_size requires an Arrow-compatible input")
            if id_col not in df:
                raise ValueError(f"Columnar mapping missing required id column {id_col!r}")
            ids = df[id_col]
            texts = df.get(text_col) if text_col else None
            vectors = df.get(vector_col) if vector_col else None
            ttls = df.get(ttl_col) if ttl_col else None
            created = df.get(created_at_col) if created_at_col else None
            reserved = {id_col, text_col, vector_col, ttl_col, created_at_col}
            attrs = {str(k): v for k, v in df.items() if k not in reserved}
            return self.upsert_columns(
                namespace,
                ids=ids,
                texts=texts,
                vectors=vectors,
                attributes=attrs or None,
                ttl_secs=ttls,
                created_at_ms=created,
            )

        raise TypeError(
            f"Unsupported DataFrame type {type(df).__name__}; expected an object implementing "
            "'__arrow_c_stream__' (Polars, PyArrow, Pandas, DuckDB, Kallima ArrowStream) or a columnar dict"
        )

    def patch(
        self,
        namespace: str,
        patches: Iterable[Mapping[str, Any]],
        *,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> WriteResult:
        """Partially updates attributes, optional text, and optional TTL of live documents WITHOUT
        re-sending or losing their existing vectors!

        Optional OCC guards (`if_updated_at_ms`, `if_manifest_epoch`, `if_doc_id`, `if_absent`)
        fail atomically with `PreconditionFailedError` if violated.
        """
        return self._native.patch(
            namespace,
            [dict(p) for p in patches],
            if_manifest_epoch=if_manifest_epoch,
            if_doc_id=if_doc_id,
            if_updated_at_ms=if_updated_at_ms,
            if_absent=bool(if_absent),
        )

    def delete(
        self,
        namespace: str,
        ids: Sequence[str],
        *,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> WriteResult:
        """Deletes documents by ID in `namespace` via lock-free WAL tombstones."""
        return self._native.delete(
            namespace,
            list(ids),
            if_manifest_epoch=if_manifest_epoch,
            if_doc_id=if_doc_id,
            if_updated_at_ms=if_updated_at_ms,
            if_absent=bool(if_absent),
        )

    def upsert_edges(
        self,
        namespace: str,
        edges: Iterable[Mapping[str, Any]],
        *,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> WriteResult:
        """Upserts bi-temporal entity-relation graph edges (`edges.kcol` / `KEDG v1`) via Conditional Put WAL."""
        return self._native.upsert_edges(
            namespace,
            [dict(e) for e in edges],
            if_manifest_epoch=if_manifest_epoch,
            if_doc_id=if_doc_id,
            if_updated_at_ms=if_updated_at_ms,
            if_absent=bool(if_absent),
        )

    def delete_edges(
        self,
        namespace: str,
        edge_ids: Sequence[str],
        *,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> WriteResult:
        """Deletes graph edges by `edge_id` via WAL/LSM edge tombstones."""
        return self._native.delete_edges(
            namespace,
            [str(eid) for eid in edge_ids],
            if_manifest_epoch=if_manifest_epoch,
            if_doc_id=if_doc_id,
            if_updated_at_ms=if_updated_at_ms,
            if_absent=bool(if_absent),
        )

    def expand_graph(
        self,
        namespace: str,
        options: Mapping[str, Any],
        *,
        consistency: Literal["strong", "eventual"] = "strong",
        as_of: int | str | Mapping[str, Any] | None = None,
        validity: Literal["current", "all"] | int | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Performs 1-2 hop bi-temporal CSR graph expansion over `edges.kcol` + WAL delta."""
        return self._native.expand_graph(
            namespace,
            dict(options),
            consistency=consistency,
            as_of=as_of,
            validity=validity,
        )

    def get(
        self,
        namespace: str,
        ids: Sequence[str],
        *,
        include_vectors: bool = False,
        consistency: Literal["strong", "eventual"] = "strong",
        as_of: int | str | Mapping[str, Any] | None = None,
    ) -> list[Document]:
        """Direct $O(|ids|)$ lookup by document ID (enforces TTL and merges uncompacted WAL delta)."""
        return self._native.get(
            namespace,
            list(ids),
            include_vectors=include_vectors,
            consistency=consistency,
            as_of=as_of,
        )

    def count(
        self,
        namespace: str,
        *,
        filter: Mapping[str, Any] | None = None,
        consistency: Literal["strong", "eventual"] = "strong",
        as_of: int | str | Mapping[str, Any] | None = None,
    ) -> int:
        """Exact count of alive documents in `namespace` matching optional `filter`."""
        compiled = parse_filter(filter)
        filter_json = json.dumps(compiled) if compiled is not None else None
        return self._native.count(
            namespace,
            filter_json=filter_json,
            consistency=consistency,
            as_of=as_of,
        )

    def open_read_snapshot(
        self,
        namespace: str,
        *,
        consistency: Literal["strong", "eventual"] = "strong",
    ) -> dict[str, Any]:
        """Captures a generation-bound view for consistent pagination.

        Resume with the entire token. If GC or deletion invalidates the view,
        catch `SnapshotExpiredError` and restart the scan from the first page."""
        return self._native.open_read_snapshot(namespace, consistency=consistency)

    def aggregate(
        self,
        namespace: str,
        *,
        filter: Mapping[str, Any] | None = None,
        group_by: str | Sequence[str] | None = None,
        metrics: Sequence[Mapping[str, Any] | tuple[str, ...]] | None = None,
        unwind_list: bool = False,
        limit: int = 100,
        consistency: Literal["strong", "eventual"] = "strong",
        as_of: int | str | Mapping[str, Any] | None = None,
        validity: Literal["current", "all"] | int | Mapping[str, Any] | None = None,
        guardrails: Mapping[str, Any] | None = None,
    ) -> AggregateResponse:
        """Grouped `Count` + SQL `SUM/AVG/MIN/MAX` aggregation over live filtered documents."""
        compiled = parse_filter(filter)
        filter_json = json.dumps(compiled) if compiled is not None else None
        if group_by is None:
            groups: list[str] = []
        elif isinstance(group_by, str):
            groups = [group_by]
        else:
            groups = [str(g) for g in group_by]
        return self._native.aggregate(
            namespace,
            filter_json=filter_json,
            group_by=groups,
            metrics=list(metrics) if metrics is not None else None,
            unwind_list=unwind_list,
            limit=limit,
            consistency=consistency,
            as_of=as_of,
            validity=validity,
            guardrails=dict(guardrails) if guardrails is not None else None,
        )

    def scan(
        self,
        namespace: str,
        *,
        filter: Mapping[str, Any] | None = None,
        after_id: str | None = None,
        limit: int = 1024,
        include_text: bool = True,
        include_vectors: bool = False,
        include_attributes: bool = True,
        columns: Sequence[str] | None = None,
        order_by: Sequence[str | tuple[str, str] | Mapping[str, Any]] | None = None,
        consistency: Literal["strong", "eventual"] = "strong",
        as_of: int | str | Mapping[str, Any] | None = None,
        snapshot: Mapping[str, Any] | None = None,
        validity: Literal["current", "all"] | int | Mapping[str, Any] | None = None,
        guardrails: Mapping[str, Any] | None = None,
    ) -> ScanResponse:
        """Keyset-paginated (`after_id`), sortable (`order_by`), snapshot-consistent (`snapshot`),
        and column-projected scan over live matching documents."""
        compiled = parse_filter(filter)
        filter_json = json.dumps(compiled) if compiled is not None else None
        cols = [str(c) for c in columns] if columns is not None else None
        return self._native.scan(
            namespace,
            filter_json=filter_json,
            after_id=after_id,
            limit=limit,
            include_text=include_text,
            include_vectors=include_vectors,
            include_attributes=include_attributes,
            columns=cols,
            order_by=list(order_by) if order_by is not None else None,
            consistency=consistency,
            as_of=as_of,
            snapshot=dict(snapshot) if snapshot is not None else None,
            validity=validity,
            guardrails=dict(guardrails) if guardrails is not None else None,
        )

    def scan_arrow(
        self,
        namespace: str,
        *,
        filter: Mapping[str, Any] | None = None,
        batch_size: int = 2048,
        include_text: bool = True,
        include_vectors: bool = False,
        columns: Sequence[str] | None = None,
        consistency: Literal["strong", "eventual"] = "strong",
    ) -> ArrowStream:
        """Returns a snapshot-consistent Arrow C Stream with filter and column pushdown.

        Opening the stream scans projected attributes in bounded pages to infer
        one schema across all batches, including sparse columns.

        Directly queryable by DuckDB SQL, Polars, PyArrow, or Pandas::

            rel = db.scan_arrow("agent_alice", filter={"verified": True})
            duckdb.sql("SELECT category, count(*), avg(importance) FROM rel GROUP BY 1").show()
            df = rel.to_polars()
        """
        compiled = parse_filter(filter)
        filter_json = json.dumps(compiled) if compiled is not None else None
        cols = [str(c) for c in columns] if columns is not None else None
        return self._native.scan_arrow(
            namespace,
            filter_json=filter_json,
            batch_size=batch_size,
            include_text=include_text,
            include_vectors=include_vectors,
            columns=cols,
            consistency=consistency,
        )

    def to_arrow(self, namespace: str, **kwargs: Any) -> Any:
        """Exports `namespace` (with optional `filter=`, `columns=`, `include_vectors=`) to a `pyarrow.Table`."""
        return self.scan_arrow(namespace, **kwargs).to_arrow()

    def to_polars(self, namespace: str, **kwargs: Any) -> Any:
        """Exports `namespace` (with optional `filter=`, `columns=`, `include_vectors=`) to a `polars.DataFrame`."""
        return self.scan_arrow(namespace, **kwargs).to_polars()

    def to_pandas(self, namespace: str, **kwargs: Any) -> Any:
        """Exports `namespace` (with optional `filter=`, `columns=`, `include_vectors=`) to a `pandas.DataFrame`."""
        return self.scan_arrow(namespace, **kwargs).to_pandas()

    def branch_namespace(self, source_namespace: str, target_namespace: str) -> BranchReport:
        """Instantly clones `source_namespace` into an isolated `target_namespace` with 0 index rebuild."""
        return self._native.branch_namespace(source_namespace, target_namespace)

    def query(
        self,
        namespace: str,
        *,
        text: str | None = None,
        vector: Sequence[float] | None = None,
        multi_vectors: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
        graph: Mapping[str, Any] | None = None,
        filter: Mapping[str, Any] | None = None,
        top_k: int = 10,
        mode: Literal["auto", "hybrid", "bm25", "vector"] = "auto",
        rrf_k: float = 60.0,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        time_decay_half_life_secs: float | None = None,
        time_decay_weight: float = 0.35,
        time_decay_access_boost_beta: float = 0.0,
        time_decay_importance_boost_gamma: float = 0.0,
        consistency: Literal["strong", "eventual"] = "strong",
        include_attributes: bool = True,
        include_vectors: bool = False,
        rerank_exact: bool = True,
        fulltext_mode: Literal["standard", "phrase", "prefix", "fuzzy"] = "standard",
        phrase_slop: int = 0,
        fuzzy_distance: int = 1,
        field_boosts: Mapping[str, float] | None = None,
        include_snippets: bool = False,
        snippet_max_chars: int = 160,
        as_of: int | str | Mapping[str, Any] | None = None,
        validity: Literal["current", "all"] | int | Mapping[str, Any] | None = None,
        record_access: bool = False,
        profile: bool = False,
        timeout_ms: int | None = None,
        guardrails: Mapping[str, Any] | None = None,
    ) -> QueryResponse:
        """Executes Hybrid Search (BM25 + Vector + Named Multi-Vectors + CSR Graph Memory + Scalar Filter + Score-Calibrated RRF + ACT-R Time-Decay + Bi-Temporal Validity + TTL).

        - `mode="auto"` (default): if `text` is passed without `vector` and an `embedder` is configured,
          automatically embeds `text` and runs full BM25 + Vector RRF hybrid search!
        - `mode="bm25"`: lexical BM25 + scalar filter only (skips embedder call, 0 tokens).
        - `mode="vector"`: vector search + scalar pre-filter only (embeds `text` if `vector` is None).
        - `multi_vectors`: optional list of `{"name": "title", "vector": [...], "weight": 1.0}` or dict shorthand `{"title": [...]}`.
        - `graph`: optional `GraphQueryOptions` dict (`seed_entities`, `relations`, `direction`, `hops`, `hop_decay`, `max_expanded_docs`, `weight`, `min_weight`, `seed_from_hits`, `seed_entity_field`).
        - `fulltext_mode`: `"standard"` | `"phrase"` (with `phrase_slop`) | `"prefix"` | `"fuzzy"` (with `fuzzy_distance`).
        - `field_boosts`: optional per-attribute BM25 weights, e.g. `{"title": 3.0}`.
        - `include_snippets=True`: returns UTF-8 safe `<em>...</em>` snippets in `ScoredDoc.snippet`.
        - `as_of`: optional point-in-time snapshot (`epoch: int`, `tag: str`, or `{"epoch"|"timestamp_ms"|"tag": ...}`).
        - `validity`: optional event-time validity scope (`"current"` default, `"all"`, `at_ms: int`, or `{"mode": "at_ms", "at_ms": ...}`).
        - `record_access=True`: reinforces returned top-K memory access counts in RAM (0 OSS PUTs on read).
        - `time_decay_access_boost_beta` / `time_decay_importance_boost_gamma`: ACT-R effective half-life reinforcement weights.
        - `profile=True`: attaches ES-style Query Phase vs Fetch Phase timing & IO bill in `response.profile`.
        - `timeout_ms`: optional cooperative execution deadline in ms (raises `DeadlineExceededError`).
        - `guardrails`: optional per-query guardrail override dict (`max_top_k`, `max_expanded_terms`,
          `max_regex_dfa_bytes`, `max_memory_per_query`, `max_rows_to_read`, `max_bytes_to_read`,
          `max_execution_ms`, `max_result_rows`, `max_multi_query_fanout`, `enforce_memory_headroom`).
        - `rerank_exact=True` (default): rescores quantized Stage-1 vector hits losslessly against
          `mmap`-ed `docs_vec.bin` IEEE-754 `f32` vectors via SIMD (`AVX2+FMA` / `NEON`).
        """
        q_text = text
        q_vec = [float(x) for x in vector] if vector is not None else None
        q_multi_vecs = _normalize_multi_vectors(multi_vectors)
        q_graph = dict(graph) if graph is not None else None

        if mode == "bm25":
            q_vec = None
            q_multi_vecs = None
        elif mode == "vector":
            if q_vec is None and q_multi_vecs is None and q_text and self.embedder is not None:
                q_vec = list(self.embedder([q_text])[0])
            q_text = None
        else:
            # "auto" or "hybrid"
            if q_vec is None and q_multi_vecs is None and q_text and self.embedder is not None:
                q_vec = list(self.embedder([q_text])[0])

        compiled_filter = parse_filter(filter)
        filter_json = json.dumps(compiled_filter) if compiled_filter is not None else None
        boosts_dict = (
            {str(k): float(v) for k, v in field_boosts.items()}
            if field_boosts is not None
            else None
        )

        return self._native.query(
            namespace,
            text=q_text,
            vector=q_vec,
            top_k=top_k,
            filter_json=filter_json,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            time_decay_half_life_secs=time_decay_half_life_secs,
            time_decay_weight=time_decay_weight,
            time_decay_access_boost_beta=float(time_decay_access_boost_beta),
            time_decay_importance_boost_gamma=float(time_decay_importance_boost_gamma),
            consistency=consistency,
            include_attributes=include_attributes,
            include_vectors=include_vectors,
            rerank_exact=rerank_exact,
            fulltext_mode=fulltext_mode,
            phrase_slop=int(phrase_slop),
            fuzzy_distance=int(fuzzy_distance),
            field_boosts=boosts_dict,
            include_snippets=bool(include_snippets),
            snippet_max_chars=int(snippet_max_chars),
            as_of=as_of,
            validity=validity,
            record_access=bool(record_access),
            profile=bool(profile),
            timeout_ms=int(timeout_ms) if timeout_ms is not None else None,
            guardrails=dict(guardrails) if guardrails is not None else None,
            multi_vectors=q_multi_vecs,
            graph=q_graph,
        )

    def explain(
        self,
        namespace: str,
        *,
        text: str | None = None,
        vector: Sequence[float] | None = None,
        multi_vectors: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
        graph: Mapping[str, Any] | None = None,
        filter: Mapping[str, Any] | None = None,
        top_k: int = 10,
        mode: Literal["auto", "hybrid", "bm25", "vector"] = "auto",
        rrf_k: float = 60.0,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        time_decay_half_life_secs: float | None = None,
        time_decay_weight: float = 0.35,
        time_decay_access_boost_beta: float = 0.0,
        time_decay_importance_boost_gamma: float = 0.0,
        consistency: Literal["strong", "eventual"] = "strong",
        include_attributes: bool = True,
        include_vectors: bool = False,
        rerank_exact: bool = True,
        fulltext_mode: Literal["standard", "phrase", "prefix", "fuzzy"] = "standard",
        phrase_slop: int = 0,
        fuzzy_distance: int = 1,
        field_boosts: Mapping[str, float] | None = None,
        include_snippets: bool = False,
        snippet_max_chars: int = 160,
        as_of: int | str | Mapping[str, Any] | None = None,
        validity: Literal["current", "all"] | int | Mapping[str, Any] | None = None,
        record_access: bool = False,
        timeout_ms: int | None = None,
        guardrails: Mapping[str, Any] | None = None,
        analyze: bool = False,
    ) -> dict[str, Any]:
        """Runs the 3-stage Binder -> LogicalOptimizer -> Cost-Guided PhysicalPlanner pipeline.

        - `analyze=False` (default): returns logical & physical plan trees, estimated cardinality,
          selectivity, and cost-chosen vector strategy with **0 remote segment data IO**.
        - `analyze=True`: executes the query with profiling enabled and annotates operators with
          actual rows, per-stage µs timings, partition pruning, and Range bytes downloaded.
        """
        q_text = text
        q_vec = [float(x) for x in vector] if vector is not None else None
        q_multi_vecs = _normalize_multi_vectors(multi_vectors)
        q_graph = dict(graph) if graph is not None else None

        if mode == "bm25":
            q_vec = None
            q_multi_vecs = None
        elif mode == "vector":
            if q_vec is None and q_multi_vecs is None and q_text and self.embedder is not None:
                q_vec = list(self.embedder([q_text])[0])
            q_text = None
        else:
            if q_vec is None and q_multi_vecs is None and q_text and self.embedder is not None:
                q_vec = list(self.embedder([q_text])[0])

        compiled_filter = parse_filter(filter)
        filter_json = json.dumps(compiled_filter) if compiled_filter is not None else None
        boosts_dict = (
            {str(k): float(v) for k, v in field_boosts.items()}
            if field_boosts is not None
            else None
        )

        return self._native.explain(
            namespace,
            text=q_text,
            vector=q_vec,
            top_k=top_k,
            filter_json=filter_json,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            time_decay_half_life_secs=time_decay_half_life_secs,
            time_decay_weight=time_decay_weight,
            time_decay_access_boost_beta=float(time_decay_access_boost_beta),
            time_decay_importance_boost_gamma=float(time_decay_importance_boost_gamma),
            consistency=consistency,
            include_attributes=include_attributes,
            include_vectors=include_vectors,
            rerank_exact=rerank_exact,
            fulltext_mode=fulltext_mode,
            phrase_slop=int(phrase_slop),
            fuzzy_distance=int(fuzzy_distance),
            field_boosts=boosts_dict,
            include_snippets=bool(include_snippets),
            snippet_max_chars=int(snippet_max_chars),
            as_of=as_of,
            validity=validity,
            record_access=bool(record_access),
            timeout_ms=int(timeout_ms) if timeout_ms is not None else None,
            guardrails=dict(guardrails) if guardrails is not None else None,
            analyze=bool(analyze),
            multi_vectors=q_multi_vecs,
            graph=q_graph,
        )

    def table_stats(self, namespace: str) -> dict[str, Any]:
        """Returns merged column and primary vector statistics without remote segment reads.

        `vector_nlist` is the maximum leaf count across visible primary IVF
        indexes. Zero with `vector_nlist_known=True` means unpartitioned.
        If any old segment lacks metadata, it is zero with the flag false.
        """
        return self._native.table_stats(namespace)

    def compact(self, namespace: str, *, force_full: bool = False) -> CompactionReport:
        """Compact WALs and segments. Full merges may emit multiple size-limited segments."""
        return self._native.compact(namespace, force_full=force_full)

    def compact_bounded(self, namespace: str, *, max_rows: int, max_bytes: int) -> CompactionReport:
        """Force a full merge with explicit per-segment input limits.

        Both limits must be positive. Bytes include canonical document JSON,
        vector payloads and slot maps. Index and compressed file sizes vary.
        Larger outputs can increase transient build memory.
        """
        return self._native.compact_bounded(namespace, max_rows=max_rows, max_bytes=max_bytes)

    def sweep_orphans(self, namespace: str, *, min_age_secs: int = 3600) -> OrphanSweepReport:
        """Reclaims unreachable crash-orphaned `.kseg` / `.del` / `.wal` objects in `namespace` older than `min_age_secs`."""
        return self._native.sweep_orphans(namespace, min_age_secs=int(min_age_secs))

    def sweep_all_orphans(self, *, min_age_secs: int = 3600) -> OrphanSweepReport:
        """Reclaims unreachable crash-orphaned objects across all active namespaces older than `min_age_secs`."""
        return self._native.sweep_all_orphans(min_age_secs=int(min_age_secs))

    def list_namespaces(self, prefix: str | None = None) -> list[str]:
        """Lists active namespaces in object storage (optionally filtered by prefix)."""
        return self._native.list_namespaces(prefix)

    def delete_namespace(self, namespace: str) -> int:
        """Permanently deletes `namespace` from local cache and remote object storage (0 leftovers)."""
        return self._native.delete_namespace(namespace)

    def evict_idle_hot(self) -> int:
        """Unloads idle Hot namespaces exceeding `idle_unload_secs` back to Warm disk cache."""
        return self._native.evict_idle_hot_namespaces()

    def unload_all_hot(self) -> int:
        """Immediately unloads all Hot namespace readers from RAM (Scale-to-Zero)."""
        return self._native.unload_all_hot_namespaces()

    def metrics(self) -> dict[str, Any]:
        """Returns live Cache, Storage, Compaction, Runtime, and Governance metrics."""
        return self._native.metrics()

    def prometheus_metrics(self) -> str:
        """Renders live engine metrics, memory pools, and Prometheus Histograms (format 0.0.4)."""
        return self._native.render_prometheus_text()

    def memory_stats(self) -> dict[str, Any]:
        """Returns per-pool and global unified MemoryManager accounting stats."""
        return self._native.memory_stats()

    def executor_stats(self) -> dict[str, Any]:
        """Returns Query CPU Pool and Background CPU Pool execution stats."""
        return self._native.executor_stats()

    def block_cache_stats(self) -> dict[str, Any]:
        """Returns scan-resistant SegmentedBlockCache (Probation / Protected LRU) stats."""
        return self._native.block_cache_stats()

    def circuit_breaker_stats(self) -> dict[str, int]:
        """Returns per-breaker trip counters for ES-style pre-allocation & cooperative guardrails."""
        return self._native.circuit_breaker_stats()

    def check_multi_query_fanout(
        self,
        fanout: int,
        *,
        guardrails: Mapping[str, Any] | None = None,
    ) -> None:
        """Checks a multi-query fanout count against `guardrails.max_multi_query_fanout` (raises `CircuitBreakerTrippedError`)."""
        self._native.check_multi_query_fanout(
            int(fanout),
            guardrails=dict(guardrails) if guardrails is not None else None,
        )

    def sys_tables(self) -> list[str]:
        """Lists all built-in read-only `__sys_*` system introspection virtual table names."""
        return self._native.sys_tables()

    def sys_table(
        self,
        table: str,
        *,
        filter: Mapping[str, Any] | None = None,
        order_by: Sequence[str | tuple[str, str] | Mapping[str, Any]] | None = None,
        columns: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> TableBatch:
        """Queries a built-in read-only `__sys_*` virtual table as a typed columnar `TableBatch`.

        The returned `TableBatch` implements `__arrow_c_stream__` so DuckDB SQL, Polars, PyArrow,
        and Pandas can query it directly with zero copy::

            pools = db.sys_table("__sys_memory_pools")
            duckdb.sql("SELECT pool, allocated_bytes FROM pools ORDER BY allocated_bytes DESC").show()
        """
        compiled = parse_filter(filter)
        filter_json = json.dumps(compiled) if compiled is not None else None
        cols = [str(c) for c in columns] if columns is not None else None
        return self._native.sys_table(
            table,
            filter_json=filter_json,
            order_by=list(order_by) if order_by is not None else None,
            columns=cols,
            limit=int(limit) if limit is not None else None,
        )

    def slow_queries(self) -> list[dict[str, Any]]:
        """Returns recent slow-query profiles exceeding `slow_query_threshold_ms`."""
        return self._native.slow_queries()

    def heatmap_metrics(self) -> list[str]:
        """Lists all rolling latency heatmap metric series tracked by the engine."""
        return self._native.heatmap_metrics()

    def latency_heatmap(
        self,
        metric: str = "query_e2e_hot",
        *,
        format: Literal["json", "ascii", "html"] = "json",
    ) -> dict[str, Any] | str:
        """Exports the 60-slot rolling latency heatmap for `metric` as JSON dict, ASCII text, or standalone HTML."""
        return self._native.latency_heatmap(metric, format=format)

    def set_quota(
        self,
        namespace: str,
        *,
        max_docs: int | None = None,
        max_storage_bytes: int | None = None,
        max_wal_pending_bytes: int | None = None,
        max_qps: int | None = None,
        max_egress_bytes_per_min: int | None = None,
    ) -> int:
        """Persists (or clears when all fields are None) a per-namespace quota via Manifest CAS."""
        return self._native.set_namespace_quota(
            namespace,
            max_docs=max_docs,
            max_storage_bytes=max_storage_bytes,
            max_wal_pending_bytes=max_wal_pending_bytes,
            max_qps=max_qps,
            max_egress_bytes_per_min=max_egress_bytes_per_min,
        )

    def get_quota(self, namespace: str) -> dict[str, Any] | None:
        """Reads the durable per-namespace quota from the latest Manifest (or None if unset)."""
        return self._native.get_namespace_quota(namespace)

    def namespace_usage(self, namespace: str) -> dict[str, Any] | None:
        """Returns live metering counters (`read_queries`, `write_ops`, `oss_egress_bytes`, etc.)."""
        return self._native.namespace_usage(namespace)

    def all_active_usage(self) -> list[dict[str, Any]]:
        """Returns snapshots for all namespaces currently tracked in the bounded UsageLedger."""
        return self._native.all_active_usage()

    def drain_usage_events(self) -> list[dict[str, Any]]:
        """Drains evicted usage snapshots plus current active snapshots."""
        return self._native.drain_usage_events()

    def verify_namespace(
        self,
        namespace: str,
        *,
        verify_checksums: bool = True,
        detect_orphans: bool = True,
    ) -> dict[str, Any]:
        """Runs read-only integrity verification (`fsck`) against object storage for `namespace`."""
        return self._native.verify_namespace(
            namespace,
            verify_checksums=bool(verify_checksums),
            detect_orphans=bool(detect_orphans),
        )

    def pin_snapshot(
        self,
        namespace: str,
        name: str,
        *,
        ttl_secs: int | None = None,
    ) -> dict[str, Any]:
        """Creates or updates a named immutable snapshot tag protected from GC and orphan sweeping."""
        return self._native.pin_snapshot(
            namespace,
            name,
            ttl_secs=int(ttl_secs) if ttl_secs is not None else None,
        )

    def unpin_snapshot(self, namespace: str, name: str) -> bool:
        """Removes a named snapshot pin, allowing GC to reclaim its superseded artifacts."""
        return bool(self._native.unpin_snapshot(namespace, name))

    def list_snapshots(self, namespace: str) -> list[dict[str, Any]]:
        """Lists retained historical manifest epochs and any active pinned snapshot tags."""
        return self._native.list_snapshots(namespace)

    def restore(
        self,
        namespace: str,
        target: int | str | Mapping[str, Any],
    ) -> dict[str, Any]:
        """O(1) zero-rebuild restore of `namespace` to a historical epoch, tag, or timestamp."""
        return self._native.restore_namespace(namespace, target)

    def set_retention(self, namespace: str, retention_ms: int | None) -> int:
        """Sets (or clears when None) the per-namespace time-travel history retention window in ms."""
        return int(
            self._native.set_namespace_retention(
                namespace,
                int(retention_ms) if retention_ms is not None else None,
            )
        )

    def get_retention(self, namespace: str) -> int | None:
        """Reads the per-namespace time-travel retention window in ms (or None if unset)."""
        return self._native.get_namespace_retention(namespace)

    def set_schema(self, namespace: str, schema: Mapping[str, Any] | None) -> int:
        """Sets (or clears when None) the optional per-namespace schema (`flexible` / `strict`)."""
        return int(self._native.set_namespace_schema(namespace, dict(schema) if schema is not None else None))

    def get_schema(self, namespace: str) -> dict[str, Any] | None:
        """Reads the durable per-namespace attribute schema from the latest Manifest."""
        return self._native.get_namespace_schema(namespace)

    def add_column(
        self,
        namespace: str,
        name: str,
        field_type: str,
        *,
        nullable: bool = True,
        default_value: Any = None,
    ) -> int:
        """Online DDL: adds a brand-new typed column with a fresh immutable ColumnId (zero rewrite)."""
        return int(
            self._native.add_column(
                namespace,
                name,
                field_type,
                nullable=bool(nullable),
                default_value=default_value,
            )
        )

    def rename_column(self, namespace: str, old_name: str, new_name: str) -> int:
        """Online DDL: renames an active column preserving its immutable ColumnId (zero rewrite)."""
        return int(self._native.rename_column(namespace, old_name, new_name))

    def drop_column(self, namespace: str, name: str) -> int:
        """Online DDL: drops a column and permanently retires its ColumnId (zero rewrite)."""
        return int(self._native.drop_column(namespace, name))

    def column_catalog(self, namespace: str) -> dict[str, Any]:
        """Returns the durable immutable ColumnId catalog from the latest Manifest."""
        return self._native.column_catalog(namespace)

    async def asys_table(self, table: str, **kwargs: Any) -> TableBatch:
        return await asyncio.to_thread(self.sys_table, table, **kwargs)

    async def aset_quota(self, namespace: str, **kwargs: Any) -> int:
        return await asyncio.to_thread(self.set_quota, namespace, **kwargs)

    async def averify_namespace(self, namespace: str, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.verify_namespace, namespace, **kwargs)

    async def apin_snapshot(self, namespace: str, name: str, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.pin_snapshot, namespace, name, **kwargs)

    async def aunpin_snapshot(self, namespace: str, name: str) -> bool:
        return await asyncio.to_thread(self.unpin_snapshot, namespace, name)

    async def alist_snapshots(self, namespace: str) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self.list_snapshots, namespace)

    async def arestore(self, namespace: str, target: int | str | Mapping[str, Any]) -> dict[str, Any]:
        return await asyncio.to_thread(self.restore, namespace, target)

    async def aset_retention(self, namespace: str, retention_ms: int | None) -> int:
        return await asyncio.to_thread(self.set_retention, namespace, retention_ms)

    async def aset_schema(self, namespace: str, schema: Mapping[str, Any] | None) -> int:
        return await asyncio.to_thread(self.set_schema, namespace, schema)

    async def aadd_column(
        self,
        namespace: str,
        name: str,
        field_type: str,
        *,
        nullable: bool = True,
        default_value: Any = None,
    ) -> int:
        return await asyncio.to_thread(
            self.add_column,
            namespace,
            name,
            field_type,
            nullable=nullable,
            default_value=default_value,
        )

    async def arename_column(self, namespace: str, old_name: str, new_name: str) -> int:
        return await asyncio.to_thread(self.rename_column, namespace, old_name, new_name)

    async def adrop_column(self, namespace: str, name: str) -> int:
        return await asyncio.to_thread(self.drop_column, namespace, name)

    async def acolumn_catalog(self, namespace: str) -> dict[str, Any]:
        return await asyncio.to_thread(self.column_catalog, namespace)

    def close(self) -> None:
        """Gracefully shuts down background tasks and drains queued writes. Idempotent."""
        self._native.shutdown()

    @property
    def closed(self) -> bool:
        return bool(self._native.is_shutdown())

    async def aclose(self) -> None:
        await asyncio.to_thread(self.close)

    def __enter__(self) -> KallimaClient:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    async def __aenter__(self) -> KallimaClient:
        return self

    async def __aexit__(self, *exc: Any) -> None:
        await self.aclose()

    # --- Asyncio Helpers (run over GIL-releasing Rust methods via asyncio.to_thread) ---

    def warm_namespace(
        self,
        namespace: str,
        *,
        mode: Literal["metadata_only", "vector_coarse", "full"] = "vector_coarse",
    ) -> dict[str, Any]:
        """Prewarms `namespace` using P2 `IoPriority::Prewarm` + Single-Flight deduplication."""
        return self._native.warm_namespace(namespace, mode)

    def pin_namespace(self, namespace: str) -> bool:
        """Pins `namespace` in Hot RAM (exempt from Hot LRU, idle unload, memory eviction, and Disk LRU)."""
        return self._native.pin_namespace(namespace)

    def unpin_namespace(self, namespace: str) -> bool:
        """Unpins `namespace`, returning True if it was previously pinned."""
        return self._native.unpin_namespace(namespace)

    def pinned_namespaces(self) -> list[str]:
        """Returns the sorted list of currently pinned namespace IDs."""
        return self._native.pinned_namespaces()

    def multi_query(
        self,
        targets: Sequence[str | Mapping[str, Any]],
        *,
        text: str | None = None,
        vector: Sequence[float] | None = None,
        multi_vectors: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
        graph: Mapping[str, Any] | None = None,
        top_k: int = 10,
        filter: Mapping[str, Any] | None = None,
        per_namespace_top_k: int | None = None,
        rrf_k: float = 60.0,
        max_concurrency: int = 8,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
        time_decay_half_life_secs: float | None = None,
        time_decay_weight: float = 0.35,
        time_decay_access_boost_beta: float = 0.0,
        time_decay_importance_boost_gamma: float = 0.0,
        consistency: Literal["strong", "eventual"] = "strong",
        include_attributes: bool = True,
        include_vectors: bool = False,
        rerank_exact: bool = True,
        fulltext_mode: Literal["standard", "phrase", "prefix", "fuzzy"] = "standard",
        phrase_slop: int = 0,
        fuzzy_distance: int = 1,
        field_boosts: Mapping[str, float] | None = None,
        include_snippets: bool = False,
        snippet_max_chars: int = 160,
        validity: Literal["current", "all"] | int | Mapping[str, Any] | None = None,
        record_access: bool = False,
        skip_missing: bool = False,
        timeout_ms: int | None = None,
        guardrails: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Bounded parallel multi-namespace fan-out search with weighted cross-namespace RRF fusion."""
        norm_targets: list[dict[str, Any]] = []
        for t in targets:
            if isinstance(t, str):
                norm_targets.append({"namespace": t, "weight": 1.0})
            elif isinstance(t, Mapping):
                entry: dict[str, Any] = {
                    "namespace": str(t["namespace"]),
                    "weight": float(t.get("weight", 1.0)),
                }
                if t.get("filter") is not None:
                    entry["filter"] = parse_filter(t["filter"])
                norm_targets.append(entry)
            else:
                raise TypeError(f"multi_query target must be str or mapping, got {type(t).__name__}")

        q_multi_vecs = _normalize_multi_vectors(multi_vectors)
        q_graph = dict(graph) if graph is not None else None
        q_vec: list[float] | None = None
        if vector is not None:
            q_vec = [float(x) for x in vector]
        elif q_multi_vecs is None and text is not None and self.embedder is not None:
            embs = self.embedder([text])
            if embs:
                q_vec = [float(x) for x in embs[0]]

        compiled_filter = parse_filter(filter) if filter is not None else None
        filter_json = json.dumps(compiled_filter) if compiled_filter is not None else None
        boosts = {str(k): float(v) for k, v in field_boosts.items()} if field_boosts else None

        return self._native.multi_query(
            json.dumps(norm_targets),
            text=text,
            vector=q_vec,
            top_k=top_k,
            filter_json=filter_json,
            per_namespace_top_k=per_namespace_top_k,
            rrf_k=rrf_k,
            max_concurrency=max_concurrency,
            bm25_weight=bm25_weight,
            vector_weight=vector_weight,
            time_decay_half_life_secs=time_decay_half_life_secs,
            time_decay_weight=time_decay_weight,
            time_decay_access_boost_beta=float(time_decay_access_boost_beta),
            time_decay_importance_boost_gamma=float(time_decay_importance_boost_gamma),
            consistency=consistency,
            include_attributes=include_attributes,
            include_vectors=include_vectors,
            rerank_exact=rerank_exact,
            fulltext_mode=fulltext_mode,
            phrase_slop=phrase_slop,
            fuzzy_distance=fuzzy_distance,
            field_boosts=boosts,
            include_snippets=include_snippets,
            snippet_max_chars=snippet_max_chars,
            validity=validity,
            record_access=bool(record_access),
            skip_missing=skip_missing,
            timeout_ms=timeout_ms,
            guardrails=dict(guardrails) if guardrails is not None else None,
            multi_vectors=q_multi_vecs,
            graph=q_graph,
        )

    def supersede(
        self,
        namespace: str,
        old_id: str,
        new_doc: Mapping[str, Any],
        *,
        effective_at_ms: int | None = None,
        idempotency_key: str | None = None,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> dict[str, Any]:
        """Atomically invalidates `old_id` (setting `valid_until_ms` & `superseded_by`) and inserts `new_doc`
        in a single Conditional Put WAL record, preserving `old_id`'s lossless vector for historical `AtMs` search.

        Supports optional durable `idempotency_key` deduplication (survives compaction & restart)
        and OCC preconditions (`if_manifest_epoch`, `if_updated_at_ms`, `if_doc_id`, `if_absent`).
        """
        doc_dict = dict(new_doc)
        if doc_dict.get("vector") is not None:
            doc_dict["vector"] = [float(x) for x in doc_dict["vector"]]
        if doc_dict.get("named_vectors") is not None:
            doc_dict["named_vectors"] = _normalize_named_vectors(doc_dict["named_vectors"])
        if self.embedder is not None and doc_dict.get("vector") is None and doc_dict.get("text"):
            vectors = self.embedder([str(doc_dict["text"])])
            if vectors:
                doc_dict["vector"] = list(vectors[0])
        return self._native.supersede(
            namespace,
            old_id,
            doc_dict,
            effective_at_ms=int(effective_at_ms) if effective_at_ms is not None else None,
            idempotency_key=idempotency_key,
            if_manifest_epoch=if_manifest_epoch,
            if_doc_id=if_doc_id,
            if_updated_at_ms=if_updated_at_ms,
            if_absent=bool(if_absent),
        )

    def lineage(
        self,
        namespace: str,
        doc_id: str,
        *,
        consistency: Literal["strong", "eventual"] = "strong",
    ) -> dict[str, Any]:
        """Returns the ordered root-to-head supersession lineage chain containing `doc_id`."""
        return self._native.lineage(namespace, doc_id, consistency=consistency)

    def delete_where(
        self,
        namespace: str,
        *,
        filter: Mapping[str, Any] | None = None,
        expr: Mapping[str, Any] | None = None,
        validity: Literal["current", "all"] | int | Mapping[str, Any] | None = None,
        limit: int = 10_000,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Conditioned bulk delete over a consistent `ReadSnapshot` (strict Kleene NULL safety, max 50,000 docs)."""
        compiled_filter = parse_filter(filter) if filter is not None else None
        filter_json = json.dumps(compiled_filter) if compiled_filter is not None else None
        expr_json = json.dumps(dict(expr)) if expr is not None else None
        return self._native.delete_where(
            namespace,
            filter_json=filter_json,
            expr_json=expr_json,
            validity=validity,
            limit=int(limit),
            if_manifest_epoch=if_manifest_epoch,
            if_doc_id=if_doc_id,
            if_updated_at_ms=if_updated_at_ms,
            if_absent=bool(if_absent),
            dry_run=bool(dry_run),
        )

    def patch_where(
        self,
        namespace: str,
        *,
        filter: Mapping[str, Any] | None = None,
        expr: Mapping[str, Any] | None = None,
        text: str | None = None,
        attributes: Mapping[str, Any] | None = None,
        unset: Sequence[str] | None = None,
        ttl_secs: int | str | None = None,
        clear_ttl: bool = False,
        valid_from_ms: int | None = None,
        valid_until_ms: int | None = None,
        importance: float | None = None,
        validity: Literal["current", "all"] | int | Mapping[str, Any] | None = None,
        limit: int = 10_000,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Conditioned bulk partial update over a consistent `ReadSnapshot`, preserving existing vectors."""
        compiled_filter = parse_filter(filter) if filter is not None else None
        filter_json = json.dumps(compiled_filter) if compiled_filter is not None else None
        expr_json = json.dumps(dict(expr)) if expr is not None else None
        return self._native.patch_where(
            namespace,
            filter_json=filter_json,
            expr_json=expr_json,
            text=text,
            attributes=dict(attributes) if attributes is not None else None,
            unset=[str(u) for u in unset] if unset is not None else None,
            ttl_secs=ttl_secs,
            clear_ttl=bool(clear_ttl),
            valid_from_ms=int(valid_from_ms) if valid_from_ms is not None else None,
            valid_until_ms=int(valid_until_ms) if valid_until_ms is not None else None,
            importance=float(importance) if importance is not None else None,
            validity=validity,
            limit=int(limit),
            if_manifest_epoch=if_manifest_epoch,
            if_doc_id=if_doc_id,
            if_updated_at_ms=if_updated_at_ms,
            if_absent=bool(if_absent),
            dry_run=bool(dry_run),
        )

    async def awarm_namespace(
        self,
        namespace: str,
        *,
        mode: Literal["metadata_only", "vector_coarse", "full"] = "vector_coarse",
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.warm_namespace, namespace, mode=mode)

    async def apin_namespace(self, namespace: str) -> bool:
        return await asyncio.to_thread(self.pin_namespace, namespace)

    async def aunpin_namespace(self, namespace: str) -> bool:
        return await asyncio.to_thread(self.unpin_namespace, namespace)

    async def amulti_query(
        self, targets: Sequence[str | Mapping[str, Any]], **kwargs: Any
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.multi_query, list(targets), **kwargs)

    async def asupersede(
        self, namespace: str, old_id: str, new_doc: Mapping[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.supersede, namespace, old_id, dict(new_doc), **kwargs)

    async def alineage(self, namespace: str, doc_id: str, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.lineage, namespace, doc_id, **kwargs)

    async def adelete_where(self, namespace: str, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.delete_where, namespace, **kwargs)

    async def apatch_where(self, namespace: str, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.patch_where, namespace, **kwargs)

    async def aupsert(
        self, namespace: str, docs: Iterable[Mapping[str, Any]], **kwargs: Any
    ) -> WriteResult:
        return await asyncio.to_thread(self.upsert, namespace, list(docs), **kwargs)

    async def aupsert_columns(self, namespace: str, **kwargs: Any) -> WriteResult:
        return await asyncio.to_thread(self.upsert_columns, namespace, **kwargs)

    async def aupsert_df(self, namespace: str, df: Any, **kwargs: Any) -> WriteResult:
        return await asyncio.to_thread(self.upsert_df, namespace, df, **kwargs)

    async def apatch(
        self, namespace: str, patches: Iterable[Mapping[str, Any]], **kwargs: Any
    ) -> WriteResult:
        return await asyncio.to_thread(self.patch, namespace, list(patches), **kwargs)

    async def adelete(self, namespace: str, ids: Sequence[str], **kwargs: Any) -> WriteResult:
        return await asyncio.to_thread(self.delete, namespace, list(ids), **kwargs)

    async def aupsert_edges(
        self, namespace: str, edges: Iterable[Mapping[str, Any]], **kwargs: Any
    ) -> WriteResult:
        return await asyncio.to_thread(self.upsert_edges, namespace, list(edges), **kwargs)

    async def adelete_edges(
        self, namespace: str, edge_ids: Sequence[str], **kwargs: Any
    ) -> WriteResult:
        return await asyncio.to_thread(self.delete_edges, namespace, list(edge_ids), **kwargs)

    async def aexpand_graph(
        self, namespace: str, options: Mapping[str, Any], **kwargs: Any
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self.expand_graph, namespace, dict(options), **kwargs)

    async def aget(self, namespace: str, ids: Sequence[str], **kwargs: Any) -> list[Document]:
        return await asyncio.to_thread(self.get, namespace, list(ids), **kwargs)

    async def acount(self, namespace: str, **kwargs: Any) -> int:
        return await asyncio.to_thread(self.count, namespace, **kwargs)

    async def aaggregate(self, namespace: str, **kwargs: Any) -> AggregateResponse:
        return await asyncio.to_thread(self.aggregate, namespace, **kwargs)

    async def ascan(self, namespace: str, **kwargs: Any) -> ScanResponse:
        return await asyncio.to_thread(self.scan, namespace, **kwargs)

    async def abranch_namespace(self, source_namespace: str, target_namespace: str) -> BranchReport:
        return await asyncio.to_thread(self.branch_namespace, source_namespace, target_namespace)

    async def aquery(self, namespace: str, **kwargs: Any) -> QueryResponse:
        return await asyncio.to_thread(self.query, namespace, **kwargs)

    async def aexplain(self, namespace: str, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.explain, namespace, **kwargs)

    async def atable_stats(self, namespace: str) -> dict[str, Any]:
        return await asyncio.to_thread(self.table_stats, namespace)

    async def acompact(self, namespace: str, *, force_full: bool = False) -> CompactionReport:
        return await asyncio.to_thread(self.compact, namespace, force_full=force_full)

    async def acompact_bounded(self, namespace: str, *, max_rows: int, max_bytes: int) -> CompactionReport:
        return await asyncio.to_thread(
            self.compact_bounded, namespace, max_rows=max_rows, max_bytes=max_bytes
        )

    async def asweep_orphans(self, namespace: str, *, min_age_secs: int = 3600) -> OrphanSweepReport:
        return await asyncio.to_thread(self.sweep_orphans, namespace, min_age_secs=min_age_secs)

    async def asweep_all_orphans(self, *, min_age_secs: int = 3600) -> OrphanSweepReport:
        return await asyncio.to_thread(self.sweep_all_orphans, min_age_secs=min_age_secs)

    async def alist_namespaces(self, prefix: str | None = None) -> list[str]:
        return await asyncio.to_thread(self.list_namespaces, prefix)

    async def adelete_namespace(self, namespace: str) -> int:
        return await asyncio.to_thread(self.delete_namespace, namespace)

    def set_tenant_key(self, namespace: str, key_id: str, key_hex: str) -> int:
        """Installs or rotates a per-tenant 32-byte AES-256 KEK (64-char hex) for `namespace`.

        Returns the newly active key version. Requires `encryption_master_key_hex` enabled at open().
        """
        return int(self._native.set_tenant_key(namespace, key_id, key_hex))

    def revoke_tenant_key(self, namespace: str) -> bool:
        """Instantly crypto-shreds `namespace` by revoking its KEKs and purging local caches."""
        return bool(self._native.revoke_tenant_key(namespace))

    async def aset_tenant_key(self, namespace: str, key_id: str, key_hex: str) -> int:
        return await asyncio.to_thread(self.set_tenant_key, namespace, key_id, key_hex)

    async def arevoke_tenant_key(self, namespace: str) -> bool:
        return await asyncio.to_thread(self.revoke_tenant_key, namespace)


def _split_bucket_and_prefix(rest: str, explicit_prefix: str | None) -> tuple[str, str | None]:
    cleaned = rest.strip("/")
    if not cleaned:
        raise ValueError("Object-storage URI must include a bucket name, e.g. 'oss://my-bucket'")
    parts = cleaned.split("/", 1)
    bucket = parts[0]
    uri_prefix = parts[1].strip("/") if len(parts) > 1 and parts[1].strip("/") else None
    if explicit_prefix and uri_prefix:
        prefix: str | None = f"{uri_prefix}/{explicit_prefix.strip('/')}"
    else:
        prefix = explicit_prefix.strip("/") if explicit_prefix else uri_prefix
    return bucket, prefix


def open(
    uri: str | os.PathLike[str] = "./data/kallima",
    *,
    config_path: str | os.PathLike[str] | None = None,
    cache_dir: str | os.PathLike[str] | None = None,
    region: str | None = None,
    endpoint: str | None = None,
    access_key_id: str | None = None,
    secret_access_key: str | None = None,
    prefix: str | None = None,
    allow_http: bool = False,
    virtual_hosted_style: bool = False,
    max_hot_namespaces: int = 64,
    max_disk_bytes: int = 2 * 1024 * 1024 * 1024,
    idle_unload_secs: int = 45,
    eventual_window_ms: int = 5000,
    max_snapshot_handles: int = 16,
    max_pinned_namespaces: int = 8,
    compaction_concurrency: int = 1,
    writer_memory_bytes: int = 15 * 1024 * 1024,
    wal_count_threshold: int = 16,
    wal_bytes_threshold: int = 4 * 1024 * 1024,
    gc_grace_period_secs: int = 300,
    max_segments: int = 4,
    tier_size_ratio: int = 4,
    scalar_segment_pruning: bool = False,
    group_commit_ms: int = 0,
    group_commit_max_ops: int = 256,
    group_commit_max_bytes: int = 1024 * 1024,
    max_delta_bytes_per_ns: int = 16 * 1024 * 1024,
    max_total_delta_bytes: int = 64 * 1024 * 1024,
    fulltext_engine: str = "tantivy-split-v1",
    vector_engine: str = "flat-sq8-v1",
    default_tokenizer: str = "bilingual-bigram-v1",
    auto_compact: bool = False,
    auto_orphan_sweep: bool = False,
    tick_interval_ms: int = 500,
    s3_head_page_keys: int = 128,
    s3_compact_head: bool = False,
    s3_coalesce_ranges: bool = False,
    cluster_ivf_partitions: bool = False,
    max_parallel_ranges: int = 4,
    adaptive_ranges: bool = False,
    adaptive_ivf_probes: bool = False,
    low_dim_ivf_probe_multiplier: int = 1,
    global_ivf_probes: bool = False,
    shared_ivf_rerank: bool = False,
    reuse_ivf_window: bool = False,
    lazy_vector_concurrency: int = 1,
    docs_range_overfetch_bytes: int = 384 * 1024,
    io_max_retries: int = 3,
    max_bg_bytes_per_sec: int = 32 * 1024 * 1024,
    hedged_read_delay_ms: int = 0,
    memory_budget_bytes: int = 512 * 1024 * 1024,
    block_cache_bytes: int = 64 * 1024 * 1024,
    rerank_disk_cache: str = "off",
    slow_query_threshold_ms: int = 250,
    guardrails: Mapping[str, Any] | None = None,
    encryption_master_key_hex: str | None = None,
    encryption_key_id: str | None = None,
    worker_threads: int = 2,
    embedder: EmbedFn | None = None,
) -> KallimaClient:
    """Opens an in-process embedded `KallimaClient`.

    `adaptive_ivf_probes=True` lets an unfiltered primary vector query on
    high-dimensional cosine data probe more IVF cells when centroid scores
    cluster closely. Multiple segments share up to 24 additional probes.
    A single segment keeps its own adaptive limit. This may increase Range
    traffic. Disabled by default.

    `low_dim_ivf_probe_multiplier` (integer 1–8, default 1) widens the IVF
    search for unfiltered primary cosine queries with exact reranking,
    up to 256 dimensions, top_k <= 32 and at most 8 immutable segments.
    Eligible 2-bit v1/v2 segments with more than 160 leaves probe at most
    384 leaves and 64 groups each. Flat v1 reranks max(64, 4 * top_k) rows
    per segment, including after a full warm-up. This reduces the ordinary
    mmap limit from 128 to 64 at top_k=10 and from 256 to 128 at top_k=32.
    Hierarchical v2 may rerank up to 256 rows per segment. Wider probing can
    change the approximate candidate order and decrease recall. Measure both
    recall and Range costs before enabling. Queries that exceed the reserved
    memory budget fail without silently lowering the multiplier.

    `global_ivf_probes=True` enables approximate cross-segment probing only
    with `low_dim_ivf_probe_multiplier=4`. It applies to eligible unfiltered
    primary cosine queries with exact reranking across 2–8 fully visible,
    homogeneous low-dimensional flat 2-bit KRBQ segments. Each segment keeps
    its first three probe waves. The fourth wave ranks centroids across
    all segments and keeps the highest-scoring half, rounded up.
    Per-segment exact rerank limits stay unchanged. This can reduce
    Range requests and lower recall. Disabled by default.

    `shared_ivf_rerank=True` lets unfiltered, high-dimensional cosine queries
    share a window of up to max(5 * top_k, 32) candidates for exact scoring
    across remote 2-bit IVF segments. Segments restricted by TTL or validity
    rerank independently. Requires exact reranking. Approximate candidate
    selection may affect recall. Disabled by default.

    `s3_coalesce_ranges=True` allows bounded extra bytes for fewer cold
    S3 reads of IVF partitions and segment footers. `cluster_ivf_partitions=True`
    changes the layout of newly built eligible 2-bit cosine indexes. Upgrade
    every reader first. Older readers reject these segments.
    `reuse_ivf_window=True` retains one query vector and the corresponding
    shared IVF candidates in memory until replacement or engine drop. Requires
    `shared_ivf_rerank=True`. Repeats recheck visibility and rerun exact scoring.
    Disabled by default.

    `lazy_vector_concurrency` limits simultaneous lazy IVF segment searches
    to 1 (default), 2 or 4. All segments share the same Range budget.

    `s3_head_page_keys` sets the native S3 namespace head LIST limit (1–1000,
    default 128). A larger page can save round trips on high-latency stores
    at the cost of listing more keys per refresh. Truncated pages use log scans.

    `s3_compact_head=True` negotiates gzip on S3 head pages and uses the
    ".wal" LIST delimiter for unchanged hot reads on ordered buckets. Endpoints
    can return plain XML. A changed or ambiguous page triggers normal discovery.

    `adaptive_ranges=True` allows each query to vary its Range concurrency with
    measured request latency and available memory. `max_parallel_ranges` remains
    the upper bound (default 4). Use a larger bound for high-latency stores.

    `rerank_disk_cache` optionally admits exact vector rows to the shared disk
    cache on first use ("always") or a memory hit ("repeated"). Disabled by
    default and for encrypted stores. Cache files may contain raw vector data.

    `docs_range_overfetch_bytes` caps the total extra compressed bytes read
    across gaps between `docs.kcol` text ranges in one ranked query (384 KiB
    by default). Only the native S3 backend uses measured latency to bridge
    gaps. Set it to zero to read only the requested ranges.

    `scalar_segment_pruning=True` records small exact value sets when compacting
    and skips segments disjoint from equality or IN filters during search.

    Supported `uri` formats:
    - Ephemeral in-memory store (3-second zero-config onboarding): `":memory:"` or `"memory://"`
    - Local directory: `"./my_db"`, `"/var/lib/kallima"`, or `"local://./my_db"`
    - Aliyun OSS (native atomic `x-oss-forbid-overwrite`): `"oss://bucket"` or `"oss://bucket/prefix"`
    - Tencent COS (native atomic `x-cos-forbid-overwrite`): `"cos://bucket"` or `"cos://bucket/prefix"`
    - AWS S3 / Cloudflare R2 / MinIO (`If-None-Match: *`): `"s3://bucket"` or `"s3://bucket/prefix"`
    """
    if config_path is not None:
        native = _NativeEngine.open_from_toml(os.fspath(config_path), worker_threads)
        return KallimaClient(native, embedder=embedder)

    if rerank_disk_cache not in ("off", "always", "repeated"):
        raise ValueError("rerank_disk_cache must be off, always or repeated")
    if type(s3_head_page_keys) is not int or not 1 <= s3_head_page_keys <= 1000:
        raise ValueError("s3_head_page_keys must be an integer between 1 and 1000")
    if type(low_dim_ivf_probe_multiplier) is not int or not 1 <= low_dim_ivf_probe_multiplier <= 8:
        raise ValueError("low_dim_ivf_probe_multiplier must be an integer between 1 and 8")
    if type(global_ivf_probes) is not bool:
        raise ValueError("global_ivf_probes must be a boolean")
    if type(lazy_vector_concurrency) is not int or lazy_vector_concurrency not in (1, 2, 4):
        raise ValueError("lazy_vector_concurrency must be 1, 2 or 4")

    uri_str = os.fspath(uri)
    temp_dir_obj: tempfile.TemporaryDirectory[str] | None = None

    if uri_str in (":memory:", "memory://"):
        storage_cfg: dict[str, Any] = {"backend": "memory"}
        if cache_dir is None:
            temp_dir_obj = tempfile.TemporaryDirectory(prefix="kallima_mem_cache_")
            resolved_cache_dir = temp_dir_obj.name
        else:
            resolved_cache_dir = os.fspath(cache_dir)
    elif uri_str.startswith("oss://"):
        bucket, merged_prefix = _split_bucket_and_prefix(uri_str[len("oss://") :], prefix)
        reg = region or os.environ.get("KALLIMA_OSS_REGION") or "oss-cn-hangzhou"
        norm_reg = reg if reg.startswith("oss-") else f"oss-{reg}"
        ep = endpoint or os.environ.get("KALLIMA_OSS_ENDPOINT") or f"https://{norm_reg}.aliyuncs.com"
        storage_cfg = {
            "backend": "oss",
            "bucket": bucket,
            "endpoint": ep,
            "access_key_id": access_key_id,
            "access_key_secret": secret_access_key,
            "prefix": merged_prefix,
        }
        if cache_dir is None:
            temp_dir_obj = tempfile.TemporaryDirectory(prefix=f"kallima_oss_{bucket}_")
            resolved_cache_dir = temp_dir_obj.name
        else:
            resolved_cache_dir = os.fspath(cache_dir)
    elif uri_str.startswith("cos://"):
        bucket, merged_prefix = _split_bucket_and_prefix(uri_str[len("cos://") :], prefix)
        reg = region or os.environ.get("KALLIMA_COS_REGION") or "ap-guangzhou"
        ep = endpoint or os.environ.get("KALLIMA_COS_ENDPOINT") or f"https://cos.{reg}.myqcloud.com"
        storage_cfg = {
            "backend": "cos",
            "bucket": bucket,
            "endpoint": ep,
            "secret_id": access_key_id,
            "secret_key": secret_access_key,
            "prefix": merged_prefix,
        }
        if cache_dir is None:
            temp_dir_obj = tempfile.TemporaryDirectory(prefix=f"kallima_cos_{bucket}_")
            resolved_cache_dir = temp_dir_obj.name
        else:
            resolved_cache_dir = os.fspath(cache_dir)
    elif uri_str.startswith("s3://"):
        bucket, merged_prefix = _split_bucket_and_prefix(uri_str[len("s3://") :], prefix)
        storage_cfg = {
            "backend": "s3",
            "bucket": bucket,
            "region": region or os.environ.get("AWS_REGION") or "us-east-1",
            "endpoint": endpoint,
            "access_key_id": access_key_id,
            "secret_access_key": secret_access_key,
            "allow_http": allow_http or bool(endpoint and endpoint.startswith("http://")),
            "virtual_hosted_style": virtual_hosted_style,
            "prefix": merged_prefix,
        }
        if cache_dir is None:
            temp_dir_obj = tempfile.TemporaryDirectory(prefix=f"kallima_s3_{bucket}_")
            resolved_cache_dir = temp_dir_obj.name
        else:
            resolved_cache_dir = os.fspath(cache_dir)
    else:
        local_base = Path(uri_str[len("local://") :] if uri_str.startswith("local://") else uri_str)
        storage_cfg = {
            "backend": "local",
            "local_root": str(local_base / "objects"),
        }
        resolved_cache_dir = (
            os.fspath(cache_dir) if cache_dir is not None else str(local_base / "cache")
        )

    engine_cfg: dict[str, Any] = {
        "storage": storage_cfg,
        "cache": {
            "dir": resolved_cache_dir,
            "max_disk_bytes": int(max_disk_bytes),
            "max_hot_namespaces": int(max_hot_namespaces),
            "idle_unload_secs": int(idle_unload_secs),
            "eventual_window_ms": int(eventual_window_ms),
            "max_snapshot_handles": int(max_snapshot_handles),
            "max_pinned_namespaces": int(max_pinned_namespaces),
        },
        "compaction": {
            "concurrency": int(compaction_concurrency),
            "writer_memory_bytes": int(writer_memory_bytes),
            "wal_count_threshold": int(wal_count_threshold),
            "wal_bytes_threshold": int(wal_bytes_threshold),
            "gc_grace_period_secs": int(gc_grace_period_secs),
            "max_segments": int(max_segments),
            "tier_size_ratio": int(tier_size_ratio),
        },
        "write": {
            "group_commit_ms": int(group_commit_ms),
            "group_commit_max_ops": int(group_commit_max_ops),
            "group_commit_max_bytes": int(group_commit_max_bytes),
            "max_delta_bytes_per_ns": int(max_delta_bytes_per_ns),
            "max_total_delta_bytes": int(max_total_delta_bytes),
        },
        "io": {
            "s3_head_page_keys": s3_head_page_keys,
            "s3_compact_head": bool(s3_compact_head),
            "s3_coalesce_ranges": bool(s3_coalesce_ranges),
            "max_parallel_ranges": int(max_parallel_ranges),
            "adaptive_ranges": bool(adaptive_ranges),
            "docs_range_overfetch_bytes": int(docs_range_overfetch_bytes),
            "max_retries": int(io_max_retries),
            "max_bg_bytes_per_sec": int(max_bg_bytes_per_sec),
            "hedged_read_delay_ms": int(hedged_read_delay_ms),
        },
        "scheduler": {
            "auto_compact": bool(auto_compact),
            "auto_orphan_sweep": bool(auto_orphan_sweep),
            "tick_interval_ms": int(tick_interval_ms),
        },
        "runtime": {
            "memory_budget_bytes": int(memory_budget_bytes),
            "block_cache_bytes": int(block_cache_bytes),
        },
        "observability": {
            "slow_query_threshold_ms": int(slow_query_threshold_ms),
        },
        "rerank_disk_cache": rerank_disk_cache,
        "default_fulltext_engine": fulltext_engine,
        "scalar_segment_pruning": bool(scalar_segment_pruning),
        "default_vector_engine": vector_engine,
        "adaptive_ivf_probes": bool(adaptive_ivf_probes),
        "low_dim_ivf_probe_multiplier": low_dim_ivf_probe_multiplier,
        "global_ivf_probes": global_ivf_probes,
        "shared_ivf_rerank": bool(shared_ivf_rerank),
        "reuse_ivf_window": bool(reuse_ivf_window),
        "cluster_ivf_partitions": bool(cluster_ivf_partitions),
        "lazy_vector_concurrency": lazy_vector_concurrency,
        "default_tokenizer": default_tokenizer,
    }
    if guardrails is not None:
        engine_cfg["guardrails"] = dict(guardrails)
    if encryption_master_key_hex is not None or encryption_key_id is not None:
        enc_cfg: dict[str, Any] = {}
        if encryption_master_key_hex is not None:
            enc_cfg["master_key_hex"] = encryption_master_key_hex
        if encryption_key_id is not None:
            enc_cfg["key_id"] = encryption_key_id
        engine_cfg["encryption"] = enc_cfg

    native = _NativeEngine.open_from_json(json.dumps(engine_cfg), worker_threads)
    return KallimaClient(native, embedder=embedder, temp_cache_dir=temp_dir_obj)
