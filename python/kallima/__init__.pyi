from __future__ import annotations

import os
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

__version__: str

AttrVal = bool | int | float | str | list[str]
EmbedFn = Callable[[Sequence[str]], Sequence[Sequence[float]]]
SnapshotRefLike = int | str | Mapping[str, Any]
ValidityScopeLike = Literal["current", "all"] | int | Mapping[str, Any]

class QuotaExceededError(RuntimeError): ...
class PreconditionFailedError(RuntimeError): ...
class SnapshotExpiredError(RuntimeError): ...
class ResourceExhaustedError(RuntimeError): ...
class DeadlineExceededError(RuntimeError): ...
class CircuitBreakerTrippedError(RuntimeError): ...

class Document:
    @property
    def id(self) -> str: ...
    @property
    def text(self) -> str | None: ...
    @property
    def vector(self) -> list[float] | None: ...
    @property
    def named_vectors(self) -> dict[str, list[float]]: ...
    @property
    def attributes(self) -> dict[str, AttrVal]: ...
    @property
    def created_at_ms(self) -> int: ...
    @property
    def updated_at_ms(self) -> int: ...
    @property
    def expires_at_ms(self) -> int | None: ...
    @property
    def valid_from_ms(self) -> int | None: ...
    @property
    def valid_until_ms(self) -> int | None: ...
    @property
    def superseded_by(self) -> str | None: ...
    @property
    def access_count(self) -> int: ...
    @property
    def last_accessed_at_ms(self) -> int | None: ...
    @property
    def importance(self) -> float | None: ...
    def to_dict(self) -> dict[str, Any]: ...

class ScoredDoc:
    @property
    def id(self) -> str: ...
    @property
    def score(self) -> float: ...
    @property
    def bm25_score(self) -> float | None: ...
    @property
    def vector_score(self) -> float | None: ...
    @property
    def graph_score(self) -> float | None: ...
    @property
    def text(self) -> str | None: ...
    @property
    def vector(self) -> list[float] | None: ...
    @property
    def named_vectors(self) -> dict[str, list[float]]: ...
    @property
    def attributes(self) -> dict[str, AttrVal]: ...
    @property
    def created_at_ms(self) -> int: ...
    @property
    def updated_at_ms(self) -> int: ...
    @property
    def expires_at_ms(self) -> int | None: ...
    @property
    def valid_from_ms(self) -> int | None: ...
    @property
    def valid_until_ms(self) -> int | None: ...
    @property
    def superseded_by(self) -> str | None: ...
    @property
    def access_count(self) -> int: ...
    @property
    def last_accessed_at_ms(self) -> int | None: ...
    @property
    def importance(self) -> float | None: ...
    @property
    def snippet(self) -> str | None: ...
    def to_dict(self) -> dict[str, Any]: ...

class ArrowStream:
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def to_arrow(self) -> Any: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...

class TableBatch:
    @property
    def num_rows(self) -> int: ...
    @property
    def columns(self) -> list[str]: ...
    @property
    def schema(self) -> list[tuple[str, str]]: ...
    def __len__(self) -> int: ...
    def to_dicts(self) -> list[dict[str, Any]]: ...
    def arrow_stream(self) -> ArrowStream: ...
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def to_arrow(self) -> Any: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...

class QueryResponse:
    @property
    def namespace(self) -> str: ...
    @property
    def took_ms(self) -> float: ...
    @property
    def cache_status(self) -> Literal["hot", "warm", "cold"]: ...
    @property
    def results(self) -> list[ScoredDoc]: ...
    @property
    def profile(self) -> dict[str, Any] | None: ...
    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> ScoredDoc: ...
    def arrow_stream(self) -> ArrowStream: ...
    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any: ...
    def to_arrow(self) -> Any: ...
    def to_polars(self) -> Any: ...
    def to_pandas(self) -> Any: ...
    def to_dict(self) -> dict[str, Any]: ...

class ScanResponse:
    @property
    def namespace(self) -> str: ...
    @property
    def next_cursor(self) -> str | None: ...
    @property
    def snapshot(self) -> dict[str, Any] | None: ...
    @property
    def took_ms(self) -> float: ...
    @property
    def cache_status(self) -> Literal["hot", "warm", "cold"]: ...
    @property
    def documents(self) -> list[Document]: ...
    def __len__(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

class AggregateResponse:
    @property
    def namespace(self) -> str: ...
    @property
    def total_matched(self) -> int: ...
    @property
    def cache_status(self) -> Literal["hot", "warm", "cold"]: ...
    @property
    def took_ms(self) -> float: ...
    @property
    def groups(self) -> list[dict[str, Any]]: ...
    def to_dict(self) -> dict[str, Any]: ...

class BranchReport:
    @property
    def source_namespace(self) -> str: ...
    @property
    def target_namespace(self) -> str: ...
    @property
    def copied_segment_id(self) -> str | None: ...
    @property
    def copied_segment_count(self) -> int: ...
    @property
    def copied_wal_count(self) -> int: ...
    @property
    def copied_bytes(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

class WriteResult:
    @property
    def namespace(self) -> str: ...
    @property
    def wal_seq(self) -> int: ...
    @property
    def affected_count(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

class CompactionReport:
    @property
    def performed(self) -> bool: ...
    @property
    def new_epoch(self) -> int: ...
    @property
    def compacted_wal_seq(self) -> int: ...
    @property
    def live_docs(self) -> int: ...
    @property
    def ttl_purged_docs(self) -> int: ...
    @property
    def gc_deleted_objects(self) -> int: ...
    @property
    def segment_size_bytes(self) -> int: ...
    @property
    def written_bytes(self) -> int: ...
    @property
    def segments_before(self) -> int: ...
    @property
    def segments_after(self) -> int: ...
    @property
    def merged_segments(self) -> int: ...
    @property
    def updated_del_bitmaps(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

class OrphanSweepReport:
    @property
    def namespaces_scanned(self) -> int: ...
    @property
    def orphan_objects_deleted(self) -> int: ...
    @property
    def orphan_bytes_reclaimed(self) -> int: ...
    def to_dict(self) -> dict[str, Any]: ...

def parse_filter(spec: Mapping[str, Any] | None) -> dict[str, Any] | None: ...

class OpenAIEmbedder:
    model: str
    base_url: str
    dimensions: int | None
    total_tokens: int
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
    ) -> None: ...
    @property
    def estimated_cost_rmb(self) -> float: ...
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...
    def __call__(self, texts: Sequence[str]) -> list[list[float]]: ...

class BailianEmbedder(OpenAIEmbedder):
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
    ) -> None: ...

class KallimaClient:
    embedder: EmbedFn | None
    def upsert(
        self,
        namespace: str,
        docs: Iterable[Mapping[str, Any]],
        *,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> WriteResult: ...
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
    ) -> WriteResult: ...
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
    ) -> WriteResult: ...
    def patch(
        self,
        namespace: str,
        patches: Iterable[Mapping[str, Any]],
        *,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> WriteResult: ...
    def delete(
        self,
        namespace: str,
        ids: Sequence[str],
        *,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> WriteResult: ...
    def upsert_edges(
        self,
        namespace: str,
        edges: Iterable[Mapping[str, Any]],
        *,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> WriteResult: ...
    def delete_edges(
        self,
        namespace: str,
        edge_ids: Sequence[str],
        *,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
    ) -> WriteResult: ...
    def expand_graph(
        self,
        namespace: str,
        options: Mapping[str, Any],
        *,
        consistency: Literal["strong", "eventual"] = "strong",
        as_of: SnapshotRefLike | None = None,
        validity: ValidityScopeLike | None = None,
    ) -> dict[str, Any]: ...
    def get(
        self,
        namespace: str,
        ids: Sequence[str],
        *,
        include_vectors: bool = False,
        consistency: Literal["strong", "eventual"] = "strong",
        as_of: SnapshotRefLike | None = None,
    ) -> list[Document]: ...
    def count(
        self,
        namespace: str,
        *,
        filter: Mapping[str, Any] | None = None,
        consistency: Literal["strong", "eventual"] = "strong",
        as_of: SnapshotRefLike | None = None,
    ) -> int: ...
    def open_read_snapshot(
        self,
        namespace: str,
        *,
        consistency: Literal["strong", "eventual"] = "strong",
    ) -> dict[str, Any]: ...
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
        as_of: SnapshotRefLike | None = None,
        validity: ValidityScopeLike | None = None,
        guardrails: Mapping[str, Any] | None = None,
    ) -> AggregateResponse: ...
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
        as_of: SnapshotRefLike | None = None,
        snapshot: Mapping[str, Any] | None = None,
        validity: ValidityScopeLike | None = None,
        guardrails: Mapping[str, Any] | None = None,
    ) -> ScanResponse: ...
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
    ) -> ArrowStream: ...
    def to_arrow(self, namespace: str, **kwargs: Any) -> Any: ...
    def to_polars(self, namespace: str, **kwargs: Any) -> Any: ...
    def to_pandas(self, namespace: str, **kwargs: Any) -> Any: ...
    def branch_namespace(self, source_namespace: str, target_namespace: str) -> BranchReport: ...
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
        as_of: SnapshotRefLike | None = None,
        validity: ValidityScopeLike | None = None,
        record_access: bool = False,
        profile: bool = False,
        timeout_ms: int | None = None,
        guardrails: Mapping[str, Any] | None = None,
    ) -> QueryResponse: ...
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
        as_of: SnapshotRefLike | None = None,
        validity: ValidityScopeLike | None = None,
        record_access: bool = False,
        timeout_ms: int | None = None,
        guardrails: Mapping[str, Any] | None = None,
        analyze: bool = False,
    ) -> dict[str, Any]: ...
    def table_stats(self, namespace: str) -> dict[str, Any]: ...
    def compact(self, namespace: str, *, force_full: bool = False) -> CompactionReport: ...
    def compact_bounded(self, namespace: str, *, max_rows: int, max_bytes: int) -> CompactionReport: ...
    def sweep_orphans(self, namespace: str, *, min_age_secs: int = 3600) -> OrphanSweepReport: ...
    def sweep_all_orphans(self, *, min_age_secs: int = 3600) -> OrphanSweepReport: ...
    def list_namespaces(self, prefix: str | None = None) -> list[str]: ...
    def delete_namespace(self, namespace: str) -> int: ...
    def evict_idle_hot(self) -> int: ...
    def unload_all_hot(self) -> int: ...
    def metrics(self) -> dict[str, Any]: ...
    def prometheus_metrics(self) -> str: ...
    def memory_stats(self) -> dict[str, Any]: ...
    def executor_stats(self) -> dict[str, Any]: ...
    def block_cache_stats(self) -> dict[str, Any]: ...
    def circuit_breaker_stats(self) -> dict[str, int]: ...
    def check_multi_query_fanout(
        self,
        fanout: int,
        *,
        guardrails: Mapping[str, Any] | None = None,
    ) -> None: ...
    def sys_tables(self) -> list[str]: ...
    def sys_table(
        self,
        table: str,
        *,
        filter: Mapping[str, Any] | None = None,
        order_by: Sequence[str | tuple[str, str] | Mapping[str, Any]] | None = None,
        columns: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> TableBatch: ...
    def slow_queries(self) -> list[dict[str, Any]]: ...
    def heatmap_metrics(self) -> list[str]: ...
    def latency_heatmap(
        self,
        metric: str = "query_e2e_hot",
        *,
        format: Literal["json", "ascii", "html"] = "json",
    ) -> dict[str, Any] | str: ...
    def set_quota(
        self,
        namespace: str,
        *,
        max_docs: int | None = None,
        max_storage_bytes: int | None = None,
        max_wal_pending_bytes: int | None = None,
        max_qps: int | None = None,
        max_egress_bytes_per_min: int | None = None,
    ) -> int: ...
    def get_quota(self, namespace: str) -> dict[str, Any] | None: ...
    def namespace_usage(self, namespace: str) -> dict[str, Any] | None: ...
    def all_active_usage(self) -> list[dict[str, Any]]: ...
    def drain_usage_events(self) -> list[dict[str, Any]]: ...
    def verify_namespace(
        self,
        namespace: str,
        *,
        verify_checksums: bool = True,
        detect_orphans: bool = True,
    ) -> dict[str, Any]: ...
    def pin_snapshot(
        self,
        namespace: str,
        name: str,
        *,
        ttl_secs: int | None = None,
    ) -> dict[str, Any]: ...
    def unpin_snapshot(self, namespace: str, name: str) -> bool: ...
    def list_snapshots(self, namespace: str) -> list[dict[str, Any]]: ...
    def restore(self, namespace: str, target: SnapshotRefLike) -> dict[str, Any]: ...
    def set_retention(self, namespace: str, retention_ms: int | None) -> int: ...
    def get_retention(self, namespace: str) -> int | None: ...
    def set_schema(self, namespace: str, schema: Mapping[str, Any] | None) -> int: ...
    def get_schema(self, namespace: str) -> dict[str, Any] | None: ...
    def add_column(
        self,
        namespace: str,
        name: str,
        field_type: str,
        *,
        nullable: bool = True,
        default_value: Any = None,
    ) -> int: ...
    def rename_column(self, namespace: str, old_name: str, new_name: str) -> int: ...
    def drop_column(self, namespace: str, name: str) -> int: ...
    def column_catalog(self, namespace: str) -> dict[str, Any]: ...
    async def asys_table(self, table: str, **kwargs: Any) -> TableBatch: ...
    async def aset_quota(self, namespace: str, **kwargs: Any) -> int: ...
    async def averify_namespace(self, namespace: str, **kwargs: Any) -> dict[str, Any]: ...
    async def apin_snapshot(self, namespace: str, name: str, **kwargs: Any) -> dict[str, Any]: ...
    async def aunpin_snapshot(self, namespace: str, name: str) -> bool: ...
    async def alist_snapshots(self, namespace: str) -> list[dict[str, Any]]: ...
    async def arestore(self, namespace: str, target: SnapshotRefLike) -> dict[str, Any]: ...
    async def aset_retention(self, namespace: str, retention_ms: int | None) -> int: ...
    async def aset_schema(self, namespace: str, schema: Mapping[str, Any] | None) -> int: ...
    async def aadd_column(
        self,
        namespace: str,
        name: str,
        field_type: str,
        *,
        nullable: bool = True,
        default_value: Any = None,
    ) -> int: ...
    async def arename_column(self, namespace: str, old_name: str, new_name: str) -> int: ...
    async def adrop_column(self, namespace: str, name: str) -> int: ...
    async def acolumn_catalog(self, namespace: str) -> dict[str, Any]: ...
    def warm_namespace(
        self,
        namespace: str,
        *,
        mode: Literal["metadata_only", "vector_coarse", "full"] = "vector_coarse",
    ) -> dict[str, Any]: ...
    def pin_namespace(self, namespace: str) -> bool: ...
    def unpin_namespace(self, namespace: str) -> bool: ...
    def pinned_namespaces(self) -> list[str]: ...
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
        validity: ValidityScopeLike | None = None,
        record_access: bool = False,
        skip_missing: bool = False,
        timeout_ms: int | None = None,
        guardrails: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]: ...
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
    ) -> dict[str, Any]: ...
    def lineage(
        self,
        namespace: str,
        doc_id: str,
        *,
        consistency: Literal["strong", "eventual"] = "strong",
    ) -> dict[str, Any]: ...
    def delete_where(
        self,
        namespace: str,
        *,
        filter: Mapping[str, Any] | None = None,
        expr: Mapping[str, Any] | None = None,
        validity: ValidityScopeLike | None = None,
        limit: int = 10_000,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]: ...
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
        validity: ValidityScopeLike | None = None,
        limit: int = 10_000,
        if_manifest_epoch: int | None = None,
        if_doc_id: str | None = None,
        if_updated_at_ms: int | None = None,
        if_absent: bool = False,
        dry_run: bool = False,
    ) -> dict[str, Any]: ...
    async def awarm_namespace(
        self,
        namespace: str,
        *,
        mode: Literal["metadata_only", "vector_coarse", "full"] = "vector_coarse",
    ) -> dict[str, Any]: ...
    async def apin_namespace(self, namespace: str) -> bool: ...
    async def aunpin_namespace(self, namespace: str) -> bool: ...
    async def amulti_query(
        self, targets: Sequence[str | Mapping[str, Any]], **kwargs: Any
    ) -> dict[str, Any]: ...
    async def asupersede(
        self, namespace: str, old_id: str, new_doc: Mapping[str, Any], **kwargs: Any
    ) -> dict[str, Any]: ...
    async def alineage(self, namespace: str, doc_id: str, **kwargs: Any) -> dict[str, Any]: ...
    async def adelete_where(self, namespace: str, **kwargs: Any) -> dict[str, Any]: ...
    async def apatch_where(self, namespace: str, **kwargs: Any) -> dict[str, Any]: ...
    def close(self) -> None: ...
    @property
    def closed(self) -> bool: ...
    async def aclose(self) -> None: ...
    def __enter__(self) -> KallimaClient: ...
    def __exit__(self, *exc: Any) -> None: ...
    async def __aenter__(self) -> KallimaClient: ...
    async def __aexit__(self, *exc: Any) -> None: ...
    async def aupsert(self, namespace: str, docs: Iterable[Mapping[str, Any]], **kwargs: Any) -> WriteResult: ...
    async def aupsert_columns(self, namespace: str, **kwargs: Any) -> WriteResult: ...
    async def aupsert_df(self, namespace: str, df: Any, **kwargs: Any) -> WriteResult: ...
    async def apatch(self, namespace: str, patches: Iterable[Mapping[str, Any]], **kwargs: Any) -> WriteResult: ...
    async def adelete(self, namespace: str, ids: Sequence[str], **kwargs: Any) -> WriteResult: ...
    async def aupsert_edges(self, namespace: str, edges: Iterable[Mapping[str, Any]], **kwargs: Any) -> WriteResult: ...
    async def adelete_edges(self, namespace: str, edge_ids: Sequence[str], **kwargs: Any) -> WriteResult: ...
    async def aexpand_graph(self, namespace: str, options: Mapping[str, Any], **kwargs: Any) -> dict[str, Any]: ...
    async def aget(self, namespace: str, ids: Sequence[str], **kwargs: Any) -> list[Document]: ...
    async def acount(self, namespace: str, **kwargs: Any) -> int: ...
    async def aaggregate(self, namespace: str, **kwargs: Any) -> AggregateResponse: ...
    async def ascan(self, namespace: str, **kwargs: Any) -> ScanResponse: ...
    async def abranch_namespace(self, source_namespace: str, target_namespace: str) -> BranchReport: ...
    async def aquery(self, namespace: str, **kwargs: Any) -> QueryResponse: ...
    async def aexplain(self, namespace: str, **kwargs: Any) -> dict[str, Any]: ...
    async def atable_stats(self, namespace: str) -> dict[str, Any]: ...
    async def acompact(self, namespace: str, *, force_full: bool = False) -> CompactionReport: ...
    async def acompact_bounded(self, namespace: str, *, max_rows: int, max_bytes: int) -> CompactionReport: ...
    async def asweep_orphans(self, namespace: str, *, min_age_secs: int = 3600) -> OrphanSweepReport: ...
    async def asweep_all_orphans(self, *, min_age_secs: int = 3600) -> OrphanSweepReport: ...
    async def alist_namespaces(self, prefix: str | None = None) -> list[str]: ...
    async def adelete_namespace(self, namespace: str) -> int: ...
    def set_tenant_key(self, namespace: str, key_id: str, key_hex: str) -> int: ...
    def revoke_tenant_key(self, namespace: str) -> bool: ...
    async def aset_tenant_key(self, namespace: str, key_id: str, key_hex: str) -> int: ...
    async def arevoke_tenant_key(self, namespace: str) -> bool: ...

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
    max_disk_bytes: int = 2147483648,
    idle_unload_secs: int = 45,
    eventual_window_ms: int = 5000,
    max_snapshot_handles: int = 16,
    max_pinned_namespaces: int = 8,
    compaction_concurrency: int = 1,
    writer_memory_bytes: int = 15728640,
    wal_count_threshold: int = 16,
    wal_bytes_threshold: int = 4194304,
    gc_grace_period_secs: int = 300,
    max_segments: int = 4,
    tier_size_ratio: int = 4,
    scalar_segment_pruning: bool = False,
    group_commit_ms: int = 0,
    group_commit_max_ops: int = 256,
    group_commit_max_bytes: int = 1048576,
    max_delta_bytes_per_ns: int = 16777216,
    max_total_delta_bytes: int = 67108864,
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
    docs_range_overfetch_bytes: int = 393216,
    io_max_retries: int = 3,
    max_bg_bytes_per_sec: int = 33554432,
    hedged_read_delay_ms: int = 0,
    memory_budget_bytes: int = 536870912,
    block_cache_bytes: int = 67108864,
    rerank_disk_cache: str = "off",
    slow_query_threshold_ms: int = 250,
    guardrails: Mapping[str, Any] | None = None,
    encryption_master_key_hex: str | None = None,
    encryption_key_id: str | None = None,
    worker_threads: int = 2,
    embedder: EmbedFn | None = None,
) -> KallimaClient: ...
