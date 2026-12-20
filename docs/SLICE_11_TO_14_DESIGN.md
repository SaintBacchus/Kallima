# Kallima Phase 3 Kernel Deepening Design Spec: Slices 11–14

> **Status**: Implementation-Grade Architecture Spec (Phase 3 Kernel Roadmap, following completed Slices 1–10)
> **Strategic Positioning**: **Serverless Multi-Tenant Hybrid Search + Agent Long-Term Memory + Million-to-Ten-Million-Scale Low-Cost Cold Search**
> **Reference Architectures**: Turbopuffer (`ANN v3` hierarchical RaBitQ + prewarm/pinning + CMK), Quickwit (`Split` `Hotcache` S3 Range), Microsoft SPFresh, SlateDB (`RFC-0025`), Chroma (`wal3`), Graphiti/Zep (Bi-Temporal Memory), Letta (Hierarchical/ACT-R Memory).
> **Hard Invariants**: All 4 slices strictly obey [AGENTS.md](../AGENTS.md) — pure embedded 5-layer isolation, zero daemon/Raft, 2C2G-first (`CARGO_BUILD_JOBS=2`, peak RSS `< 512 MiB` on `--profile lite` and streaming compaction), zero third-party index leaks outside `index/`, zero production `.unwrap()`/`.expect()`, `ManualClock` determinism, and 100% backward compatibility with `.kseg v1/v2`, `KRBQ v1`, `KSPL v1`, and `Manifest v1–v3`.

---

## Executive Summary & Execution Order

| Slice | Theme | Primary Layers | Key Differentiation | Exit Metric |
| :--- | :--- | :--- | :--- | :--- |
| **Slice 11** | End-to-End 2C2G Streaming Compaction + `KRBQ` Per-Partition Filter Pruning + `warm`/`pin`/`multi_query` | L1, L2, L3, L4 | Closes end-to-end 1M streaming RAM gap; cuts filtered cold egress before Range GET; eliminates multi-ns cold tail | `100k×768d` full engine `compact_full` `VmHWM < 256 MiB`; Bloom prunes `>= 50%` partitions at `0` false negatives; `warm_namespace` cuts cold tail `> 5×` |
| **Slice 12** | Agent-Native Bi-Temporal Memory (`valid_from`/`valid_until`), Atomic `supersede`, Bulk DML (`delete_where`/`patch_where`) & ACT-R Decay | L0, L1, L3, L4, Py | True 2D time (`as_of` × `valid_at`), zero-hallucination fact evolution, cognitive reinforcement decay | Bi-temporal 2D parity 100%; atomic `supersede` zero-tear; `delete_where`/`patch_where` exact oracle match; `0` extra OSS PUTs on read |
| **Slice 13** | Zero-Daemon Embedded Graph Memory (`edges.kcol` 1–2 Hop Tri-Branch RRF) + Multi-Vector Fields + `ORDER BY`/Numeric Agg | L0, L1, L2, L3, L4, Py | Multi-hop reasoning without Neo4j + heterogeneous multi-vector spaces with independent Range cold fetch | 2-hop multi-hop recall `>= 0.95`; `0 B` overhead when graph unused; multi-vector Range isolates unused spaces `100%` |
| **Slice 14** | 10M-Scale Cold Search: Tantivy `Hotcache` Term-Level Range (`KSPL v2`), 2-Level `KRBQ v2` + `AVX-512`, & Chunked AEAD BYOK Encryption (`KENC v1`) | L0, L1, L2, L3, L4 | Quickwit-grade `< 2%` cold BM25 + Turbopuffer-grade 2-level RaBitQ + Range-compatible tenant encryption | Cold BM25 downloads `< 5%` of `ft.idx` with exact score parity; 2-level `KRBQ v2` scales `nlist > 1024`; chunked AEAD preserves HTTP `Range` |

---

## Slice 11: End-to-End 2C2G Streaming Compaction, Per-Partition Filter Pruning (`KRBQ`) & `warm`/`pin`/`multi_query`

### 11.1 Problem & Goals
Slice 10 proved that [`IvfRabitqVectorBackend::build_streaming`](../crates/kallima-core/src/index/vector/ivf_rabitq.rs#L753) builds `1,000,000 × 768d` (`2.93 GiB` raw `f32`) in just **`41.8 MiB` `VmHWM`**, and [`LazyRabitqHandle`](../crates/kallima-core/src/cache/lazy_rabitq.rs#L116) cold-queries a `3.47 GiB` segment by downloading **`0.90%` (`31.2 MiB`)**. Three real production bottlenecks remain in the end-to-end engine path:
1. [`Compactor::compact_namespace_opts`](../crates/kallima-core/src/compact/mod.rs) still loads all vectors of merged suffix segments into `suffix_live_docs: Vec<Document>`, builds `docs.kcol`/`docs_vec.bin` from that slice, and reads the entire `.kseg` into memory via `fs::read(&kseg_out)` before `put_create` — capping single-segment end-to-end compaction below ~150k vectors on a 2C2G box.
2. Under 1%–10% filters on `100k–1M` segments (`allow_set.len() > 256`), [`LazyRabitqHandle`](../crates/kallima-core/src/cache/lazy_rabitq.rs#L116) currently fetches `nprobe` partitions *before* learning whether a partition even contains any documents matching the filter.
3. Multi-namespace Agent workloads (e.g., querying `org_kb` + `user_alice` + `session_42` simultaneously) suffer from the slowest cold namespace tail latency and lack explicit `warm_namespace` / `pin_namespace` / `multi_query` primitives.

### 11.2 End-to-End Out-of-Core Streaming Compaction (`compact/mod.rs`, `storage/kseg.rs`, `storage/mod.rs`)

1. **Decouple Metadata Merge from Vector Payload**:
   - Introduce internal `CompactDocRef`:
     ```rust
     enum VectorSource {
         None,
         /// Vector lives inside an already-mmap'd suffix segment `docs_vec.bin` (0 heap copy!).
         SegmentSlot { seg_idx: usize, vec_slot: usize },
         /// Vector came from an uncompacted WAL batch (bounded by `max_delta_bytes_per_ns`).
         Inline(Vec<f32>),
     }
     struct CompactDocEntry {
         meta_doc: Document, // `meta_doc.vector` is always `None` here!
         vector_src: VectorSource,
     }
     ```
   - When merging suffix segments `split_idx..k`, load only lightweight metadata from `docs.kcol` (skipping `docs_vec.bin` heap copies!), resolving `VectorSource::SegmentSlot` via O(1) `MmapDocStore::doc_vec_slot`.
2. **Streaming `docs_vec.bin` Writer (`write_docs_vec_bin_streaming`)**:
   - In [storage/kseg.rs](../crates/kallima-core/src/storage/kseg.rs), add `write_docs_vec_bin_streaming` writing `KDVC` header + `vec_slots: [i32; N]` + streaming `f32` bytes (reading directly from `MmapDocStore::raw_vec_bytes_by_slot` or `Inline`) through a `256 KiB` `BufWriter`.
   - Pass a zero-RAM `StreamingDocsVecIter` over this temporary `docs_vec.bin` directly into `vec_backend.build_streaming(...)`!
   - Add `pack_kseg_from_staged_files(meta, kcol_path, docs_vec_path_opt, ft_path_opt, vec_path_opt, output_kseg)` so `pack_kseg` streams `vec.idx` and `docs_vec.bin` directly from staged disk paths with `64 KiB` buffers (`0` duplicate file copies).
3. **Streaming File Upload (`StorageClient::put_create_file`)**:
   - In [storage/mod.rs](../crates/kallima-core/src/storage/mod.rs):
     - For files `<= 8 MiB`: keep single-shot `put_create` (`PutMode::Create`).
     - For large `.kseg` files (`> 8 MiB`, fresh ULID key `segments/{ulid}.kseg`): stream chunks (`8 MiB` parts) via `ObjectStore::put_multipart` under `IoPriority::Background` (with automatic `abort()` on error!). Atomicity & OCC are still 100% enforced by the subsequent `PutMode::Create` Manifest CAS (`manifests/{epoch:012}.json`), and local cache warming renames/hardlinks `kseg_out` or unpacks directly from disk without buffering the full `.kseg` in RAM!
4. **Streaming Local Disk Cache Promotion**:
   - When compaction finishes a large `ivf-rabitq*` segment (`> 16 MiB`), seed only `kseg_v2_footer.json` + `docs.kcol` + `vec_header.bin` into local cache (respecting `max_disk_bytes`), rather than keeping the full `3.5 GiB` file unpacked in RAM/cache.

### 11.3 Per-Partition Filter Summary & Pre-Range Pruning (`KRBQ` Flag `1 << 3`)

- Extend [ivf_rabitq.rs](../crates/kallima-core/src/index/vector/ivf_rabitq.rs) with **100% backward-compatible** optional partition summaries:
  - Flag: `KRBQ_FLAG_HAS_PART_SUMMARY: u32 = 1 << 3` (header stays `80 B`; `part_summary_off` placed immediately after `Partition Directory` and before `partitions_off`, so `ensure_krbq_coarse_header` fetches `[Header + f16 Centroids + Partition Directory + Partition Summaries]` in **the exact same single Range GET**!).
  - Fixed `80 B` per partition (`KrbqPartitionSummary`):
    ```rust
    pub struct KrbqPartitionSummary {
        /// 512-bit (8 x u64) 2-hash Split-Block Bloom filter over `(field, discrete_value)` pairs.
        pub bloom: [u64; 8],
        /// Exact min/max `created_at_ms` of docs in this partition (for range pruning).
        pub min_created_at_ms: i64,
        pub max_created_at_ms: i64,
    }
    ```
    Total overhead at `nlist = 1000`: only **`80 KiB`**!
  - Populate via an optional `PartitionSummaryInput` callback passed from `Compactor` (hashing `AttrValue::{Bool, I64, String}` and every element of `StringList` using deterministic FNV-1a + SplitMix64 double hashing).
  - **Zero-False-Negative Pruning (`Filter::may_match_partition_summary`)**:
    - `Eq { field, value }` -> check Bloom bit pair for `(field, value)`.
    - `In { field, values }` -> true iff ANY value matches Bloom.
    - `Contains { field, value }` / `ContainsAny` / `ContainsAll` -> check element Bloom bits.
    - `And(children)` -> true iff ALL children may match; `Or(children)` -> true iff ANY child may match.
    - Unsupported/negated/numeric-range ops (`Ne`, `Gt`, `Regex`, `Not`) conservatively return `true` (never false-negative!).
  - In [`LazyRabitqHandle`](../crates/kallima-core/src/cache/lazy_rabitq.rs#L116): before fetching wave partitions via `fetch_partitions_batch`, drop any partition where `!filter.may_match_partition_summary(&summary)` — saving 50%–90% of filtered cold Range bytes!

### 11.4 Prewarm, Pinning & Cross-Namespace Fan-Out (`cache/mod.rs`, `engine.rs`, `kallima-py`)

1. **`WarmMode` & `KallimaEngine::warm_namespace(&self, ns: &str, mode: WarmMode) -> Result<WarmReport>`**:
   - `WarmMode::MetadataOnly`: fetches Manifest + `docs.kcol` (plus uncompacted WALs).
   - `WarmMode::VectorCoarse` (default for Agent chat-open prewarm): fetches Manifest + `docs.kcol` + `vec_header.bin` (for `ivf-rabitq*`) or `vec.idx` (for small `flat-*`).
   - `WarmMode::Full`: materializes all components into local NVMe & opens Hot handle.
   - Safe to call speculatively (runs through existing Single-Flight lock so concurrent warm + query coalesce into 1 fetch!).
2. **`pin_namespace(ns)` / `unpin_namespace(ns)`**:
   - Add `CacheConfig::max_pinned_namespaces: usize` (default `8` on 2C2G; `#[serde(default)]`).
   - Pinned namespaces are skipped by `Hot` LRU eviction and background idle reaper; pinning beyond `max_pinned_namespaces` returns `KallimaError::QuotaExceeded`.
3. **`KallimaEngine::multi_query(&self, req: MultiQueryRequest) -> Result<MultiQueryResponse>`**:
   - `MultiQueryRequest { namespaces: Vec<String>, query: QueryRequest, max_concurrency: usize, fail_fast: bool, namespace_weights: BTreeMap<String, f32> }`.
   - Fans out across `namespaces` via `futures::stream::iter(...).buffer_unordered(max_concurrency.clamp(1, 16))`.
   - Merges per-namespace hits globally using Score-Calibrated RRF / weighted score normalization, tagging each `MultiQueryHit` with `namespace: String`, plus per-namespace latency/cache-tier telemetry (`MultiQueryNsStatus`).
4. **Python SDK Bindings**: `db.warm_namespace(ns, mode="vector_coarse")`, `db.pin_namespace(ns)` / `db.unpin_namespace(ns)`, `db.multi_query(namespaces, ..., namespace_weights=...)` + async variants `awarm_namespace` / `amulti_query`.

### 11.5 Slice 11 Verification Harness
- New integration test `crates/kallima-core/tests/streaming_compact_and_fanout.rs`:
  1. `test_streaming_compaction_matches_legacy_and_bounds_rss`: compacts `10k × 512d` via streaming path (`put_create_file` multipart threshold lowered to `1 MiB` in test) -> bit-exact query results, `fsck` healthy, 0 orphan files on injected mid-upload failure.
  2. `test_krbq_partition_bloom_pruning_zero_false_negatives_and_cuts_egress`: creates `10k × 256d` clustered by tenant/category -> asserts 100% recall parity vs brute-force Oracle across `Eq`/`In`/`Contains`/`And`/`Or`/`Not`/`Regex`, and asserts filtered cold Range downloads `< 50%` of unfiltered partitions.
  3. `test_warm_pin_and_multi_query_fanout`: verifies `warm_namespace` transitions `Cold -> Hot`, `pin_namespace` survives Hot LRU thrash & idle clock advance, respects `max_pinned_namespaces`, and `multi_query` fuses 5 heterogeneous namespaces cleanly.
- Python pytest: `test_slice11_warm_pin_and_multi_query_python_sdk`.

---

## Slice 12: Agent-Native Bi-Temporal Memory, Atomic `supersede`, Conditioned Bulk DML & ACT-R Reinforced Decay

### 12.1 Problem & Goals
Real AI Agents constantly update beliefs ("User lived in Beijing in 2024; moved to Shanghai in March 2026"). Standard vector stores force an ugly dilemma:
- Hard overwrite/delete loses historical facts ("Where did Alice live last year?").
- Appending without invalidation causes contradictory facts to both rank high, triggering LLM hallucination.
- Monotonic creation-time decay forgets core stable preferences that the user confirms every week.

Slice 12 adds **native Bi-Temporal fact validity + atomic superseding + conditioned bulk DML + cognitive ACT-R reinforcement** directly into Kallima's Layer 0–4 kernel with **0 breaking changes**.

### 12.2 Layer 0 & Layer 1 Bi-Temporal Extensions (`types.rs`, `storage/wal.rs`, `storage/kcol.rs`)

1. **`Document` & `UpsertDoc` (100% `#[serde(default)]` backward-compatible)**:
   ```rust
   pub struct Document {
       pub id: String,
       pub text: Option<String>,
       pub vector: Option<Vec<f32>>,
       #[serde(default)]
       pub attributes: BTreeMap<String, AttrValue>,
       pub created_at_ms: i64,
       pub updated_at_ms: i64,
       pub expires_at_ms: Option<i64>,
       /// Real-world event validity start (`None` => valid since `created_at_ms`).
       #[serde(default)]
       pub valid_from_ms: Option<i64>,
       /// Real-world event validity end (`None` => still currently valid).
       #[serde(default)]
       pub valid_until_ms: Option<i64>,
       /// Optional doc_id of the superseding fact that invalidated this document.
       #[serde(default)]
       pub superseded_by: Option<String>,
       /// Reinforcement access count for ACT-R cognitive decay (0 for legacy docs).
       #[serde(default)]
       pub access_count: u32,
       /// Timestamp of last recall reinforcement.
       #[serde(default)]
       pub last_accessed_at_ms: Option<i64>,
   }
   ```
   Helper invariant:
   ```rust
   impl Document {
       #[inline]
       pub fn is_valid_at(&self, valid_at_ms: i64) -> bool {
           let from = self.valid_from_ms.unwrap_or(self.created_at_ms);
           from <= valid_at_ms && self.valid_until_ms.is_none_or(|until| valid_at_ms < until)
       }
   }
   ```
2. **`ValidityScope` on `QueryRequest` / `ScanRequest` / `CountRequest`**:
   ```rust
   #[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
   #[serde(rename_all = "snake_case", tag = "mode", content = "ms")]
   pub enum ValidityScope {
       /// Exclude facts invalidated at `now_ms` (`valid_until <= now` or `valid_from > now`).
       #[default]
       Current,
       /// Point-in-world-time validity (`valid_from <= t < valid_until`), composable with `as_of`!
       AtMs(i64),
       /// Include all superseded / future facts (audit & lineage).
       All,
   }
   ```
3. **`docs.kcol` Columnar Storage**:
   - Store `_valid_from_ms` (optional `i64` column + 256-row ZoneMap), `_valid_until_ms` (optional `i64` column + ZoneMap), `_superseded_by` (optional string column), and `_access_count` / `_last_accessed_at_ms` ONLY when non-default values exist in the segment (`0` extra bytes for non-bitemporal segments!).
   - Legacy `.kcol` files without these columns transparently report `valid_from = created_at_ms`, `valid_until = None`, `superseded_by = None`, `access_count = 0`.

### 12.3 Atomic `supersede`, Lineage Traversal & Conditioned Bulk DML (`storage/wal.rs`, `engine.rs`)

1. **Atomic `WalOp::Supersede`**:
   ```rust
   WalOp::Supersede {
       old_id: String,
       new_document: Document,
       effective_at_ms: i64,
   }
   ```
   - `KallimaEngine::supersede(&self, ns, old_id, new_doc, effective_at_ms, condition)`:
     - Verifies `old_id` exists & is currently valid (or fails with `NotFound` / `PreconditionFailed`).
     - Commits ONE atomic WAL entry: sets `old_doc.valid_until_ms = Some(effective_at_ms)`, `old_doc.superseded_by = Some(new_doc.id)`, AND inserts `new_doc` with `valid_from_ms = Some(effective_at_ms)` — **vector of `old_doc` preserved** (historical `AtMs` vector queries still recall `old_doc` cleanly!).
   - `KallimaEngine::lineage(&self, ns, doc_id, max_depth) -> Result<Vec<Document>>`: walks `superseded_by` links to return the chronological evolution chain of a fact.
2. **Conditioned Bulk DML (`delete_where` & `patch_where`)**:
   - `engine.delete_where(ns, filter, limit, condition) -> Result<BulkDmlReport>`
   - `engine.patch_where(ns, filter, patch_template, limit, condition) -> Result<BulkDmlReport>`
   - Evaluates `filter` against the strongly consistent namespace view (`docs.kcol` + `DeltaOverlay`), caps matched IDs at `limit.min(50_000)` (2C2G safety guard), and writes matched `WalOp::Delete` / `WalOp::Patch` operations in bounded WAL batches (preserving `WriteCondition::IfManifestEpochEq`).

### 12.4 Cognitive ACT-R Access-Reinforced Decay (`query/mod.rs`, `engine.rs`)

- Extend [`TimeDecayConfig`](../crates/kallima-core/src/query/mod.rs#L29) (`#[serde(default)]`):
  ```rust
  pub struct TimeDecayConfig {
      pub half_life_secs: f64,
      pub weight: f64,
      /// Log-access half-life multiplier beta (`0.0` = pure legacy exponential decay).
      #[serde(default)]
      pub access_boost: f64,
      /// Optional numeric attribute field (e.g. `"importance"`) multiplying effective half-life.
      #[serde(default)]
      pub importance_field: Option<String>,
      /// Importance multiplier gamma (default `0.0`).
      #[serde(default)]
      pub importance_weight: f64,
      /// Use `max(created_at_ms, last_accessed_at_ms)` as decay anchor when true.
      #[serde(default)]
      pub anchor_on_last_access: bool,
  }
  ```
  Formula:
  $$H_{\text{eff}} = H \cdot \left(1 + \beta \ln(1 + \text{access\_count})\right) \cdot \left(1 + \gamma \cdot \max(0, \text{importance})\right)$$
- **Zero-Write-Amplification Reinforcement**:
  - Explicit `engine.reinforce(ns, doc_ids)` commits a compact `WalOp::Patch` / `WalOp::Reinforce { ids, accessed_at_ms }` batch.
  - Optional `QueryRequest::record_access: bool` increments an in-memory bounded per-namespace `AccessBuffer` (capped at `4,096` entries per Hot ns, `0` OSS PUTs on read!), folded into scoring immediately and flushed opportunistically on the next write or compaction!

### 12.5 Slice 12 Verification Harness
- New integration test `crates/kallima-core/tests/bitemporal_dml_and_memory.rs`:
  1. `test_bitemporal_2d_matrix_as_of_times_valid_at_and_supersede_lineage`: verifies all 4 quadrants of `(as_of epoch T1/T2) × (valid_at world-time W1/W2)` across Hot WAL, Cold restart, and Compacted `.kseg v2`, plus `lineage()`.
  2. `test_delete_where_and_patch_where_oracle_parity_and_occ`: verifies bulk filter-driven delete/patch parity across multi-segment LSM + DeltaOverlay + OCC conflict rejection.
  3. `test_actr_reinforced_decay_monotonicity_with_manual_clock`: deterministic `ManualClock` test proving frequently recalled / high-importance memories outrank stale noise while `access_boost = 0.0` preserves 100% legacy scores.
- Python pytest: `test_slice12_bitemporal_supersede_bulk_dml_and_actr_python_sdk`.

---

## Slice 13: Zero-Daemon Embedded Graph Memory (`edges.kcol` 1–2 Hop Tri-Branch RRF), Named Multi-Vector Spaces & `ORDER BY`/Numeric Aggregations

### 13.1 Problem & Goals
1. **Multi-hop Agent Recall without Neo4j**: Agents frequently need 1–2 hop relational recall (e.g., `"Which cloud provider does Alice's current database project use?"` -> `Alice --owns--> Kallima --runs_on--> Aliyun_OSS`), which pure lexical + single-hop vector search misses.
2. **Multi-Vector Representation**: Real RAG/Agent documents often carry multiple distinct embeddings (`title_vec` + `content_vec`, or `text_vec` + `code_vec` / `image_vec`) with different dimensions or metrics.
3. **Analytical Completeness without DataFusion Bloat**: Users routinely ask for `ORDER BY importance DESC, created_at_ms DESC` on `scan` and `SUM/AVG/MIN/MAX` on `aggregate`.

### 13.2 Embedded Columnar Graph Store (`edges.kcol`, `KEDG v1`) & Tri-Branch RRF

1. **Layer 0 Graph Model (`types.rs` / `graph.rs`)**:
   ```rust
   #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
   pub struct EdgeRecord {
       pub id: String,
       pub src: String,          // normalized entity key (e.g. "person:alice")
       pub rel: String,          // relation label (e.g. "works_on")
       pub dst: String,          // target entity key (e.g. "project:kallima")
       #[serde(default)]
       pub doc_id: Option<String>, // optional provenance document ID
       #[serde(default = "default_edge_weight")]
       pub weight: f32,
       #[serde(default)]
       pub valid_from_ms: Option<i64>,
       #[serde(default)]
       pub valid_until_ms: Option<i64>,
   }
   ```
   - `WalOp::UpsertEdges { edges: Vec<EdgeRecord> }` and `WalOp::DeleteEdges { edge_ids: Vec<String> }`, replayed into a bounded `DeltaOverlay.edges` map (strictly accounted in `DeltaOverlay` heap bytes for Slice 3 backpressure!).
2. **`edges.kcol` (`KEDG v1`) Binary Format inside `.kseg v2`**:
   - Stored ONLY when a segment has `>= 1` live edge (`0 B` overhead for non-graph namespaces!).
   - Layout (independently HTTP-Range fetchable via `.kseg v2` footer entry `"edges.kcol"`):
     ```text
     [Header (32B): "KEDG" | ver=1 | num_entities | num_rels | num_edges | flags]
     [Entity Dictionary: sorted UTF-8 strings + u32 offsets -> O(log V) binary search]
     [Relation Dictionary: UTF-8 strings + u32 offsets]
     [Forward CSR: offsets[V+1] + sorted edge_indices]
     [Reverse CSR: offsets[V+1] + sorted edge_indices]
     [Edge Payload Columns: src_id, rel_id, dst_id, doc_idx (i32, -1 if none), weight (f32),
      valid_from_ms (i64), valid_until_ms (i64), edge_id_strings]
     ```
3. **1–2 Hop Subgraph Expansion & Tri-Branch RRF (`query/mod.rs`, `engine.rs`)**:
   - `GraphQueryOptions` on `QueryRequest` (`#[serde(default)]`):
     - `seed_entities: Vec<String>`
     - `entity_attr_field: Option<String>` (auto-seeds entities from Stage-1 BM25/Vector top-K hit `StringList` attributes!)
     - `rel_filter: Vec<String>` (empty = all relations)
     - `max_hops: u8` (clamped `1..=2` on 2C2G)
     - `hop_decay: f32` (default `0.5`)
     - `max_expanded_docs: usize` (default `64`, hard cap `256`)
   - Traversal respects `ValidityScope` (`valid_from_ms`/`valid_until_ms`) and segment deletion bitmaps (`doc_idx` liveness!).
   - Extend `rrf_fuse` to **Tri-Branch Score-Calibrated RRF** (`bm25_weight`, `vector_weight`, `graph_weight` — when `graph_hits.is_empty()`, mathematically 100% identical to existing 2-branch `rrf_fuse`!).

### 13.3 Named Multi-Vector Fields (`types.rs`, `storage/kseg.rs`, `cache/mod.rs`, `compact/mod.rs`)

- Backward-compatible `#[serde(default)] pub named_vectors: BTreeMap<String, Vec<f32>>` on `Document` and `UpsertDoc` (validation rejects empty or non-`[a-zA-Z0-9_-]{1,32}` names and caps at `8` vector spaces per namespace).
- `Manifest.named_vectors: BTreeMap<String, VectorSpaceMeta>` (`{ dim, metric, vector_engine }`), `#[serde(default)]`.
- Inside `.kseg v2`, each named space `name` gets its own independently Range-addressable entries:
  - `vec.{name}.idx` (built with `VectorBackend::build_streaming`)
  - `docs_vec.{name}.bin` (`KDVC v1`, `Raw` when `ivf-rabitq*` or `> 2 MiB`)
- `SegmentNeeds` gains `named_vectors: SmallVec<[String; 2]>` (or `Vec<String>`): cold queries specifying `vector_field = Some("title")` download **ZERO bytes** of `"content"`'s index or vectors!
- `QueryRequest` adds `vector_field: Option<String>` (default = primary `Document.vector`) and `multi_vectors: Vec<WeightedVectorQuery>` (`{ field, vector, weight }`) fused cleanly in RRF.

### 13.4 `docs.kcol` `ORDER BY` Scan & Numeric Aggregations (`storage/kcol.rs`, `engine.rs`)

- Extend `ScanRequest` with `order_by: Option<OrderBySpec { field: String, descending: bool }>` (bounded top-N / cursor sort over `docs.kcol` + `DeltaOverlay`, leveraging numeric ZoneMaps to skip non-qualifying 256-row blocks when `limit` is small!).
- Extend `AggregateRequest` with `metrics: Vec<AggMetric>` (`Count`, `Sum(field)`, `Avg(field)`, `Min(field)`, `Max(field)`), computed in a single streaming pass over `docs.kcol` typed `I64`/`F64` columns with zero heap cloning!

### 13.5 Slice 13 Verification Harness
- New integration test `crates/kallima-core/tests/graph_memory_and_multivector.rs`:
  1. `test_embedded_graph_1_and_2_hop_bitemporal_tri_branch_rrf`: constructs multi-hop Agent knowledge graph, verifies 2-hop recall finds target doc unreachable by direct BM25 or Vector alone, respects `valid_at` edge invalidation, and verifies `0 B` `edges.kcol` overhead for plain namespaces.
  2. `test_named_multivector_heterogeneous_dims_and_range_isolation`: creates namespace with `title` (`256d Cosine`) + `body` (`512d L2`), compacts to `.kseg v2`, asserts cold query on `title` downloads 0 bytes of `body`'s index/vectors and achieves `Recall@10 = 1.000`.
  3. `test_scan_order_by_and_numeric_aggregations_parity`: verifies `ORDER BY` + `SUM/AVG/MIN/MAX` exact parity against brute-force oracle across multi-segment LSM + DeltaOverlay + TTL.
- Python pytest: `test_slice13_graph_multivector_and_analytics_python_sdk`.

---

## Slice 14: 10M-Scale Cold Search — Tantivy `Hotcache` Term-Level Range (`KSPL v2`), 2-Level `KRBQ v2` + `AVX-512`, & Chunked AEAD BYOK Encryption (`KENC v1`)

### 14.1 Problem & Goals
1. **Cold Lexical Search at `100k–1M+` Docs**: Currently `.kseg v2` skips `vec.idx`/`docs_vec.bin` on cold BM25, but still downloads the entire `ft.idx` (`40–300 MiB` on `1M` docs).
2. **Scaling Beyond `1M` to `10M+` Vectors**: Single-level `KRBQ v1` caps `nlist = 1024` (at `10M`, each partition holds `~10,000` vectors -> `nprobe = 48` scans `480k` vectors). Moreover, `build_streaming` is single-threaded and lacks `AVX-512 VPOPCNTDQ`.
3. **Zero-Trust Regulated Multi-Tenancy**: Enterprise users storing sensitive Agent memories on shared S3/OSS buckets require **client-side per-tenant envelope encryption (BYOK)** *without* breaking `.kseg v2` HTTP `Range` partial cold reads!

### 14.2 Quickwit-Style Full-Text `Hotcache` + Term-Level HTTP `Range` (`tantivy-split-v2`)

- Register new backward-compatible full-text backend **`"tantivy-split-v2"`** in [tantivy_backend.rs](../crates/kallima-core/src/index/fulltext/tantivy_backend.rs) (keeping `"tantivy-split-v1"` 100% readable & default for small `< 2 MiB` segments):
  - **Build-Time `Hotcache` Capture (Exact Quickwit Pattern)**:
    1. Build Tantivy index into `work_dir` -> pack into single `KSPL v2` file with `EntryEncoding::Raw` inside `.kseg v2` (uncompressed inner files so every byte offset is directly HTTP-Range addressable!).
    2. Wrap the packed split in a tiny `RecordingDirectory` and run Tantivy's `Index::open` + schema/term-dictionary FST header warmup -> records the exact hot byte ranges (`meta.json`, `.term` FST root/blocks, `.fieldnorm` headers — typically `1%–3%` of `ft.idx`).
    3. Append a zstd-compressed `Hotcache` block + fixed 32-byte `KSP2` trailer at the end of `ft.idx` (`[files... | hotcache_zst | KSP2 trailer]`).
  - **Cold Term-Level Range Search (`LazyTantivyHandle` in `cache/lazy_ft.rs`)**:
    1. On cold BM25 against a large `tantivy-split-v2` segment (`> 2 MiB`), fetch ONLY the `KSP2` trailer + `Hotcache` (1–2 Range GETs -> cached in `seg_dir/ft_hotcache.bin`).
    2. Open Tantivy `Index` backed by `RangeCachedDirectory`: reads hitting `Hotcache` or local `64 KiB`-aligned block cache (`seg_dir/ft_blocks/b_{id}.bin`) serve at `0 RTT`; cache-miss posting/position slices fetch ONLY the missing `64 KiB`-aligned byte ranges via `StorageClient::get_ranges_coalesced`!
    3. **Target**: On `50k–1M` doc segments, cold BM25 downloads **`< 5%` (`< 2%` at 1M)** of `ft.idx` with **bit-exact BM25 scores** matching local `mmap`!

### 14.3 2-Level Hierarchical `KRBQ v2` + Multi-Thread Pass 2 + `AVX-512 VPOPCNTDQ`

1. **2-Level Coarse Tree (`KRBQ_FLAG_HIERARCHICAL_L2 = 1 << 4`)**:
   - Triggered automatically when `num_vecs > 500_000` (so `<= 500k` segments keep compact 1-level `KRBQ v1` with 0 extra RTT!):
   - `nlist` scales up to `min(16_384, round(sqrt(num_vecs) * 2))` (e.g., `nlist = 6,324` at `10M`, keeping avg partition size `~1,580` vectors!).
   - L1 super-centroids (`n_super = sqrt(nlist)`, `<= 128`, only `~256 KiB` in `vec_header.bin`!) route queries to top `nprobe_l1` super-clusters (typically `6–8`) -> 1 coalesced Range GET fetches ONLY their L2 sub-centroids + partition directory (`~120 KiB`) -> 1 coalesced Range GET fetches top `nprobe` leaf partitions!
   - Keeps `vec_header.bin` **`< 512 KiB`** even at **`10,000,000 × 768d`**!
2. **Bounded Multi-Thread Pass 2 (`BuildBudget::threads`)**:
   - Default `threads = 1` on 2C2G (`AGENTS.md` compliance).
   - When `budget.threads > 1` (e.g. `4` on workstation/cloud workers), Pass 2 reads batches of `2,048` vectors, quantizes in parallel across `std::thread::scope` workers (zero `rayon` dependency bloat!), and commits partition spills in deterministic slot order -> **`3×–4×` faster `1M` build (`~40 s`)** with **100% byte-identical output** vs `threads = 1`!
3. **Runtime-Dispatched `AVX-512 VPOPCNTDQ` (`simd.rs`)**:
   - Behind `is_x86_feature_detected!("avx512vpopcntdq") && is_x86_feature_detected!("avx512f")`, accelerate `rabitq1_dot_u64` via `_mm512_popcnt_epi64` (`8 × u64` per cycle), strictly unit-tested for bit-exact parity with scalar.
4. **Local Partition Split / Merge (SPFresh-Inspired Hook)**:
   - Optional `IvfRabitqVectorBackend::split_oversized_partitions` helper for incremental L0->L1 segment merges when an existing partition grows `> 4×` median size.

### 14.4 Range-Compatible Client-Side Envelope Encryption (`KENC v1`, `storage/crypto.rs`)

- **Critical Insight**: Encrypting a `.kseg v2` as one monolithic ciphertext blob would **destroy** HTTP `Range` partial cold reads!
- **Solution — 64 KiB Authenticated Block Framing (`KENC v1`)**:
  ```text
  [Header (48B): "KENC" | ver=1 | cipher(1=AES-256-GCM) | block_size(65536) |
                 plaintext_len(u64) | nonce_prefix(12B) | key_id_hash(8B) | reserved(8B)]
  [Block 0: ciphertext(<= 65536B) || auth_tag(16B)]
  [Block 1: ciphertext(<= 65536B) || auth_tag(16B)]
  ...
  ```
  - Nonce for block `i`: `nonce_prefix[0..4] || (nonce_prefix_lo ^ i as u64)`.
  - AAD for block `i`: `ns_id || object_rel_key || block_idx || is_final_block` (prevents block reordering, cross-object splicing, or cross-tenant swap attacks!).
  - **O(1) Byte-Range Translation**: Any plaintext `get_range(key, start..end)` maps deterministically to cipher block range `b_start = start / 65536 ..= (end - 1) / 65536`, fetches ONLY those encrypted blocks in ONE `get_range`, verifies every 16-byte GCM tag, and slices exact `[start..end]` plaintext — **100% transparent to Layer 2–4 (`docs.kcol`, `LazyRabitqHandle`, `LazyTantivyHandle`)**!
- **Key Management (`KeyProvider` trait)**:
  - Layer 1 `StorageClient` accepts optional `Arc<dyn KeyProvider>` (default `None` = zero overhead plaintext).
  - Per-namespace random 256-bit DEK wrapped by tenant KEK (`Manifest.encryption: Option<EncryptionMeta>`), enabling instant **crypto-shredding** when revoking a tenant key.

### 14.5 Slice 14 Verification Harness
- New integration test `crates/kallima-core/tests/hotcache_hierarchical_and_crypto.rs`:
  1. `test_tantivy_split_v2_hotcache_cold_bm25_downloads_under_5_percent_exact_parity`: builds `20k`-doc `tantivy-split-v2` `.kseg v2`, executes cold BM25 (Standard + Phrase + Prefix + Fuzzy) -> asserts `< 5%` of `ft.idx` downloaded AND exact score parity vs `tantivy-split-v1`.
  2. `test_krbq_v2_hierarchical_2level_and_multithread_byte_identical`: verifies 2-level coarse tree routing & recall `>= 0.99` after rerank, plus byte-for-byte determinism between `threads = 1` and `threads = 4`.
  3. `test_kenc_v1_chunked_aead_preserves_http_range_and_rejects_tamper`: runs full `.kseg v2` + `ivf-rabitq-v1` Partition-Range cold query over encrypted storage -> asserts `< 15%` download, exact results, flipped ciphertext byte -> `KallimaError::CorruptArtifact`, and wrong tenant key -> rejection.
- `kallima-bench`: add `--profile 1m --threads 4` benchmark measurement & optional `tantivy-split-v2` cold BM25 Row in Suite 1A.

---

## Cross-Cutting Compatibility & Guardrail Checklist (Slices 11–14)

1. **Backward Compatibility**: Every new `Manifest`, `Document`, `QueryRequest`, `EngineConfig`, `KrbqHeader`, and `KsegV2Footer` field uses `#[serde(default)]` or explicit feature flags (`KRBQ_FLAG_*`, `KSPL v2`, `KENC v1`). Engines built on Slice 14 must open and query segments written by v0.1–Slice 10 without migration downtime.
2. **2C2G Enforcement**: `CARGO_BUILD_JOBS=2`, default `compaction.concurrency = 1`, `BuildBudget::default().threads = 1`, `max_pinned_namespaces = 8`, `max_expanded_docs = 64`, `scripts/check_invariants.py` + `.github/workflows/ci.yml` green on every PR.
3. **One Slice = One Vertical Delivery**: Each slice ships Rust core + deterministic harness tests + Python SDK bindings + `pytest` + synced `ARCHITECTURE.md` / `BENCHMARKS.md` / `README.md` before starting the next slice.
