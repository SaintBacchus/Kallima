# Kallima Public Standard Dataset Competitive Benchmarks (`benchmarks/public/`)

Reproducible benchmark scripts evaluating Kallima on industry-standard public datasets and realistic multi-category Agent memory workloads (Slice 21.4).

## 1. Vector Scale & Cold HTTP Range (`bench_cohere_vector.py`)

Evaluates streaming build time, Peak RSS (`VmHWM`), `.kseg v2` size, **Cold Range download ratio (`egress %`)**, Warm/Cold `P50`/`P99` latency, unfiltered `Recall@10`, and `1%` selective-filter `Recall@10` against an exact `f32` cosine oracle.

### Offline Reproducible Run (2C2G Safe)

```bash
# 20k x 768d Cohere-like clustered spherical distribution (~15s on 2C2G)
python3 benchmarks/public/bench_cohere_vector.py \
  --profile cohere-768d --n 20000 --queries 50 --engine ivf-rabitq-v1

# 10k x 1536d DBpedia-like distribution
python3 benchmarks/public/bench_cohere_vector.py \
  --profile dbpedia-1536d --n 10000 --queries 50 --engine ivf-rabitq-v1
```

### Real Public Datasets (`Cohere-1M` / `DBpedia-1M`)

Download Parquet shards from HuggingFace (`Cohere/wikipedia-22-12-en-embeddings` 768d or `KShivendu/dbpedia-entities-openai-1M` 1536d) and pass `--parquet-glob`:

```bash
python3 benchmarks/public/bench_cohere_vector.py \
  --parquet-glob "/data/cohere-1m/*.parquet" \
  --embedding-col emb --text-col text \
  --n 1000000 --queries 100 --engine ivf-rabitq-v1 \
  --compare lancedb,usearch,qdrant
```

Optional competitor adapters (`--compare lancedb,usearch,qdrant`) automatically activate when the corresponding Python packages (`lancedb`, `usearch`, `qdrant-client`) are installed in the environment.

---

## 2. Agent Long-Term Memory Quality (`bench_locomo_memory.py`)

Evaluates **Bi-Temporal (`valid_from_ms`/`valid_until_ms` + atomic `supersede`) + Embedded CSR Graph (`edges.kcol` 1–2 hop) + ACT-R Decay + 3-Way Hybrid RRF** head-to-head against flat `Vector-Only` and `Hybrid BM25+Vector` baselines.

### Offline 5-Category Evaluation Suite (60 Curated Queries)

```bash
python3 benchmarks/public/bench_locomo_memory.py
```

### Official `LoCoMo` / `LongMemEval` JSON Datasets

Download `locomo10.json` from `snap-research/locomo` (or `longmemeval_oracle.json` from `xiaowu0162/longmemeval`) and run:

```bash
python3 benchmarks/public/bench_locomo_memory.py \
  --locomo-json /data/locomo/locomo10.json
```
