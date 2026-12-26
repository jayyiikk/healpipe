# healpipe

[![HealPipe CI](https://github.com/jayyiikk/healpipe/actions/workflows/ci.yml/badge.svg)](https://github.com/jayyiikk/healpipe/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A self-healing AI data pipeline combining **Apache Airflow 3.0** (`airflow.sdk` TaskFlow + Dynamic Task Mapping + Assets), **Ollama (`llama3.2`)** with circuit-breaker graceful degradation, a **Bronze → Silver/DLQ → Gold Hive-Partitioned Parquet Medallion Lakehouse**, and batch sentiment analysis benchmarked locally on **50,400 + 653,900 real `Yelp/yelp_review_full` records**.

Traditional ETL jobs fail loudly on unexpected encoding corruption, stringified ratings, or missing fields—or worse, silently propagate garbage into downstream ML tables. `healpipe` diagnoses every Bronze record across six concrete anomaly classes, routes lossless mechanical fixes through a deterministic fast path (`<0.1 ms/row`), delegates ambiguous semantic repairs (missing/out-of-range star ratings) to local **Ollama (`llama3.2`)** with strict JSON output and automatic circuit-breaker fallback, enforces a **Pydantic v2 Silver contract** so an LLM can never hallucinate invalid rows, and quarantines truly unrecoverable records to a **Dead-Letter Queue (DLQ)**.

---

## Architecture (Bronze → Silver / DLQ → Gold)

```mermaid
flowchart LR
    HF["HuggingFace Yelp Parquet\n(50,000 Real Reviews)"] --> B["Stage 1: Bronze Parquet\n(Immutable Raw + Fault Telemetry)"]
    B --> D["Stage 2: Vectorized DQ Diagnosis\n(6 Anomaly Classes + DQ Score)"]
    D --> T1["Tier 1: Deterministic Fast-Path\n(Dedup, Encoding, Type Parser)"]
    D --> T2["Tier 2: Semantic Healer\n(Ollama llama3.2 + Circuit Breaker)"]
    T2 -. "Circuit OPEN / Offline" .-> ML["Calibrated ML Fallback\n(TF-IDF + LogisticRegression)"]
    T1 --> GATE{"Pydantic v2 Silver Gate"}
    T2 --> GATE
    ML --> GATE
    GATE -- "Valid" --> S["Silver Parquet\n(100% Schema-Validated)"]
    GATE -- "Unrecoverable\n(Missing/Short Text)" --> DLQ["Dead-Letter Queue\n(dlq/part-000.parquet)"]
    S --> G["Stage 4: Batch Sentiment & Hive Gold\n(gold/sentiment=negative|neutral|positive)"]
```

---

## Verified 50,400-Row Real Yelp Benchmark (`python -m healpipe.cli run`)

Executed locally on the full **50,000-row HuggingFace `Yelp/yelp_review_full` test split** with an injected 8% synthetic fault rate (`+400` duplicate rows → **`50,400` Bronze rows**) and a ground-truth audit log. **Note:** Ollama (`llama3.2`) LLM repair is implemented behind a circuit breaker; this benchmark ran with Ollama offline, exercising the calibrated ML fallback.

### 1. Data Quality Diagnosis & Two-Tier Self-Healing

| Metric | Measured Result | Notes |
| :--- | ---: | :--- |
| **Bronze Rows Ingested** | `50,400` | 50,000 real Yelp reviews + 400 exact duplicates |
| **DQ Score (Before → After)** | **`41.5%` → `100.0%`** | Over 26,800 raw Yelp rows naturally had escaped `\n`/`\"` artifacts |
| **Silver Rows (Contract-Valid)** | **`49,379`** | 100% pass `YelpReviewSilver` Pydantic v2 contract |
| **Quarantined to DLQ** | **`621`** | 600 injected missing/short text + 21 genuinely too-short raw Yelp rows |
| **Tier-1 Deterministic Rating Acc** | **`100.0%`** (`999/999`) | Exact recovery of `"five"`, `"4/5"`, `"3.0 stars"` |
| **Tier-2 Semantic Rating Acc** | **`74.0%` polarity / `90.8%` ±1★** | On `999` missing/out-of-range (`None`, `99`, `-1`) ratings via graceful fallback |
| **DLQ Recall (Unrecoverable)** | **`100.0%`** (`600/600`) | Zero hallucinated text on missing/empty reviews |
| **Ollama Circuit Breaker** | `OPEN` (`999` degraded, `0` crashes) | Cleanly degraded to calibrated ML fallback when Ollama was offline |

![Detected DQ Anomalies and Self-Healing Resolution Breakdown](docs/figures/01_dq_diagnosis_and_healing.png)

#### Live Local Ollama (`llama3.2:1b`) vs. Calibrated ML Fallback (`n = 50` Corrupted Yelp Reviews)

Measured live via `src/healpipe/benchmarks/live_ollama_eval.py` against a local Ollama daemon (`10` reviews per star class `1★..5★`):

| Tier-2 Repair Engine | Exact Star Acc | ±1★ Acc | Polarity Acc | Valid JSON Rate | p50 Latency | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Live Ollama (`llama3.2:1b`, JSON mode)** | `48.0%` | `78.0%` | `60.0%` | `86.0%` | `206.2 ms` | `4,465.5 ms` |
| **Calibrated ML Fallback (TF-IDF + LogReg)** | **`74.0%`** | **`96.0%`** | **`88.0%`** | `100.0%` | — | **`0.17 ms`** |

*Takeaway:* For structured in-domain tabular repair, a 1B local LLM is >1,200× slower at p50, fails JSON/timeout checks on 14% of rows, and trails a domain-trained linear classifier by 28 percentage points on polarity—empirically validating HealPipe's two-tier circuit-breaker + ML fallback design.

### 2. Gold Layer Batch Sentiment Enrichment (`n = 9,876` Held-Out Real Reviews)

Evaluated on a strictly held-out 20% stratified split (`9,876` real Yelp reviews) against true Yelp star polarity (`1–2★ = Negative`, `3★ = Neutral`, `4–5★ = Positive`), then written to **Hive-partitioned Gold Parquet** (`gold/sentiment=negative|neutral|positive/part-000.parquet`):

- **Held-Out 3-Class Accuracy:** **`77.5%`** · **Macro-F1:** **`0.7150`**
- **Per-Class Recall:** Negative **`87.3%`** (`3,452/3,955`), Positive **`86.2%`** (`3,408/3,954`), Neutral (`3★`) **`40.4%`** (`795/1,967` — the classic Yelp 3-star ambiguity boundary where mixed reviews split evenly toward positive/negative).
- **Gold Hive Partitions:** `negative = 20,812` · `neutral = 7,908` · `positive = 20,659`.

![Gold Sentiment Distribution and Held-Out Confusion Matrix](docs/figures/02_sentiment_and_confusion.png)

### 3. Stage-by-Stage Throughput & Memory Profile (`tracemalloc`)

| Stage | Rows In | Rows Out | Wall Time (s) | Throughput (rows/s) | Peak RAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1_bronze_ingest` | 50,000 | 50,400 | `2.91` | `17,343.4` | `44.9` |
| `2_dq_diagnosis` | 50,400 | 50,400 | `1.69` | `29,786.5` | `8.4` |
| `3_self_healing_silver_dlq` | 50,400 | 49,379 | `26.73` | `1,885.6` | `100.7` |
| `4_sentiment_gold_hive` | 49,379 | 49,379 | `96.06` | `514.1` | `452.4` |

![Pipeline Execution Time, Throughput, and Peak Memory Profile](docs/figures/03_pipeline_throughput_and_memory.png)

---

## V2 Out-of-Core Streaming Scale: `653,900` Real Yelp Rows (`python -m healpipe.cli stream-650k`)

To demonstrate constant-memory streaming beyond single-batch DataFrames, `healpipe` streams the entire **650,000-row `Yelp/yelp_review_full` train Parquet** (`299.4 MB`, with 6% synthetically injected faults) in 13 PyArrow `50,000`-row RecordBatches (`iter_batches`) using an out-of-core `HashingVectorizer` + incremental `SGDClassifier.partial_fit()` pipeline, writing streamed Bronze/Silver/DLQ and Hive-partitioned Gold Parquet directly to disk via `ParquetWriter` (using the ML fallback for semantic rating repair):

| Metric | 650k Streaming Benchmark Result |
| :--- | ---: |
| **Total Bronze Rows Streamed** | **`653,900`** (13 micro-batches × 50,300 rows) |
| **Silver Promoted / DLQ Quarantined** | **`645,766`** Silver / **`4,234`** DLQ (`0.65%` DLQ ratio) |
| **Wall Time & Sustained Throughput** | **`246.4 s`** (**`2,653.9 rows/s`** steady across all 13 chunks) |
| **Bounded OS RSS Memory (`O(1)`)** | **`565.5 MB` (Chunk 1) → `577.1 MB` (Chunk 13)** · Peak `637.3 MB` |
| **Declarative YAML Contract (`contracts/yelp_silver_contract.yaml`)** | **`PASSED`** (DLQ `< 5%`, DQ `100.0%`, Sentiment Acc `>= 72%`) |
| **Ground-Truth Healing Accuracy** | Tier-1 Exact **`100.0%`** · Tier-2 Polarity **`72.0%`** (**`89.5%`** ±1★) · DLQ Recall **`100.0%`** |
| **Held-Out Sentiment (`n = 99,364` unseen reviews)** | **`79.6%` Accuracy** · **`0.6968` Macro-F1** |
| **Observability & Operations** | Exports Prometheus OpenMetrics (`data/healpipe_metrics.prom`) + operator **`healpipe replay-dlq`** CLI |
| **DuckDB 2.0.1 OLAP SQL (`healpipe query-gold`)** | Partition-pruned high-conf negative scan (`49,288` rows) in **`4.89 ms`** · Star-vs-sentiment disagreement audit (`35,357` rows) in **`6.66 ms`** · Full 645k rollup in **`39.02 ms`** |

![Out-of-Core 650k Streaming Throughput and Bounded O(1) Memory](docs/figures/04_streaming_650k_scalability.png)

---

## Apache Airflow 3.0 + Ollama Docker Stack

The repository includes an **Airflow 3.0 DAG** ([dags/yelp_self_healing_dag.py](dags/yelp_self_healing_dag.py)) using `airflow.sdk` (`@dag`, `@task`, `Asset`) with **Dynamic Task Mapping (`.expand()`)** for parallel micro-batch healing and an automated **5% DLQ SLA gate**, plus a `docker-compose.yml` running **Apache Airflow 3.0 + PostgreSQL 16 + Ollama (`llama3.2`)**:

```bash
# 1. Start Airflow 3.0 + Postgres + Ollama (auto-pulls llama3.2)
docker compose up --build

# 2. Open Airflow 3.0 UI at http://localhost:8080 and trigger:
#    yelp_self_healing_medallion_v3
```

## Local CLI Quick Start

```bash
pip install -e ".[dev]"
pytest -v

# Run full 50,000-row real Yelp self-healing pipeline + generate 3 figures
python -m healpipe.cli run

# Run with a live local Ollama server (llama3.2)
python -m healpipe.cli run --ollama-url http://127.0.0.1:11434 --ollama-model llama3.2
```

## License

MIT
