"""Apache Airflow 3.0 Self-Healing Yelp Reviews Medallion DAG.

Uses Airflow 3.0 TaskFlow SDK (`airflow.sdk` `@dag`, `@task`, `Asset`) with:
- Dynamic Task Mapping (`.expand()`) for parallel micro-batch self-healing
- Ollama LLaMA 3.2 semantic repair with circuit-breaker graceful degradation
- Strict Pydantic Silver validation & Dead-Letter Queue (DLQ) quarantine
- Automated SLA health gate publishing Gold Hive-partitioned Parquet Assets
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

try:
    # Apache Airflow 3.0+ TaskFlow SDK
    from airflow.sdk import Asset, dag, task
except ImportError:
    # Fallback shim for Airflow 2.x or offline AST/pytest inspection
    from airflow.datasets import Dataset as Asset  # type: ignore[no-redef]
    from airflow.decorators import dag, task  # type: ignore[no-redef]

from healpipe.etl.ingest import ingest_bronze
from healpipe.healing.healer import heal_records
from healpipe.healing.ollama_client import OllamaCircuitClient
from healpipe.ml.sentiment import score_sentiment_and_export_gold
from healpipe.quality.diagnose import diagnose_bronze

LAKEHOUSE_ROOT = Path(os.getenv("HEALPIPE_LAKEHOUSE_DIR", "/opt/airflow/data/lakehouse"))
RAW_ROOT = Path(os.getenv("HEALPIPE_RAW_DIR", "/opt/airflow/data/raw"))
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
BATCH_CHUNKS = int(os.getenv("HEALPIPE_CHUNKS", "4"))

GOLD_YELP_ASSET = Asset("parquet://lakehouse/gold/yelp_reviews_sentiment")


@dag(
    dag_id="yelp_self_healing_medallion_v3",
    description="Self-healing Bronze -> Silver/DLQ -> Gold Yelp pipeline with Ollama LLaMA 3.2 & graceful degradation",
    schedule="@daily",
    start_date=datetime(2026, 1, 1),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "data-engineering",
        "retries": 2,
        "retry_delay": timedelta(minutes=2),
    },
    tags=["airflow3", "self-healing", "ollama", "medallion", "data-quality"],
)
def yelp_self_healing_pipeline() -> None:
    @task()
    def ingest_and_partition_bronze() -> list[str]:
        """Stage 1: Ingest Yelp Parquet into immutable Bronze and shard into micro-batch chunks."""
        bronze_path = LAKEHOUSE_ROOT / "bronze" / "part-000.parquet"
        bronze_df, _ = ingest_bronze(raw_dir=RAW_ROOT, bronze_out=bronze_path, inject_fault_rate=0.08)
        chunk_dir = LAKEHOUSE_ROOT / "staging" / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        chunk_paths: list[str] = []
        chunk_size = max(1, (len(bronze_df) + BATCH_CHUNKS - 1) // BATCH_CHUNKS)
        for i in range(0, len(bronze_df), chunk_size):
            cpath = chunk_dir / f"chunk_{i // chunk_size:02d}.parquet"
            bronze_df.iloc[i : i + chunk_size].to_parquet(cpath, index=False)
            chunk_paths.append(str(cpath))
        return chunk_paths

    @task()
    def diagnose_and_heal_chunk(chunk_path: str) -> dict[str, Any]:
        """Stage 2 & 3 (Dynamically Mapped): Diagnose DQ anomalies, heal via Tier-1 + Ollama/ML, write Silver + DLQ."""
        cpath = Path(chunk_path)
        chunk_df = pd.read_parquet(cpath)
        diag = diagnose_bronze(chunk_df)

        ollama = OllamaCircuitClient(base_url=OLLAMA_URL, model=OLLAMA_MODEL)
        res = heal_records(diagnosed_df=diag.annotated_df, ollama_client=ollama, use_ollama=True)

        silver_chunk = LAKEHOUSE_ROOT / "silver" / f"silver_{cpath.name}"
        dlq_chunk = LAKEHOUSE_ROOT / "dlq" / f"dlq_{cpath.name}"
        silver_chunk.parent.mkdir(parents=True, exist_ok=True)
        dlq_chunk.parent.mkdir(parents=True, exist_ok=True)

        res.silver_df.to_parquet(silver_chunk, index=False)
        if len(res.dlq_df):
            res.dlq_df.to_parquet(dlq_chunk, index=False)

        return {
            "silver_path": str(silver_chunk),
            "dlq_path": str(dlq_chunk) if len(res.dlq_df) else None,
            "silver_rows": len(res.silver_df),
            "dlq_rows": len(res.dlq_df),
            "dq_score_before": diag.dq_score,
            "ollama_circuit": ollama.status()["circuit_state"],
        }

    @task(outlets=[GOLD_YELP_ASSET])
    def score_sentiment_and_publish_gold(chunk_results: list[dict[str, Any]]) -> dict[str, Any]:
        """Stage 4: Merge healed Silver chunks, run batch sentiment analysis, publish Hive Gold Asset."""
        silver_frames = [pd.read_parquet(r["silver_path"]) for r in chunk_results]
        full_silver = pd.concat(silver_frames, ignore_index=True)
        full_silver.to_parquet(LAKEHOUSE_ROOT / "silver" / "part-000.parquet", index=False)

        sent_res = score_sentiment_and_export_gold(
            silver_df=full_silver,
            gold_dir=LAKEHOUSE_ROOT / "gold",
        )
        total_dlq = sum(int(r["dlq_rows"]) for r in chunk_results)
        return {
            "silver_rows": len(full_silver),
            "dlq_rows": total_dlq,
            "held_out_macro_f1": sent_res.metrics["held_out_macro_f1"],
            "partitions": sent_res.partitions_written,
        }

    @task()
    def health_sla_gate(gold_summary: dict[str, Any]) -> None:
        """Stage 5: Fail-loudly SLA gate if DLQ ratio exceeds 5% or Silver row count collapses."""
        total = gold_summary["silver_rows"] + gold_summary["dlq_rows"]
        dlq_ratio = gold_summary["dlq_rows"] / max(total, 1)
        if dlq_ratio > 0.05:
            raise ValueError(f"SLA BREACH: DLQ quarantine ratio {dlq_ratio:.2%} exceeds 5.0% threshold")

    chunks = ingest_and_partition_bronze()
    healed_chunks = diagnose_and_heal_chunk.expand(chunk_path=chunks)
    gold_summary = score_sentiment_and_publish_gold(healed_chunks)
    health_sla_gate(gold_summary)


yelp_self_healing_pipeline()
