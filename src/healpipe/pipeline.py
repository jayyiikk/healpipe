from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Callable, TypeVar

from healpipe.domain.models import PipelineHealthReport, StageProfile
from healpipe.etl.ingest import ingest_bronze
from healpipe.healing.healer import heal_records
from healpipe.healing.ollama_client import OllamaCircuitClient
from healpipe.ml.sentiment import score_sentiment_and_export_gold
from healpipe.quality.diagnose import diagnose_bronze

T = TypeVar("T")


def _profile_stage(stage: str, rows_in: int, fn: Callable[[], T]) -> tuple[T, StageProfile]:
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn()
    dt = max(time.perf_counter() - t0, 1e-6)
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, StageProfile(
        stage=stage,
        rows_in=rows_in,
        rows_out=rows_in,
        duration_s=round(dt, 3),
        throughput_rows_per_s=round(rows_in / dt, 1),
        peak_ram_mb=round(peak_bytes / (1024 * 1024), 2),
    )


def run_medallion_pipeline(
    raw_dir: Path,
    lakehouse_dir: Path,
    report_out: Path,
    limit: int | None = None,
    inject_fault_rate: float = 0.08,
    use_ollama: bool = True,
    ollama_url: str = "http://127.0.0.1:11434",
    ollama_model: str = "llama3.2",
    seed: int = 42,
) -> PipelineHealthReport:
    """Execute full Bronze -> Diagnose -> Self-Heal (Silver + DLQ) -> Gold Sentiment pipeline."""
    profiles: list[StageProfile] = []
    bronze_path = lakehouse_dir / "bronze" / "part-000.parquet"
    silver_path = lakehouse_dir / "silver" / "part-000.parquet"
    dlq_path = lakehouse_dir / "dlq" / "part-000.parquet"
    gold_dir = lakehouse_dir / "gold"

    # Stage 1: Bronze Ingest
    (bronze_df, gt_df), p1 = _profile_stage(
        "1_bronze_ingest",
        limit or 50000,
        lambda: ingest_bronze(
            raw_dir=raw_dir,
            bronze_out=bronze_path,
            limit=limit,
            inject_fault_rate=inject_fault_rate,
            seed=seed,
        ),
    )
    p1.rows_in = len(gt_df)
    p1.rows_out = len(bronze_df)
    p1.throughput_rows_per_s = round(len(bronze_df) / max(p1.duration_s, 1e-6), 1)
    profiles.append(p1)

    # Stage 2: Automated DQ Diagnosis
    diag, p2 = _profile_stage(
        "2_dq_diagnosis",
        len(bronze_df),
        lambda: diagnose_bronze(bronze_df),
    )
    profiles.append(p2)

    # Stage 3: Two-Tier Self-Healing + Silver/DLQ Export
    ollama = OllamaCircuitClient(base_url=ollama_url, model=ollama_model)
    heal_res, p3 = _profile_stage(
        "3_self_healing_silver_dlq",
        len(bronze_df),
        lambda: heal_records(
            diagnosed_df=diag.annotated_df,
            ground_truth_df=gt_df,
            ollama_client=ollama,
            use_ollama=use_ollama,
        ),
    )
    silver_path.parent.mkdir(parents=True, exist_ok=True)
    heal_res.silver_df.to_parquet(silver_path, index=False)
    dlq_path.parent.mkdir(parents=True, exist_ok=True)
    if len(heal_res.dlq_df):
        heal_res.dlq_df.to_parquet(dlq_path, index=False)
    p3.rows_out = len(heal_res.silver_df)
    profiles.append(p3)

    # Stage 4: Batch Sentiment Scoring + Hive Gold Export
    sent_res, p4 = _profile_stage(
        "4_sentiment_gold_hive",
        len(heal_res.silver_df),
        lambda: score_sentiment_and_export_gold(
            silver_df=heal_res.silver_df,
            gold_dir=gold_dir,
            seed=seed,
        ),
    )
    p4.rows_out = len(sent_res.gold_df)
    profiles.append(p4)

    report = PipelineHealthReport(
        dataset="Yelp/yelp_review_full (HuggingFace Parquet)",
        total_bronze_rows=len(bronze_df),
        silver_rows=len(heal_res.silver_df),
        dlq_rows=len(heal_res.dlq_df),
        dq_score_before=diag.dq_score,
        dq_score_after=heal_res.dq_score_after,
        anomaly_counts=diag.anomaly_counts,
        healing_tier_counts=heal_res.tier_counts,
        ground_truth_eval=heal_res.ground_truth_eval,
        sentiment_metrics=sent_res.metrics,
        ollama_status=ollama.status(),
        stage_profiles=profiles,
    )

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(report.model_dump(), indent=2), encoding="utf-8")
    return report
