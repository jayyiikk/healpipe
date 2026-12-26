from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ContractCheckResult:
    passed: bool
    contract_name: str
    violations: list[str]
    checked_slas: dict[str, Any]


def evaluate_contract(contract_path: Path, report_dict: dict[str, Any]) -> ContractCheckResult:
    """Evaluate a declarative YAML Silver data contract against pipeline telemetry."""
    spec = yaml.safe_load(contract_path.read_text(encoding="utf-8"))
    sla = spec.get("sla", {})
    violations: list[str] = []

    silver_rows = int(report_dict.get("silver_rows", 0))
    dlq_rows = int(report_dict.get("dlq_rows", 0))
    total = max(silver_rows + dlq_rows, 1)
    dlq_ratio = dlq_rows / total
    dq_after = float(report_dict.get("dq_score_after", 0.0))
    sent_acc = float(report_dict.get("sentiment_metrics", {}).get("held_out_accuracy", 0.0))

    max_dlq = float(sla.get("max_dlq_ratio", 0.05))
    min_dq = float(sla.get("min_dq_score_after", 99.9))
    min_acc = float(sla.get("min_held_out_sentiment_acc", 0.70))

    if dlq_ratio > max_dlq:
        violations.append(f"dlq_ratio {dlq_ratio:.4f} > max_dlq_ratio {max_dlq:.4f}")
    if dq_after < min_dq:
        violations.append(f"dq_score_after {dq_after:.2f} < min_dq_score_after {min_dq:.2f}")
    if sent_acc < min_acc:
        violations.append(f"held_out_sentiment_acc {sent_acc:.4f} < {min_acc:.4f}")

    return ContractCheckResult(
        passed=len(violations) == 0,
        contract_name=str(spec.get("contract_name", "unknown")),
        violations=violations,
        checked_slas={
            "dlq_ratio": round(dlq_ratio, 5),
            "max_dlq_ratio": max_dlq,
            "dq_score_after": dq_after,
            "held_out_sentiment_acc": sent_acc,
        },
    )


def export_prometheus_metrics(report_dict: dict[str, Any], out_path: Path) -> Path:
    """Export Prometheus OpenMetrics textfile for node_exporter / Pushgateway scraping."""
    sm = report_dict.get("sentiment_metrics", {})
    lines = [
        "# HELP healpipe_bronze_rows_total Total Bronze rows processed",
        "# TYPE healpipe_bronze_rows_total counter",
        f"healpipe_bronze_rows_total {report_dict.get('total_bronze_rows', 0)}",
        "# HELP healpipe_silver_rows_total Total schema-valid Silver rows promoted",
        "# TYPE healpipe_silver_rows_total counter",
        f"healpipe_silver_rows_total {report_dict.get('silver_rows', 0)}",
        "# HELP healpipe_dlq_rows_total Total unrecoverable rows quarantined to DLQ",
        "# TYPE healpipe_dlq_rows_total counter",
        f"healpipe_dlq_rows_total {report_dict.get('dlq_rows', 0)}",
        "# HELP healpipe_dq_score_before Raw Bronze Data Quality Score (0-100)",
        "# TYPE healpipe_dq_score_before gauge",
        f"healpipe_dq_score_before {report_dict.get('dq_score_before', 0.0)}",
        "# HELP healpipe_dq_score_after Healed Silver Data Quality Score (0-100)",
        "# TYPE healpipe_dq_score_after gauge",
        f"healpipe_dq_score_after {report_dict.get('dq_score_after', 0.0)}",
        "# HELP healpipe_sentiment_held_out_accuracy Held-out 3-class sentiment accuracy",
        "# TYPE healpipe_sentiment_held_out_accuracy gauge",
        f"healpipe_sentiment_held_out_accuracy {sm.get('held_out_accuracy', 0.0)}",
        "# HELP healpipe_throughput_rows_per_second End-to-end streaming throughput",
        "# TYPE healpipe_throughput_rows_per_second gauge",
        f"healpipe_throughput_rows_per_second {report_dict.get('overall_throughput_rps', 0.0)}",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
