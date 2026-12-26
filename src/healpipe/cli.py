from __future__ import annotations

import argparse
import sys
from pathlib import Path

from healpipe.pipeline import run_medallion_pipeline
from healpipe.viz.charts import generate_all_charts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="healpipe",
        description="Self-healing AI data pipeline (Bronze -> Silver/DLQ -> Gold) with Ollama & Airflow 3.0.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run the full Medallion self-healing pipeline on real Yelp reviews")
    run.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    run.add_argument("--lakehouse-dir", type=Path, default=Path("data/lakehouse"))
    run.add_argument("--report-out", type=Path, default=Path("data/health_report.json"))
    run.add_argument("--fig-dir", type=Path, default=Path("docs/figures"))
    run.add_argument("--limit", type=int, default=None, help="Optional row limit (default: full 50,000 rows)")
    run.add_argument("--inject-fault-rate", type=float, default=0.08)
    run.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    run.add_argument("--ollama-model", default="llama3.2")
    run.add_argument("--no-ollama", action="store_true", help="Skip Ollama probe and run pure ML fallback")

    args = parser.parse_args(argv)

    if args.command == "run":
        report = run_medallion_pipeline(
            raw_dir=args.raw_dir,
            lakehouse_dir=args.lakehouse_dir,
            report_out=args.report_out,
            limit=args.limit,
            inject_fault_rate=args.inject_fault_rate,
            use_ollama=not args.no_ollama,
            ollama_url=args.ollama_url,
            ollama_model=args.ollama_model,
        )
        figs = generate_all_charts(report, args.fig_dir)

        gt = report.ground_truth_eval
        sm = report.sentiment_metrics
        print(
            f"HealPipe Complete | Bronze={report.total_bronze_rows:,} -> Silver={report.silver_rows:,} | "
            f"DLQ={report.dlq_rows:,} | DQ Score: {report.dq_score_before:.1f}% -> {report.dq_score_after:.1f}%"
        )
        print(
            f"Ollama Circuit: {report.ollama_status['circuit_state']} (available={report.ollama_status['available']}, "
            f"degraded={report.ollama_status['calls_degraded']})"
        )
        print(
            f"Ground-Truth Healing: Tier-1 Exact={gt.get('tier1_rating_exact_acc', 1.0):.1%} | "
            f"Tier-2 Polarity={gt.get('tier2_semantic_polarity_acc', 0.0):.1%} "
            f"(±1 star={gt.get('tier2_semantic_within_1_star_acc', 0.0):.1%}) | "
            f"DLQ Recall={gt.get('dlq_recall_on_unrecoverable', 1.0):.1%}"
        )
        print(
            f"Gold Sentiment (n={sm['eval_split_size']:,} held-out): "
            f"Acc={sm['held_out_accuracy']:.1%} | Macro-F1={sm['held_out_macro_f1']:.4f} | "
            f"Partitions={sm['sentiment_distribution']}"
        )
        print("\n| Stage | Rows In | Rows Out | Time (s) | Throughput (rows/s) | Peak RAM (MB) |")
        print("| :--- | ---: | ---: | ---: | ---: | ---: |")
        for p in report.stage_profiles:
            print(
                f"| {p.stage} | {p.rows_in:,} | {p.rows_out:,} | {p.duration_s:.2f} | "
                f"{p.throughput_rows_per_s:,.1f} | {p.peak_ram_mb:.1f} |"
            )
        print("\nGenerated charts:", ", ".join(str(f) for f in figs))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
