from __future__ import annotations

import argparse
import sys
from pathlib import Path

from healpipe.analytics.duckdb_gold import run_gold_olap_queries
from healpipe.pipeline import run_medallion_pipeline
from healpipe.streaming import replay_dlq, run_streaming_650k_pipeline
from healpipe.viz.charts import generate_all_charts, plot_streaming_650k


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

    stream = sub.add_parser("stream-650k", help="Run O(1)-RAM streaming Lakehouse pipeline on 650,000 real Yelp rows")
    stream.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    stream.add_argument("--lakehouse-dir", type=Path, default=Path("data/lakehouse"))
    stream.add_argument("--report-out", type=Path, default=Path("data/streaming_650k_report.json"))
    stream.add_argument("--prom-out", type=Path, default=Path("data/healpipe_metrics.prom"))
    stream.add_argument("--contract", type=Path, default=Path("contracts/yelp_silver_contract.yaml"))
    stream.add_argument("--fig-dir", type=Path, default=Path("docs/figures"))
    stream.add_argument("--batch-size", type=int, default=50_000)
    stream.add_argument("--max-rows", type=int, default=None)

    dlq_cmd = sub.add_parser("replay-dlq", help="Inspect and replay quarantined DLQ records into Silver")
    dlq_cmd.add_argument("--dlq-path", type=Path, default=Path("data/lakehouse/dlq_650k/part-000.parquet"))
    dlq_cmd.add_argument("--silver-out", type=Path, default=Path("data/lakehouse/silver_replayed/part-000.parquet"))
    dlq_cmd.add_argument("--patch-text", default=None)

    olap = sub.add_parser("query-gold", help="Run DuckDB OLAP SQL queries over Hive-partitioned Gold Parquet")
    olap.add_argument("--gold-dir", type=Path, default=Path("data/lakehouse/gold_650k"))
    olap.add_argument("--report-out", type=Path, default=Path("data/duckdb_olap_report.json"))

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

    if args.command == "stream-650k":
        rep = run_streaming_650k_pipeline(
            raw_dir=args.raw_dir,
            lakehouse_dir=args.lakehouse_dir,
            report_out=args.report_out,
            prom_out=args.prom_out,
            contract_path=args.contract,
            batch_size=args.batch_size,
            max_rows=args.max_rows,
        )
        fig_path = plot_streaming_650k(rep, args.fig_dir / "04_streaming_650k_scalability.png")
        gt = rep["ground_truth_eval"]
        sm = rep["sentiment_metrics"]
        cc = rep["contract_check"]
        print(
            f"Streaming 650k Complete | Bronze={rep['total_bronze_rows']:,} -> Silver={rep['silver_rows']:,} | "
            f"DLQ={rep['dlq_rows']:,} | Wall={rep['total_wall_s']}s ({rep['overall_throughput_rps']:,.1f} rows/s) | "
            f"Peak RAM={rep['peak_ram_mb']} MB"
        )
        print(
            f"Contract '{cc['contract_name']}': {'PASSED' if cc['passed'] else 'FAILED'} | "
            f"Tier-1 Exact={gt['tier1_rating_exact_acc']:.1%} | "
            f"Tier-2 Polarity={gt['tier2_semantic_polarity_acc']:.1%} (±1★={gt['tier2_semantic_within_1_star_acc']:.1%}) | "
            f"DLQ Recall={gt['dlq_recall_on_unrecoverable']:.1%}"
        )
        print(
            f"Held-Out Sentiment (n={sm['eval_split_size']:,}): "
            f"Acc={sm['held_out_accuracy']:.1%} | Macro-F1={sm['held_out_macro_f1']:.4f}"
        )
        print(f"Chart: {fig_path} | Prometheus: {args.prom_out}")
        return 0

    if args.command == "replay-dlq":
        res = replay_dlq(args.dlq_path, args.silver_out, patch_text=args.patch_text)
        print(f"DLQ Replay: {res}")
        return 0

    if args.command == "query-gold":
        res = run_gold_olap_queries(args.gold_dir, report_out=args.report_out)
        print(f"DuckDB {res['duckdb_version']} OLAP Queries on {res['gold_dir']}:")
        for qname, qdata in res["queries"].items():
            print(f"  {qname} ({qdata['latency_ms']} ms): {qdata['rows']}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
