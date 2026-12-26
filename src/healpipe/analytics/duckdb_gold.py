from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import duckdb


def run_gold_olap_queries(gold_dir: Path, report_out: Path | None = None) -> dict[str, Any]:
    """Run real DuckDB OLAP SQL queries over Hive-partitioned Gold Parquet with exact latency profiling."""
    glob_pattern = (gold_dir / "sentiment=*" / "*.parquet").as_posix()
    con = duckdb.connect(":memory:")

    queries = {
        "q1_sentiment_rollup": f"""
            SELECT sentiment,
                   COUNT(*) AS rows,
                   ROUND(AVG(stars), 3) AS avg_stars,
                   ROUND(AVG(sentiment_confidence), 4) AS avg_conf
            FROM read_parquet('{glob_pattern}', hive_partitioning=true)
            GROUP BY sentiment
            ORDER BY rows DESC
        """,
        "q2_healing_tier_breakdown": f"""
            SELECT healing_tier,
                   COUNT(*) AS rows,
                   ROUND(AVG(stars), 3) AS avg_stars
            FROM read_parquet('{glob_pattern}', hive_partitioning=true)
            GROUP BY healing_tier
            ORDER BY rows DESC
        """,
        "q3_partition_pruned_high_conf_negative": f"""
            SELECT COUNT(*) AS high_conf_negative_rows,
                   ROUND(AVG(stars), 3) AS avg_stars
            FROM read_parquet('{glob_pattern}', hive_partitioning=true)
            WHERE sentiment = 'negative' AND sentiment_confidence >= 0.90
        """,
        "q4_star_sentiment_disagreement": f"""
            SELECT COUNT(*) AS disagreement_rows
            FROM read_parquet('{glob_pattern}', hive_partitioning=true)
            WHERE (stars >= 4 AND sentiment = 'negative')
               OR (stars <= 2 AND sentiment = 'positive')
        """,
    }

    results: dict[str, Any] = {"gold_dir": str(gold_dir), "duckdb_version": duckdb.__version__, "queries": {}}
    for name, sql in queries.items():
        t0 = time.perf_counter()
        rel = con.execute(sql)
        cols = [d[0] for d in rel.description]
        rows = [dict(zip(cols, r)) for r in rel.fetchall()]
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        results["queries"][name] = {"latency_ms": dt_ms, "rows": rows}

    con.close()
    if report_out is not None:
        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
