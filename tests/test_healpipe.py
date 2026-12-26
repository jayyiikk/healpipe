from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

from healpipe.domain.models import AnomalyType, HealingTier
from healpipe.healing.healer import clean_text_deterministic, heal_records, parse_rating_deterministic
from healpipe.healing.ollama_client import OllamaCircuitClient
from healpipe.ml.sentiment import score_sentiment_and_export_gold
from healpipe.quality.diagnose import diagnose_bronze


def test_deterministic_cleaners_and_rating_parsers():
    assert clean_text_deterministic("&amp; Great   tacos!\x00\\nBest spot&#39;s") == "Great tacos! Best spot's"
    assert parse_rating_deterministic("five") == 5
    assert parse_rating_deterministic("4/5") == 4
    assert parse_rating_deterministic("3.0 stars") == 3
    assert parse_rating_deterministic(99) is None
    assert parse_rating_deterministic(-1) is None
    assert parse_rating_deterministic(None) is None


def test_dq_diagnosis_and_two_tier_self_healing_with_dlq(tmp_path: Path):
    # Build a synthetic mini-Bronze dataset covering all 6 anomaly classes
    clean_pos = [
        ("yelp-c1", 5, "Amazing food, super friendly staff, loved every single dish we ordered!"),
        ("yelp-c2", 5, "Best pizza in town! Crispy crust, fresh basil, and fast service."),
        ("yelp-c3", 5, "Incredible atmosphere and delicious desserts, will definitely come back."),
        ("yelp-c4", 5, "Five stars all the way! Outstanding steak and attentive waiter."),
    ]
    clean_neg = [
        ("yelp-c5", 1, "Terrible service, cold food, waited an hour and they still messed up."),
        ("yelp-c6", 1, "Worst meal ever. Dirty tables, rude manager, never coming back again."),
        ("yelp-c7", 1, "Horrible experience, overpriced and tasteless food, complete waste of money."),
        ("yelp-c8", 1, "Disgusting bathroom and burnt burger. Avoid this place at all costs."),
    ]
    clean_neu = [
        ("yelp-c9", 3, "Food was okay, nothing special. Service was average and prices fair."),
        ("yelp-c10", 3, "Decent lunch spot, portions are fine but the menu is pretty basic."),
        ("yelp-c11", 3, "Not bad, not great. Would go again if nearby, otherwise skip."),
        ("yelp-c12", 3, "Average coffee and pastries. Nice seating area though."),
    ]
    dirty = [
        # Duplicate of yelp-c1
        ("yelp-c1", 5, "Amazing food, super friendly staff, loved every single dish we ordered!"),
        # Malformed encoding (Tier 1)
        ("yelp-d1", 4, "&amp; Really good ramen and cozy ambiance!\x00&#39;"),
        # Invalid rating type (Tier 1)
        ("yelp-d2", "five", "Loved the sushi rolls and quick service, highly recommended!"),
        # Out-of-range rating -> requires Tier 2 semantic healing (graceful degradation when Ollama offline)
        ("yelp-d3", 99, "Terrible service, cold food, rude manager, worst meal ever!"),
        # Unrecoverable missing text -> DLQ
        ("yelp-d4", 2, None),
        # Unrecoverable short text -> DLQ
        ("yelp-d5", 4, "N/A"),
    ]
    bronze = pd.DataFrame(clean_pos + clean_neg + clean_neu + dirty, columns=["review_id", "stars", "text"])

    diag = diagnose_bronze(bronze)
    assert diag.anomaly_counts[AnomalyType.DUPLICATE_RECORD.value] == 1
    assert diag.anomaly_counts[AnomalyType.MALFORMED_ENCODING.value] == 1
    assert diag.anomaly_counts[AnomalyType.INVALID_RATING_TYPE.value] == 1
    assert diag.anomaly_counts[AnomalyType.OUT_OF_RANGE_RATING.value] == 1
    assert diag.anomaly_counts[AnomalyType.MISSING_TEXT.value] == 1
    assert diag.anomaly_counts[AnomalyType.CORRUPT_SHORT_TEXT.value] == 1

    # Point Ollama to closed port so circuit breaker opens and degrades cleanly
    ollama = OllamaCircuitClient(base_url="http://127.0.0.1:19999", timeout_s=0.2)
    res = heal_records(diag.annotated_df, ollama_client=ollama, use_ollama=True)

    assert ollama.status()["circuit_state"] == "OPEN"
    assert len(res.dlq_df) == 2
    assert set(res.dlq_df["review_id"]) == {"yelp-d4", "yelp-d5"}
    assert len(res.silver_df) == 15  # 12 clean + 3 healed (dup dropped, 2 DLQ)
    assert res.dq_score_after == 100.0

    # Verify Tier-1 and Tier-2 healing outcomes
    by_id = res.silver_df.set_index("review_id")
    assert by_id.loc["yelp-d2", "stars"] == 5
    assert by_id.loc["yelp-d2", "healing_tier"] == HealingTier.TIER1_DETERMINISTIC.value
    assert by_id.loc["yelp-d3", "healing_tier"] == HealingTier.TIER2_ML_FALLBACK.value
    assert 1 <= int(by_id.loc["yelp-d3", "stars"]) <= 5

    # Verify Gold Hive Parquet partitioning
    gold_dir = tmp_path / "gold"
    sent_res = score_sentiment_and_export_gold(res.silver_df, gold_dir=gold_dir)
    assert sum(sent_res.partitions_written.values()) == len(res.silver_df)
    assert (gold_dir / "sentiment=positive" / "part-000.parquet").exists()

    # Verify DuckDB OLAP SQL layer over Hive-partitioned Gold Parquet
    from healpipe.analytics.duckdb_gold import run_gold_olap_queries

    olap = run_gold_olap_queries(gold_dir)
    total_olap_rows = sum(r["rows"] for r in olap["queries"]["q1_sentiment_rollup"]["rows"])
    assert total_olap_rows == len(res.silver_df)


def test_airflow_3_dag_syntax_and_taskflow_structure():
    dag_file = Path(__file__).resolve().parents[1] / "dags" / "yelp_self_healing_dag.py"
    source = dag_file.read_text(encoding="utf-8")
    tree = ast.parse(source)
    func_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "yelp_self_healing_pipeline" in func_names
    assert "diagnose_and_heal_chunk" in func_names
    assert "health_sla_gate" in func_names
    assert ".expand(" in source


def test_yaml_contract_prometheus_export_and_dlq_replay(tmp_path: Path):
    from healpipe.quality.contract import evaluate_contract, export_prometheus_metrics
    from healpipe.streaming import replay_dlq

    contract = Path(__file__).resolve().parents[1] / "contracts" / "yelp_silver_contract.yaml"
    fake_report = {
        "total_bronze_rows": 1000,
        "silver_rows": 980,
        "dlq_rows": 20,
        "dq_score_before": 50.0,
        "dq_score_after": 100.0,
        "overall_throughput_rps": 5000.0,
        "sentiment_metrics": {"held_out_accuracy": 0.78},
    }
    res = evaluate_contract(contract, fake_report)
    assert res.passed
    assert res.violations == []

    prom_file = export_prometheus_metrics(fake_report, tmp_path / "metrics.prom")
    prom_txt = prom_file.read_text(encoding="utf-8")
    assert "healpipe_silver_rows_total 980" in prom_txt

    dlq_path = tmp_path / "dlq.parquet"
    pd.DataFrame(
        [
            {"review_id": "r1", "raw_stars": "5", "raw_text": "", "dlq_reason": "missing_text"},
            {"review_id": "r2", "raw_stars": "4", "raw_text": "N/A", "dlq_reason": "short_text"},
        ]
    ).to_parquet(dlq_path, index=False)
    rep = replay_dlq(dlq_path, tmp_path / "silver_replayed.parquet", patch_text="Operator patched review text.")
    assert rep == {"dlq_total": 2, "replayed": 2, "still_quarantined": 0}
