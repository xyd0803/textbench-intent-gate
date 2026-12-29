"""L2 v2 · V1 P2 2000 条合成、五份契约与评审结论测试。"""

from __future__ import annotations

import json
import re
from pathlib import Path

from textbench.cli import show_status
from textbench.data import PROJECT_ROOT
from textbench.workorder_data import load_contracts
from textbench.workorder_v2_gen import ROWS_TOTAL, load_v2_contract

GEN_DIR = PROJECT_ROOT / "data" / "workorder" / "v2" / "generated"
LEDGER = GEN_DIR / "v2_validation.json"
JSONL = GEN_DIR / "workorders.jsonl"
REPORT = PROJECT_ROOT / "docs" / "reports" / "workorder_v2_generation.md"
REVIEW = PROJECT_ROOT / "docs" / "reports" / "v2_quota_and_gate_review.md"


def _ledger() -> dict:
    return json.loads(LEDGER.read_text(encoding="utf-8"))


def _rows() -> list[dict]:
    return [json.loads(l) for l in JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_five_contracts_fingerprint_verified():
    _, _, _, fp = load_contracts()
    _, all_fp = load_v2_contract()
    assert len(all_fp) == 7
    assert len(fp["contracts"]) == 7
    assert "workorder_synth_templates_v2.yaml" in all_fp


def test_v1_generation_three_gates_pass():
    g = _ledger()
    assert g["overall_status"] == "PASS" and g["go_no_go"] == "GO"
    assert g["confirmed_decisions"] == {
        "quota": "Q1_均衡_1.33:1", "gate": "H2=R1+R2",
        "zero_domain_signal": "Reject-OOD", "v1_route": "P2_only",
    }
    g1, g2, g3 = g["gate_1_consistency"], g["gate_2_collision"], g["gate_3_distribution"]
    assert g1["status"] == g2["status"] == g3["status"] == "PASS"
    assert g1["rows"] == ROWS_TOTAL and g1["schema_errors"] == 0 and g1["pii_hits"] == 0
    assert g2["internal_exact_duplicates"] == 0 and g2["near_cross_cluster"] == 0
    assert g2["news_exact_collisions"] == 0 and g2["news_max_3gram_jaccard"] <= 0.55
    assert g3["head_tail_ratio"] == 1.33 and g3["clusters"] == 171
    assert g3["cluster_size_min"] >= 3 and g3["cluster_size_max"] <= 12
    assert g3["aliases_observed"] >= 30


def test_v2_rows_clean_and_q1_quotas_exact():
    rows = _rows()
    assert len(rows) == 2000
    assert all(not re.search(r"\{[a-z_]+\}", r["text"]) for r in rows)
    assert all(r["source_tier"] == "P2" and r["review_status"] == "pending_human_review" for r in rows)
    assert len({r["uid"] for r in rows}) == 2000
    assert len({r["template_id"] for r in rows}) == 171
    from collections import Counter
    assert dict(Counter(r["tier"] for r in rows)) == {
        "id": 1400, "ood": 300, "clarify": 200, "adversarial": 100,
    }
    assert dict(Counter(r["label_id"] for r in rows if r["tier"] == "id")) == {
        "EQ_REPAIR": 200, "QUAL_DEFECT": 190, "PROC_ANOMALY": 180,
        "MAINT_ROUTINE": 175, "SPARE_CONSUMABLE": 175,
        "FACILITY_UTILITY": 170, "METROLOGY": 160, "SAFETY_HAZARD": 150,
    }


def test_review_and_report_content():
    rv = REVIEW.read_text(encoding="utf-8")
    assert "Q1 均衡 1.33:1" in rv and "H2 = R1+R2" in rv
    assert "净误伤仅 3" in rv and "确认后才进入 V1" not in rv
    rp = REPORT.read_text(encoding="utf-8")
    assert _ledger()["run_id"] in rp
    assert "不报任何工单域性能指标" in rp


def test_v1_does_not_touch_frozen_v1_artifacts():
    st = show_status()
    assert st["workorder_full"]["rows"] == 1200
    assert st["workorder_split"]["split_rows"]["train.jsonl"] == 468
    assert st["workorder_calibration"]["policy_fingerprint"] == (
        "6c4af1beaa772366ba772d40dfceef74ecf0cf2af27a921f9152f5afbf93aacb"
    )
    assert st["calibration"]["policy_fingerprint"] == (
        "9c768d6f9d8d3ee94654b2650daf24ebad2ce945f28ccb015c07fb8b68d98335"
    )
    assert st["v2_generation"] == "V1_P2_2000_generated_gates_PASS"
