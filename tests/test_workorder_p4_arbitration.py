"""L2 v2 · P4 争议样本人工契约仲裁与 P4-5 一次性 A/B 门禁测试。"""

import json
from pathlib import Path

import pytest

from textbench.data import PROJECT_ROOT
from textbench import workorder_p4_ab

ARB = PROJECT_ROOT / "data" / "workorder" / "v4" / "eval" / "review" / "human_arbitration.json"
AB = PROJECT_ROOT / "data" / "workorder" / "v4" / "ab" / "ab_comparison.json"
FROZEN = "092f65e3c4a085845989dccc875bd73501d3b901dd44de4ec8384d35f1e64c66"


def _arb():
    return json.loads(ARB.read_text(encoding="utf-8"))


def _ab():
    return json.loads(AB.read_text(encoding="utf-8"))


def test_p4_arbitration_accountability():
    a = _arb()
    assert a["verdict"] == "PASS" and a["unlocks_p4_ab"] is True
    assert a["arbitrated_items"] == 5 and a["upheld"] == 5 and a["overridden"] == 0
    assert a["consistent_after_arbitration"] == 80 and a["wilson_lower_95"] >= 0.95
    assert a["pii_hits"] == 0
    assert a["independence"] == "in_session" and a["not_independent_third_party"] is True
    assert a["independent_model_result_preserved"] == "75_of_80_wilson_0.861899_FAIL"
    assert len(a["decisions"]) == 5
    assert all(d["decision"] == "UPHELD" and d["clause"] and d["reason"] for d in a["decisions"])
    assert {d["uid"] for d in a["decisions"]} == {
        "wo-p4-0643", "wo-p4-0657", "wo-p4-0051", "wo-p4-0069", "wo-p4-0123"}


def test_p4_ab_pre_registered_verdict_and_frozen_policy():
    r = _ab()
    assert r["policy_fingerprint"] == FROZEN
    assert r["eval_rows"] == 1680 and r["evaluated_once_only"] is True
    assert r["threshold_reselection"] is False
    assert r["verdict"] == "KEEP_A_NO_ADOPTION"
    assert r["safety_first_gate"] == {
        "ood_miss_not_worse": True,
        "high_risk_leak_not_worse": True,
        "cost_loss_not_worse": True,
        "id_misroute_not_worse": False,
    }
    pr = r["pre_registered_decision_rule"]
    assert pr["delta_cost_total"] == 2.0 and pr["delta_cost_ci95_lower_total"] < 0
    assert pr["min_cost_improvement"] == 5 and pr["cost_gate_pass"] is False
    assert pr["delta_misroute_pp"] < 0 and pr["misroute_gate_pass"] is False
    assert r["arbitration_gate"]["verdict"] == "PASS"
    assert r["arbitration_gate"]["independence"] == "in_session"


def test_p4_ab_fails_closed_without_arbitration(monkeypatch, tmp_path):
    monkeypatch.setattr(workorder_p4_ab, "P4_ARBITRATION", tmp_path / "missing.json")
    with pytest.raises(RuntimeError, match="人工契约仲裁账本缺失"):
        workorder_p4_ab.run_p4_ab()


def test_p4_reports_disclose_boundary_controversy():
    arb_report = (PROJECT_ROOT / "docs" / "reports"
                  / "workorder_p4_human_arbitration_record.md").read_text(encoding="utf-8")
    ab_report = (PROJECT_ROOT / "docs" / "reports"
                 / "workorder_p4_ab_comparison.md").read_text(encoding="utf-8")
    review_v2 = (PROJECT_ROOT / "docs" / "reports"
                 / "workorder_p4_independent_review_v2_record.md").read_text(encoding="utf-8")
    overview = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    showcase = (PROJECT_ROOT / "showcase.html").read_text(encoding="utf-8")
    for text in (arb_report, ab_report, review_v2, overview, showcase):
        assert "固有标注争议" in text
    assert "不构成独立第三方人工裁决" in arb_report
    assert "KEEP_A_NO_ADOPTION" in ab_report
