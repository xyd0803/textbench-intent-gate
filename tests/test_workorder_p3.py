"""L2 v2 · P3 自然度增强 <=30% 混入、抽检与 A/B 安全优先测试（只读冻结制品）。"""

from __future__ import annotations

import json
import os
import pytest
import yaml

from textbench.data import PROJECT_ROOT
from textbench.workorder_p3 import external_preflight, load_p3_contract
from textbench.workorder_p3_review import compare_blind, load_p3_rows

V3 = PROJECT_ROOT / "data" / "workorder" / "v3"


def _j(rel: str) -> dict:
    return json.loads((V3 / rel).read_text(encoding="utf-8"))


def test_p3_contract_and_gates_pass():
    contract, all_fp = load_p3_contract()
    assert len(all_fp) == 7
    assert contract["mix_cap_ratio"] == 0.30
    assert contract["contains_corpus_text"] is False
    g = _j("p3/p3_validation.json")
    assert g["overall_status"] == "PASS"
    assert g["gate_1_consistency"]["rows"] == 600
    assert g["gate_1_consistency"]["mix_ratio"] <= 0.30
    assert g["gate_1_consistency"]["pii_hits"] == 0
    assert all(v == 0 for k, v in g["gate_2_collision"].items()
               if k in {"internal_exact", "cross_p2_exact", "cross_news_exact", "near_cross_p2"})
    assert g["gate_2_collision"]["max_jaccard_vs_p2"] <= 0.55
    assert g["gate_3_distribution"]["clusters"] == 147
    assert 3 <= g["gate_3_distribution"]["cluster_min"] <= g["gate_3_distribution"]["cluster_max"] <= 12
    rows = load_p3_rows()
    assert len(rows) == 600
    p2_rows = [json.loads(l) for l in (PROJECT_ROOT / "data" / "workorder" / "v2" / "generated" / "workorders.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not ({r["template_id"] for r in rows} & {r["template_id"] for r in p2_rows})
    assert not ({r["device_group"] for r in rows} & {r["device_group"] for r in p2_rows})
    assert all(r["source_tier"] == "P3_in_session" and r["template_id"].startswith("p3-")
               and r["device_group"].startswith("DG_") for r in rows)


def test_p3_external_mode_fails_closed_without_credentials(monkeypatch):
    for k in ("TEXTBENCH_LLM_TOKEN", "TEXTBENCH_LLM_ENDPOINT",
              "TEXTBENCH_LLM_MODEL", "TEXTBENCH_LLM_ACCESS"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError, match="P3-0 fail-closed"):
        external_preflight()


def test_p3_blind_review_record_pass():
    rec = (PROJECT_ROOT / "docs" / "reports" / "workorder_p3_human_review_record.md").read_text(encoding="utf-8")
    cmp = _j("p3/review/blind_comparison.json")
    assert "80 / 80 条一致" in rec and "0.954182" in rec and "**PASS**" in rec
    assert "in_session_blind" in rec and "确认偏差风险" in rec
    assert cmp["consistent"] == 80 and cmp["pii_hits"] == 0 and not cmp["inconsistent_items"]
    preds = [json.loads(l) for l in (V3 / "p3" / "review" / "blind_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert compare_blind(preds)["consistent"] == 80


def test_p3_ab_safety_first_and_frozen_policy_unchanged():
    ab = _j("ab/ab_comparison.json")
    assert ab["verdict"] == "KEEP_A_B_NOT_FULLY_POSITIVE"
    assert ab["threshold_reselection"] is False and ab["evaluated_once_only"] is True
    assert ab["safety_first_gate"]["cost_loss_not_worse"] is False
    assert ab["safety_first_gate"]["id_misroute_not_worse"] is False
    p3_policy = yaml.safe_load((PROJECT_ROOT / "configs" / "workorder_routing_policy_v2.yaml").read_text(encoding="utf-8"))
    news_policy = yaml.safe_load((PROJECT_ROOT / "configs" / "routing_policy.yaml").read_text(encoding="utf-8"))
    assert p3_policy["calibration_policy_fingerprint"] == "092f65e3c4a085845989dccc875bd73501d3b901dd44de4ec8384d35f1e64c66"
    assert news_policy["calibration_policy_fingerprint"].startswith("9c768d6f")
    assert news_policy["thresholds"]["tau_accept"] == 0.639
