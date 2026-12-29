"""L2 v2 · P3 r2 槽位搭配打磨、门禁、抽检与 A/B 安全优先测试（只读冻结制品）。"""

from __future__ import annotations

import json
import pytest
import yaml

from textbench.data import PROJECT_ROOT, sha256_file
from textbench.workorder_data import load_contracts
from textbench.workorder_p3 import (
    CODE_VERSION, CODE_VERSION_R2, P3_CONTRACT_V2,
    P3_V2_FINGERPRINT_FILE, load_p3_contract, render_in_session,
)
from textbench.workorder_p3_collocation import audit_rows, verify_role_coverage
from textbench.workorder_p3_review import compare_blind, load_p3_rows

V3 = PROJECT_ROOT / "data" / "workorder" / "v3"
P3_R2 = V3 / "p3_r2"


def _j(rel: str) -> dict:
    return json.loads(rel.read_text(encoding="utf-8"))


def test_p3_r2_contract_fingerprints_and_baseline_unchanged():
    _, _, _, fp = load_contracts()
    assert len(fp["contracts"]) == 7  # 基线 7 份冻结契约清单未改
    v2_fp = _j(P3_V2_FINGERPRINT_FILE)
    assert v2_fp["base_contract_fingerprints_sha256"] == sha256_file(
        PROJECT_ROOT / "configs" / "workorder_contract_fingerprints.json")
    contract, merged = load_p3_contract(P3_CONTRACT_V2)
    assert contract["version"] == "1.1"
    assert contract["contains_corpus_text"] is False
    assert contract["mix_cap_ratio"] == 0.30
    assert merged[P3_CONTRACT_V2] == sha256_file(
        PROJECT_ROOT / "configs" / P3_CONTRACT_V2)
    verify_role_coverage(load_contracts()[0])


def test_p3_r2_gates_and_collocation_audit():
    classes, _, _, _ = load_contracts()
    g = _j(P3_R2 / "p3_validation.json")
    assert g["code_version"] == CODE_VERSION_R2
    assert g["overall_status"] == "PASS"
    assert g["gate_1_consistency"]["rows"] == 600
    assert g["gate_1_consistency"]["mix_ratio"] <= 0.30
    assert g["gate_1_consistency"]["pii_hits"] == 0
    assert g["gate_1_consistency"]["collocation_quarantined"] > 0
    assert all(v == 0 for k, v in g["gate_2_collision"].items()
               if k in {"internal_exact", "cross_p2_exact", "cross_news_exact", "near_cross_p2"})
    assert g["gate_2_collision"]["max_jaccard_vs_p2"] <= 0.55
    assert g["gate_3_distribution"]["clusters"] == 147
    assert 3 <= g["gate_3_distribution"]["cluster_min"] <= g["gate_3_distribution"]["cluster_max"] <= 12
    assert g["gate_3_distribution"]["aliases_observed"] >= 30

    r2 = load_p3_rows(P3_R2)
    r1 = load_p3_rows()
    assert len(r2) == len(r1) == 600
    a2 = audit_rows(r2, classes)
    a1 = audit_rows(r1, classes)
    assert a1["adjacent_repeat_items"] == 4 and a1["role_mismatch_items"] == 26
    assert a2["adjacent_repeat_items"] == 0 and a2["role_mismatch_items"] == 0
    assert a2["total_flagged"] == 0
    p2_rows = [json.loads(l) for l in (PROJECT_ROOT / "data" / "workorder" / "v2" / "generated" / "workorders.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not ({r["template_id"] for r in r2} & {r["template_id"] for r in p2_rows})
    assert all(r["source_tier"] == "P3_in_session" and r["template_id"].startswith("p3-") for r in r2)


def test_p3_r1_generation_still_byte_identical():
    contract, _ = load_p3_contract()
    classes, _, _, _ = load_contracts()
    rows, _ = render_in_session(contract, classes, code_version=CODE_VERSION)
    expected = [json.loads(l) for l in (V3 / "p3" / "enhanced.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows == expected


def test_p3_r2_blind_review_record_pass():
    rec = (PROJECT_ROOT / "docs" / "reports" / "workorder_p3_r2_human_review_record.md").read_text(encoding="utf-8")
    cmp = _j(P3_R2 / "review" / "blind_comparison.json")
    assert "80 / 80 条一致" in rec and "0.954182" in rec and "**PASS**" in rec
    assert "in_session_blind" in rec and "确认偏差风险" in rec
    assert cmp["consistent"] == 80 and cmp["pii_hits"] == 0 and not cmp["inconsistent_items"]
    preds = [json.loads(l) for l in (P3_R2 / "review" / "blind_predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert compare_blind(preds, P3_R2)["consistent"] == 80


def test_p3_r2_ab_safety_first_and_frozen_policy_unchanged():
    ab = _j(V3 / "ab_r2" / "ab_comparison.json")
    assert ab["code_version"] == "workorder-p3-ab-r2"
    assert ab["verdict"] == "B_RECOMMENDED"
    assert ab["threshold_reselection"] is False and ab["evaluated_once_only"] is True
    assert all(ab["safety_first_gate"].values())
    assert ab["B_P2_train_plus_P3"]["metrics"]["cost_weighted_loss"] <= ab["A_P2_train"]["metrics"]["cost_weighted_loss"]
    assert ab["B_P2_train_plus_P3"]["metrics"]["id_misroute_rate_in_accept"] <= ab["A_P2_train"]["metrics"]["id_misroute_rate_in_accept"]
    # r1 结论与冻结策略均不回改
    ab_r1 = _j(V3 / "ab" / "ab_comparison.json")
    assert ab_r1["verdict"] == "KEEP_A_B_NOT_FULLY_POSITIVE"
    p3_policy = yaml.safe_load((PROJECT_ROOT / "configs" / "workorder_routing_policy_v2.yaml").read_text(encoding="utf-8"))
    assert p3_policy["calibration_policy_fingerprint"] == "092f65e3c4a085845989dccc875bd73501d3b901dd44de4ec8384d35f1e64c66"
