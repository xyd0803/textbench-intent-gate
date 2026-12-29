"""L2 S0/S2 · 工单契约指纹、500 条烟测三道门禁与冻结策略不变测试。"""

from __future__ import annotations

import json
import yaml
import pytest

from textbench.data import PROJECT_ROOT
from textbench.workorder_data import WorkOrderContractError, load_contracts
from textbench.workorder_synth import (
    OUT_DIR,
    SEED,
    SMOKE_ID_QUOTAS,
    SMOKE_TIER_QUOTAS,
    generate_llm_enhanced,
    generate_smoke,
    run_gates,
)


def test_contract_fingerprints_fail_closed(monkeypatch, tmp_path):
    classes, cost, templates, fp = load_contracts()
    assert len(classes["classes"]) == 8
    assert len(cost["matrix"]) == 8
    assert len(templates["clusters"]) == 64
    assert len(fp["contracts"]) == 7  # v1 四份 + v2 模板簇 + v2 成本矩阵
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"version": "1.0", "contracts": {"workorder_classes.yaml": "0" * 64}}),
                   encoding="utf-8")
    monkeypatch.setattr("textbench.workorder_data.FINGERPRINT_FILE", bad)
    with pytest.raises(WorkOrderContractError, match="指纹不一致"):
        load_contracts()


def test_smoke_generation_is_deterministic():
    a = generate_smoke(SEED)
    b = generate_smoke(SEED)
    assert a == b
    assert len(a) == 500
    assert len({r["uid"] for r in a}) == 500
    assert all(r["source_tier"] == "P2" for r in a)
    assert all(r["review_status"] == "pending_human_review" for r in a)


def test_smoke_three_gates_pass():
    gates = run_gates(generate_smoke(SEED))
    assert gates["overall_status"] == "PASS"
    assert gates["go_no_go"] == "GO"
    assert all(gates[k]["status"] == "PASS"
               for k in ("gate_1_consistency", "gate_2_collision", "gate_3_distribution"))
    g1, g2, g3 = gates["gate_1_consistency"], gates["gate_2_collision"], gates["gate_3_distribution"]
    assert g1["pii_hits"] == 0 and g1["schema_errors"] == 0
    assert g2["internal_exact_duplicates"] == 0 and g2["near_cross_cluster"] == 0
    assert g2["news_exact_collisions"] == 0 and g2["news_max_3gram_jaccard"] <= 0.55
    assert g3["tier_counts"] == {"id": 350, "ood": 75, "clarify": 50, "adversarial": 25}
    assert g3["class_counts"] == SMOKE_ID_QUOTAS
    assert 3 <= g3["cluster_size_min"] <= g3["cluster_size_max"] <= 12
    assert g3["aliases_observed"] >= 30


def test_smoke_artifact_matches_ledger():
    rows = [json.loads(l) for l in (OUT_DIR / "workorders.jsonl").read_text(encoding="utf-8").splitlines()]
    ledger = json.loads((OUT_DIR / "smoke_validation.json").read_text(encoding="utf-8"))
    assert rows == generate_smoke(SEED)
    assert ledger["overall_status"] == run_gates(rows)["overall_status"] == "PASS"
    assert ledger["gate_1_consistency"]["rows"] == len(rows) == 500
    assert ledger["gate_3_distribution"]["tier_counts"] == {"id": 350, "ood": 75, "clarify": 50, "adversarial": 25}


def test_l2_smoke_does_not_reuse_news_thresholds_or_policy():
    policy = yaml.safe_load((PROJECT_ROOT / "configs" / "routing_policy.yaml").read_text(encoding="utf-8"))
    assert policy["policy_id"] == "m3-routing-v1"
    assert policy["thresholds"]["tau_accept"] == 0.639
    assert policy["thresholds"]["tau_uncertain"] == 0.5065
    cost = yaml.safe_load((PROJECT_ROOT / "configs" / "workorder_cost_matrix.yaml").read_text(encoding="utf-8"))
    assert cost["calibration_contract"]["test_touched"] is False
    assert cost["calibration_contract"]["news_thresholds_reused"] is False
    assert cost["threshold_shift"]["safety_override"].startswith("SAFETY_HAZARD")
    assert (PROJECT_ROOT / "docs" / "reports" / "workorder_smoke_validation.md").is_file()


def test_p3_llm_enhancement_fails_closed_during_smoke():
    with pytest.raises(RuntimeError, match="P3 LLM 增强仅在 S3"):
        generate_llm_enhanced()
