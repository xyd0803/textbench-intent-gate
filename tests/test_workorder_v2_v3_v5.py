"""L2 v2 · V3 切分 / V4 重标定 / V5 回测关键不变量测试（只读冻结制品）。"""

from __future__ import annotations

import hashlib
import json
import yaml

from textbench.data import PROJECT_ROOT
from textbench.workorder_v2_calibration import ood_signals_v2
from textbench.workorder_data import load_contracts

V2 = PROJECT_ROOT / "data" / "workorder" / "v2"


def _j(rel: str) -> dict:
    return json.loads((V2 / rel).read_text(encoding="utf-8"))


def test_v3_six_zero_leakage_and_calib_sufficiency():
    audit = _j("split/split_audit.json")
    assert audit["overall_status"] == "PASS"
    assert audit["clusters_total"] == audit["clusters_assigned"] == 171
    assert not audit["quarantined_clusters"]
    assert all(v == 0 for v in audit["leakage_audit"].values())
    assert audit["calib_sufficient_for_per_class_shift"] is True
    assert all(v >= 30 for v in audit["dev_calib_per_class"].values())
    assert sum(audit["split_sizes"].values()) == 2000


def test_v3_manifest_hashes_match_disk_bytes():
    manifest = _j("split/split_manifest.json")
    for name, meta in manifest["files"].items():
        assert hashlib.sha256((V2 / "split" / name).read_bytes()).hexdigest() == meta["sha256"]


def test_v4_ece_pass_and_independent_frozen_policy():
    art = _j("calibration/calibration_artifacts.json")
    policy = yaml.safe_load((PROJECT_ROOT / "configs" / "workorder_routing_policy_v2.yaml").read_text(encoding="utf-8"))
    news = yaml.safe_load((PROJECT_ROOT / "configs" / "routing_policy.yaml").read_text(encoding="utf-8"))
    v1 = yaml.safe_load((PROJECT_ROOT / "configs" / "workorder_routing_policy.yaml").read_text(encoding="utf-8"))
    assert art["ece_gate"]["status"] == "PASS" and art["ece_gate"]["holdout_ece"] <= 0.10
    assert art["auto_dispatch_authorized"] is True
    assert policy["calibration_policy_fingerprint"] == art["calibration_policy_fingerprint"]
    assert policy["calibration_policy_fingerprint"] not in {
        news["calibration_policy_fingerprint"], v1["calibration_policy_fingerprint"]}
    assert policy["thresholds"]["tau_accept"] not in {news["thresholds"]["tau_accept"], v1["thresholds"]["tau_accept"]}
    assert policy["thresholds"]["tau_uncertain"] not in {news["thresholds"]["tau_uncertain"], v1["thresholds"]["tau_uncertain"]}
    assert policy["calibration_contract"]["test_touched"] is False
    assert policy["calibration_contract"]["stress_touched"] is False
    assert policy["cost_aware"]["per_class_cost_shift_enabled"] is True
    assert policy["cost_aware"]["cost_matrix_version"] == "workorder-cost-matrix-v2"
    assert policy["cost_aware"]["detail"]["tau_accept_by_class"]["SAFETY_HAZARD"] == max(
        policy["cost_aware"]["detail"]["tau_accept_by_class"].values())


def test_v4_cost_matrix_v2_formula_sign_and_h2_gates():
    cost = yaml.safe_load((PROJECT_ROOT / "configs" / "workorder_cost_matrix_v2.yaml").read_text(encoding="utf-8"))
    assert "E_cost(c) - E_bar" in cost["threshold_shift"]["formula"]
    assert cost["threshold_shift"]["tau_hi"] == 0.98
    fp = json.loads((PROJECT_ROOT / "configs" / "workorder_contract_fingerprints.json").read_text(encoding="utf-8"))
    assert len(fp["contracts"]) == 7
    policy = yaml.safe_load((PROJECT_ROOT / "configs" / "workorder_routing_policy_v2.yaml").read_text(encoding="utf-8"))
    gates = policy["h2_hard_gates"]
    assert "domain_signal_zero_hit" in gates["R1_strong_ood_evidence"]
    assert gates["R2_high_risk_keyword"] is True
    assert gates["cross_class_rule_conflict_hard_gate"] is False
    assert "template_outlier" in gates["deprecated_signals"]
    classes, _, _, _ = load_contracts()
    row = {"text": "系统提示：会员积分兑换规则更新", "ood_signals": ["template_outlier"]}
    assert "template_outlier" not in ood_signals_v2(row, classes)


def test_v5_frozen_backtest_no_reselection_and_safety_gains():
    bt = _j("backtest/backtest_comparison.json")
    art = _j("calibration/calibration_artifacts.json")
    assert bt["evaluated_once_only"] is True and bt["test_touched_for_selection"] is False
    assert bt["threshold_reselection"] is False and bt["news_domain_mixed"] is False
    assert bt["preflight"]["fingerprint"] == art["calibration_policy_fingerprint"]
    c = bt["combined_test_stress"]
    assert c["S0_closed_set"]["rows"] == c["S1_single_threshold_0.5"]["rows"] == c["S2_frozen_v2_h2"]["rows"] == 480
    assert c["S2_frozen_v2_h2"]["ood_miss_rate"] == 0
    assert c["S2_frozen_v2_h2"]["high_risk_leak"] == 0
    assert c["S2_frozen_v2_h2"]["cost_weighted_loss"] < c["S1_single_threshold_0.5"]["cost_weighted_loss"]
    assert c["S1_single_threshold_0.5"]["cost_weighted_loss"] < c["S0_closed_set"]["cost_weighted_loss"]
    assert c["S2_frozen_v2_h2"]["id_misroute_rate_in_accept"] < c["S0_closed_set"]["id_misroute_rate_in_accept"]
