"""L2 S5/S6 · 独立重标定 fail-closed、策略冻结与诊断性回测测试。"""

from __future__ import annotations

import json
import yaml

from textbench.data import PROJECT_ROOT
from textbench.workorder_backtest import OUT_DIR as BT_DIR
from textbench.workorder_backtest import run_backtest
from textbench.workorder_calibration import (
    CALIB_DIR,
    NEWS_POLICY_PATH,
    POLICY_PATH,
    run_calibration,
)


def test_s5_independent_policy_and_no_news_reuse():
    calib = json.loads((CALIB_DIR / "calibration_artifacts.json").read_text(encoding="utf-8"))
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    news = yaml.safe_load(NEWS_POLICY_PATH.read_text(encoding="utf-8"))
    assert policy["policy_id"] == "workorder-routing-v1"
    assert policy["calibration_policy_fingerprint"] == calib["calibration_policy_fingerprint"]
    assert policy["calibration_policy_fingerprint"] != news["calibration_policy_fingerprint"]
    assert policy["thresholds"]["tau_accept"] != news["thresholds"]["tau_accept"] == 0.639
    assert policy["thresholds"]["tau_uncertain"] != news["thresholds"]["tau_uncertain"] == 0.5065
    assert policy["thresholds"]["tau_uncertain"] < policy["thresholds"]["tau_accept"]
    assert policy["calibration_contract"]["test_touched"] is False
    assert policy["calibration_contract"]["stress_touched"] is False
    assert policy["calibration_contract"]["news_thresholds_reused"] is False
    assert policy["cost_aware"]["per_class_cost_shift_enabled"] is False


def test_s5_ece_gate_fail_closed():
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    assert policy["auto_dispatch_authorized"] is False
    assert policy["tiers"]["registered"] == []
    assert policy["ece_gate"]["holdout_ece"] == 0.148824
    assert policy["ece_gate"]["status"] == "FAIL"
    assert "fail-closed" in policy["gate_note"]
    result = run_calibration()
    assert result["calibration_policy_fingerprint"] == policy["calibration_policy_fingerprint"]
    assert result["auto_dispatch_authorized"] is False


def test_s6_snapshots_diagnostic_only():
    bt = json.loads((BT_DIR / "backtest_comparison.json").read_text(encoding="utf-8"))
    assert bt["verdict"] == "DIAGNOSTIC_ONLY_NO_AUTO_DISPATCH"
    assert bt["auto_dispatch_authorized"] is False
    assert bt["no_threshold_reselection"] is True
    assert bt["evaluated_once"] == {"test": 161, "stress": 160, "total": 321}
    assert bt["snapshots"]["S0"]["ood_miss_reject_rate"] == 1.0
    assert bt["snapshots"]["S0"]["safety_leak_count"] == 15
    assert bt["snapshots"]["S1"]["safety_leak_count"] == 0
    assert bt["snapshots"]["S1"]["id_misroute_rate"] == 0.0
    assert bt["snapshots"]["S2"]["safety_leak_count"] == 15
    assert bt["snapshots"]["S2"]["ood_reject_rate"] == 0.0
    assert "不混算" in bt["cross_scenario_note"]
    assert run_backtest()["snapshots"]["S2"]["cost_weighted_loss"] == bt["snapshots"]["S2"]["cost_weighted_loss"]


def test_s5_s6_reports_exist():
    for rel in ("workorder_calibration_report.md", "workorder_backtest_comparison.md",
                "cross_scenario_comparison.md"):
        p = PROJECT_ROOT / "docs" / "reports" / rel
        assert p.is_file(), f"缺少报告: {rel}"
        assert p.stat().st_size > 500
