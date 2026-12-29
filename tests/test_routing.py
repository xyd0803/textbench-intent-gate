"""M3 冻结路由策略、双出口决策与日志契约测试。"""

from __future__ import annotations

import copy
import json

import pytest

from textbench.routing import (
    Decision,
    DecisionLog,
    PolicyError,
    TierRegistry,
    build_registry,
    decide,
    load_policy,
)


def test_frozen_policy_loads_and_matches_calibration_artifact():
    policy = load_policy()
    assert policy["policy_id"] == "m3-routing-v1"
    assert policy["calibration_contract"]["test_touched"] is False
    assert policy["calibration_contract"]["benchmark_touched"] is False
    assert policy["thresholds"]["tau_uncertain"] < policy["thresholds"]["tau_accept"]
    assert build_registry(policy).names() == ["rule", "tfidf_lr"]


def test_policy_fails_closed_on_broken_contract(tmp_path):
    import yaml

    base = load_policy()
    bad = copy.deepcopy(base)
    bad["thresholds"]["tau_uncertain"] = 0.9
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad, allow_unicode=True), encoding="utf-8")
    with pytest.raises(PolicyError, match="单调性"):
        load_policy(p)

    bad2 = copy.deepcopy(base)
    bad2["calibration_contract"]["test_touched"] = True
    p.write_text(yaml.safe_dump(bad2, allow_unicode=True), encoding="utf-8")
    with pytest.raises(PolicyError, match="隔离"):
        load_policy(p)

    bad3 = copy.deepcopy(base)
    bad3["calibration_policy_fingerprint"] = "0" * 64
    p.write_text(yaml.safe_dump(bad3, allow_unicode=True), encoding="utf-8")
    with pytest.raises(PolicyError, match="指纹"):
        load_policy(p)


def test_tier_registry_rejects_biased_or_unproven_tiers():
    reg = TierRegistry()
    reg.register("tfidf_lr", {"macro_f1": 0.920886, "ece": 0.062786}, "docs/reports/baseline_report.md")
    with pytest.raises(PolicyError, match="ECE"):
        reg.register("tfidf_rf", {"macro_f1": 0.690731, "ece": 0.494781}, "docs/reports/baseline_report.md")
    with pytest.raises(PolicyError, match="证据"):
        reg.register("no_evidence", {"macro_f1": 0.9, "ece": 0.01}, "")


def test_decide_enforces_dual_exit_and_no_ood_without_evidence():
    policy = load_policy()
    ta, tu = policy["thresholds"]["tau_accept"], policy["thresholds"]["tau_uncertain"]

    d1 = decide(policy, calibrated_conf=ta + 0.01)
    assert d1.outcome == "Accept-ID" and d1.degradation_reason is None
    d2 = decide(policy, calibrated_conf=(ta + tu) / 2)
    assert d2.outcome == "Clarify" and "tau_uncertain_le_conf_lt_tau_accept" in d2.reasons
    d3 = decide(policy, calibrated_conf=tu - 0.01)
    assert d3.outcome == "Clarify" and "ood_evidence_absent_conservative" in d3.reasons
    d4 = decide(policy, calibrated_conf=tu - 0.01,
                ood_signals=["domain_signal_zero_hit"])
    assert d4.outcome == "Reject-OOD" and "ood_evidence_present" in d4.reasons
    d5 = decide(policy, calibrated_conf=ta + 0.01, technical_error="tier_timeout")
    assert d5.outcome == "Clarify" and d5.degradation_reason == "tier_timeout"
    assert all(d.policy_fingerprint == policy["calibration_policy_fingerprint"] for d in (d1, d2, d3, d4, d5))


def test_decision_log_records_metadata_only(tmp_path):
    policy = load_policy()
    log = DecisionLog(tmp_path / "decision_log.jsonl", run_id="test-run")
    d = decide(policy, calibrated_conf=0.3, ood_signals=["cross_class_rule_conflict"], latency_ms=1.2)
    row = log.append(d)
    assert row["contains_text"] is False and row["outcome"] == "Reject-OOD"
    assert "text" not in row and "title" not in row
    saved = json.loads(log.path.read_text(encoding="utf-8").strip())
    assert saved == row
    from textbench.routing import assert_no_forbidden_fields

    with pytest.raises(PolicyError, match="禁止字段"):
        assert_no_forbidden_fields({"text": "绝不可入库的原文"}, log.forbidden)
    with pytest.raises(PolicyError, match="禁止字段"):
        assert_no_forbidden_fields({"parent_id": "L123"}, log.forbidden)
