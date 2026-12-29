"""干净环境可运行性测试（无私有路径、无外部数据）。"""

from __future__ import annotations

import pytest

from textbench.cli import show_status
from textbench.evaluate import evaluate
from textbench.routing import load_policy
from textbench.rules import RuleContractError, load_rules, verify_reference_cases


def test_load_rules_without_baseline_path(monkeypatch):
    monkeypatch.delenv("TEXTBENCH_RULES_BASELINE", raising=False)
    cfg = load_rules()
    assert cfg["baseline_verified"] is False
    assert len(cfg["labels"]) == 10
    assert sum(len(g["rules"]) for g in cfg["boundary_groups"]) == 31
    assert len(cfg["reference_cases"]) == 14
    assert verify_reference_cases(cfg)["rule_target_match"] == 14


def test_load_rules_verifies_baseline_when_explicitly_provided(tmp_path, monkeypatch):
    bad = tmp_path / "rules_baseline.txt"
    bad.write_text("mismatched rule baseline", encoding="utf-8")
    monkeypatch.setenv("TEXTBENCH_RULES_BASELINE", str(bad))
    with pytest.raises(RuleContractError, match="指纹不一致"):
        load_rules()


def test_frozen_policy_and_cli_status_work_offline():
    policy = load_policy()
    assert policy["policy_id"] == "m3-routing-v1"
    st = show_status()
    assert st["contains_text"] is False and st["accepted_versions"]["v2"] == 1701


def test_evaluate_and_rejection_metrics_offline():
    r = evaluate([0, 1, -1], [0, 0, -1], [str(i) for i in range(10)], "smoke")
    assert r["rejection"]["accept_id"] == pytest.approx(0.5)
    assert r["rejection"]["reject_ood"] == 1.0
