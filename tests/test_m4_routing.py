"""M4 分级路由仿真与回测闭环测试。"""

from __future__ import annotations

import pytest

from textbench.m4_backtest import build_comparison
from textbench.m4_routing import _platt_conf, ood_signals_for
from textbench.routing import load_policy


def test_platt_conf_monotonic_and_bounded():
    policy = load_policy()
    assert 0.0 < _platt_conf(0.1, policy) < _platt_conf(0.5, policy) < _platt_conf(0.9, policy) < 1.0


def test_ood_signals_do_not_use_labels():
    decisive = ["银行", "股价", "体育比赛"]
    conflict = {"银行": ["finance"], "股价": ["stocks"], "体育比赛": ["sports"]}
    assert ood_signals_for("木地板受潮修复步骤", 0.01, decisive, conflict) == [
        "boundary_conflict", "domain_signal_zero_hit"]
    assert ood_signals_for("银行发布贷款细则", 0.8, decisive, conflict) == []
    assert "cross_class_rule_conflict" in ood_signals_for("银行股价体育比赛", 0.8, decisive, conflict)


def test_backtest_comparison_reads_frozen_artifacts():
    cmp = build_comparison()
    assert cmp["S0"]["reject_ood"] == 0.0 and cmp["S0"]["false_accept_rate"] == 1.0
    assert 0 < cmp["S1"]["os_harmonic"] < 1
    assert 0 < cmp["S2"]["reject_ood"] < 1
    assert cmp["S2"]["false_reject_rate"] < cmp["S1"]["false_reject_rate"]
