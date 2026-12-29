"""规则结构化与 Q3 真值核验测试。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from textbench.rules import load_rules, signal_hits, verify_reference_cases


def test_rules_contract_and_reference_cases():
    cfg = load_rules()
    assert len(cfg["boundary_groups"]) == 6
    assert len(cfg["reference_cases"]) == 14
    res = verify_reference_cases(cfg)
    assert res["rule_target_match"] == 14


def test_signal_hits_are_decisive_only():
    cfg = load_rules()
    hits = signal_hits("今日A股资金净流入520亿元，超过3500只个股上涨。", cfg)
    assert "B1-R1" in [r["id"] for r in hits]
    assert all(len(r["target_labels"]) == 1 for r in hits)
