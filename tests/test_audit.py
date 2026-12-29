"""D2 审计逻辑测试：SimHash 确定性、精确泄漏与标签冲突检出。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from textbench.audit import exact_audit, hamming, simhash
from textbench.data import Record


def test_simhash_deterministic_and_near():
    a = simhash("今日A股资金净流入520亿元")
    b = simhash("今日A股资金净流入520亿元")
    c = simhash("某高校公布体育专业招生要求")
    assert a == b
    assert hamming(a, c) > 3


def test_exact_audit_detects_leak_and_conflict():
    splits = {
        "train": [Record("标题A", 0, 1), Record("标题A", 0, 2), Record("标题B", 1, 3), Record("标题C", 0, 4), Record("标题C", 1, 5)],
        "dev": [Record("标题B", 1, 1), Record("标题D", 2, 2)],
        "test": [Record("标题E", 3, 1)],
    }
    res = exact_audit(splits)
    assert res["within"]["train"]["duplicate_rows"] == 2
    assert res["within"]["train"]["conflicting_label_texts"] == 1
    assert res["cross"]["train∩dev"]["shared_unique_texts"] == 1
    assert res["cross"]["train∩dev"]["label_consistent_texts"] == 1
