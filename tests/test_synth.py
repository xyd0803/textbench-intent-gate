"""可控合成引擎测试：槽位组合、模板信号一致、确定性抽样。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from textbench.rules import load_rules
from textbench.synth import _entity_combos, gen_boundary, gen_ood, load_templates


def test_entity_combos_and_boundary_determinism():
    tpl = load_templates()
    rules = load_rules()
    combos = _entity_combos("{company}与{city}", tpl["entities"], max_combos=100)
    assert len(combos) == min(10 * 10, 100)
    a = gen_boundary(tpl, rules, 300, seed=20261226)
    b = gen_boundary(tpl, rules, 300, seed=20261226)
    assert [x["text"] for x in a] == [x["text"] for x in b]
    assert all(isinstance(x["label"], int) for x in a)
    assert all(x["verifiable"] for x in a)


def test_ood_is_all_negative_and_unique():
    tpl = load_templates()
    rows = gen_ood(tpl, 500, seed=20261226)
    assert len(rows) == 500
    assert all(r["label"] == -1 for r in rows)
    assert len({r["text"] for r in rows}) == 500
