"""L2 v2 · V2 80 条抽检表、盲审契约与 fail-closed 落账测试。"""

from __future__ import annotations

import json
import pytest

from textbench.data import PROJECT_ROOT
from textbench.workorder_review import STRATUM_QUOTAS, collect_checklist_rows
from textbench.workorder_v2_review import (
    BLIND_TASKS, OUT_BLIND, OUT_CHECKLIST,
    compare_blind, load_v2_rows, render_record,
)


def _rows_text(f: object) -> str:
    return PROJECT_ROOT.joinpath(f).read_text(encoding="utf-8") if isinstance(f, str) else f.read_text(encoding="utf-8")


def test_checklists_generated_and_blank():
    chk = _rows_text(OUT_CHECKLIST)
    blind = _rows_text(OUT_BLIND)
    for content in (chk, blind):
        table_rows = [l for l in content.splitlines() if "`wo-v2-" in l]
        assert len(table_rows) == 80
    # 人工表判定列留空
    for line in [l for l in chk.splitlines() if "`wo-v2-" in l]:
        assert all(not c.strip() for c in line.strip("|").split("|")[6:10])
    # 盲审表表头与数据行不含期望标签/层级/模板（说明文字提及字段名不算泄漏）
    assert "| # | uid | 文本 | 判定 label_id | pii_hit |" in blind
    assert "| # | uid | template_id | 层级 | 标注类目 | 文本 |" not in blind
    for line in [l for l in blind.splitlines() if "`wo-v2-" in l]:
        assert all(not c.strip() for c in line.strip("|").split("|")[3:5])


def test_blind_tasks_have_no_label_leakage():
    tasks = json.loads(BLIND_TASKS.read_text(encoding="utf-8"))
    assert len(tasks) == 80
    assert all(set(t) == {"uid", "text"} for t in tasks)
    assert len({t["uid"] for t in tasks}) == 80


def test_sampling_is_deterministic_and_stratified():
    rows = load_v2_rows()
    s1 = collect_checklist_rows(rows)
    s2 = collect_checklist_rows(rows)
    assert [r["uid"] for r in s1] == [r["uid"] for r in s2]
    assert len(s1) == 80
    from collections import Counter
    def stratum(r):
        return r["label_id"] if r["tier"] == "id" else {"ood": "OOD", "clarify": "CLARIFY",
                                                        "adversarial": "ADVERSARIAL"}[r["tier"]]
    assert dict(Counter(stratum(r) for r in s1)) == STRATUM_QUOTAS


def test_compare_blind_detects_mismatch_and_missing():
    sampled = collect_checklist_rows(load_v2_rows())
    preds = [{"uid": r["uid"], "label_id": r["label_id"], "pii_hit": False} for r in sampled]
    res = compare_blind(preds)
    assert res["consistent"] == 80 and res["wilson_lower_95"] == 0.954182
    assert res["pii_hits"] == 0 and not res["inconsistent_items"]
    preds[0]["label_id"] = "UNKNOWN_QUEUE"
    preds.pop()
    res2 = compare_blind(preds)
    assert res2["consistent"] == 78 and res2["inconsistent"] == 2
    assert len(res2["missing_uids"]) == 1 and len(res2["inconsistent_items"]) == 1


@pytest.mark.parametrize("kwargs", [
    {"k": 81, "n": 80, "pii_hits": 0, "reviewer": "x", "independence": "in_session",
     "method": "human", "model_name": ""},
    {"k": 80, "n": 80, "pii_hits": 0, "reviewer": "  ", "independence": "in_session",
     "method": "human", "model_name": ""},
    {"k": 80, "n": 80, "pii_hits": 0, "reviewer": "x", "independence": "independent_model",
     "method": "independent_model", "model_name": ""},
])
def test_record_fails_closed(kwargs):
    with pytest.raises(ValueError):
        render_record(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"k": 78, "n": 80, "pii_hits": 0, "reviewer": "x", "independence": "in_session",
     "method": "human", "model_name": ""},
    {"k": 80, "n": 80, "pii_hits": 1, "reviewer": "x", "independence": "in_session",
     "method": "human", "model_name": ""},
])
def test_record_returns_fail_verdict(kwargs):
    _, summary = render_record(**kwargs)
    assert summary["verdict"].startswith("FAIL")


def test_record_accepts_explicit_independent_model_claim():
    text, summary = render_record(k=80, n=80, pii_hits=0, reviewer="独立模型复核员",
                                  independence="independent_model", method="independent_model",
                                  model_name="example-independent-llm")
    assert "PASS" in text and summary["wilson_lower_95"] == 0.954182
    assert summary["model_name"] == "example-independent-llm"
    assert summary["independence"] == "independent_model"


def test_blind_review_r1_fail_archived_and_r2_pass_recorded():
    rec_r1 = (PROJECT_ROOT / "docs" / "reports" / "workorder_v2_human_review_record_r1.md").read_text(encoding="utf-8")
    rec = (PROJECT_ROOT / "docs" / "reports" / "workorder_v2_human_review_record.md").read_text(encoding="utf-8")
    blind = (PROJECT_ROOT / "docs" / "reports" / "workorder_v2_blind_review_checklist.md").read_text(encoding="utf-8")
    cmp_r1 = json.loads((PROJECT_ROOT / "data" / "workorder" / "v2" / "review" / "blind_comparison_r1.json").read_text(encoding="utf-8"))
    cmp = json.loads((PROJECT_ROOT / "data" / "workorder" / "v2" / "review" / "blind_comparison.json").read_text(encoding="utf-8"))
    assert "78 / 80 条一致" in rec_r1 and "0.913356" in rec_r1 and "FAIL" in rec_r1
    assert cmp_r1["consistent"] == 78 and cmp_r1["wilson_lower_95"] == 0.913356
    assert {x["uid"] for x in cmp_r1["inconsistent_items"]} == {"wo-v2-0751", "wo-v2-1981"}
    assert "80 / 80 条一致" in rec and "0.954182" in rec and "| 结论 | **PASS**" in rec
    assert "会话内盲审" in rec and "非独立第三方复核" in rec
    assert "r1" in rec and "确认偏差风险" in rec
    assert cmp["consistent"] == 80 and cmp["wilson_lower_95"] == 0.954182 and cmp["pii_hits"] == 0
    assert "否定语境" in blind and "对抗诱导" in blind and "SAFETY_HAZARD" in blind
    text, summary = render_record(k=78, n=80, pii_hits=0, reviewer="WorkBuddy（会话内盲审）",
                                  independence="in_session", method="in_session_blind",
                                  model_name="", note="契约歧义说明")
    assert summary["verdict"].startswith("FAIL") and "契约歧义说明" in text
