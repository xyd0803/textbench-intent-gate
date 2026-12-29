"""M1 / Q7 人工抽检复核表与落账门禁测试。"""

from __future__ import annotations

import json

import pytest

from textbench.human_review import (
    SAMPLE_FILES,
    build_record,
    collect_items,
    md_cell,
    render_checklist,
    render_record,
    sample_sandbox,
)


def test_collect_items_returns_80_samples_and_20_sandbox_metadata():
    samples, sandbox, labels = collect_items()
    assert len(samples) == 80
    assert len(sandbox) == 20
    assert len(labels) == 10
    assert len({r["id"] for r in samples + sandbox}) == 100
    assert all("text" not in r for r in sandbox)
    for dataset, _ in SAMPLE_FILES:
        assert sum(1 for r in samples if r["dataset"] == dataset) == 20
    assert sorted({r["dataset"] for r in sandbox}) == ["adversarial", "boundary", "ood"]


def test_sandbox_sampling_is_deterministic_and_excludes_text():
    a = sample_sandbox()
    b = sample_sandbox()
    assert [r["id"] for r in a] == [r["id"] for r in b]
    assert all("text" not in r and "text_md5" in r for r in a)


def test_checklist_has_blank_judgements_and_all_ids():
    samples, sandbox, _ = collect_items()
    md = render_checklist(samples, sandbox)
    for r in samples + sandbox:
        assert r["id"] in md
    assert "一致率仅在人工逐条判定后" in md
    assert "|  |  |" in md  # 人工判定与备注列留空
    assert "**待复核**" in md
    assert "98.75%" not in md  # 不预填任何一致率数字


def test_build_record_fails_closed_on_missing_or_unknown_decisions():
    samples, sandbox, _ = collect_items()
    all_ids = [r["id"] for r in samples + sandbox]
    ok = {i: {"agree": True, "note": ""} for i in all_ids}
    with pytest.raises(ValueError, match="不完整"):
        build_record(samples, sandbox, dict(list(ok.items())[:-1]), "reviewer", "2026-12-26")
    with pytest.raises(ValueError, match="空"):
        build_record(samples, sandbox, ok, "", "2026-12-26")
    with pytest.raises(ValueError, match="非抽检"):
        bad = dict(ok)
        bad["NOT-AN-ID"] = {"agree": True}
        build_record(samples, sandbox, bad, "reviewer", "2026-12-26")


def test_build_record_computes_consistency_and_q7_gate():
    samples, sandbox, _ = collect_items()
    all_ids = [r["id"] for r in samples + sandbox]
    ok = {i: {"agree": True, "note": ""} for i in all_ids}
    perfect = build_record(samples, sandbox, ok, "reviewer", "2026-12-26")
    assert perfect["baseline"]["rate"] == 1.0 and perfect["q7_pass"] is True
    assert perfect["sandbox"]["rate"] == 1.0 and perfect["draft_pass"] is True
    assert perfect["disagreements"] == []

    one_bad = dict(ok)
    target = next(r["id"] for r in samples if r["dataset"] == "boundary")
    one_bad[target] = {"agree": False, "note": "主议题存疑"}
    res = build_record(samples, sandbox, one_bad, "reviewer", "2026-12-26")
    assert res["baseline"]["agree"] == 79 and res["baseline"]["disagree"] == 1
    assert res["baseline"]["rate"] == pytest.approx(79 / 80)
    assert res["q7_pass"] is True  # 98.75% ≥ 95%
    assert len(res["disagreements"]) == 1 and res["disagreements"][0]["id"] == target
    assert "98.75%" in render_record(res)

    five_bad = dict(ok)
    for r in [x for x in samples][:5]:
        five_bad[r["id"]] = {"agree": False, "note": "分歧"}
    fail = build_record(samples, sandbox, five_bad, "reviewer", "2026-12-26")
    assert fail["baseline"]["rate"] == pytest.approx(75 / 80)
    assert fail["q7_pass"] is False  # 93.75% < 95%，不放宽门禁
    assert "FAIL" in render_record(fail)


def test_md_cell_escapes_pipe():
    assert md_cell("A|B") == "A\\|B"


def test_external_draft_review_checklist_and_gate(tmp_path, monkeypatch):
    import textbench.human_review as hr

    draft = tmp_path / "accepted_draft.jsonl"
    rows = []
    for ds, n in (("boundary", 8), ("ood", 8), ("adversarial", 4)):
        for i in range(n):
            rows.append({"id": f"ext-{ds}-{i:02d}", "dataset": ds, "text": f"测试标题{ds}{i}",
                         "label": -1 if ds == "ood" else 0, "label_name": "OOD" if ds == "ood" else "finance",
                         "rule_id": "R1", "rationale": "test", "text_md5": "0" * 32})
    draft.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    monkeypatch.setattr(hr, "EXTERNAL_DRAFT", draft)
    monkeypatch.setattr(hr, "EXTERNAL_EXCERPT", tmp_path / "excerpt.md")
    monkeypatch.setattr(hr, "EXTERNAL_CHECKLIST_PATH", tmp_path / "checklist.md")
    monkeypatch.setattr(hr, "EXTERNAL_RECORD_PATH", tmp_path / "record.md")

    items = hr.collect_external()
    assert len(items) == 20 and all("text" not in r for r in items)
    md = hr.render_external_checklist(items, "a" * 64)
    assert all(r["id"] in md for r in items) and "|  |  |" in md
    excerpt = hr.render_external_excerpt(items)
    assert "测试标题boundary" in excerpt or "测试标题ood" in excerpt

    ok = {r["id"]: {"agree": True, "note": ""} for r in items}
    with pytest.raises(ValueError, match="不完整"):
        hr.build_external_record(items, dict(list(ok.items())[:-1]), "复核人A", "2026-12-26")
    assert hr.build_external_record(items, ok, "复核人A", "2026-12-26")["pass"] is True
    bad = dict(ok)
    bad[items[0]["id"]] = {"agree": False, "note": "分歧"}
    assert hr.build_external_record(items, bad, "复核人A", "2026-12-26")["rate"] == pytest.approx(0.95)
    bad[items[1]["id"]] = {"agree": False, "note": "分歧"}
    assert hr.build_external_record(items, bad, "复核人A", "2026-12-26")["pass"] is False


def test_wilson_lower_bound_honest_for_small_samples():
    from textbench.human_review import wilson_lower

    assert wilson_lower(80, 80) >= 0.95      # Q7 基准 80/80 在下界口径亦达标
    assert wilson_lower(20, 20) < 0.95       # 外部 20/20 下界不足 95%，须条件放行
    assert 0.83 < wilson_lower(20, 20) < 0.85
