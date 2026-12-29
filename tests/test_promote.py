"""M2 外部草稿 promote 门禁测试。"""

from __future__ import annotations

import json

import pytest

from textbench.llm_pipeline import GovernanceError
from textbench.promote import promote_external


def _setup(tmp_path, monkeypatch, *, status="PASS", rate="100.00", acl=True):
    import textbench.promote as pm

    src = tmp_path / "external" / "v1"
    src.mkdir(parents=True, exist_ok=True)
    (src / "accepted_draft.jsonl").write_text(
        json.dumps({"id": "ext-1", "text": "测试标题", "dataset": "ood", "label": -1}, ensure_ascii=False) + "\n",
        encoding="utf-8")
    (src / "validation_report.json").write_text(json.dumps(
        {"run_id": "test-run", "status": status, "model": "deepseek-v4.1-flash-1017",
         "stats": {"status": status, "quarantine_reasons": {}, "class_share_pass": True,
                   "class_shares": {}, "ood_domains": 121, "max_3gram_jaccard": 0.21}},
        ensure_ascii=False), encoding="utf-8")
    record = tmp_path / "review.md"
    record.write_text(f"- 复核人：`复核人A` ｜ 一致率 **{rate}%** ｜ 门禁 ≥95%：**PASS**\n", encoding="utf-8")
    monkeypatch.setattr(pm, "external_output_paths", lambda external=False: (src, tmp_path / "report.md"))
    if acl:
        monkeypatch.setenv("TEXTBENCH_LLM_ACCESS", "grant")
        monkeypatch.setenv("TEXTBENCH_LLM_REVIEWER", "复核人A")
    else:
        monkeypatch.delenv("TEXTBENCH_LLM_ACCESS", raising=False)
        monkeypatch.delenv("TEXTBENCH_LLM_REVIEWER", raising=False)
    return accepted_root(tmp_path), record


def accepted_root(tmp_path):
    return tmp_path / "accepted" / "v1"


def test_promote_fails_closed_on_missing_record(tmp_path, monkeypatch):
    root, _ = _setup(tmp_path, monkeypatch)
    with pytest.raises(GovernanceError, match="抽检记录缺失"):
        promote_external(accepted_root=root, data_card_path=tmp_path / "card.md",
                         record_path=tmp_path / "missing.md")
    assert not (root / "accepted.jsonl").exists()


def test_promote_fails_closed_on_gate_or_acl(tmp_path, monkeypatch):
    root, record = _setup(tmp_path, monkeypatch, status="FAIL")
    with pytest.raises(GovernanceError, match="被拒"):
        promote_external(accepted_root=root, data_card_path=tmp_path / "card.md", record_path=record)
    root2, record2 = _setup(tmp_path, monkeypatch, acl=False)
    with pytest.raises(GovernanceError, match="被拒"):
        promote_external(accepted_root=root2, data_card_path=tmp_path / "card.md", record_path=record2)
    root3, record3 = _setup(tmp_path, monkeypatch, rate="90.00")
    with pytest.raises(GovernanceError, match="被拒"):
        promote_external(accepted_root=root3, data_card_path=tmp_path / "card.md", record_path=record3)


def test_promote_succeeds_with_full_gate(tmp_path, monkeypatch):
    root, record = _setup(tmp_path, monkeypatch)
    card = tmp_path / "card.md"
    manifest = promote_external(accepted_root=root, data_card_path=card, record_path=record)
    assert manifest["rows"] == 1 and manifest["consistency_rate"] == 1.0
    assert manifest["validation_status"] == "PASS" and manifest["reviewer"] == "复核人A"
    assert (root / "accepted.jsonl").is_file() and (root / "manifest.json").is_file()
    assert card.is_file() and "deepseek-v4.1-flash-1017" in card.read_text(encoding="utf-8")


def test_check_promote_accepts_nested_stats_status(tmp_path, monkeypatch):
    from textbench.llm_pipeline import AccessPolicy

    monkeypatch.setenv("TEXTBENCH_LLM_ACCESS", "grant")
    monkeypatch.setenv("TEXTBENCH_LLM_REVIEWER", "复核人A")
    pol = AccessPolicy(tmp_path)
    ok, _ = pol.check_promote({"stats": {"status": "PASS"}, "artifact_fingerprint": "abc"},
                              {"consistency_rate": 1.0})
    assert ok is True
