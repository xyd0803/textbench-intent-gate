"""独立大模型辅助生成管线的治理门禁测试（ACL / 脱敏 / 校验）。"""

from __future__ import annotations

import hashlib
import os

import pytest

from textbench.llm_pipeline import (
    AccessPolicy,
    DistributionValidator,
    GovernanceError,
    desensitize,
    external_llm_generate,
    validate,
)


def test_desensitize_detects_and_replaces_pii():
    text = "联系13800138000或test@example.com了解详情"
    cleaned, hits = desensitize(text)
    assert "phone" in hits and "email" in hits
    assert "13800138000" not in cleaned and "test@example.com" not in cleaned
    assert "⟨PII:phone⟩" in cleaned and "⟨PII:email⟩" in cleaned
    clean, hits2 = desensitize("普通无敏感信息文本")
    assert hits2 == [] and clean == "普通无敏感信息文本"


def test_access_policy_denies_by_default_and_allows_with_explicit_grant(tmp_path, monkeypatch):
    pol = AccessPolicy(tmp_path)
    report_pass = {"status": "PASS", "artifact_fingerprint": "abc"}
    review_ok = {"consistency_rate": 0.97}
    monkeypatch.delenv("TEXTBENCH_LLM_ACCESS", raising=False)
    monkeypatch.delenv("TEXTBENCH_LLM_REVIEWER", raising=False)
    ok, reason = pol.check_promote(report_pass, review_ok)
    assert not ok and "授权" in reason
    monkeypatch.setenv("TEXTBENCH_LLM_ACCESS", "grant")
    monkeypatch.setenv("TEXTBENCH_LLM_REVIEWER", "reviewer_a")
    ok, _ = pol.check_promote({"status": "FAIL"}, review_ok)
    assert not ok
    ok, _ = pol.check_promote(report_pass, {"consistency_rate": 0.90})
    assert not ok
    ok, reason = pol.check_promote(report_pass, review_ok)
    assert ok and "授权通过" in reason
    assert pol.log_path.exists()
    lines = pol.log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4 and all('"contains_text": false' in l for l in lines)


def test_external_llm_requires_explicit_authorization(monkeypatch):
    monkeypatch.delenv("TEXTBENCH_LLM_ALLOW", raising=False)
    with pytest.raises(GovernanceError):
        external_llm_generate({"boundary_groups": []}, ["finance"])


def test_validator_quarantines_collision_and_ood_signal(monkeypatch):
    from textbench.rules import load_rules

    rules = load_rules()
    labels = rules["labels"]
    val = DistributionValidator(["央行公开市场操作调整利率水平"])
    good = {
        "id": "1", "dataset": "boundary", "text": "商业银行信贷投放公布了普惠支持细则",
        "label": labels.index("finance"), "label_name": "finance", "source": "llm_sandbox",
        "generator": "sandbox", "rule_id": "B1-R2", "parent_id": None, "rationale": "test",
        "seed": 1, "text_md5": hashlib.md5("商业银行信贷投放公布了普惠支持细则".encode()).hexdigest(),
        "norm_md5": hashlib.md5("商业银行信贷投放公布了普惠支持细则".encode()).hexdigest(),
        "pii_hits": [], "desensitized": True, "access_policy": "isolated_v1",
        "review_status": "pending_human_review",
    }
    def with_text(base: dict, text: str) -> dict:
        return {**base, "text": text,
                "text_md5": hashlib.md5(text.encode()).hexdigest(),
                "norm_md5": hashlib.md5(text.replace(" ", "").strip().encode()).hexdigest()}

    bad_collision = with_text({**good, "id": "2"}, "央行公开市场操作调整利率水平")
    bad_ood = with_text({**good, "id": "3", "dataset": "ood", "label": -1,
                         "label_name": "OOD", "rule_id": "OOD-EXT-1"}, "央行公开市场操作调整利率水平")
    accepted, quarantined, stats = validate([good, bad_collision, bad_ood], labels, rules, val)
    assert len(accepted) == 1 and accepted[0]["id"] == "1"
    assert len(quarantined) == 2
    assert stats["quarantine_reasons"].get("real_corpus_collision") == 1
    assert stats["quarantine_reasons"].get("ood_domain_signal_hit") == 1
