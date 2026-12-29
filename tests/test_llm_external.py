"""M2 外部 LLM 适配器契约测试（OpenAI 兼容 /v1、隔离、脱敏、fail-closed）。"""

from __future__ import annotations

import json

import pytest

from textbench.llm_pipeline import (
    DEFAULT_MODEL,
    GovernanceError,
    _endpoint_chat_url,
    build_external_payload,
    external_llm_generate,
    external_output_paths,
    render_report,
    VERSION,
)


def _mock_transport(records_by_batch: list[list[dict]], captured: list[dict]):
    def _send(req):
        captured.append({
            "url": req.full_url,
            "auth": req.get_header("Authorization"),
            "payload": json.loads(req.data.decode("utf-8")),
        })
        idx = len(captured) - 1
        content = json.dumps(records_by_batch[idx], ensure_ascii=False)
        return json.dumps({"choices": [{"message": {"content": content}}]}, ensure_ascii=False)
    return _send


def test_endpoint_url_normalization():
    assert _endpoint_chat_url("https://example.com/v1") == (
        "https://example.com/v1/chat/completions")
    assert _endpoint_chat_url("https://x/v1/chat/completions/") == "https://x/v1/chat/completions"


def test_external_payload_contains_only_schema_and_default_model():
    from textbench.rules import load_rules

    rules = load_rules()
    payload = build_external_payload(rules, rules["labels"])
    assert payload["model"] == DEFAULT_MODEL == "glm-5.3-flash"
    assert payload["stream"] is False
    assert payload["contains_corpus_text"] is False
    user = json.loads(payload["messages"][1]["content"])
    assert user["contains_corpus_text"] is False
    assert len(user["labels"]) == 10 and len(user["rules"]) == 31
    assert "真实" in payload["messages"][0]["content"] and "严禁" in payload["messages"][0]["content"]


def test_external_generate_batches_and_desensitizes(monkeypatch):
    from textbench.rules import load_rules

    monkeypatch.setenv("TEXTBENCH_LLM_ALLOW", "1")
    monkeypatch.setenv("TEXTBENCH_LLM_ENDPOINT", "https://example.com/v1")
    monkeypatch.setenv("TEXTBENCH_LLM_TOKEN", "test-token-not-real")
    monkeypatch.delenv("TEXTBENCH_LLM_MODEL", raising=False)
    rules = load_rules()
    captured: list[dict] = []
    batch1 = [
        {"dataset": "boundary", "text": "商业银行信贷投放公布了普惠支持细则", "label": 0,
         "label_name": "finance", "rule_id": "B1-R2", "rationale": "银行信贷"},
        {"dataset": "ood", "text": "木地板受潮起拱的修复步骤说明", "label": -1,
         "label_name": "OOD", "rule_id": "OOD-EXT-home", "rationale": "域外"},
    ]
    batch2 = [
        {"dataset": "adversarial", "text": "联系13800138000了解A股涨停资金净流入", "label": 8,
         "label_name": "game", "rule_id": "P2", "rationale": "主议题为游戏"},
    ]
    transport = _mock_transport([batch1, batch2], captured)
    rows = external_llm_generate(rules, rules["labels"], transport=transport,
                                 targets={"boundary": 1, "ood": 1, "adversarial": 1}, batch_size=2)
    assert len(rows) == 3
    assert len(captured) == 2
    assert captured[0]["url"] == "https://example.com/v1/chat/completions"
    assert captured[0]["auth"] == "Bearer test-token-not-real"
    assert captured[0]["payload"]["model"] == "glm-5.3-flash"
    assert all(r["source"] == "llm_external" and r["generator"] == "http_llm" for r in rows)
    assert rows[2]["pii_hits"] == ["phone"] and "13800138000" not in rows[2]["text"]
    assert rows[1]["label"] == -1


def test_external_generate_fails_closed_on_bad_json(monkeypatch):
    from textbench.rules import load_rules

    monkeypatch.setenv("TEXTBENCH_LLM_ALLOW", "1")
    monkeypatch.setenv("TEXTBENCH_LLM_ENDPOINT", "https://example.com/v1")
    monkeypatch.setenv("TEXTBENCH_LLM_TOKEN", "test-token")
    rules = load_rules()
    with pytest.raises(GovernanceError, match="非合法 JSON"):
        external_llm_generate(rules, rules["labels"],
                              transport=lambda req: json.dumps({"choices": [{"message": {"content": "not json"}}]}),
                              targets={"boundary": 1}, batch_size=1)


def test_external_and_sandbox_outputs_are_isolated(tmp_path):
    ext_root, ext_report = external_output_paths(True)
    sbx_root, sbx_report = external_output_paths(False)
    assert ext_root.parent.name == "llm_external" and sbx_root.parent.name == "llm_sandbox"
    assert ext_root.name == sbx_root.name == "v1"
    assert ext_report.name == "llm_external_validation.md"
    assert sbx_report.name == "llm_pipeline_validation.md"

    fake = {
        "run_id": "llm-pipeline-test", "code_version": "m2-r1", "generator": "http_llm",
        "external_llm_called": True, "model": "glm-5.3-flash", "generator_read_real_corpus": False,
        "dir_mode": "0o700", "rules_sha256": "a" * 64, "labels_sha256": "b" * 64,
        "artifact_fingerprint": "c" * 64, "real_texts_sampled_for_validation_only": 15722,
        "generated_rows": 3, "accepted_rows": 2, "quarantined_rows": 1, "promoted": False,
        "review_status": "pending_human_review",
        "stats": {"status": "PASS", "quarantine_reasons": {}, "class_share_pass": True,
                  "class_shares": {}, "ood_domains": 24, "ood_domains_pass": True,
                  "max_3gram_jaccard": 0.1, "jaccard_pass": True},
    }
    out = tmp_path / "external_validation.md"
    text = render_report(fake, out)
    assert out.is_file() and "glm-5.3-flash" in text and "data/llm_external/v1/" in text


def test_parse_external_content_tolerates_prose_and_writes_diagnostic(tmp_path):
    from textbench.llm_pipeline import _parse_external_content

    ok = _parse_external_content('好的，以下是样本：\n```json\n[{"dataset": "ood"}]\n```\n请查收')
    assert ok == [{"dataset": "ood"}]

    with pytest.raises(GovernanceError, match="为空"):
        _parse_external_content("", diagnostic_dir=tmp_path)
    assert (tmp_path / "diagnostic_last_response.txt").read_text(encoding="utf-8") == "<EMPTY>"

    with pytest.raises(GovernanceError, match="非合法 JSON"):
        _parse_external_content("联系13800138000获取纯文本回复", diagnostic_dir=tmp_path)
    diag = (tmp_path / "diagnostic_last_response.txt").read_text(encoding="utf-8")
    assert "13800138000" not in diag and "⟨PII:phone⟩" in diag


def test_external_targets_env_override_and_fail_closed(monkeypatch):
    from textbench.rules import load_rules

    monkeypatch.setenv("TEXTBENCH_LLM_ALLOW", "1")
    monkeypatch.setenv("TEXTBENCH_LLM_ENDPOINT", "https://example.com/v1")
    monkeypatch.setenv("TEXTBENCH_LLM_TOKEN", "test-token")
    rules = load_rules()
    captured: list[dict] = []
    smoke = [{"dataset": "ood", "text": "木地板受潮起拱的修复步骤说明", "label": -1,
              "label_name": "OOD", "rule_id": "OOD-EXT-home", "rationale": "域外"}]
    monkeypatch.setenv("TEXTBENCH_LLM_EXTERNAL_TARGETS", '{"ood": 1}')
    rows = external_llm_generate(rules, rules["labels"], transport=_mock_transport([smoke], captured))
    assert len(rows) == 1 and len(captured) == 1
    assert captured[0]["payload"]["messages"][1]["content"].count('"ood"') >= 1

    monkeypatch.setenv("TEXTBENCH_LLM_EXTERNAL_TARGETS", '{"illegal": 1}')
    with pytest.raises(GovernanceError, match="目标键非法"):
        external_llm_generate(rules, rules["labels"], transport=_mock_transport([smoke], captured))


def test_non_ascii_token_fails_closed_before_http(monkeypatch):
    from textbench.rules import load_rules

    monkeypatch.setenv("TEXTBENCH_LLM_ALLOW", "1")
    monkeypatch.setenv("TEXTBENCH_LLM_ENDPOINT", "https://example.com/v1")
    monkeypatch.setenv("TEXTBENCH_LLM_TOKEN", "含中文")
    rules = load_rules()
    with pytest.raises(GovernanceError, match="非 ASCII"):
        external_llm_generate(rules, rules["labels"], transport=lambda req: "{}")


def test_extra_body_and_compact_prompt(monkeypatch):
    from textbench.rules import load_rules

    monkeypatch.setenv("TEXTBENCH_LLM_EXTRA_BODY", '{"enable_thinking": false}')
    payload = build_external_payload(load_rules(), load_rules()["labels"])
    assert payload["enable_thinking"] is False
    assert "严格 JSONL" in payload["messages"][0]["content"]
    assert "rationale 不超过 20 字" in payload["messages"][0]["content"]
    monkeypatch.setenv("TEXTBENCH_LLM_EXTRA_BODY", "bad json")
    with pytest.raises(GovernanceError, match="EXTRA_BODY"):
        build_external_payload(load_rules(), load_rules()["labels"])


def test_jsonl_tail_truncation_recovery(tmp_path):
    from textbench.llm_pipeline import _parse_external_records

    good = '{"dataset":"ood","text":"木地板受潮起拱的修复步骤说明","label":-1,"label_name":"OOD","rule_id":"OOD-EXT-home"}'
    truncated = '{"dataset":"ood","text":"未写完的标题'
    content = good + "\n" + good + "\n" + truncated
    rows, dropped = _parse_external_records(content, tmp_path, allow_tail_truncation=True)
    assert len(rows) == 2 and dropped is True
    with pytest.raises(GovernanceError, match="非合法 JSON"):
        _parse_external_records(content, tmp_path, allow_tail_truncation=False)


def test_resume_batches_and_shortfall_retry(tmp_path, monkeypatch):
    import textbench.llm_pipeline as lp

    monkeypatch.setattr(lp, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("TEXTBENCH_LLM_ALLOW", "1")
    monkeypatch.setenv("TEXTBENCH_LLM_ENDPOINT", "https://x/v1")
    monkeypatch.setenv("TEXTBENCH_LLM_TOKEN", "ascii-token")
    monkeypatch.delenv("TEXTBENCH_LLM_EXTRA_BODY", raising=False)
    monkeypatch.delenv("TEXTBENCH_LLM_EXTERNAL_TARGETS", raising=False)
    monkeypatch.delenv("TEXTBENCH_LLM_RESET_BATCHES", raising=False)
    from textbench.rules import load_rules

    rules = load_rules()
    good = '{"dataset":"ood","text":"木地板受潮起拱的修复步骤说明","label":-1,"label_name":"OOD","rule_id":"OOD-EXT-home"}'
    calls = {"n": 0}

    def fake_batch(url, token, payload, transport=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return good + "\n" + '{"dataset":"ood","text":"截断'  # 1 完整 + 1 截断尾行
        return good + "\n" + good

    monkeypatch.setattr(lp, "_call_external_batch", fake_batch)
    rows = lp.external_llm_generate(rules, rules["labels"], targets={"ood": 3}, batch_size=2)
    assert len(rows) == 3 and calls["n"] == 2
    batch_dir = tmp_path / "data" / "llm_external" / VERSION / "batches"
    assert (batch_dir / "batch_001.jsonl").is_file() and (batch_dir / "batch_002.jsonl").is_file()

    # 断点续跑：不改配置重跑，应 0 次新请求、全部从磁盘恢复
    rows2 = lp.external_llm_generate(rules, rules["labels"], targets={"ood": 3}, batch_size=2)
    assert len(rows2) == 3 and calls["n"] == 2


def test_transient_disconnect_retries_then_succeeds(monkeypatch):
    import textbench.llm_pipeline as lp

    monkeypatch.setattr(lp.time, "sleep", lambda _: None)
    monkeypatch.setenv("TEXTBENCH_LLM_ALLOW", "1")
    monkeypatch.setenv("TEXTBENCH_LLM_ENDPOINT", "https://x/v1")
    monkeypatch.setenv("TEXTBENCH_LLM_TOKEN", "ascii-token")
    monkeypatch.delenv("TEXTBENCH_LLM_EXTRA_BODY", raising=False)
    from textbench.rules import load_rules

    rules = load_rules()
    good = '{"dataset":"ood","text":"木地板受潮起拱的修复步骤说明","label":-1,"label_name":"OOD","rule_id":"OOD-EXT-home"}'
    calls = {"n": 0}

    def flaky(req):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionResetError("RemoteDisconnected")
        return json.dumps({"choices": [{"message": {"content": good}}]})

    rows = lp.external_llm_generate(rules, rules["labels"], transport=flaky,
                                    targets={"ood": 1}, batch_size=1)
    assert len(rows) == 1 and calls["n"] == 2
