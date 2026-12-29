"""M2 定向补类别与全量重验测试。"""

from __future__ import annotations

import json
import os

import pytest

from textbench.external_fill import build_fill_payload, fill_classes
from textbench.rules import load_rules


def test_build_fill_payload_restricts_classes_and_signals(monkeypatch):
    monkeypatch.delenv("TEXTBENCH_LLM_EXTRA_BODY", raising=False)
    rules = load_rules()
    payload = build_fill_payload(rules, rules["labels"], {"sports": 2, "education": 1})
    schema = json.loads(payload["messages"][1]["content"])
    assert schema["only_dataset"] == "boundary"
    assert set(schema["boundary_class_targets"]) == {"sports", "education"}
    assert "体育比赛" in schema["boundary_class_targets"]["sports"]["required_signals"]
    system = payload["messages"][0]["content"]
    assert "定向补类" in system and "不得输出其它类别" in system


def test_fill_classes_enforces_class_quota(monkeypatch):
    import textbench.external_fill as ef

    monkeypatch.setenv("TEXTBENCH_LLM_ALLOW", "1")
    monkeypatch.setenv("TEXTBENCH_LLM_ENDPOINT", "https://x/v1")
    monkeypatch.setenv("TEXTBENCH_LLM_TOKEN", "ascii-token")
    monkeypatch.delenv("TEXTBENCH_LLM_EXTRA_BODY", raising=False)
    rules = load_rules()
    sports = '{"dataset":"boundary","text":"体育比赛冠军争夺战今日打响","label":7,"label_name":"sports","rule_id":"B6-R2","rationale":"竞技表现"}'
    edu = '{"dataset":"boundary","text":"高校招生考试政策发布","label":3,"label_name":"education","rule_id":"B6-R1","rationale":"招生政策"}'

    def transport(req):
        # 每批超额输出同类样本，验证按配额截断
        return json.dumps({"choices": [{"message": {"content": "\n".join([sports, sports, sports, edu])}}]})

    rows = fill_classes({"sports": 2, "education": 1}, batch_size=2, transport=transport)
    assert len(rows) == 3
    assert sum(1 for r in rows if r["label_name"] == "sports") == 2
    assert sum(1 for r in rows if r["label_name"] == "education") == 1
    assert len({r["id"] for r in rows}) == 3
    assert all(r["source"] == "llm_external" for r in rows)
