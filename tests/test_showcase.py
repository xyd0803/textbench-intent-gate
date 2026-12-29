"""单文件展示页离线自包含、演示数据与证据一致性测试。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from textbench.data import PROJECT_ROOT
from textbench.llm_pipeline import desensitize
from textbench.showcase_demo import DEMO_INPUTS, START_MARK, END_MARK

HTML = PROJECT_ROOT / "showcase.html"


def _html() -> str:
    return HTML.read_text(encoding="utf-8")


def _demo_payload(text: str) -> dict:
    m = re.search(r'<script id="demo-data" type="application/json">(.*?)</script>', text, re.S)
    assert m, "缺少内嵌 demo-data JSON"
    return json.loads(m.group(1))


def test_showcase_offline_self_contained():
    s = _html()
    assert not re.search(r"https?://", s), "展示页不得含任何外部 URL"
    assert "<script src=" not in s and "<link rel=\"stylesheet\"" not in s
    assert START_MARK in s and END_MARK in s
    assert s.count("<script") == s.count("</script>")
    assert s.count("<style") == s.count("</style>")
    assert s.count("<section") == s.count("</section>")


def test_showcase_demo_matches_frozen_policy():
    s = _html()
    data = _demo_payload(s)
    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "routing_policy.yaml").read_text(encoding="utf-8"))
    assert data["policy_id"] == cfg["policy_id"]
    assert data["policy_fingerprint"] == cfg["calibration_policy_fingerprint"]
    assert data["tau_accept"] == cfg["thresholds"]["tau_accept"]
    assert data["tau_uncertain"] == cfg["thresholds"]["tau_uncertain"]
    assert "离线预计算" in data["disclaimer"] and "非实时在线推理" in data["disclaimer"]
    assert len(data["rows"]) == len(DEMO_INPUTS) == 8
    assert {r["outcome"] for r in data["rows"]} == {"Accept-ID", "Clarify", "Reject-OOD"}
    assert [r["text"] for r in data["rows"]] == [x["text"] for x in DEMO_INPUTS]
    artifact = json.loads((PROJECT_ROOT / "data" / "m4" / "v1" / "showcase_demo.json").read_text(encoding="utf-8"))
    assert data["rows"] == artifact["rows"]
    ta, tu = data["tau_accept"], data["tau_uncertain"]
    for r in data["rows"]:
        conf, sigs = r["calibrated_conf"], r["ood_signals"]
        if conf >= ta:
            assert r["outcome"] == "Accept-ID"
        elif conf < tu and sigs:
            assert r["outcome"] == "Reject-OOD"
        else:
            assert r["outcome"] == "Clarify"
        assert 0.0 <= r["probs_max"] <= 1.0
        assert 0.0 <= r["margin"] <= 1.0


def test_showcase_demo_texts_are_synthetic_and_clean():
    data = _demo_payload(_html())
    corpus = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in (PROJECT_ROOT / "data" / "clean" / "v1").glob("*.txt")
    )
    bench = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in (PROJECT_ROOT / "data" / "benchmark" / "v5").glob("*.jsonl")
    )
    for r in data["rows"]:
        clean, _ = desensitize(r["text"])
        assert clean == r["text"], "演示文本不得含 PII"
        assert r["text"] not in corpus and r["text"] not in bench, "演示文本不得取自真实语料"


def test_showcase_interactions_and_evidence_links():
    s = _html()
    for token in ['id="demo-grid"', 'id="demo-disclaimer"', 'id="copy-cmd"',
                  'id="checklist"', 'id="quickstart-cmd"', 'data-outcome="Reject-OOD"']:
        assert token in s, f"缺少交互/结构元素: {token}"
    assert s.count('class="fbtn"') == 4
    assert s.count("<tr>") >= 22, "评测清单与数据表行数不足"
    links = re.findall(r'href="([^"#][^"]*)"', s)
    assert links
    for rel in set(links):
        assert (PROJECT_ROOT / rel).is_file(), f"证据链接失效: {rel}"


def test_showcase_numbers_consistent():
    s = _html()
    for token in ["198,578", "27,731", "1,701", "141 passed", "30 个模块",
                  "入库候选 0 违规", "95.42%", "83.89%", "9c768d6f"]:
        assert token in s, f"缺少实测口径: {token}"
    for stale in ["57 passed", "95.51%", "全部 15 个"]:
        assert stale not in s, f"存在过期数字: {stale}"


@pytest.mark.parametrize("role", ["Accept-ID", "Clarify", "Reject-OOD"])
def test_showcase_outcome_style_exists(role):
    assert f".out-{role}" in _html()
