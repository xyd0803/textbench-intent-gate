"""场景定位与对外口径一致性测试。"""

from __future__ import annotations

import yaml

from textbench.cli import show_status
from textbench.data import PROJECT_ROOT


def _read(rel: str) -> str:
    return (PROJECT_ROOT / rel).read_text(encoding="utf-8")


def test_positioning_consistent_across_deliverables():
    targets = ["README.md", "showcase.html"]
    for rel in targets:
        text = _read(rel)
        assert "新闻标题" in text, f"{rel} 缺少新闻标题场景"
        assert "制造业" in text and "工单分派" in text, f"{rel} 缺少工单分派场景"
        assert "不涉及舆情监控" in text, f"{rel} 缺少范围说明"


def test_never_claims_workorder_experiment():
    showcase = _read("showcase.html")
    assert "真实生产工单未授权自动派单" in showcase
    assert "不涉及舆情监控" in showcase
    assert "主动 fail-closed" in showcase
    assert "KEEP_A_NO_ADOPTION" in showcase
    assert "保留 A 主档" in showcase
    assert "B_RECOMMENDED" in showcase
    contributing = _read("CONTRIBUTING.md")
    assert "不要把合成域数字外推成真实生产效果" in contributing
    ab = _read("docs/reports/workorder_p4_ab_comparison.md")
    assert "KEEP_A_NO_ADOPTION" in ab
    readme = _read("README.md")
    assert "KEEP_A_NO_ADOPTION" in readme
    for forbidden in ["已完成工单分类实验", "工单自动派单上线", "搭建舆情监控系统"]:
        assert forbidden not in showcase, f"展示页出现越界表述: {forbidden}"
        assert forbidden not in readme, f"README 出现越界表述: {forbidden}"


def test_cli_status_exposes_scenario_positioning():
    st = show_status()
    pos = st["positioning"]
    assert "新闻标题" in pos["news"]
    assert "工单分派" in pos["workorder"]
    assert "不涉及舆情监控" in pos["scope"]
    assert "v2_stage" not in st


def test_showcase_scenario_section_and_evidence_links():
    s = _read("showcase.html")
    assert 'id="scenario"' in s and 'href="#scenario"' in s
    assert 'href="docs/reports/calibration_report.md"' in s
    assert 'href="docs/reports/workorder_v2_backtest_comparison.md"' in s
    for token in ["Accept-ID", "Clarify", "Reject-OOD", "高置信自动派单", "未知故障兜底转人工"]:
        assert token in s, f"场景映射表缺少: {token}"


def test_reports_cover_governance_gates():
    report_dir = PROJECT_ROOT / "docs" / "reports"
    corpus = "\n".join(p.read_text(encoding="utf-8") for p in report_dir.glob("*.md"))
    required = [
        "合规合成", "独立重标定", "错误代价", "防泄漏", "不混训", "不混算",
        "S0/S1/S2", "Wilson", "策略指纹", "PII", "三道门禁", "跨场景对照", "高风险",
    ]
    for token in required:
        assert token in corpus, f"公开报告缺少必需治理项: {token}"


def test_does_not_mutate_frozen_policy():
    cfg = yaml.safe_load(_read("configs/routing_policy.yaml"))
    assert cfg["policy_id"] == "m3-routing-v1"
    assert cfg["thresholds"]["tau_accept"] == 0.639
    assert cfg["thresholds"]["tau_uncertain"] == 0.5065
    assert cfg["calibration_contract"]["test_touched"] is False
