"""L2 扩数据前根因诊断与 v2 方案测试（只读，不触碰 test/stress）。"""

from __future__ import annotations

import json
from pathlib import Path

from textbench.cli import show_status
from textbench.data import PROJECT_ROOT
from textbench.workorder_diagnose import STRONG_OOD_EVIDENCE, OUT_JSON, run_diagnosis

PLAN = PROJECT_ROOT / "docs" / "14_L2_扩数据与S4-S6重跑方案.md"
REPORT = PROJECT_ROOT / "docs" / "reports" / "workorder_diagnosis.md"


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_diagnosis_ledger_present_and_scoped():
    assert OUT_JSON.is_file() and REPORT.is_file()
    d = json.loads(_read(OUT_JSON))
    assert d["scope"] == "train / dev_calib / dev_holdout only; test & stress untouched"
    assert "test" not in d["accuracy_by_split"] and "stress" not in d["accuracy_by_split"]
    assert d["accuracy_by_split"]["train"]["id_accuracy"] == 1.0
    assert d["accuracy_by_split"]["dev_holdout"]["id_accuracy"] == 0.864662
    assert d["accuracy_by_split"]["train"]["legacy_mislabeled_accuracy"] == 0.692308


def test_diagnosis_identifies_decide_short_circuit_and_capacity():
    d = json.loads(_read(OUT_JSON))
    sc = d["decide_short_circuit_by_tier"]
    assert sc["ood"] == 24 and sc["clarify"] == 24 and sc["adversarial"] == 12
    assert "domain_signal_zero_hit" in STRONG_OOD_EVIDENCE
    assert "insufficient_info" in STRONG_OOD_EVIDENCE
    assert "negation_trap" in STRONG_OOD_EVIDENCE
    assert "cross_class_rule_conflict" not in STRONG_OOD_EVIDENCE
    cap = d["capacity_2000"]
    assert cap["min_new_clusters_required"] == 62
    assert cap["proposed_min_class_calib"] >= cap["min_calib_per_class_required"]
    assert cap["proposed_id_quotas"]["SAFETY_HAZARD"] == 150


def test_diagnosis_is_deterministic_in_metrics():
    d1 = run_diagnosis()
    d2 = run_diagnosis()
    for key in ("accuracy_by_split", "confusion_dev_holdout", "learning_curve",
                "decide_short_circuit_by_tier", "capacity_2000"):
        assert d1[key] == d2[key]


def test_v2_plan_covers_governance_and_does_not_overclaim():
    t = _read(PLAN)
    for token in ["R1", "R2", "R3", "R4", "R5", "R6", "R7",
                  "强 OOD 证据硬闸", "关键词硬闸", "废止该信号",
                  "新增 ≥62 个模板簇", "≥80 条", "P10 纪律不变",
                  "本轮未扩量、未调用外部大模型", "不承诺具体准确率数字"]:
        assert token in t, token
    assert "data/workorder/v2/" in t
    assert "不覆盖 v1 任何文件" in t
    assert "IMDD-1M" in t and "未申请、未下载、不承诺可用" in t


def test_v2_plan_status_does_not_change_frozen_news_policy():
    st = show_status()
    assert st["v2_generation"] == "V1_P2_2000_generated_gates_PASS"
    assert st["workorder_calibration"]["ece_gate"] == "FAIL"
    assert st["workorder_calibration"]["policy_fingerprint"] == (
        "6c4af1beaa772366ba772d40dfceef74ecf0cf2af27a921f9152f5afbf93aacb"
    )
    assert st["calibration"]["policy_fingerprint"] == (
        "9c768d6f9d8d3ee94654b2650daf24ebad2ce945f28ccb015c07fb8b68d98335"
    )
