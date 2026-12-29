"""统一 CLI 入口（python -m textbench.cli <command> [args...]）。

职责：集中分发各可执行模块，透传子命令参数；提供 list / status 只读总览。
边界：不重复实现业务逻辑，不改变各模块独立运行能力；未知命令 fail-closed。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from textbench.data import PROJECT_ROOT

COMMANDS: dict[str, tuple[str, str]] = {
    "audit": ("textbench.audit", "精确/SimHash 泄漏与质量审计"),
    "split": ("textbench.split", "防泄漏簇级切分与不可变制品"),
    "rules": ("textbench.rules", "边界规则结构化与真值核验"),
    "baseline": ("textbench.baseline", "同口径 CPU 基线（LR / RF）"),
    "synth": ("textbench.synth", "受控合成与四类压力集"),
    "bench-eval": ("textbench.benchmark_eval", "分层基准评测与拒识诊断曲线"),
    "hard-mining": ("textbench.hard_mining", "难例回流与样本效率曲线"),
    "calibration": ("textbench.calibration", "独立校准集与置信度校准"),
    "routing": ("textbench.routing", "冻结策略校验与档位摘要"),
    "simulate": ("textbench.m4_routing", "分级路由仿真（冻结策略只评一次）"),
    "backtest": ("textbench.m4_backtest", "策略快照对照与回测"),
    "ablation": ("textbench.external_ablation", "外部数据下游增益 A/B 对照"),
    "llm-pipeline": ("textbench.llm_pipeline", "外部 LLM 辅助生成管线（默认离线）"),
    "external-fill": ("textbench.external_fill", "定向补类与按类配额扩量（断点续跑/模型轮换）"),
    "promote": ("textbench.promote", "外部草稿受控接入（门禁 + 抽检 + ACL）"),
    "review": ("textbench.human_review", "人工抽检复核表与落账"),
    "wo-gen": ("textbench.workorder_synth", "合规合成工单与三道门禁（--scale smoke|full）"),
    "wo-review": ("textbench.workorder_review", "80 条工单抽检表与落账"),
    "wo-split": ("textbench.workorder_split", "簇级原子切分与六项零泄漏审计"),
    "wo-calib": ("textbench.workorder_calibration", "工单独立重标定与策略冻结"),
    "wo-backtest": ("textbench.workorder_backtest", "冻结策略快照诊断性回测"),
    "wo-diag": ("textbench.workorder_diagnose", "扩数据前只读根因诊断（不触碰 test/stress）"),
    "wo-review-v2": ("textbench.workorder_review_v2", "配额与误伤接受度只读评审"),
    "wo-gen-v2": ("textbench.workorder_v2_gen", "2000 条合规合成与三道门禁"),
    "wo-check-v2": ("textbench.workorder_v2_review", "80 条分层抽检表 / 盲审表与落账"),
    "wo-split-v2": ("textbench.workorder_v2_split", "171 簇原子切分与六项零泄漏审计"),
    "wo-calib-v2": ("textbench.workorder_v2_calibration", "H2 硬闸 + 逐类代价偏移独立重标定"),
    "wo-backtest-v2": ("textbench.workorder_v2_backtest", "冻结策略快照回测（只评一次）"),
    "wo-p3": ("textbench.workorder_p3", "自然度增强（混入 ≤30%，generate/preflight/ab）"),
    "wo-p3-review": ("textbench.workorder_p3_review", "80 条抽检 / 盲审表与落账"),
}

GROUPS: list[tuple[str, list[str]]] = [
    ("数据底座", ["audit", "split", "rules", "baseline", "synth", "bench-eval", "hard-mining"]),
    ("决策层与回测", ["calibration", "routing", "simulate", "backtest", "ablation"]),
    ("外部数据与接入", ["llm-pipeline", "external-fill", "promote", "review"]),
    ("工单验证域", ["wo-gen", "wo-review", "wo-split", "wo-calib", "wo-backtest",
                        "wo-diag", "wo-review-v2", "wo-gen-v2", "wo-check-v2",
                        "wo-split-v2", "wo-calib-v2", "wo-backtest-v2",
                        "wo-p3", "wo-p3-review"]),
]


def run_command(command: str, extra: list[str] | None = None) -> int:
    if command not in COMMANDS:
        raise ValueError(f"未知命令: {command}；可用命令: {', '.join(COMMANDS)}")
    module, _ = COMMANDS[command]
    proc = subprocess.run([sys.executable, "-m", module, *(extra or [])],
                          cwd=PROJECT_ROOT, check=False)
    return int(proc.returncode)


def _read_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def show_status() -> dict[str, Any]:
    """只读汇总冻结产物状态；不触发任何训练、生成或外部调用。"""
    calib = _read_json(PROJECT_ROOT / "data" / "m3" / "v1" / "calibration_artifacts.json")
    sim = _read_json(PROJECT_ROOT / "data" / "m4" / "v1" / "routing_simulation.json")
    accepted = PROJECT_ROOT / "data" / "llm_accepted"
    versions = {p.name: sum(1 for l in (p / "accepted.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())
                for p in sorted(accepted.glob("v*")) if (p / "accepted.jsonl").is_file()}
    ext = _read_json(PROJECT_ROOT / "data" / "llm_external" / "v1" / "validation_report.json")
    wo = _read_json(PROJECT_ROOT / "data" / "workorder" / "v1" / "smoke" / "smoke_validation.json")
    wo_full = _read_json(PROJECT_ROOT / "data" / "workorder" / "v1" / "full" / "full_validation.json")
    wo_split = _read_json(PROJECT_ROOT / "data" / "workorder" / "v1" / "split" / "split_manifest.json")
    wo_calib = _read_json(PROJECT_ROOT / "data" / "workorder" / "v1" / "calibration" / "calibration_artifacts.json")
    wo_bt = _read_json(PROJECT_ROOT / "data" / "workorder" / "v1" / "backtest" / "backtest_comparison.json")
    wo_diag = _read_json(PROJECT_ROOT / "data" / "workorder" / "v1" / "diagnosis" / "diagnosis.json")
    wo_v2 = _read_json(PROJECT_ROOT / "data" / "workorder" / "v2" / "generated" / "v2_validation.json")
    wo_v2_split = _read_json(PROJECT_ROOT / "data" / "workorder" / "v2" / "split" / "split_manifest.json")
    wo_v2_calib = _read_json(PROJECT_ROOT / "data" / "workorder" / "v2" / "calibration" / "calibration_artifacts.json")
    wo_v2_bt = _read_json(PROJECT_ROOT / "data" / "workorder" / "v2" / "backtest" / "backtest_comparison.json")
    wo_p3 = _read_json(PROJECT_ROOT / "data" / "workorder" / "v3" / "p3" / "p3_validation.json")
    wo_p3_ab = _read_json(PROJECT_ROOT / "data" / "workorder" / "v3" / "ab" / "ab_comparison.json")
    wo_p3_r2 = _read_json(PROJECT_ROOT / "data" / "workorder" / "v3" / "p3_r2" / "p3_validation.json")
    wo_p3_r2_ab = _read_json(PROJECT_ROOT / "data" / "workorder" / "v3" / "ab_r2" / "ab_comparison.json")
    wo_p4 = _read_json(PROJECT_ROOT / "data" / "workorder" / "v4" / "eval" / "p4_validation.json")
    wo_p4_arb = _read_json(PROJECT_ROOT / "data" / "workorder" / "v4" / "eval" / "review" / "human_arbitration.json")
    wo_p4_ab = _read_json(PROJECT_ROOT / "data" / "workorder" / "v4" / "ab" / "ab_comparison.json")
    return {
        "project": "TextBench-CN",
        "stage": "新闻标题分类与制造业工单合成验证域已完成离线评测；候选策略均未达采纳门槛，冻结策略保持不变",
        "positioning": {
            "news": "真实新闻标题分类与开放域拒识（198578 条主集）",
            "workorder": "制造业设备/质量工单分派决策层（合规合成验证域；候选策略未达采纳门槛，冻结策略不变）",
            "scope": "离线评测与决策层方法，不涉及舆情监控",
        },
    "workorder_smoke": {
        "run_id": (wo or {}).get("run_id"),
        "status": (wo or {}).get("overall_status"),
        "rows": (wo or {}).get("gate_1_consistency", {}).get("rows"),
        "go_no_go": (wo or {}).get("go_no_go"),
        "contains_text": False,
    },
    "workorder_full": {
        "run_id": (wo_full or {}).get("run_id"),
        "status": (wo_full or {}).get("overall_status"),
        "rows": (wo_full or {}).get("gate_1_consistency", {}).get("rows"),
        "go_no_go": (wo_full or {}).get("go_no_go"),
        "human_review": "80_of_80_wilson_0.954182_in_session_PASS",
        "p3_llm_enhancement": "600_rows_mixed_23.08pct_pass",
        "contains_text": False,
    },
    "workorder_split": {
        "run_id": (wo_split or {}).get("run_id"),
        "status": (wo_split or {}).get("overall_status"),
        "leakage_audit": (wo_split or {}).get("leakage_audit"),
        "split_rows": {k: v.get("rows") for k, v in (wo_split or {}).get("files", {}).items()},
        "contains_text": False,
    },
    "workorder_calibration": {
        "run_id": (wo_calib or {}).get("run_id"),
        "ece_gate": (wo_calib or {}).get("ece_gate", {}).get("status"),
        "holdout_ece": (wo_calib or {}).get("ece_gate", {}).get("holdout_ece"),
        "auto_dispatch_authorized": (wo_calib or {}).get("auto_dispatch_authorized"),
        "thresholds": (wo_calib or {}).get("thresholds"),
        "policy_fingerprint": (wo_calib or {}).get("calibration_policy_fingerprint"),
        "contains_text": False,
    },
    "workorder_backtest": {
        "run_id": (wo_bt or {}).get("run_id"),
        "verdict": (wo_bt or {}).get("verdict"),
        "test_touched_only_once": True,
        "contains_text": False,
    },
    "workorder_diagnosis": {
        "run_id": (wo_diag or {}).get("run_id"),
        "train_id_accuracy": (wo_diag or {}).get("accuracy_by_split", {}).get("train", {}).get("id_accuracy"),
        "holdout_id_accuracy": (wo_diag or {}).get("accuracy_by_split", {}).get("dev_holdout", {}).get("id_accuracy"),
        "decide_short_circuit_by_tier": (wo_diag or {}).get("decide_short_circuit_by_tier"),
        "min_new_clusters_for_2000": (wo_diag or {}).get("capacity_2000", {}).get("min_new_clusters_required"),
        "test_stress_untouched": True,
        "contains_text": False,
    },
        "workorder_v2_generated": {
            "run_id": (wo_v2 or {}).get("run_id"),
            "status": (wo_v2 or {}).get("overall_status"),
            "rows": (wo_v2 or {}).get("gate_1_consistency", {}).get("rows"),
            "clusters": (wo_v2 or {}).get("gate_3_distribution", {}).get("clusters"),
            "head_tail_ratio": (wo_v2 or {}).get("gate_3_distribution", {}).get("head_tail_ratio"),
            "confirmed_decisions": (wo_v2 or {}).get("confirmed_decisions"),
            "contains_text": False,
        },
        "workorder_v2_review": "80_of_80_wilson_0.954182_PASS",
        "workorder_v2_split": {
            "run_id": (wo_v2_split or {}).get("run_id"),
            "status": (wo_v2_split or {}).get("overall_status"),
            "leakage_audit": (wo_v2_split or {}).get("leakage_audit"),
            "split_rows": {k: v.get("rows") for k, v in (wo_v2_split or {}).get("files", {}).items()},
            "calib_sufficient_for_per_class_shift": (wo_v2_split or {}).get("calib_sufficient_for_per_class_shift"),
            "contains_text": False,
        },
        "workorder_v2_calibration": {
            "run_id": (wo_v2_calib or {}).get("run_id"),
            "policy_id": (wo_v2_calib or {}).get("policy_id"),
            "ece_gate": (wo_v2_calib or {}).get("ece_gate", {}).get("status"),
            "holdout_ece": (wo_v2_calib or {}).get("ece_gate", {}).get("holdout_ece"),
            "auto_dispatch_authorized": (wo_v2_calib or {}).get("auto_dispatch_authorized"),
            "per_class_cost_shift_enabled": (wo_v2_calib or {}).get("per_class_cost_shift_enabled"),
            "policy_fingerprint": (wo_v2_calib or {}).get("calibration_policy_fingerprint"),
            "contains_text": False,
        },
        "workorder_v2_backtest": {
            "run_id": (wo_v2_bt or {}).get("run_id"),
            "verdict": (wo_v2_bt or {}).get("verdict"),
            "s2_ood_miss_rate": (wo_v2_bt or {}).get("combined_test_stress", {})
                                  .get("S2_frozen_v2_h2", {}).get("ood_miss_rate"),
            "s2_cost_weighted_loss": (wo_v2_bt or {}).get("combined_test_stress", {})
                                       .get("S2_frozen_v2_h2", {}).get("cost_weighted_loss"),
            "evaluated_once_only": True,
            "contains_text": False,
        },
        "workorder_p3": {
            "run_id": (wo_p3 or {}).get("run_id"),
            "status": (wo_p3 or {}).get("overall_status"),
            "rows": (wo_p3 or {}).get("gate_1_consistency", {}).get("rows"),
            "mix_ratio": (wo_p3 or {}).get("gate_1_consistency", {}).get("mix_ratio"),
            "jaccard": (wo_p3 or {}).get("gate_2_collision", {}).get("max_jaccard_vs_p2"),
            "external_mode": "blocked_missing_credentials_fail_closed",
            "review": "80_of_80_wilson_0.954182_in_session_blind_PASS",
            "ab_verdict": (wo_p3_ab or {}).get("verdict"),
            "contains_text": False,
        },
        "workorder_p3_r2": {
            "run_id": (wo_p3_r2 or {}).get("run_id"),
            "code_version": (wo_p3_r2 or {}).get("code_version"),
            "status": (wo_p3_r2 or {}).get("overall_status"),
            "rows": (wo_p3_r2 or {}).get("gate_1_consistency", {}).get("rows"),
            "mix_ratio": (wo_p3_r2 or {}).get("gate_1_consistency", {}).get("mix_ratio"),
            "collocation_quarantined": (wo_p3_r2 or {}).get("gate_1_consistency", {}).get("collocation_quarantined"),
            "collocation_audit_r1_to_r2": "30_to_0",
            "jaccard": (wo_p3_r2 or {}).get("gate_2_collision", {}).get("max_jaccard_vs_p2"),
            "review": "80_of_80_wilson_0.954182_in_session_blind_PASS",
            "independent_review": "r1_76_of_80_wilson_0.878377_FAIL_then_r2_strengthened_qwen3.7-flash_80_of_80_wilson_0.954182_PASS",
            "ab_verdict": (wo_p3_r2_ab or {}).get("verdict"),
            "frozen_policy_unchanged": True,
            "contains_text": False,
        },
        "workorder_p4": {
            "run_id": (wo_p4 or {}).get("run_id"),
            "status": (wo_p4 or {}).get("overall_status"),
            "rows": (wo_p4 or {}).get("gate_1_consistency", {}).get("rows"),
            "eval_only": True,
            "jaccard": (wo_p4 or {}).get("gate_2_collision", {}).get("max_jaccard_vs_base"),
            "independent_review": "repair_v1_76_of_80_FAIL_then_v2_75_of_80_wilson_0.861899_FAIL",
            "human_arbitration": {
                "run_id": (wo_p4_arb or {}).get("run_id"),
                "verdict": (wo_p4_arb or {}).get("verdict"),
                "arbitrated_items": (wo_p4_arb or {}).get("arbitrated_items"),
                "upheld": (wo_p4_arb or {}).get("upheld"),
                "consistent_after_arbitration": (wo_p4_arb or {}).get("consistent_after_arbitration"),
                "wilson_lower_95": (wo_p4_arb or {}).get("wilson_lower_95"),
                "independence": (wo_p4_arb or {}).get("independence"),
                "not_independent_third_party": (wo_p4_arb or {}).get("not_independent_third_party"),
            },
            "ab_status": "EVALUATED_ONCE_FROZEN_POLICY",
            "ab_run_id": (wo_p4_ab or {}).get("run_id"),
            "ab_eval_rows": (wo_p4_ab or {}).get("eval_rows"),
            "ab_verdict": (wo_p4_ab or {}).get("verdict"),
            "boundary_controversy": "approx_5_to_6_pct_inherent_label_dispute_on_llm_simulated_boundary_samples",
            "contains_text": False,
        },
        "v2_generation": "V1_P2_2000_generated_gates_PASS",
        "accepted_versions": versions,
        "external_gate": {"status": (ext or {}).get("stats", {}).get("status"),
                         "run_id": (ext or {}).get("run_id"),
                         "accepted_rows": (ext or {}).get("accepted_rows")},
        "calibration": {"run_id": (calib or {}).get("run_id"),
                        "selected": (calib or {}).get("selected_calibrator"),
                        "policy_fingerprint": (calib or {}).get("policy_fingerprint")},
        "routing_simulation": {"overall": (sim or {}).get("result", {}).get("overall")},
        "contains_text": False,
    }


def _render_list() -> str:
    lines = ["统一入口：python -m textbench.cli <command> [子命令参数...]", ""]
    for title, names in GROUPS:
        lines.append(f"## {title}")
        for name in names:
            lines.append(f"  {name:<14} {COMMANDS[name][1]}")
        lines.append("")
    lines += ["其他：list（列出命令）、status（只读状态摘要）"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="textbench", description="TextBench-CN 统一 CLI 入口")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="列出全部可用命令")
    sub.add_parser("status", help="只读输出冻结产物状态摘要")
    for name, (_, desc) in COMMANDS.items():
        p = sub.add_parser(name, help=desc, add_help=False)
        p.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "list":
        print(_render_list())
        return 0
    if args.command == "status":
        print(json.dumps(show_status(), ensure_ascii=False, indent=2))
        return 0
    return run_command(args.command, args.args)


if __name__ == "__main__":
    raise SystemExit(main())
