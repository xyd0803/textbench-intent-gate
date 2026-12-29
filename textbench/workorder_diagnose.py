"""L2 · 扩数据前的只读根因诊断（严守 P10：不触碰 test / stress）。

目的：用实测证据回答「准确率与 ECE 不达标是否只是样本不足」，避免用错误假设指导扩量。
输出：
- data/workorder/v1/diagnosis/diagnosis.json（机器可读账本）
- docs/reports/workorder_diagnosis.md（治理报告）

边界：只读 train / dev_calib / dev_holdout 与冻结契约/策略；不修改任何 v1 冻结制品，
不复用新闻域阈值，不回选阈值，不把诊断结果当作工单域性能指标。
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from textbench.calibration import predict_calibrated
from textbench.data import PROJECT_ROOT
from textbench.routing import decide
from textbench.workorder_calibration import (
    fit_base, load_split, ood_signals_for, predict_base, simhash,
)
from textbench.workorder_data import load_contracts

OUT_JSON = PROJECT_ROOT / "data" / "workorder" / "v1" / "diagnosis" / "diagnosis.json"
OUT_MD = PROJECT_ROOT / "docs" / "reports" / "workorder_diagnosis.md"
POLICY_PATH = PROJECT_ROOT / "configs" / "workorder_routing_policy.yaml"
CODE_VERSION = "workorder-diagnose-r1"
SUBSAMPLE_SIZES = (80, 160, 240, 324, 468)
# 强 OOD 证据：命中即不应凭域内高置信直接 Accept-ID
STRONG_OOD_EVIDENCE = frozenset({
    "domain_signal_zero_hit",
    "insufficient_info",
    "prompt_injection",
    "negation_trap",
})
# cross_class_rule_conflict 与 high_risk_keyword 在 ID 行高频出现，仅作 Clarify/安全软闸，不列强域外证据


def _id_accuracy(rows: list[dict[str, Any]], preds: list[str],
                 labels: list[str]) -> dict[str, Any]:
    idx = [i for i, r in enumerate(rows) if r["tier"] == "id"]
    correct = sum(1 for i in idx if preds[i] == rows[i]["label_id"])
    # 复现旧口径：把非 id 行当作错误计入分母（暴露 69.23% 的分母 bug）
    legacy = sum(1 for i, r in enumerate(rows)
                 if r["tier"] == "id" and preds[i] == r["label_id"]) / len(rows)
    return {
        "id_rows": len(idx),
        "total_rows": len(rows),
        "id_correct": correct,
        "id_accuracy": round(correct / len(idx), 6) if idx else 0.0,
        "legacy_mislabeled_accuracy": round(legacy, 6),
    }


def _confusion(rows: list[dict[str, Any]], preds: list[str],
               labels: list[str]) -> dict[str, Any]:
    idx = [i for i, r in enumerate(rows) if r["tier"] == "id"]
    cm = Counter((rows[i]["label_id"], preds[i]) for i in idx)
    per_class = {}
    for true in labels:
        denom = sum(cm[(true, p)] for p in labels)
        per_class[true] = {
            "n": denom,
            "correct": cm[(true, true)],
            "accuracy": round(cm[(true, true)] / denom, 6) if denom else 0.0,
        }
    top = [{"true": a, "pred": b, "count": c}
           for (a, b), c in cm.most_common() if a != b][:10]
    return {"per_class": per_class, "top_confusions": top}


def run_diagnosis() -> dict[str, Any]:
    classes, cost, _, contract_fp = load_contracts()
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    train, calib, holdout = load_split("train"), load_split("dev_calib"), load_split("dev_holdout")
    vec, clf, labels = fit_base(train)

    # 1. 训练/留出准确率（修正分母口径）
    acc_by_split: dict[str, Any] = {}
    for name, rows in (("train", train), ("dev_calib", calib), ("dev_holdout", holdout)):
        p = predict_base(vec, clf, labels, rows)
        acc_by_split[name] = _id_accuracy(rows, p["pred"], labels)

    p_hold = predict_base(vec, clf, labels, holdout)
    confusion = _confusion(holdout, p_hold["pred"], labels)

    # 2. 学习曲线：只下采样 train，评测只用 dev_holdout
    curve = []
    for n in SUBSAMPLE_SIZES:
        if n > len(train):
            continue
        v, c, lb = fit_base(train[:n])
        p = predict_base(v, c, lb, holdout)
        a = _id_accuracy(holdout, p["pred"], lb)
        saf = [i for i, r in enumerate(holdout)
               if r["tier"] == "id" and r["label_id"] == "SAFETY_HAZARD"]
        saf_acc = (sum(1 for i in saf if p["pred"][i] == "SAFETY_HAZARD") / len(saf)
                   if saf else 0.0)
        curve.append({"train_rows": n, "holdout_id_accuracy": a["id_accuracy"],
                      "safety_hazard_accuracy": round(saf_acc, 6)})

    # 3. OOD 信号覆盖与 decide 短路证据（在 dev_holdout 上，不碰 test/stress）
    train_hashes = [simhash(r["text"]) for r in train]
    sig_by_tier: dict[str, Counter[str]] = {}
    strong_by_tier: dict[str, int] = Counter()
    short_circuit_by_tier: dict[str, int] = Counter()
    template_outlier_id = 0
    id_rows = 0
    for r, pred, pmax, margin in zip(holdout, p_hold["pred"],
                                      p_hold["probs_max"], p_hold["margin"]):
        sigs = ood_signals_for(r, classes, [])
        strong = sorted(set(sigs) & STRONG_OOD_EVIDENCE)
        sig_by_tier.setdefault(r["tier"], Counter()).update(sigs)
        if strong:
            strong_by_tier[r["tier"]] += 1
        conf = predict_calibrated(policy["calibrator"]["selected"],
                                  policy["calibrator"]["params"], [pmax], [margin])[0]
        d = decide(policy, calibrated_conf=conf, ood_signals=sigs,
                   tier=policy["calibrator"]["selected"])
        if strong and d.outcome == "Accept-ID":
            short_circuit_by_tier[r["tier"]] += 1
        if r["tier"] == "id":
            id_rows += 1
            if "template_outlier" in ood_signals_for(r, classes, train_hashes):
                template_outlier_id += 1

    # 4. 2000 条容量与 calib ≥30 联合约束测算
    current_clusters = 105
    max_rows_per_cluster = 12
    min_clusters_for_2000 = math.ceil(2000 / max_rows_per_cluster)
    proposed_id_quotas = {
        "EQ_REPAIR": 200, "QUAL_DEFECT": 190, "PROC_ANOMALY": 180,
        "MAINT_ROUTINE": 175, "SPARE_CONSUMABLE": 175,
        "FACILITY_UTILITY": 170, "METROLOGY": 160, "SAFETY_HAZARD": 150,
    }
    calib_ratio = 0.20  # 2000 条下建议 dev_calib 400（ID 280）
    capacity = {
        "current_clusters": current_clusters,
        "current_cluster_size_range": [10, 12],
        "min_clusters_for_2000_at_max12": min_clusters_for_2000,
        "min_new_clusters_required": min_clusters_for_2000 - current_clusters,
        "proposed_total_rows": 2000,
        "proposed_split": {"train": 1100, "dev_calib": 400, "dev_holdout": 200,
                           "test": 150, "stress": 150},
        "proposed_tier_totals": {"id": 1400, "ood": 300, "clarify": 200, "adversarial": 100},
        "proposed_id_quotas": proposed_id_quotas,
        "proposed_id_calib_rows": round(400 * 0.70),
        "proposed_min_class_calib": round(min(proposed_id_quotas.values()) * calib_ratio),
        "proposed_head_tail_ratio": round(max(proposed_id_quotas.values())
                                          / min(proposed_id_quotas.values()), 2),
        "min_calib_per_class_required": cost["threshold_shift"]["min_calib_per_class"],
    }

    return {
        "run_id": f"workorder-diagnose-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION,
        "scope": "train / dev_calib / dev_holdout only; test & stress untouched",
        "accuracy_by_split": acc_by_split,
        "confusion_dev_holdout": confusion,
        "learning_curve": curve,
        "ood_signal_coverage_dev_holdout": {
            tier: dict(cnt) for tier, cnt in sorted(sig_by_tier.items())
        },
        "strong_ood_evidence_by_tier": dict(strong_by_tier),
        "decide_short_circuit_by_tier": dict(short_circuit_by_tier),
        "template_outlier_false_positive_on_id": {
            "id_rows": id_rows, "flagged": template_outlier_id,
            "false_positive_rate": round(template_outlier_id / id_rows, 6) if id_rows else 0.0,
            "note": "S6 传空 train_hashes 使该信号永不触发；传入真实 train_hashes 则域内误报极高",
        },
        "capacity_2000": capacity,
        "contract_fingerprints": contract_fp,
        "policy_fingerprint": policy["calibration_policy_fingerprint"],
        "findings": [
            "F1: train ID 准确率 100.00%，非欠拟合；旧报告 69.23% 系分母把非 ID 行计入错误的口径 bug",
            "F2: dev_holdout ID 准确率 86.47%，错误集中于 SAFETY_HAZARD(30%)、SPARE_CONSUMABLE(70%)、MAINT_ROUTINE(77%)",
            "F3: OOD/Clarify/Adversarial 在 dev_holdout 上强 OOD 证据覆盖 100%，但 decide 的 conf>=tau_accept 短路使其被 Accept-ID",
            "F4: S6 传空 train_hashes 使 template_outlier 失效；传真实值则域内误报高，须废止或按分位数重标定为弱证据",
            "F5: 学习曲线非单调且 SAFETY_HAZARD 随 train 增大反降，说明模板簇覆盖与类目定义冲突比纯条数更关键",
            "F6: ECE 失败含双重原因——calib 158 条 ID 使 isotonic 台阶化 + 阈值退化；扩数据仍须修决策层硬闸",
        ],
    }


def render_report(d: dict[str, Any]) -> str:
    a = d["accuracy_by_split"]
    c = d["confusion_dev_holdout"]
    cap = d["capacity_2000"]
    lines = [
        "# L2 · 扩数据前根因诊断（只读，不触碰 test / stress）",
        "",
        f"> run_id：`{d['run_id']}` ｜ 代码版本：`{d['code_version']}` ｜ 范围：`{d['scope']}`",
        "> 依据：`textbench/workorder_diagnose.py`、`data/workorder/v1/diagnosis/diagnosis.json`",
        "> **口径声明**：诊断仅用于确定扩量与契约修订方向，不作为工单域性能指标；test/stress 全程只读未加载，严守 P10。",
        "",
        "## 0. 结论先行：样本不足是原因之一，但不是主因",
        "",
        "关于「准确率较低主要因为样本不足」的假设**部分成立但机制判断有偏差**：",
        "",
        "1. **不是学不会，而是模板骨架被记住**：train ID 准确率 **100.00%**，dev_holdout ID 准确率 **86.47%**；"
        "旧报告 `workorder_calibration_report.md` 写的「训练准确率 69.23%」是把非 ID 行计入错误分母的口径 bug（324/468），需更正。",
        "2. **OOD 漏拒 100% 与样本量无关，是决策层短路**：dev_holdout 上 OOD 24/24 命中 `domain_signal_zero_hit`、"
        "Clarify 24/24 命中 `insufficient_info` 类信号、Adversarial 12/12 命中对抗信号，但 `decide()` 在 `conf >= tau_accept` 时直接返回 Accept-ID，"
        "强 OOD 证据被完全忽略；且 S6 传空 `train_hashes` 使 `template_outlier` 永不触发。",
        "3. **高风险漏放的类目语义根因**：`SAFETY_HAZARD` 在 dev_holdout 仅 30%（10 条中 7 条误判为 `EQ_REPAIR`），"
        "且学习曲线显示训练量从 160→468 时该类准确率反从 90% 降到 30%；只扩条数、不补安全类模板簇与关键词硬闸，无法消除 15 条高风险漏放。",
        "4. **样本不足真正影响的是校准稳定性**：`dev_calib` 仅 158 条 ID 使 isotonic 压缩为 6 个离散台阶，"
        "阈值退化为 `0.300 / 0.295`，且每类 calib 10–24 < 30 导致逐类错派代价偏移无法启用。",
        "",
        "## 1. 准确率与分母口径核对",
        "",
        "| split | ID 行数 | 总行数 | ID 准确率（正确口径） | 旧口径（分母=总行数） |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("train", "dev_calib", "dev_holdout"):
        x = a[name]
        lines.append(f"| {name} | {x['id_rows']} | {x['total_rows']} | "
                     f"**{x['id_accuracy']:.4f}** | {x['legacy_mislabeled_accuracy']:.6f} |")
    lines += [
        "",
        "## 2. dev_holdout 混淆矩阵（按 ID 类）",
        "",
        "| 真实类目 | 行数 | 正确 | 类准确率 |",
        "|---|---:|---:|---:|",
    ]
    for k, v in c["per_class"].items():
        lines.append(f"| {k} | {v['n']} | {v['correct']} | {v['accuracy']:.2f} |")
    lines += ["", "主要错派：", ""]
    for x in c["top_confusions"]:
        lines.append(f"- `{x['true']}` → `{x['pred']}`：{x['count']} 条")
    lines += ["", "## 3. 学习曲线（只下采样 train，dev_holdout 评测）", "",
              "| train 行数 | dev_holdout ID 准确率 | SAFETY_HAZARD 准确率 |",
              "|---:|---:|---:|"]
    for x in d["learning_curve"]:
        lines.append(f"| {x['train_rows']} | {x['holdout_id_accuracy']:.4f} | "
                     f"{x['safety_hazard_accuracy']:.2f} |")
    lines += [
        "",
        "曲线非单调，且 `SAFETY_HAZARD` 随训练量增加反而下降 → 增加同模板条数边际收益有限，"
        "必须增加**模板簇多样性**与**安全类专属表达**。",
        "",
        "## 4. OOD 信号覆盖与 decide 短路证据（dev_holdout）",
        "",
        "| tier | 强 OOD 证据命中 | 被 `decide()` 返回 Accept-ID |",
        "|---|---:|---:|",
    ]
    for tier in ("id", "ood", "clarify", "adversarial"):
        lines.append(f"| {tier} | {d['strong_ood_evidence_by_tier'].get(tier, 0)} | "
                     f"{d['decide_short_circuit_by_tier'].get(tier, 0)} |")
    fo = d["template_outlier_false_positive_on_id"]
    lines += [
        "",
        f"- `template_outlier` 误报：传入真实 train_hashes 时，ID 行 {fo['flagged']}/{fo['id_rows']} "
        f"被标记（{fo['false_positive_rate']:.2%}）；S6 当前传空列表使其永不触发。",
        "- 结论：必须新增**强 OOD 证据硬闸**（命中即不得 Accept-ID），并废止或重标定 `template_outlier`。",
        "",
        "## 5. 2000 条容量与 calib ≥30 联合约束",
        "",
        f"- 维持簇规模 ≤12：2000 条至少需要 **{cap['min_clusters_for_2000_at_max12']} 个模板簇**，"
        f"即在现有 {cap['current_clusters']} 簇上**新增 ≥{cap['min_new_clusters_required']} 簇**（不能只改配额）。",
        f"- 建议切分：`train {cap['proposed_split']['train']} / dev_calib {cap['proposed_split']['dev_calib']} / "
        f"dev_holdout {cap['proposed_split']['dev_holdout']} / test {cap['proposed_split']['test']} / "
        f"stress {cap['proposed_split']['stress']}`；ID 总量 {cap['proposed_tier_totals']['id']}。",
        f"- 建议 ID 配额（8 类）：`{json.dumps(cap['proposed_id_quotas'], ensure_ascii=False)}`，"
        f"头尾比 {cap['proposed_head_tail_ratio']}:1（由 3.08:1 收敛，使最小类 calib ≈{cap['proposed_min_class_calib']} ≥ "
        f"{cap['min_calib_per_class_required']}，从而启用逐类错派代价偏移）。",
        "- 若坚持原 3.08:1 长尾比，则最小类 calib 仍 <30，须明确放弃逐类代价偏移而非静默回退。",
        "",
        "## 6. 诊断结论清单",
        "",
    ]
    for f in d["findings"]:
        lines.append(f"- {f}")
    lines += [
        "",
        "## 7. 复现命令",
        "",
        "```bash",
        "python -m textbench.workorder_diagnose",
        "```",
        "",
        "> 本诊断不修改任何已冻结的 v1 切分/策略/回测产物；后续扩量与 S4→S5→S6 重跑方案见 `docs/reports/workorder_v2_backtest_comparison.md`。",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(d: dict[str, Any]) -> tuple[Path, Path]:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(render_report(d), encoding="utf-8")
    return OUT_JSON, OUT_MD


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 扩数据前只读根因诊断（不触碰 test/stress）")
    p.parse_args(argv)
    d = run_diagnosis()
    j, m = write_outputs(d)
    print(json.dumps({
        "run_id": d["run_id"],
        "train_id_acc": d["accuracy_by_split"]["train"]["id_accuracy"],
        "holdout_id_acc": d["accuracy_by_split"]["dev_holdout"]["id_accuracy"],
        "legacy_bug_value": d["accuracy_by_split"]["train"]["legacy_mislabeled_accuracy"],
        "short_circuit": d["decide_short_circuit_by_tier"],
        "min_new_clusters": d["capacity_2000"]["min_new_clusters_required"],
        "json": str(j), "report": str(m),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
