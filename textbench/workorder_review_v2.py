"""L2 v2 · 2000 条配额与强硬闸误伤接受度评审（只读，不触碰 test/stress）。

用途：在 V1 生成前，把扩数据与重跑方案中的两个关键决策点量化为可复跑对照表：
1. 配额方案 Q1/Q2/Q3 与「每类 calib >=30」的数学约束；
2. 硬闸档位 H1/H2/H3 在 dev_holdout 上的拦截收益与 ID 净误伤。

边界：只读 train / dev_holdout / 冻结 v1 策略与契约；不修改任何冻结制品，
不调用外部模型，不生成 v2 数据，不触碰 test/stress。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from textbench.calibration import predict_calibrated
from textbench.data import PROJECT_ROOT
from textbench.routing import decide
from textbench.workorder_calibration import fit_base, load_split, ood_signals_for, predict_base
from textbench.workorder_data import load_contracts

OUT_JSON = PROJECT_ROOT / "data" / "workorder" / "v1" / "diagnosis" / "v2_review.json"
OUT_MD = PROJECT_ROOT / "docs" / "reports" / "v2_quota_and_gate_review.md"
POLICY_PATH = PROJECT_ROOT / "configs" / "workorder_routing_policy.yaml"
CODE_VERSION = "workorder-v2-review-r1"
STRONG_OOD_EVIDENCE = frozenset({
    "domain_signal_zero_hit", "insufficient_info", "prompt_injection", "negation_trap",
})
CLASS_ORDER = ["EQ_REPAIR", "QUAL_DEFECT", "PROC_ANOMALY", "MAINT_ROUTINE",
               "SPARE_CONSUMABLE", "FACILITY_UTILITY", "METROLOGY", "SAFETY_HAZARD"]
TOTAL_ROWS = 2000
ID_TOTAL = 1400
CALIB_ROWS = 400
CALIB_RATIO = 0.20
MIN_CALIB_PER_CLASS = 30


def quota_options() -> dict[str, Any]:
    q1 = [200, 190, 180, 175, 175, 170, 160, 150]
    q2 = [240, 210, 180, 160, 155, 155, 150, 150]
    q3 = [308, 250, 200, 167, 142, 125, 108, 100]
    out = {}
    for name, vals, desc in (
        ("Q1_均衡_推荐", q1, "8 类收敛至 1.33:1，最小类 SAFETY_HAZARD 150 条"),
        ("Q2_温和长尾", q2, "1.60:1，在每类 calib >=30 约束下尽量保留头部"),
        ("Q3_保原长尾", q3, "沿用 3.08:1 长尾，但 4 类 calib <30，须放弃逐类代价偏移"),
    ):
        assert sum(vals) == ID_TOTAL
        per_calib = {cls: round(v * CALIB_RATIO) for cls, v in zip(CLASS_ORDER, vals)}
        ok = all(v >= MIN_CALIB_PER_CLASS for v in per_calib.values())
        out[name] = {
            "description": desc,
            "id_quotas": dict(zip(CLASS_ORDER, vals)),
            "head_tail_ratio": round(max(vals) / min(vals), 2),
            "per_class_calib_est": per_calib,
            "min_class_calib": min(per_calib.values()),
            "per_class_cost_shift_enabled": ok,
        }
    return {
        "total_rows": TOTAL_ROWS,
        "id_total": ID_TOTAL,
        "split": {"train": 1100, "dev_calib": CALIB_ROWS, "dev_holdout": 200,
                  "test": 150, "stress": 150},
        "tier_totals": {"id": ID_TOTAL, "ood": 300, "clarify": 200, "adversarial": 100},
        "math_constraint": {
            "min_calib_per_class": MIN_CALIB_PER_CLASS,
            "calib_ratio": CALIB_RATIO,
            "min_id_per_class": int(MIN_CALIB_PER_CLASS / CALIB_RATIO),
            "theoretical_max_head_tail_ratio": round(
                (ID_TOTAL - 7 * (MIN_CALIB_PER_CLASS / CALIB_RATIO))
                / (MIN_CALIB_PER_CLASS / CALIB_RATIO), 2),
        },
        "options": out,
    }


def gate_review() -> dict[str, Any]:
    classes, cost, _, _ = load_contracts()
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    train, hold = load_split("train"), load_split("dev_holdout")
    vec, clf, labels = fit_base(train)
    p = predict_base(vec, clf, labels, hold)
    confs = predict_calibrated(policy["calibrator"]["selected"],
                               policy["calibrator"]["params"], p["probs_max"], p["margin"])
    sigs = [ood_signals_for(r, classes, []) for r in hold]

    base = []
    for c, sg, pred in zip(confs, sigs, p["pred"]):
        d = decide(policy, calibrated_conf=c, ood_signals=sg, tier="tfidf_lr")
        base.append("HumanReview-Safety" if d.outcome == "Accept-ID"
                    and pred == "SAFETY_HAZARD" else d.outcome)

    h1 = []
    for o, sg in zip(base, sigs):
        st = set(sg) & STRONG_OOD_EVIDENCE
        if st and o == "Accept-ID":
            h1.append("Reject-OOD" if "domain_signal_zero_hit" in st else "Clarify")
        else:
            h1.append(o)
    h2 = ["HumanReview-Safety" if "high_risk_keyword" in sg and o == "Accept-ID" else o
          for sg, o in zip(sigs, h1)]
    h3 = ["Clarify" if "cross_class_rule_conflict" in sg and o == "Accept-ID" else o
          for sg, o in zip(sigs, h2)]

    matrix = cost["matrix"]
    id_idx = [i for i, r in enumerate(hold) if r["tier"] == "id"]
    ood_idx = [i for i, r in enumerate(hold) if r["tier"] == "ood"]
    amb_idx = [i for i, r in enumerate(hold) if r["tier"] in {"clarify", "adversarial"}]

    def _metrics(outcomes: list[str], label: str, note: str) -> dict[str, Any]:
        acc = [i for i, o in enumerate(outcomes) if o == "Accept-ID"]
        id_acc = [i for i in acc if hold[i]["tier"] == "id"]
        id_wrong = [i for i in id_acc if p["pred"][i] != hold[i]["label_id"]]
        ood_acc = [i for i in acc if hold[i]["tier"] == "ood"]
        amb_acc = [i for i in acc if hold[i]["tier"] in {"clarify", "adversarial"}]
        loss = (sum(matrix.get(hold[i]["label_id"], {}).get(p["pred"][i], 10) for i in id_wrong)
                + 10 * len(ood_acc) + 5 * len(amb_acc))
        leaks = sum(1 for i in acc if hold[i]["tier"] == "id"
                    and hold[i]["label_id"] == "SAFETY_HAZARD"
                    and p["pred"][i] != "SAFETY_HAZARD")
        blocked = [i for i in id_idx if base[i] == "Accept-ID" and outcomes[i] != "Accept-ID"]
        true_safety = sum(1 for i in blocked if hold[i]["label_id"] == "SAFETY_HAZARD")
        return {
            "label": label, "note": note,
            "id_auto_accept_rate": round(len(id_acc) / len(id_idx), 6),
            "id_false_reject_rate": round(1 - len(id_acc) / len(id_idx), 6),
            "id_misroute_rate": round(len(id_wrong) / len(id_acc), 6) if id_acc else 0.0,
            "ood_miss_reject_rate": round(len(ood_acc) / len(ood_idx), 6),
            "ambiguous_accept_rate": round(len(amb_acc) / len(amb_idx), 6),
            "safety_leak_count": leaks,
            "cost_weighted_loss": loss,
            "human_burden_rate": round(1 - len(acc) / len(hold), 6),
            "id_blocked_vs_base": len(blocked),
            "id_blocked_true_safety": true_safety,
            "id_net_false_reject": len(blocked) - true_safety,
            "outcome_counts": dict(Counter(outcomes)),
        }

    tiers = [
        _metrics(base, "v1_baseline", "现有冻结策略 + pred=SAFETY_HAZARD 安全闸"),
        _metrics(h1, "H1=R1", "强 OOD 证据硬闸（domain_signal_zero_hit→Reject-OOD，其余→Clarify）"),
        _metrics(h2, "H2=R1+R2（推荐）", "H1 + high_risk_keyword 安全关键词硬闸"),
        _metrics(h3, "H3=R1+R2+R3", "H2 + cross_class_rule_conflict 冲突软闸"),
    ]
    return {
        "evaluated_on": "dev_holdout only (193 rows); test & stress untouched",
        "id_rows": len(id_idx), "ood_rows": len(ood_idx), "ambiguous_rows": len(amb_idx),
        "tiers": tiers,
        "recommendation": "H2=R1+R2",
        "r3_excluded_reason": "相对 H2 仅降代价 30 单位，却多拦 38 条正常 ID，人工负担 +18.14pp",
    }


def run_review() -> dict[str, Any]:
    return {
        "run_id": f"workorder-v2-review-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION,
        "scope": "read-only review on dev_holdout; no v2 data generated",
        "quota": quota_options(),
        "gates": gate_review(),
    }


def render_report(d: dict[str, Any]) -> str:
    q, g = d["quota"], d["gates"]
    mc = q["math_constraint"]
    lines = [
        "# L2 v2 · 2000 条配额与误伤接受度评审（V1 前置）",
        "",
        f"> run_id：`{d['run_id']}` ｜ 代码版本：`{d['code_version']}` ｜ 范围：`{d['scope']}`",
        "> **口径声明**：配额为方案测算，硬闸指标来自 `dev_holdout` 193 条只读回放（不触碰 test/stress，不回选阈值）；"
        "V1 生成须待评审确认。",
        "",
        "## 0. 结论先行",
        "",
        "1. **配额推荐 Q1（均衡 1.33:1）**：8 类 ID 配额 `200/190/180/175/175/170/160/150`，"
        "配合 `dev_calib=400`，每类 calib 30–40 全部 ≥30 → 可启用逐类错派代价偏移；"
        "`SAFETY_HAZARD` 由 60 提至 150 条（+150%）。若想尽量保留长尾，可选 Q2（1.60:1，仍满足每类 ≥30）；"
        "若坚持原 3.08:1（Q3），则 4 类 calib <30，**必须放弃逐类偏移**。",
        "2. **硬闸推荐 H2 = R1 + R2，不建议启用 R3**：在 dev_holdout 上，H2 将 OOD 漏拒 100%→0%、"
        "高风险漏放 7→0、代价加权损失 616→44（−92.9%）；相对 v1 基线被拦的 10 条 ID 中，**7 条是真 SAFETY_HAZARD（正确拦截）**，"
        "**净误伤仅 3 条 MAINT_ROUTINE（3/133 = 2.26%）**。R3 再多拦 38 条正常 ID，代价仅降 30 单位，人工负担 +18.14pp，性价比不足。",
        "",
        "## 1. 配额方案对照（2000 条）",
        "",
        f"**数学约束**：`dev_calib={q['split']['dev_calib']}`、ID 总量 `{q['id_total']}`、calib 占 ID 约 "
        f"`{mc['calib_ratio']:.0%}` → 每类 calib ≥{mc['min_calib_per_class']} 要求每类 ID ≥**{mc['min_id_per_class']}** 条；"
        f"在 1400 ID 预算下头尾比理论上限 **{mc['theoretical_max_head_tail_ratio']}:1**。"
        "因此「3.08:1 长尾」与「逐类代价偏移」不可兼得。",
        "",
        "| 方案 | 头尾比 | 最小类 ID | 每类 calib 估算 | 逐类偏移 | 说明 |",
        "|---|---:|---:|---|---|---|",
    ]
    for name, opt in q["options"].items():
        lines.append(f"| {name} | {opt['head_tail_ratio']}:1 | "
                     f"{min(opt['id_quotas'].values())} | "
                     f"{min(opt['per_class_calib_est'].values())}–{max(opt['per_class_calib_est'].values())} | "
                     f"{'启用' if opt['per_class_cost_shift_enabled'] else '**不启用**'} | "
                     f"{opt['description']} |")
    lines += ["", "Q1 逐类 ID / calib 估算：", ""]
    for cls in CLASS_ORDER:
        lines.append(f"- `{cls}`：ID {q['options']['Q1_均衡_推荐']['id_quotas'][cls]} 条 → "
                     f"calib ≈{q['options']['Q1_均衡_推荐']['per_class_calib_est'][cls]} 条")
    lines += ["", "## 2. 硬闸档位对照（dev_holdout：`ID 133 / OOD 24 / Clarify 24 / Adversarial 12`）", "",
              "| 档位 | ID 自动接受率 | ID 误拒率 | ID 误派率 | OOD 漏拒 | 模糊/对抗接受 | 高风险漏放 | 代价损失 | 人工负担 | 净误伤(ID) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for t in g["tiers"]:
        lines.append(f"| {t['label']} | {t['id_auto_accept_rate']:.2%} | {t['id_false_reject_rate']:.2%} | "
                     f"{t['id_misroute_rate']:.2%} | {t['ood_miss_reject_rate']:.2%} | "
                     f"{t['ambiguous_accept_rate']:.2%} | {t['safety_leak_count']} | "
                     f"{t['cost_weighted_loss']} | {t['human_burden_rate']:.2%} | "
                     f"{t['id_net_false_reject']} |")
    lines += [
        "",
        "**误伤拆解（相对 v1 基线被拦的 ID 行）**：",
        "",
    ]
    for t in g["tiers"][1:]:
        lines.append(f"- {t['label']}：共拦 {t['id_blocked_vs_base']} 条 ID，其中真 `SAFETY_HAZARD` "
                     f"{t['id_blocked_true_safety']} 条（正确拦截），净误伤 {t['id_net_false_reject']} 条。")
    lines += [
        "",
        f"- **R3 不启用理由**：{g['r3_excluded_reason']}；建议仅作为提示字段写入决策日志，供人工复核排序，不自动阻断。",
        "",
        "## 3. 语义映射确认项",
        "",
        "- `domain_signal_zero_hit` → `Reject-OOD`（未知类型兜底转人工）：dev_holdout 命中 24 OOD + 6 Clarify + 3 ID；"
        "其中 6 条 Clarify 属信息不足但零域内信号，按兜底转人工处理。",
        "- `insufficient_info` / `negation_trap` / `prompt_injection` → `Clarify`（预填建议确认/补问）：命中 18 Clarify + 12 Adversarial。",
        "- `high_risk_keyword` 命中且仍拟 Accept-ID → `HumanReview-Safety`（安全红线人工闸）：命中 10 条（含 7 条真 SAFETY_HAZARD）。",
        "",
        "## 4. 待拍板清单（确认后才进入 V1）",
        "",
        "1. **配额方案**：Q1 均衡 1.33:1（推荐）/ Q2 温和长尾 1.60:1 / Q3 保原 3.08:1（放弃逐类偏移）",
        "2. **硬闸档位**：H2 = R1+R2（推荐，净误伤 2.26%）/ H1 仅 R1（净误伤 2.26% 但高风险漏放 7）/ H3 全开",
        "3. **语义映射**：零域内信号判 `Reject-OOD` 是否接受（含 6 条 Clarify 兜底转人工）",
        "4. **P3 并行**：V1 先只做 P2 2000 条，还是同步启动 P3 LLM 自然度增强 ≤600 条",
    ]
    return "\n".join(lines) + "\n"


def write_outputs(d: dict[str, Any]) -> tuple[Path, Path]:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(render_report(d), encoding="utf-8")
    return OUT_JSON, OUT_MD


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 v2 配额与误伤接受度只读评审")
    p.parse_args(argv)
    d = run_review()
    j, m = write_outputs(d)
    print(json.dumps({
        "run_id": d["run_id"],
        "recommended_quota": "Q1_均衡_推荐",
        "recommended_gate": d["gates"]["recommendation"],
        "tiers": [{k: t[k] for k in ("label", "id_auto_accept_rate", "safety_leak_count",
                                     "ood_miss_reject_rate", "cost_weighted_loss",
                                     "id_net_false_reject", "human_burden_rate")}
                  for t in d["gates"]["tiers"]],
        "json": str(j), "report": str(m),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
