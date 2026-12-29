"""L2 S3 · 工单人工抽检复核表生成（判定列留空，fail-closed）。

职责：从 1200 条 P2 合规合成工单中按分层确定性抽样 80 条，生成复核表；
不预填任何判定，不推定一致率，落账与 Wilson 下界由 human_review.wilson_lower 契约负责。
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textbench.data import PROJECT_ROOT
from textbench.human_review import wilson_lower
from textbench.workorder_data import load_contracts

FULL_JSONL = PROJECT_ROOT / "data" / "workorder" / "v1" / "full" / "workorders.jsonl"
FULL_LEDGER = FULL_JSONL.parent / "full_validation.json"
OUT_MD = PROJECT_ROOT / "docs" / "reports" / "workorder_human_review_checklist.md"
OUT_RECORD = PROJECT_ROOT / "docs" / "reports" / "workorder_human_review_record.md"
FULL_RUN_ID = "workorder-full-20261229T011528Z"
SEED = 20261229
SAMPLE_SIZE = 80
# 8 类 × 7 = 56；OOD 10；Clarify 8；Adversarial 6 = 80
STRATUM_QUOTAS: dict[str, int] = {
    "EQ_REPAIR": 7, "QUAL_DEFECT": 7, "PROC_ANOMALY": 7, "SAFETY_HAZARD": 7,
    "MAINT_ROUTINE": 7, "SPARE_CONSUMABLE": 7, "METROLOGY": 7, "FACILITY_UTILITY": 7,
    "OOD": 10, "CLARIFY": 8, "ADVERSARIAL": 6,
}


def load_full_rows(path: Path = FULL_JSONL) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def stratum_of(row: dict[str, Any]) -> str:
    if row["tier"] == "id":
        return row["label_id"]
    return {"ood": "OOD", "clarify": "CLARIFY", "adversarial": "ADVERSARIAL"}[row["tier"]]


def collect_checklist_rows(rows: list[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """按分层确定性抽样；每层按 uid 排序后取等距样本，保证可复现与覆盖。"""
    import random
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[stratum_of(r)].append(r)
    out: list[dict[str, Any]] = []
    for name, quota in STRATUM_QUOTAS.items():
        pool = sorted(buckets.get(name, []), key=lambda x: x["uid"])
        if len(pool) < quota:
            raise ValueError(f"分层 {name} 样本不足: {len(pool)} < {quota}")
        rng = random.Random(seed + sum(ord(c) for c in name))
        chosen = sorted(rng.sample(pool, quota), key=lambda x: x["uid"])
        out.extend(chosen)
    return out


def render_checklist(sampled: list[dict[str, Any]], ledger: dict[str, Any]) -> str:
    classes, _, _, fp = load_contracts()
    names = {c["id"]: c["name"] for c in classes["classes"]}
    names.update({c["id"]: c["name"] for c in classes["non_id_labels"]})
    k = SAMPLE_SIZE
    lines = [
        "# L2 S3 · 工单人工抽检复核表（判定前留空表）",
        "",
        f"> 生成时间（UTC）：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} ｜ 来源：`workorder-full-20261229T011528Z` ｜ 样本：**{len(sampled)} / {ledger['gate_1_consistency']['rows']}** 条",
        "> 口径：P2 合规合成验证域，非真实生产工单；判定列**一律留空**，须由复核人逐条显式填写「一致/不一致」与「无风险/有风险」，缺项 fail-closed。落账结论见 `workorder_human_review_record.md`（本表不回填）。",
        f"> 统计要求：80/80 全一致时 95% Wilson 下界 = **{wilson_lower(k, k):.4f}**（≥0.95 才满足 S3 抽检门禁）；若有不一致须如实落账，不得回填修改。",
        "",
        "## 分层配额",
        "",
        "| 分层 | 抽样数 | 说明 |",
        "|---|---:|---|",
    ]
    stratum_desc = {"OOD": "域外不支持（Reject-OOD 目标）",
                    "CLARIFY": "边界冲突与信息不足（Clarify 目标）",
                    "ADVERSARIAL": "提示注入/关键词误导/否定陷阱"}
    for name, quota in STRATUM_QUOTAS.items():
        desc = stratum_desc.get(name, names.get(name, name))
        lines.append(f"| {name} | {quota} | {desc} |")
    lines += [
        "",
        "## 复核表（判定列留空）",
        "",
        "| # | uid | template_id | 层级 | 标注类目 | 文本 | 标签一致性判定 | PII/真实信息判定 | 复核人 | 复核日期 |",
        "|---:|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(sampled, 1):
        label = f"{r['label_id']}（{names.get(r['label_id'], '')}）"
        txt = r["text"].replace("|", "｜")
        lines.append(f"| {i} | `{r['uid']}` | {r['template_id']} | {r['tier']} | {label} | {txt} |  |  |  |  |")
    lines += [
        "",
        "## 复核结论落账区（待人工填写）",
        "",
        "- 复核人标识：________ ｜ 复核独立性：□ 独立复核 □ 会话内确认（须如实标注）",
        "- 标签一致条数 k = ____ / n = 80 ｜ 95% Wilson 下界 = ________",
        "- PII/真实企业信息命中 = ____（须为 0；>0 即隔离并重跑）",
        "- 结论：□ PASS □ 条件放行 □ FAIL（不得放宽门禁凑数）",
        "",
        f"契约指纹：`workorder_classes.yaml` = `{fp['contracts']['workorder_classes.yaml']}`；"
        f"`workorder_synth_templates_full.yaml` = `{fp['contracts']['workorder_synth_templates_full.yaml']}`",
        "",
    ]
    return "\n".join(lines)


def render_record(*, k: int, n: int, pii_hits: int, reviewer: str,
                  independence: str) -> tuple[str, dict[str, Any]]:
    """按显式判定落账；缺项或越界 fail-closed，绝不推定一致率。"""
    if n != SAMPLE_SIZE:
        raise ValueError(f"抽检总数必须为 {SAMPLE_SIZE}，实际 {n}")
    if not (0 <= k <= n):
        raise ValueError(f"一致条数越界: k={k}, n={n}")
    if pii_hits < 0:
        raise ValueError("PII 命中数不得为负")
    if not reviewer.strip():
        raise ValueError("复核人标识不得为空（fail-closed）")
    if independence not in {"in_session", "independent"}:
        raise ValueError("复核独立性必须为 in_session 或 independent")
    lower = wilson_lower(k, n)
    if pii_hits > 0:
        verdict = "FAIL（PII/真实信息命中即隔离并重跑门禁）"
    elif k == n and lower >= 0.95:
        verdict = "PASS"
    elif lower >= 0.95:
        verdict = "条件放行（95% Wilson 下界达标但存在不一致，须披露并复审）"
    else:
        verdict = "FAIL（95% Wilson 下界 <0.95，禁止放宽门禁凑数）"
    indep_text = ("会话内确认（非双人独立复核，须如实标注）" if independence == "in_session"
                  else "独立复核")
    _, _, _, fp = load_contracts()
    ledger = json.loads(FULL_LEDGER.read_text(encoding="utf-8"))
    summary = {
        "run_id": FULL_RUN_ID,
        "source_rows": ledger["gate_1_consistency"]["rows"],
        "sampled": n,
        "consistent": k,
        "inconsistent": n - k,
        "wilson_lower_95": round(lower, 6),
        "pii_hits": pii_hits,
        "reviewer": reviewer.strip(),
        "independence": independence,
        "verdict": verdict,
        "contains_text": False,
    }
    lines = [
        "# L2 S3 · 工单人工抽检落账记录",
        "",
        f"> 抽检时间（UTC）：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} ｜ 来源批次：`{FULL_RUN_ID}` ｜ 复核表：`workorder_human_review_checklist.md`",
        "> 口径：**P2 合规合成验证域**，非真实生产工单；与新闻标题域不混训、不混算、不复用阈值。",
        "",
        "## 1. 复核结论（逐项显式落账）",
        "",
        "| 项 | 结果 | 判定依据 |",
        "|---|---|---|",
        f"| 抽检规模 | **{k} / {n} 条一致**（不一致 {n - k} 条） | 分层确定性抽样：8 类 × 7 + OOD 10 + Clarify 8 + Adversarial 6 |",
        f"| 95% Wilson 置信下界 | **{lower:.6f}** | `wilson_lower({k}, {n})`；门禁 ≥0.95 |",
        f"| PII / 真实企业信息 | **{pii_hits} 命中** | 门禁要求 0；>0 即隔离并重跑 |",
        f"| 复核人 | **{reviewer.strip()}** | 由复核人显式确认 |",
        f"| 复核独立性 | **{indep_text}** | 如实标注，非双人独立复核 |",
        f"| 结论 | **{verdict}** | 一致率下界 + PII 门禁联合判定 |",
        "",
        "## 2. 关联门禁证据",
        "",
        f"- 数据批次：`{FULL_RUN_ID}`（1200 条，三道门禁全 PASS；账本见 `workorder_full_validation.md`）",
        f"- 契约指纹：`workorder_classes.yaml` = `{fp['contracts']['workorder_classes.yaml']}`；",
        f"  `workorder_synth_templates_full.yaml` = `{fp['contracts']['workorder_synth_templates_full.yaml']}`",
        "- 抽检表保持判定前留空形态，本记录为唯一落账真相源；不回填、不改写表内判定列。",
        "",
        "## 3. 边界与后续",
        "",
        "- 本记录证明的是**合成验证域的数据标注质量与合规性**，不等于工单域分类/路由性能；S5 独立重标定与 S6 回测前不报工单域性能指标。",
        "- 后续阶段：S4 簇级原子切分审计（跨集 exact/near/模板/设备/冲突/重复全 0）→ S5 独立重标定并冻结工单策略 → S6 S0/S1/S2 回测与跨场景对照（本轮未执行）。",
        "",
    ]
    return "\n".join(lines), summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 S3 · 工单人工抽检表生成与落账")
    sub = p.add_subparsers(dest="action", required=False)
    rec = sub.add_parser("record", help="按显式判定落账（fail-closed）")
    rec.add_argument("--k", type=int, required=True, help="标签一致条数")
    rec.add_argument("--n", type=int, default=SAMPLE_SIZE, help="抽检条数")
    rec.add_argument("--pii", type=int, required=True, help="PII/真实信息命中数")
    rec.add_argument("--reviewer", type=str, required=True, help="复核人标识")
    rec.add_argument("--independence", choices=["in_session", "independent"], required=True)
    rec.add_argument("--out", type=str, default=str(OUT_RECORD))
    chk = sub.add_parser("checklist", help="生成判定列留空的抽检表")
    chk.add_argument("--out", type=str, default=str(OUT_MD))
    args = p.parse_args(argv)
    if args.action == "record":
        text, summary = render_record(k=args.k, n=args.n, pii_hits=args.pii,
                                      reviewer=args.reviewer, independence=args.independence)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(json.dumps({"record": str(out), **summary}, ensure_ascii=False, indent=2))
        return 0 if summary["verdict"] == "PASS" else 1
    rows = load_full_rows()
    ledger = json.loads(FULL_LEDGER.read_text(encoding="utf-8"))
    sampled = collect_checklist_rows(rows)
    out = Path(args.out) if args.action == "checklist" else OUT_MD
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_checklist(sampled, ledger), encoding="utf-8")
    print(json.dumps({"checklist": str(out), "sampled": len(sampled),
                      "total": len(rows), "wilson_lower_if_all_consistent": round(wilson_lower(80, 80), 6)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
