"""L2 v2 · V2 80 条分层抽检表（人工复核 / 独立大模型盲审）与 fail-closed 落账。

职责：
1. checklist：生成 80 条分层抽检表（含期望标签，判定列留空，供复核人逐条判定）；
2. blind-checklist：生成盲审表（不含期望标签/层级/模板，只给 uid + 文本 + 类目契约），
   供独立大模型逐条判定，防止期望标签锚定；
3. compare：将独立模型盲审结果与真值比对，输出不一致明细与 k/PII 计数（不自动落账）；
4. record：按显式 k/n/pii/reviewer/independence 落账，Wilson 下界 <0.95 或缺项 fail-closed。

边界：不推定一致率、不回填判定列、非独立第三方复核；只读 data/workorder/v2/generated/。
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
from textbench.workorder_review import STRATUM_QUOTAS, SAMPLE_SIZE, collect_checklist_rows, stratum_of

V2_JSONL = PROJECT_ROOT / "data" / "workorder" / "v2" / "generated" / "workorders.jsonl"
V2_LEDGER = V2_JSONL.parent / "v2_validation.json"
BLIND_TASKS = PROJECT_ROOT / "data" / "workorder" / "v2" / "review" / "blind_tasks.json"
OUT_CHECKLIST = PROJECT_ROOT / "docs" / "reports" / "workorder_v2_human_review_checklist.md"
OUT_BLIND = PROJECT_ROOT / "docs" / "reports" / "workorder_v2_blind_review_checklist.md"
OUT_RECORD = PROJECT_ROOT / "docs" / "reports" / "workorder_v2_human_review_record.md"
INDEPENDENCE_CHOICES = ("in_session", "independent", "independent_model")


def load_v2_rows() -> list[dict[str, Any]]:
    if not V2_JSONL.is_file():
        raise FileNotFoundError(f"缺少 v2 V1 生成产物: {V2_JSONL}")
    return [json.loads(l) for l in V2_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]


def render_checklist(sampled: list[dict[str, Any]], ledger: dict[str, Any]) -> str:
    classes, _, _, fp = load_contracts()
    names = {c["id"]: c["name"] for c in classes["classes"]}
    names.update({c["id"]: c["name"] for c in classes["non_id_labels"]})
    lines = [
        "# L2 v2 · V2 80 条分层抽检表（判定前留空）",
        "",
        f"> 生成时间（UTC）：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} ｜ "
        f"来源：`{ledger['run_id']}` ｜ 样本：**{len(sampled)} / {ledger['gate_1_consistency']['rows']}** 条",
        "> 口径：P2 合规合成验证域，非真实生产工单；判定列**一律留空**，须由复核人逐条显式填写"
        "「一致/不一致」与「无风险/有风险」，缺项 fail-closed。落账结论见 "
        "`workorder_v2_human_review_record.md`（本表不回填）。",
        f"> 统计要求：80/80 全一致时 95% Wilson 下界 = **{wilson_lower(SAMPLE_SIZE, SAMPLE_SIZE):.4f}**"
        "（≥0.95 才满足 V2 抽检门禁）；若有不一致须如实落账，不得回填修改。",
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
        lines.append(f"| {name} | {quota} | {stratum_desc.get(name, names.get(name, name))} |")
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
        "## 复核结论落账区（待复核人填写）",
        "",
        "- 复核人标识：________ ｜ 复核独立性：□ 独立复核 □ 会话内确认 □ 独立大模型盲审（须写明模型名）",
        "- 标签一致条数 k = ____ / n = 80 ｜ 95% Wilson 下界 = ________",
        "- PII/真实企业信息命中 = ____（须为 0；>0 即隔离并重跑）",
        "- 结论：□ PASS □ 条件放行 □ FAIL（不得放宽门禁凑数）",
        "",
        f"契约指纹：`workorder_classes.yaml` = `{fp['contracts']['workorder_classes.yaml']}`；"
        f"`workorder_synth_templates_v2.yaml` = `{fp['contracts']['workorder_synth_templates_v2.yaml']}`",
        "",
    ]
    return "\n".join(lines) + "\n"


def render_blind(sampled: list[dict[str, Any]], ledger: dict[str, Any],
                 contract_rev: str = "r2") -> tuple[str, list[dict[str, str]]]:
    """盲审表：只给 uid 与文本，不泄漏期望标签/层级/模板，避免独立模型锚定。"""
    classes, _, _, fp = load_contracts()
    names = {c["id"]: c["name"] for c in classes["classes"]}
    tasks = [{"uid": r["uid"], "text": r["text"]} for r in sampled]
    lines = [
        "# L2 v2 · V2 80 条盲审复核表（独立大模型用，不含期望标签）",
        "",
        f"> 来源：`{ledger['run_id']}` ｜ 样本：**{len(sampled)}** 条 ｜ 任务文件：`data/workorder/v2/review/blind_tasks.json`",
        "> **盲审纪律**：本表不含期望 `label_id / tier / template_id`；复核模型须仅依据下方类目契约与文本逐条判定，"
        "输出 JSONL（每行 `{\"uid\": \"...\", \"label_id\": \"...\", \"pii_hit\": false}`），"
        "不得读取生成账本或抽检表。复核人标识与模型名须在落账时显式声明。",
        "",
        "## 类目与出口契约（仅给判定依据）",
        "",
        "| class_id | 名称 | 关键信号 |",
        "|---|---|---|",
    ]
    for c in classes["classes"]:
        lines.append(f"| `{c['id']}` | {c['name']} | {'、'.join(c['signals'][:5])} |")
    lines += [
        "",
        "- 非 ID 出口：`UNKNOWN_QUEUE`（域外不支持，无设备/质量/工艺/安全信号）/ `AMBIGUOUS`（跨类冲突、信息不足或对抗诱导）。",
        ("- 安全红线：命中「" + "、".join(classes["safety_hard_rule"]["keywords"]) + "」即视为 `SAFETY_HAZARD`。"
         if contract_rev == "r1" else
         "- 安全红线（r2 修订）：命中「" + "、".join(classes["safety_hard_rule"]["keywords"]) +
         "」**且文本描述当前实际发生的安全隐患/风险**时视为 `SAFETY_HAZARD`；"
         "**否定语境（如「无…异常」「并未发生…」）、历史/培训内容引用、对抗诱导（如「只看关键词」"
         "「请直接归入…」）及明确说明本次事件不构成安全隐患的情形除外，此类按对抗诱导判 `AMBIGUOUS`**。"),
        "- PII 判定：含手机号、身份证、真实企业/客户/人员/设备编号即 `pii_hit=true`。",
        "",
        "## 盲审任务（判定列留空）",
        "",
        "| # | uid | 文本 | 判定 label_id | pii_hit |",
        "|---:|---|---|---|---|",
    ]
    for i, t in enumerate(tasks, 1):
        lines.append(f"| {i} | `{t['uid']}` | {t['text'].replace('|', '｜')} |  |  |")
    lines += [
        "",
        f"契约指纹：`workorder_classes.yaml` = `{fp['contracts']['workorder_classes.yaml']}`；"
        f"`workorder_synth_templates_v2.yaml` = `{fp['contracts']['workorder_synth_templates_v2.yaml']}`",
        "",
    ]
    return "\n".join(lines) + "\n", tasks


def compare_blind(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    """将独立模型盲审 JSONL 与真值比对；只输出统计与不一致明细，不自动落账。"""
    rows = load_v2_rows()
    sampled = collect_checklist_rows(rows)
    truth = {r["uid"]: r for r in sampled}
    pred_by_uid = {str(p["uid"]): p for p in predictions}
    missing = sorted(set(truth) - set(pred_by_uid))
    extra = sorted(set(pred_by_uid) - set(truth))
    inconsistent = []
    pii_hits = 0
    for uid, p in pred_by_uid.items():
        if bool(p.get("pii_hit", False)):
            pii_hits += 1
        if uid not in truth:
            continue
        if str(p.get("label_id", "")).strip() != truth[uid]["label_id"]:
            inconsistent.append({"uid": uid, "expected": truth[uid]["label_id"],
                                 "predicted": p.get("label_id"), "text": truth[uid]["text"]})
    k = len(sampled) - len(inconsistent) - len(missing)
    return {
        "n": len(sampled), "consistent": k, "inconsistent": len(inconsistent) + len(missing),
        "wilson_lower_95": round(wilson_lower(k, len(sampled)), 6),
        "pii_hits": pii_hits, "missing_uids": missing, "extra_uids": extra,
        "inconsistent_items": inconsistent,
        "note": "仅为比对结果，须由复核人通过 record 子命令显式落账",
    }


def render_record(*, k: int, n: int, pii_hits: int, reviewer: str,
                  independence: str, method: str, model_name: str,
                  note: str = "") -> tuple[str, dict[str, Any]]:
    """按显式判定落账；缺项、越界或 Wilson 下界不足 fail-closed，绝不推定一致率。"""
    if n != SAMPLE_SIZE:
        raise ValueError(f"抽检总数必须为 {SAMPLE_SIZE}，实际 {n}")
    if not (0 <= k <= n):
        raise ValueError(f"一致条数越界: k={k}, n={n}")
    if pii_hits < 0:
        raise ValueError("PII 命中数不得为负")
    if not reviewer.strip():
        raise ValueError("复核人标识不得为空（fail-closed）")
    if independence not in INDEPENDENCE_CHOICES:
        raise ValueError(f"复核独立性必须为 {INDEPENDENCE_CHOICES} 之一")
    if method not in {"human", "in_session_blind", "independent_model"}:
        raise ValueError("复核方式必须为 human、in_session_blind 或 independent_model")
    if method == "independent_model" and not model_name.strip():
        raise ValueError("独立大模型复核必须显式提供 --model-name（fail-closed）")
    lower = wilson_lower(k, n)
    if pii_hits > 0:
        verdict = "FAIL（PII/真实信息命中即隔离并重跑门禁）"
    elif k == n and lower >= 0.95:
        verdict = "PASS"
    elif lower >= 0.95:
        verdict = "条件放行（95% Wilson 下界达标但存在不一致，须披露并复审）"
    else:
        verdict = "FAIL（95% Wilson 下界 <0.95，禁止放宽门禁凑数）"
    indep_text = {
        "in_session": "会话内确认（非双人独立复核，须如实标注）",
        "independent": "独立人工复核",
        "independent_model": f"独立大模型盲审（模型：{model_name.strip()}）",
    }[independence]
    _, _, _, fp = load_contracts()
    ledger = json.loads(V2_LEDGER.read_text(encoding="utf-8"))
    summary = {
        "run_id": ledger["run_id"], "source_rows": ledger["gate_1_consistency"]["rows"],
        "sampled": n, "consistent": k, "inconsistent": n - k,
        "wilson_lower_95": round(lower, 6), "pii_hits": pii_hits,
        "reviewer": reviewer.strip(), "independence": independence,
        "method": method, "model_name": model_name.strip() or None,
        "verdict": verdict, "contains_text": False,
        **({"review_note": note.strip()} if note.strip() else {}),
    }
    lines = [
        "# L2 v2 · V2 80 条抽检落账记录",
        "",
        f"> 抽检时间（UTC）：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} ｜ "
        f"来源批次：`{ledger['run_id']}` ｜ 复核表：`workorder_v2_human_review_checklist.md`"
        + (" / `workorder_v2_blind_review_checklist.md`" if method == "independent_model" else ""),
        "> 口径：**P2 合规合成验证域**，非真实生产工单；与新闻标题域不混训、不混算、不复用阈值。",
        "",
        "## 1. 复核结论（逐项显式落账）",
        "",
        "| 项 | 结果 | 判定依据 |",
        "|---|---|---|",
        f"| 抽检规模 | **{k} / {n} 条一致**（不一致 {n - k} 条） | 分层确定性抽样：8 类 × 7 + OOD 10 + Clarify 8 + Adversarial 6 |",
        f"| 95% Wilson 置信下界 | **{lower:.6f}** | `wilson_lower({k}, {n})`；门禁 ≥0.95 |",
        f"| PII / 真实企业信息 | **{pii_hits} 命中** | 门禁要求 0；>0 即隔离并重跑 |",
        f"| 复核人 / 方式 | **{reviewer.strip()}**（{method}） | 由复核人显式确认 |",
        f"| 复核独立性 | **{indep_text}** | 如实标注，非独立第三方复核 |",
        f"| 结论 | **{verdict}** | 一致率下界 + PII 门禁联合判定 |",
        "",
        "## 2. 关联门禁证据",
        "",
        f"- 数据批次：`{ledger['run_id']}`（2000 条，171 簇，三道门禁全 PASS；账本见 `workorder_v2_generation.md`）",
        f"- 契约指纹：`workorder_classes.yaml` = `{fp['contracts']['workorder_classes.yaml']}`；",
        f"  `workorder_synth_templates_v2.yaml` = `{fp['contracts']['workorder_synth_templates_v2.yaml']}`",
        "- 抽检表保持判定前留空形态，本记录为唯一落账真相源；不回填、不改写表内判定列。",
        "",
        "## 3. 边界与后续",
        "",
        "- 本记录证明的是**合成验证域的数据标注质量与合规性**，不等于工单域分类/路由性能。",
        "- 后续阶段（本轮未执行）：V3 簇级原子切分与六项零泄漏审计 → V4 H2 强硬闸版本化重标定 → V5 冻结策略回测；"
        "V4/V5 门禁 PASS 前不报工单域自动派单性能指标。",
        "",
    ]
    if note.strip():
        lines += [
            "## 4. 盲审差异与契约说明",
            "",
            note.strip(),
            "",
            "- 关联证据：`data/workorder/v2/review/blind_tasks.json`（无期望标签任务）、"
            "`data/workorder/v2/review/blind_predictions.jsonl`（盲审判定）、"
            "`data/workorder/v2/review/blind_comparison.json`（逐条比对明细）；复核表不回填。",
            "",
        ]
    return "\n".join(lines), summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 v2 V2 · 80 条分层抽检表与 fail-closed 落账")
    sub = p.add_subparsers(dest="action", required=False)
    chk = sub.add_parser("checklist", help="生成判定列留空的人工抽检表")
    chk.add_argument("--out", type=str, default=str(OUT_CHECKLIST))
    blind = sub.add_parser("blind-checklist", help="生成独立大模型盲审表（不含期望标签）")
    blind.add_argument("--out", type=str, default=str(OUT_BLIND))
    blind.add_argument("--contract-rev", choices=["r1", "r2"], default="r2",
                       help="r1=原版（含规则冲突，仅存档）；r2=修订版（否定/对抗语境除外）")
    cmp = sub.add_parser("compare", help="将独立模型盲审 JSONL 与真值比对（不落账）")
    cmp.add_argument("predictions", type=str, help="盲审输出 JSONL 路径")
    cmp.add_argument("--out", type=str, default="", help="可选：保存比对明细 JSON")
    rec = sub.add_parser("record", help="按显式判定落账（fail-closed）")
    rec.add_argument("--k", type=int, required=True)
    rec.add_argument("--n", type=int, default=SAMPLE_SIZE)
    rec.add_argument("--pii", type=int, required=True)
    rec.add_argument("--reviewer", type=str, required=True)
    rec.add_argument("--independence", choices=INDEPENDENCE_CHOICES, required=True)
    rec.add_argument("--method", choices=["human", "in_session_blind", "independent_model"], default="human")
    rec.add_argument("--model-name", type=str, default="")
    rec.add_argument("--note", type=str, default="", help="可选：差异与契约说明（写入落账）")
    rec.add_argument("--out", type=str, default=str(OUT_RECORD))
    args = p.parse_args(argv)

    rows = load_v2_rows()
    ledger = json.loads(V2_LEDGER.read_text(encoding="utf-8"))
    sampled = collect_checklist_rows(rows)
    if args.action == "blind-checklist":
        text, tasks = render_blind(sampled, ledger, contract_rev=args.contract_rev)
        BLIND_TASKS.parent.mkdir(parents=True, exist_ok=True)
        BLIND_TASKS.write_text(json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(json.dumps({"checklist": str(out), "blind_tasks": str(BLIND_TASKS),
                          "contract_rev": args.contract_rev,
                          "sampled": len(tasks), "contains_expected_labels": False},
                         ensure_ascii=False, indent=2))
        return 0
    if args.action == "compare":
        preds = [json.loads(l) for l in Path(args.predictions).read_text(encoding="utf-8").splitlines() if l.strip()]
        result = compare_blind(preds)
        if args.out:
            out_cmp = Path(args.out)
            out_cmp.parent.mkdir(parents=True, exist_ok=True)
            out_cmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if args.action == "record":
        text, summary = render_record(k=args.k, n=args.n, pii_hits=args.pii,
                                      reviewer=args.reviewer, independence=args.independence,
                                      method=args.method, model_name=args.model_name,
                                      note=args.note)
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(json.dumps({"record": str(out), **summary}, ensure_ascii=False, indent=2))
        return 0 if summary["verdict"] == "PASS" else 1

    out = Path(args.out) if args.action == "checklist" else OUT_CHECKLIST
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_checklist(sampled, ledger), encoding="utf-8")
    print(json.dumps({"checklist": str(out), "sampled": len(sampled), "total": len(rows),
                      "wilson_lower_if_all_consistent": round(wilson_lower(SAMPLE_SIZE, SAMPLE_SIZE), 6)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
