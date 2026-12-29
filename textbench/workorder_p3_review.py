"""L2 v2 · P3-3 80 条分层抽检表、r2 契约盲审表与 fail-closed 落账。

职责：
1. checklist：从 P3 600 条分层确定性抽样 80 条（判定列留空）；
2. blind-checklist：生成不含期望标签/层级的盲审表（沿用 r2 修订后的安全红线条款）；
3. compare：将盲审 JSONL 与真值比对，输出 k/PII/Wilson 与不一致明细，不自动落账；
4. record：显式 k/n/pii/reviewer/independence/method 落账，Wilson <0.95 或缺项 fail-closed。

边界：不推定一致率、不回填抽检表、非独立第三方复核。
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textbench.data import PROJECT_ROOT
from textbench.human_review import wilson_lower
from textbench.workorder_data import load_contracts
from textbench.workorder_review import SAMPLE_SIZE, STRATUM_QUOTAS
from textbench.workorder_v2_review import INDEPENDENCE_CHOICES

P3_DIR = PROJECT_ROOT / "data" / "workorder" / "v3" / "p3"
P3_JSONL = P3_DIR / "enhanced.jsonl"
P3_LEDGER = P3_DIR / "p3_validation.json"
REVIEW_DIR = P3_DIR / "review"
BLIND_TASKS = REVIEW_DIR / "blind_tasks.json"
OUT_CHECKLIST = PROJECT_ROOT / "docs" / "reports" / "workorder_p3_human_review_checklist.md"
OUT_BLIND = PROJECT_ROOT / "docs" / "reports" / "workorder_p3_blind_review_checklist.md"
OUT_RECORD = PROJECT_ROOT / "docs" / "reports" / "workorder_p3_human_review_record.md"


def load_p3_rows(p3_dir: Path = P3_DIR, filename: str = "enhanced.jsonl") -> list[dict[str, Any]]:
    path = p3_dir / filename
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def stratum_of(row: dict[str, Any]) -> str:
    return row["label_id"] if row["tier"] == "id" else row["tier"].upper()


def collect_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """分层确定性抽样：与 v2 同配额（8 类 ×7 + OOD 10 + Clarify 8 + Adv 6）。"""
    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by.setdefault(stratum_of(r), []).append(r)
    sampled: list[dict[str, Any]] = []
    for name, quota in STRATUM_QUOTAS.items():
        pool = sorted(by.get(name, []), key=lambda x: x["uid"])
        if len(pool) < quota:
            raise RuntimeError(f"P3 抽检 fail-closed：层 {name} 仅有 {len(pool)} < {quota}")
        step = max(1, len(pool) // quota)
        sampled.extend(pool[::step][:quota])
    sampled.sort(key=lambda x: x["uid"])
    if len(sampled) != SAMPLE_SIZE:
        raise RuntimeError(f"P3 抽检数 {len(sampled)} != {SAMPLE_SIZE} fail-closed")
    return sampled


def render_checklist(sampled: list[dict[str, Any]], ledger: dict[str, Any],
                     *, suffix: str = "", contract_name: str = "workorder_p3_natural_styles.yaml") -> str:
    classes, _, _, fp = load_contracts()
    names = {c["id"]: c["name"] for c in classes["classes"]}
    names.update({c["id"]: c["name"] for c in classes["non_id_labels"]})
    mix = ledger["gate_1_consistency"].get("mix_ratio")
    mix_desc = (f"混入比 **{mix:.4f}**（上限 0.30）" if mix is not None
                else "全量 eval 侧独立簇（不适用 train 混入比）")
    lines = [
        f"# L2 v2 · P3 80 条分层抽检表{suffix.upper()}（判定前留空）",
        "",
        f"> 来源：`{ledger['run_id']}` ｜ 样本：**{len(sampled)} / {ledger['gate_1_consistency']['rows']}** 条 ｜ "
        + mix_desc,
        "> 口径：P3 会话内 LLM 自然度增强的合规合成验证域，非真实生产工单；判定列**一律留空**，"
        "落账结论见 `workorder_p3_human_review_record.md`（本表不回填）。",
        f"> 统计要求：80/80 全一致时 95% Wilson 下界 = **{wilson_lower(SAMPLE_SIZE, SAMPLE_SIZE):.4f}**（≥0.95）。",
        "",
        "| # | uid | template_id | 层级 | 标注类目 | 文本 | 标签一致性判定 | PII/真实信息判定 | 复核人 | 复核日期 |",
        "|---:|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(sampled, 1):
        label = f"{r['label_id']}（{names.get(r['label_id'], '')}）"
        lines.append(f"| {i} | `{r['uid']}` | {r['template_id']} | {r['tier']} | {label} | "
                     f"{r['text'].replace('|', '｜')} |  |  |  |  |")
    lines += ["", f"契约指纹：`{contract_name}` = `{ledger['contract_fingerprints'].get(contract_name, fp['contracts'].get(contract_name, ''))}`", ""]
    return "\n".join(lines) + "\n"


def render_blind(sampled: list[dict[str, Any]], ledger: dict[str, Any],
                 *, suffix: str = "", contract_name: str = "workorder_p3_natural_styles.yaml",
                 p3_dir: Path = P3_DIR) -> tuple[str, list[dict[str, str]]]:
    classes, _, _, fp = load_contracts()
    tasks = [{"uid": r["uid"], "text": r["text"]} for r in sampled]
    lines = [
        f"# L2 v2 · P3 80 条盲审复核表{suffix.upper()}（r2 契约，不含期望标签）",
        "",
        f"> 来源：`{ledger['run_id']}` ｜ 样本：**{len(sampled)}** 条 ｜ 任务文件：`{(p3_dir / 'review' / 'blind_tasks.json').as_posix()}`",
        "> **盲审纪律**：本表不含期望 `label_id / tier / template_id`；仅依据下方类目契约与文本逐条判定，"
        "输出 JSONL（每行 `{\"uid\": \"...\", \"label_id\": \"...\", \"pii_hit\": false}`），不得读取抽检表与生成账本标签列。",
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
        "- 安全红线（r2 修订）：命中「" + "、".join(classes["safety_hard_rule"]["keywords"]) +
        "」**且文本描述当前实际发生的安全隐患/风险**时视为 `SAFETY_HAZARD`；"
        "**否定语境、历史/培训内容引用、对抗诱导及明确说明本次事件不构成安全隐患的情形除外，此类按对抗诱导判 `AMBIGUOUS`**。",
        "- PII 判定：含手机号、身份证、真实企业/客户/人员/设备编号即 `pii_hit=true`。",
        "",
        "## 盲审任务（判定列留空）",
        "",
        "| # | uid | 文本 | 判定 label_id | pii_hit |",
        "|---:|---|---|---|---|",
    ]
    for i, t in enumerate(tasks, 1):
        lines.append(f"| {i} | `{t['uid']}` | {t['text'].replace('|', '｜')} |  |  |")
    lines += ["", f"契约指纹：`{contract_name}` = `{ledger['contract_fingerprints'].get(contract_name, fp['contracts'].get(contract_name, ''))}`", ""]
    return "\n".join(lines) + "\n", tasks


def render_independent_checklist(sampled: list[dict[str, Any]], ledger: dict[str, Any],
                                 *, suffix: str = "",
                                 contract_name: str = "workorder_p3_natural_styles.yaml",
                                 p3_dir: Path = P3_DIR,
                                 seed: int = 20261229) -> tuple[str, list[dict[str, str]]]:
    """打乱顺序的独立复核表：仅 uid+文本+r2 契约，不含期望标签/层级/簇信息。"""
    blind_text, _ = render_blind(sampled, ledger, suffix=suffix,
                                 contract_name=contract_name, p3_dir=p3_dir)
    header = blind_text.split("## 盲审任务（判定列留空）")[0].rstrip()
    header = header.replace("80 条盲审复核表", "80 条独立复核表")
    header = header.replace("**盲审纪律**", "**独立复核纪律**")
    header = header.replace("blind_tasks.json", "independent_tasks.json")
    tasks = [{"uid": r["uid"], "text": r["text"]} for r in sampled]
    shuffled = random.Random(seed).sample(tasks, len(tasks))
    lines = [
        header,
        "",
        "> **独立性要求**：本表由句式库撰写主体之外的独立复核人判定；判定列留空，"
        "输出 JSONL（每行 `{\"uid\": \"...\", \"label_id\": \"...\", \"pii_hit\": false}`），"
        "不得读取抽检表、生成账本标签列或既有盲审预测。任务顺序已按固定种子打乱，避免簇序锚定。",
        "",
        "## 独立复核任务（判定列留空）",
        "",
        "| # | uid | 文本 | 判定 label_id | pii_hit |",
        "|---:|---|---|---|---|",
    ]
    for i, t in enumerate(shuffled, 1):
        lines.append(f"| {i} | `{t['uid']}` | {t['text'].replace('|', '｜')} |  |  |")
    lines += ["", f"契约指纹：`{contract_name}` = `{ledger['contract_fingerprints'].get(contract_name, '')}`", ""]
    return "\n".join(lines) + "\n", shuffled


def compare_blind(predictions: list[dict[str, Any]], p3_dir: Path = P3_DIR,
                  filename: str = "enhanced.jsonl") -> dict[str, Any]:
    sampled = collect_rows(load_p3_rows(p3_dir, filename))
    truth = {r["uid"]: r for r in sampled}
    pred_by_uid = {str(p["uid"]): p for p in predictions}
    missing = sorted(set(truth) - set(pred_by_uid))
    extra = sorted(set(pred_by_uid) - set(truth))
    inconsistent = []
    pii_hits = sum(1 for p in pred_by_uid.values() if bool(p.get("pii_hit", False)))
    for uid, p in pred_by_uid.items():
        if uid in truth and str(p.get("label_id", "")).strip() != truth[uid]["label_id"]:
            inconsistent.append({"uid": uid, "expected": truth[uid]["label_id"],
                                 "predicted": p.get("label_id"), "text": truth[uid]["text"]})
    k = len(sampled) - len(inconsistent) - len(missing)
    return {"n": len(sampled), "consistent": k, "inconsistent": len(inconsistent) + len(missing),
            "wilson_lower_95": round(wilson_lower(k, len(sampled)), 6),
            "pii_hits": pii_hits, "missing_uids": missing, "extra_uids": extra,
            "inconsistent_items": inconsistent,
            "note": "仅为比对结果，须由复核人通过 record 子命令显式落账"}


def render_record(*, k: int, n: int, pii_hits: int, reviewer: str,
                  independence: str, method: str, model_name: str,
                  note: str = "", p3_dir: Path = P3_DIR, suffix: str = "",
                  ledger_path: Path | None = None) -> tuple[str, dict[str, Any]]:
    if n != SAMPLE_SIZE or not (0 <= k <= n) or pii_hits < 0 or not reviewer.strip():
        raise ValueError("P3 落账参数越界或缺复核人（fail-closed）")
    if independence not in INDEPENDENCE_CHOICES:
        raise ValueError("复核独立性声明非法（fail-closed）")
    if method not in {"human", "in_session_blind", "independent_model"}:
        raise ValueError("复核方式非法（fail-closed）")
    if method == "independent_model" and not model_name.strip():
        raise ValueError("独立大模型复核必须提供 --model-name（fail-closed）")
    lower = wilson_lower(k, n)
    if pii_hits > 0:
        verdict = "FAIL（PII/真实信息命中即隔离并重跑）"
    elif k == n and lower >= 0.95:
        verdict = "PASS"
    elif lower >= 0.95:
        verdict = "条件放行（Wilson 下界达标但存在不一致）"
    else:
        verdict = "FAIL（95% Wilson 下界 <0.95，禁止放宽门禁凑数）"
    ledger = json.loads((ledger_path or (p3_dir / "p3_validation.json")).read_text(encoding="utf-8"))
    _, _, _, fp = load_contracts()
    contract_name = ("workorder_p4_sim_eval.yaml" if "workorder_p4_sim_eval.yaml" in ledger["contract_fingerprints"]
                     else ("workorder_p3_natural_styles_v2.yaml" if suffix
                           else "workorder_p3_natural_styles.yaml"))
    contract_sha = ledger["contract_fingerprints"].get(
        contract_name, fp["contracts"].get(contract_name, ""))
    summary = {"run_id": ledger["run_id"], "sampled": n, "consistent": k,
               "wilson_lower_95": round(lower, 6), "pii_hits": pii_hits,
               "reviewer": reviewer.strip(), "independence": independence,
               "method": method, "verdict": verdict, "contains_text": False}
    lines = [
        f"# L2 v2 · P3 80 条抽检落账记录{suffix.upper()}",
        "",
        f"> 抽检时间（UTC）：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} ｜ "
        f"来源批次：`{ledger['run_id']}` ｜ 复核表：`workorder_p3{suffix}_blind_review_checklist.md`",
        "> 口径：P3 会话内 LLM 自然度增强的**合规合成验证域**，非真实生产工单；与新闻域不混算、不复用阈值。",
        "",
        "| 项 | 结果 |",
        "|---|---|",
        f"| 抽检规模 | **{k} / {n} 条一致**（不一致 {n - k} 条） |",
        f"| 95% Wilson 置信下界 | **{lower:.6f}**（门禁 ≥0.95） |",
        f"| PII / 真实企业信息 | **{pii_hits} 命中** |",
        f"| 复核人 / 方式 | **{reviewer.strip()}**（{method}） |",
        f"| 复核独立性 | **{independence}**（非独立第三方复核） |",
        f"| 结论 | **{verdict}** |",
        "",
        f"- 门禁：`{ledger['overall_status']}`；"
        + (f"混入比 `{ledger['gate_1_consistency']['mix_ratio']}`（≤0.30）；"
           if "mix_ratio" in ledger["gate_1_consistency"] else "全量 eval 侧独立簇；")
        + f"最大 3-gram Jaccard `{ledger['gate_2_collision'].get('max_jaccard_vs_p2', ledger['gate_2_collision'].get('max_jaccard_vs_base'))}`（≤0.55）",
        f"- 契约指纹：`{contract_name}` = `{contract_sha}`",
        "- 抽检表保持判定前留空形态，本记录为唯一落账真相源；不回填。",
        "",
    ]
    if note.strip():
        lines += ["## 说明", "", note.strip(), ""]
    return "\n".join(lines), summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 v2 · P3 80 条抽检与 fail-closed 落账")
    p.add_argument("--p3-dir", type=str, default="")
    p.add_argument("--suffix", type=str, default="")
    p.add_argument("--prefix", type=str, default="workorder_p3")
    p.add_argument("--ledger-file", type=str, default="")
    p.add_argument("--rows-file", type=str, default="enhanced.jsonl")
    sub = p.add_subparsers(dest="action", required=False)
    sub.add_parser("checklist", help="生成人工抽检留空表")
    sub.add_parser("blind-checklist", help="生成 r2 契约盲审表")
    sub.add_parser("independent-checklist", help="生成打乱顺序的独立复核表（不含期望标签）")
    cmp = sub.add_parser("compare", help="比对盲审 JSONL（不落账）")
    cmp.add_argument("predictions", type=str)
    cmp.add_argument("--out", type=str, default="")
    rec = sub.add_parser("record", help="显式落账（fail-closed）")
    rec.add_argument("--k", type=int, required=True)
    rec.add_argument("--n", type=int, default=SAMPLE_SIZE)
    rec.add_argument("--pii", type=int, required=True)
    rec.add_argument("--reviewer", type=str, required=True)
    rec.add_argument("--independence", choices=INDEPENDENCE_CHOICES, required=True)
    rec.add_argument("--method", choices=["human", "in_session_blind", "independent_model"], default="human")
    rec.add_argument("--model-name", type=str, default="")
    rec.add_argument("--note", type=str, default="")
    rec.add_argument("--out-file", type=str, default="", help="独立落账文件路径（默认不覆盖既有落账）")
    args = p.parse_args(argv)
    p3_dir = Path(args.p3_dir) if args.p3_dir else P3_DIR
    suffix = args.suffix
    prefix = args.prefix
    ledger_path = Path(args.ledger_file) if args.ledger_file else (p3_dir / "p3_validation.json")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    contract_name = ("workorder_p4_sim_eval.yaml" if "workorder_p4_sim_eval.yaml" in ledger["contract_fingerprints"]
                     else ("workorder_p3_natural_styles_v2.yaml" if suffix else "workorder_p3_natural_styles.yaml"))
    review_dir = p3_dir / "review"
    blind_tasks = review_dir / "blind_tasks.json"
    out_checklist = PROJECT_ROOT / "docs" / "reports" / f"{prefix}{suffix}_human_review_checklist.md"
    out_blind = PROJECT_ROOT / "docs" / "reports" / f"{prefix}{suffix}_blind_review_checklist.md"
    out_record = PROJECT_ROOT / "docs" / "reports" / f"{prefix}{suffix}_human_review_record.md"
    sampled = collect_rows(load_p3_rows(p3_dir, args.rows_file))
    if args.action == "blind-checklist":
        text, tasks = render_blind(sampled, ledger, suffix=suffix, contract_name=contract_name,
                                   p3_dir=p3_dir)
        review_dir.mkdir(parents=True, exist_ok=True)
        blind_tasks.write_text(json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        out_blind.write_text(text, encoding="utf-8")
        print(json.dumps({"checklist": str(out_blind), "sampled": len(tasks),
                          "contains_expected_labels": False}, ensure_ascii=False, indent=2))
        return 0
    if args.action == "independent-checklist":
        text, tasks = render_independent_checklist(sampled, ledger, suffix=suffix,
                                                   contract_name=contract_name, p3_dir=p3_dir)
        review_dir.mkdir(parents=True, exist_ok=True)
        (review_dir / "independent_tasks.json").write_text(
            json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        out_independent = PROJECT_ROOT / "docs" / "reports" / f"{prefix}{suffix}_independent_review_checklist.md"
        out_independent.write_text(text, encoding="utf-8")
        print(json.dumps({"checklist": str(out_independent),
                          "tasks": str(review_dir / "independent_tasks.json"),
                          "sampled": len(tasks), "contains_expected_labels": False,
                          "shuffled": True}, ensure_ascii=False, indent=2))
        return 0
    if args.action == "compare":
        preds = [json.loads(l) for l in Path(args.predictions).read_text(encoding="utf-8").splitlines() if l.strip()]
        res = compare_blind(preds, p3_dir, args.rows_file)
        if args.out:
            Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    if args.action == "record":
        text, summary = render_record(k=args.k, n=args.n, pii_hits=args.pii,
                                      reviewer=args.reviewer, independence=args.independence,
                                      method=args.method, model_name=args.model_name, note=args.note,
                                      p3_dir=p3_dir, suffix=suffix, ledger_path=ledger_path)
        target = Path(args.out_file) if args.out_file else out_record
        target.write_text(text, encoding="utf-8")
        print(json.dumps({"record": str(target), **summary}, ensure_ascii=False, indent=2))
        return 0 if summary["verdict"] == "PASS" else 1
    out_checklist.write_text(render_checklist(sampled, ledger, suffix=suffix,
                                              contract_name=contract_name), encoding="utf-8")
    print(json.dumps({"checklist": str(out_checklist), "sampled": len(sampled),
                      "wilson_if_all_consistent": round(wilson_lower(SAMPLE_SIZE, SAMPLE_SIZE), 6)},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
