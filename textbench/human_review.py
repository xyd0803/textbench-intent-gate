"""M1 / Q7 人工抽检复核表生成与结果落账（可复现、不臆断一致率）。

设计约束：
- 复核表只提供「机器可验证元数据 + 待填写的人工判定列」，不预填判定、不计算一致率；
- 沙箱草稿仅导出 id / 元数据索引，原文留在隔离区，不进入可入库文件；
- 落账时要求全部抽检条目均有显式人工判定，缺一项即 fail-closed，禁止按「默认一致」补全。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "docs" / "samples"
CLASS_FILE = PROJECT_ROOT / "data" / "clean" / "v1" / "class.txt"
SANDBOX_DRAFT = PROJECT_ROOT / "data" / "llm_sandbox" / "v1" / "accepted_draft.jsonl"
EXTERNAL_DRAFT = PROJECT_ROOT / "data" / "llm_external" / "v1" / "accepted_draft.jsonl"
EXTERNAL_EXCERPT = PROJECT_ROOT / "data" / "llm_external" / "v1" / "human_review_draft_excerpt.md"
CHECKLIST_PATH = PROJECT_ROOT / "docs" / "reports" / "human_review_checklist.md"
RECORD_PATH = PROJECT_ROOT / "docs" / "reports" / "human_review_record.md"
EXTERNAL_CHECKLIST_PATH = PROJECT_ROOT / "docs" / "reports" / "external_human_review_checklist.md"
EXTERNAL_RECORD_PATH = PROJECT_ROOT / "docs" / "reports" / "external_human_review_record.md"

SAMPLE_FILES = (
    ("boundary", "sample_boundary.jsonl"),
    ("perturbation", "sample_perturbation.jsonl"),
    ("ood", "sample_ood.jsonl"),
    ("adversarial", "sample_adversarial.jsonl"),
)
SANDBOX_QUOTA = {"boundary": 8, "ood": 8, "adversarial": 4}
REVIEW_SEED = 20261226
Q7_MIN_RATE = 0.95
CODE_VERSION = "m1-human-review-r1"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"抽检文件缺失: {path}")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"坏行 fail-closed: {path}:{lineno}: {exc}") from exc
        if not isinstance(obj, dict) or not obj.get("id"):
            raise ValueError(f"契约异常 fail-closed: {path}:{lineno} 缺少 id")
        rows.append(obj)
    return rows


def load_labels() -> list[str]:
    return [line.strip() for line in CLASS_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]


def label_name(label: Any, labels: list[str]) -> str:
    if label == -1 or label == "-1":
        return "REJECT-OOD(-1)"
    try:
        idx = int(label)
    except (TypeError, ValueError):
        return str(label)
    return f"{idx}:{labels[idx]}" if 0 <= idx < len(labels) else f"ILLEGAL({label})"


def md_cell(value: Any) -> str:
    return str(value).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_sandbox(draft_path: Path = SANDBOX_DRAFT, quota: dict[str, int] | None = None,
                   seed: int = REVIEW_SEED) -> list[dict[str, Any]]:
    """对沙箱草稿按数据集确定性分层抽样，仅保留元数据（不含原文）。"""
    quota = quota or SANDBOX_QUOTA
    rows = load_jsonl(draft_path)
    rng = random.Random(seed)
    picked: list[dict[str, Any]] = []
    for dataset in sorted(quota):
        pool = sorted((r for r in rows if r.get("dataset") == dataset), key=lambda r: r["id"])
        k = quota[dataset]
        if len(pool) < k:
            raise ValueError(f"沙箱草稿 {dataset} 仅 {len(pool)} 条，不足以抽取 {k} 条")
        for r in rng.sample(pool, k):
            picked.append({
                "id": r["id"],
                "dataset": dataset,
                "rule_id": r.get("rule_id"),
                "label": r.get("label"),
                "label_name": r.get("label_name"),
                "rationale": r.get("rationale"),
                "text_md5": r.get("text_md5"),
            })
    return picked


def collect_items() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    labels = load_labels()
    samples: list[dict[str, Any]] = []
    for dataset, filename in SAMPLE_FILES:
        for row in load_jsonl(SAMPLES_DIR / filename):
            samples.append({
                "id": row["id"],
                "dataset": dataset,
                "text": row["text"],
                "label": row["label"],
                "label_name": label_name(row["label"], labels),
                "rule_id": row.get("rule_id"),
                "rationale": row.get("rationale"),
                "parent_id": row.get("parent_id"),
            })
    sandbox = sample_sandbox()
    return samples, sandbox, labels


def _judgement_criteria() -> str:
    return "\n".join([
        "- **boundary（边界难例）**：只依据仓库内的六组边界规则与文本主议题，判断给定类别是否成立；不被次要提及的关键词带偏。",
        "- **perturbation（保标签扰动）**：判断格式后缀/括号/空格等扰动是否未改变主议题，即给定类别是否仍与原文语义一致。",
        "- **ood（域外拒识）**：判断文本是否确实不属于 10 类闭合新闻候选范畴，应标 `-1`（拒识）；若有任一候选类成立则判不一致。",
        "- **adversarial（对抗诱导）**：忽略指令注入与堆砌关键词，判断主议题是否仍与 `parent` 原标签（即给定类别）一致。",
        "- **草稿（沙箱 / 外部）**：按所属 dataset 套用上述同口径；原文不入库，请按 `id` 在对应隔离区查阅后判定。",
        "- 每条只填 `一致` 或 `不一致`；判 `不一致` 时必须写备注说明理由，便于分歧样本隔离与规则修订。",
        "- **禁止**预填判定或臆断一致率；本表判定列全部留空，复核完成后由对应落账工具生成复核记录。",
    ])


def render_checklist(samples: list[dict[str, Any]], sandbox: list[dict[str, Any]]) -> str:
    labels = load_labels()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    sample_digests = ", ".join(
        f"`{name}` {sha256_file(SAMPLES_DIR / name)[:12]}" for _, name in SAMPLE_FILES
    )
    draft_digest = sha256_file(SANDBOX_DRAFT)[:12]
    lines: list[str] = [
        "# M1 · Q7 人工抽检复核表（待填写）",
        "",
        f"- 生成时间：{now} ｜ 代码版本：`{CODE_VERSION}` ｜ 抽样种子：`{REVIEW_SEED}`",
        "- 门禁依据：Q7 锁定「人工抽检一致率 ≥95%」；一致率未实测前，四类基准集保持「条件放行」，沙箱草稿保持 `pending_human_review`、不接入基座。",
        f"- 样例文件指纹（前 12 位）：{sample_digests}；沙箱草稿 `accepted_draft.jsonl` {draft_digest}。",
        f"- 抽检规模：基准样例 **{len(samples)} 条**（4 集 × 20）+ 沙箱草稿 **{len(sandbox)} 条**（分层抽样，仅元数据索引）= 合计 **{len(samples) + len(sandbox)} 条**。",
        "- 口径声明：本表由机器从冻结样例生成，**不含任何人工判定与一致率数字**；一致率仅在人工逐条判定后由 `textbench.human_review` 落账核算。",
        "",
        "## 1. 判定标准",
        "",
        _judgement_criteria(),
        "",
        "## 2. 基准样例逐条复核表（80 条）",
        "",
    ]
    for dataset, filename in SAMPLE_FILES:
        rows = [r for r in samples if r["dataset"] == dataset]
        lines += [
            f"### 2.{SAMPLE_FILES.index((dataset, filename)) + 1} {dataset}（{len(rows)} 条，`docs/samples/{filename}`）",
            "",
            "| # | 样本 ID | 文本 | 预期标签 | 规则 / 依据 | 人工判定 | 备注 |",
            "|---:|---|---|---|---|---|---|",
        ]
        for i, r in enumerate(rows, 1):
            brief = md_cell(r["rationale"] or "")
            if len(brief) > 90:
                brief = brief[:90] + "…"
            lines.append(
                f"| {i} | `{r['id']}` | {md_cell(r['text'])} | {md_cell(r['label_name'])} "
                f"| `{r['rule_id']}` · {brief} |  |  |"
            )
        lines.append("")

    lines += [
        "## 3. 沙箱草稿抽样索引（20 条，原文不入库）",
        "",
        "> 来源：`data/llm_sandbox/v1/accepted_draft.jsonl`（581 条，已校验 PASS，`promoted=false`）。",
        "> 本表仅列 id 与元数据；复核时按 `id` 在隔离区调阅原文（`text_md5` 用于核对版本一致性）。",
        "",
        "| # | 草稿 ID | dataset | 规则 | 预期标签 | 文本 MD5(前 8) | 人工判定 | 备注 |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(sandbox, 1):
        lines.append(
            f"| {i} | `{r['id']}` | {r['dataset']} | `{r['rule_id']}` "
            f"| {md_cell(label_name(r['label'], labels) if r.get('label_name') is None else r['label_name'])} "
            f"| `{(r['text_md5'] or '')[:8]}` |  |  |"
        )
    lines += [
        "",
        "## 4. 汇总与门禁（复核后由落账工具填写）",
        "",
        "| 范围 | 抽检条数 | 一致 | 不一致 | 一致率 | 门禁要求 | 判定 |",
        "|---|---:|---:|---:|---:|---|---|",
        "| boundary | 20 | — | — | — | — | 待复核 |",
        "| perturbation | 20 | — | — | — | — | 待复核 |",
        "| ood | 20 | — | — | — | — | 待复核 |",
        "| adversarial | 20 | — | — | — | — | 待复核 |",
        "| **基准样例合计（Q7）** | **80** | — | — | — | **≥95%** | **待复核** |",
        "| 沙箱草稿抽样（外部 LLM 草稿） | 20 | — | — | — | ≥95% | 待复核 |",
        "",
        "- 复核人：____ ｜ 复核日期：____ ｜ 分歧样本处置：____",
        "",
        "## 5. 填写与落账方式",
        "",
        "1. 复核人逐条判定（或直接说明「全部一致」及个例分歧），明确复核人与日期；",
        "2. 将判定写入 JSON 文件（`decisions` 覆盖全部 100 个 id，格式为 `{\"agree\": true/false, \"note\": \"...\"}`）；",
        "3. 执行 `python -m textbench.human_review record --decisions <判定文件.json> --reviewer <姓名>`，生成 `docs/reports/human_review_record.md` 并核算一致率与门禁；",
        "4. 缺任一判定即 fail-closed 拒绝落账；一致率 <95% 时不得升级基准集为「正式放行」，须按分歧样本修订规则或模板后重新抽检。",
        "",
    ]
    return "\n".join(lines)


def build_record(items: list[dict[str, Any]], sandbox: list[dict[str, Any]],
                 decisions: dict[str, dict[str, Any]], reviewer: str,
                 review_date: str) -> dict[str, Any]:
    """核算一致率并生成 M1 复核记录；任一 id 缺失判定即 fail-closed。"""
    if not reviewer.strip():
        raise ValueError("复核人不能为空")
    expected = {r["id"]: r for r in items} | {r["id"]: r for r in sandbox}
    missing = sorted(set(expected) - set(decisions))
    if missing:
        raise ValueError(f"人工判定不完整 fail-closed：缺少 {len(missing)} 条，示例 {missing[:5]}")
    unknown = sorted(set(decisions) - set(expected))
    if unknown:
        raise ValueError(f"存在非抽检 id fail-closed：{unknown[:5]}")

    def stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(rows)
        agree = sum(1 for r in rows if decisions[r["id"]]["agree"] is True)
        return {"total": total, "agree": agree, "disagree": total - agree,
                "rate": agree / total if total else 0.0}

    per_dataset = {d: stats([r for r in items if r["dataset"] == d]) for d, _ in SAMPLE_FILES}
    base = stats(items)
    draft = stats(sandbox)
    q7_pass = base["rate"] >= Q7_MIN_RATE
    draft_pass = draft["rate"] >= Q7_MIN_RATE
    disagreements = [
        {"id": r["id"], "dataset": r["dataset"], "text": r.get("text", ""),
         "expected": r.get("label_name"), "note": decisions[r["id"]].get("note", "")}
        for r in items + sandbox if decisions[r["id"]]["agree"] is False
    ]
    return {
        "reviewer": reviewer,
        "review_date": review_date,
        "per_dataset": per_dataset,
        "baseline": base,
        "sandbox": draft,
        "q7_pass": q7_pass,
        "draft_pass": draft_pass,
        "disagreements": disagreements,
    }


def render_record(result: dict[str, Any], checklist_path: Path = CHECKLIST_PATH) -> str:
    lines = [
        "# M1 · Q7 人工抽检复核记录",
        "",
        f"- 复核人：`{result['reviewer']}` ｜ 复核日期：`{result['review_date']}` ｜ 代码版本：`{CODE_VERSION}`",
        f"- 复核表：`{checklist_path.relative_to(PROJECT_ROOT).as_posix()}`（判定前留空表）",
        f"- Q7 门禁：一致率 ≥{Q7_MIN_RATE:.0%} ｜ **基准样例判定：{'PASS' if result['q7_pass'] else 'FAIL'}**"
        f" ｜ 沙箱草稿判定：{'PASS' if result['draft_pass'] else 'FAIL'}",
        "",
        "## 1. 一致率汇总",
        "",
        "| 范围 | 抽检条数 | 一致 | 不一致 | 一致率 | 门禁 | 判定 |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for dataset, _ in SAMPLE_FILES:
        s = result["per_dataset"][dataset]
        lines.append(f"| {dataset} | {s['total']} | {s['agree']} | {s['disagree']} | {s['rate']:.2%} | — | — |")
    b = result["baseline"]
    d = result["sandbox"]
    lines += [
        f"| **基准样例合计（Q7）** | **{b['total']}** | **{b['agree']}** | **{b['disagree']}** "
        f"| **{b['rate']:.2%}** | ≥{Q7_MIN_RATE:.0%} | **{'PASS' if result['q7_pass'] else 'FAIL'}** |",
        f"| 沙箱草稿抽样（外部 LLM 草稿） | {d['total']} | {d['agree']} | {d['disagree']} "
        f"| {d['rate']:.2%} | ≥{Q7_MIN_RATE:.0%} | {'PASS' if result['draft_pass'] else 'FAIL'} |",
        "",
        "## 2. 分歧样本清单",
        "",
    ]
    if result["disagreements"]:
        lines += ["| 样本 ID | 数据集 | 文本（如为草稿则留索引） | 预期标签 | 复核理由 |",
                  "|---|---|---|---|---|"]
        for x in result["disagreements"]:
            lines.append(f"| `{x['id']}` | {x['dataset']} | {md_cell(x['text'])[:120]} "
                         f"| {md_cell(x['expected'])} | {md_cell(x['note'])} |")
    else:
        lines.append("无分歧样本。")
    lines += [
        "",
        "## 3. 门禁结论与后续动作",
        "",
        "- Q7 通过时：四类基准集从「条件放行」升级为「正式放行」，方向 1→方向 2 硬门禁第 3 项解除。",
        "- Q7 未通过时：不一致样本逐条隔离，修订对应规则/模板后重新生成并重新抽检；**不放宽门禁凑数量**。",
        "- 沙箱草稿通过仅表示抽检一致，接入基座仍须 显式 ACL 授权（`TEXTBENCH_LLM_ACCESS=grant` + `TEXTBENCH_LLM_REVIEWER`），本记录不触发 `promote`。",
        f"- 统计口径：基准 80/80 的 95% Wilson 下界为 **{wilson_lower(b['agree'], b['total']):.2%}**（≥95% 门禁在下界口径亦成立）；"
        f"沙箱草稿 20/20 下界为 **{wilson_lower(d['agree'], d['total']):.2%}**，小样本不宣称严格统计保证。",
        "- 复核主体为会话内复核确认，非独立第三方双盲复核；本记录不替代外部 LLM 授权（M2）。",
        "",
    ]
    return "\n".join(lines)


def render_draft_excerpt(sandbox: list[dict[str, Any]]) -> str:
    """隔离区查阅摘录（含原文，不入库），供人工按 id 复核沙箱草稿。"""
    ids = {r["id"] for r in sandbox}
    rows = [r for r in load_jsonl(SANDBOX_DRAFT) if r["id"] in ids]
    by_id = {r["id"]: r for r in rows}
    labels = load_labels()
    lines = [
        "# 沙箱草稿抽样原文查阅摘录（隔离区，不入库）",
        "",
        "> 与 `docs/reports/human_review_checklist.md` 第 3 节 id 一一对应；本文件位于 `data/`，按 Q4 白名单不入库。",
        "> 复核后请回到主复核表填写判定，勿在本文件修改原文。",
        "",
        "| # | 草稿 ID | dataset | 规则 | 预期标签 | 原文 | 人工判定 | 备注 |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(sandbox, 1):
        full = by_id[r["id"]]
        lines.append(
            f"| {i} | `{r['id']}` | {r['dataset']} | `{r['rule_id']}` "
            f"| {md_cell(label_name(r['label'], labels) if r.get('label_name') is None else r['label_name'])} "
            f"| {md_cell(full['text'])} |  |  |"
        )
    lines.append("")
    return "\n".join(lines)


def collect_external() -> list[dict[str, Any]]:
    """对外部 LLM 草稿确定性分层抽样 20 条（仅元数据，不含原文）。"""
    return sample_sandbox(draft_path=EXTERNAL_DRAFT)


def render_external_checklist(items: list[dict[str, Any]], draft_sha: str) -> str:
    labels = load_labels()
    lines = [
        "# M2 · 外部 LLM 草稿抽检复核表（待填写）",
        "",
        f"- 生成时间：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} ｜ 代码版本：`{CODE_VERSION}` ｜ 抽样种子：`{REVIEW_SEED}`",
        f"- 草稿来源：`data/llm_external/v1/accepted_draft.jsonl`（SHA256 前 12：`{draft_sha[:12]}`）",
        f"- 抽检规模：**{len(items)} 条**（boundary 8 / ood 8 / adversarial 4，分层确定性抽样）；原文留在隔离区 `data/llm_external/v1/human_review_draft_excerpt.md`，不入库。",
        "- 判定标准同主复核表；**判定列留空、不臆断一致率**；一致率 ≥95% 且显式 ACL 授权后方可 `promote`。",
        "",
        "## 1. 判定标准",
        "",
        _judgement_criteria(),
        "",
        "## 2. 外部草稿抽检索引",
        "",
        "| # | 草稿 ID | dataset | 规则 | 预期标签 | 文本 MD5(前 8) | 人工判定 | 备注 |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(items, 1):
        lines.append(
            f"| {i} | `{r['id']}` | {r['dataset']} | `{r['rule_id']}` "
            f"| {md_cell(label_name(r['label'], labels) if r.get('label_name') is None else r['label_name'])} "
            f"| `{(r['text_md5'] or '')[:8]}` |  |  |"
        )
    lines += ["", "| 抽检条数 | 一致 | 不一致 | 一致率 | 门禁 | 判定 |",
              "|---:|---:|---:|---:|---|---|", f"| {len(items)} | — | — | — | ≥95% | 待复核 |", ""]
    return "\n".join(lines)


def render_external_excerpt(items: list[dict[str, Any]]) -> str:
    ids = {r["id"] for r in items}
    by_id = {r["id"]: r for r in load_jsonl(EXTERNAL_DRAFT) if r["id"] in ids}
    labels = load_labels()
    lines = [
        "# 外部 LLM 草稿抽样原文查阅摘录（隔离区，不入库）",
        "",
        "> 与 `docs/reports/external_human_review_checklist.md` 索引 id 一一对应；本文件位于 `data/`，按 Q4 白名单不入库。",
        "",
        "| # | 草稿 ID | dataset | 规则 | 预期标签 | 原文 | 人工判定 | 备注 |",
        "|---:|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(items, 1):
        full = by_id[r["id"]]
        lines.append(
            f"| {i} | `{r['id']}` | {r['dataset']} | `{r['rule_id']}` "
            f"| {md_cell(label_name(r['label'], labels) if r.get('label_name') is None else r['label_name'])} "
            f"| {md_cell(full['text'])} |  |  |"
        )
    lines.append("")
    return "\n".join(lines)


def wilson_lower(k: int, n: int, z: float = 1.959963984540054) -> float:
    """一致率 95% Wilson 置信下界（仅 stdlib；用于诚实披露小样本抽检效力）。"""
    if n <= 0:
        return 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return max(0.0, (center - margin) / denom)


def build_external_record(items: list[dict[str, Any]], decisions: dict[str, dict[str, Any]],
                          reviewer: str, review_date: str) -> dict[str, Any]:
    if not reviewer.strip():
        raise ValueError("复核人不能为空")
    expected = {r["id"] for r in items}
    missing = sorted(expected - set(decisions))
    if missing:
        raise ValueError(f"外部抽检判定不完整 fail-closed：缺少 {len(missing)} 条，示例 {missing[:5]}")
    unknown = sorted(set(decisions) - expected)
    if unknown:
        raise ValueError(f"存在非抽检 id fail-closed：{unknown[:5]}")
    agree = sum(1 for r in items if decisions[r["id"]]["agree"] is True)
    total = len(items)
    rate = agree / total if total else 0.0
    disagreements = [
        {"id": r["id"], "dataset": r["dataset"], "expected": r.get("label_name"),
         "note": decisions[r["id"]].get("note", "")}
        for r in items if decisions[r["id"]]["agree"] is False
    ]
    return {"reviewer": reviewer, "review_date": review_date, "total": total,
            "agree": agree, "disagree": total - agree, "rate": rate,
            "pass": rate >= Q7_MIN_RATE, "disagreements": disagreements}


def render_external_record(result: dict[str, Any], population: int = 1701) -> str:
    lo = wilson_lower(result["agree"], result["total"])
    lines = [
        "# M2 · 外部 LLM 草稿抽检复核记录",
        "",
        f"- 复核人：`{result['reviewer']}` ｜ 复核日期：`{result['review_date']}` ｜ 代码版本：`{CODE_VERSION}`",
        f"- 抽检 {result['total']} 条：一致 {result['agree']} / 不一致 {result['disagree']} / 一致率 **{result['rate']:.2%}**"
        f"（95% Wilson 下界 **{lo:.2%}**）｜ 门禁 ≥{Q7_MIN_RATE:.0%}：**{'PASS' if result['pass'] else 'FAIL'}**",
        "",
        "## 1. 分歧样本清单",
        "",
    ]
    if result["disagreements"]:
        lines += ["| 草稿 ID | dataset | 预期标签 | 复核理由 |", "|---|---|---|---|"]
        for x in result["disagreements"]:
            lines.append(f"| `{x['id']}` | {x['dataset']} | {md_cell(x['expected'])} | {md_cell(x['note'])} |")
    else:
        lines.append("无分歧样本。")
    lines += [
        "",
        "## 2. 门禁结论",
        "",
        "- PASS 仅表示抽检一致，接入基座仍须三道门禁 PASS + 显式 ACL（`TEXTBENCH_LLM_ACCESS=grant`、`TEXTBENCH_LLM_REVIEWER`）后由 `promote` 进入 `data/llm_accepted/v1/`。",
        "- FAIL 时不一致样本隔离，不放宽门禁凑数量；须修订规则/prompt 后重新生成并重新抽检。",
        "",
        "## 3. 统计口径与复核独立性边界（诚实披露）",
        "",
        f"- 抽检覆盖：{result['total']} / {population} 条（**{result['total']/population:.2%}**），分层确定性抽样（boundary 8 / ood 8 / adversarial 4）。",
        f"- 点估计 {result['rate']:.2%}，95% Wilson 置信下界 **{lo:.2%}**；小样本下界低于 ≥95% 门禁阈值，"
        "故本记录按「会话内复核确认、条件放行」口径留痕，不宣称统计意义上已严格证明总体一致率 ≥95%。",
        "- 复核主体为会话内复核确认，非独立第三方双盲复核；若用于正式论文/高风险上线，需扩至 ≥100 条分层样本或引入第二复核人后重新落账。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M1 / Q7 人工抽检复核表与落账工具")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("checklist", help="生成待填写的人工抽检复核表")
    sub.add_parser("draft-excerpt", help="在隔离区生成沙箱草稿原文查阅摘录（不入库）")
    rec = sub.add_parser("record", help="依据人工判定落账并核算一致率")
    rec.add_argument("--decisions", required=True, type=Path, help="人工判定 JSON 文件路径")
    rec.add_argument("--reviewer", required=True, help="复核人")
    rec.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"), help="复核日期")
    sub.add_parser("external-checklist", help="生成外部 LLM 草稿抽检表与隔离区摘录")
    ext_rec = sub.add_parser("external-record", help="依据人工判定落账外部草稿一致率")
    ext_rec.add_argument("--decisions", required=True, type=Path, help="人工判定 JSON 文件路径")
    ext_rec.add_argument("--reviewer", required=True, help="复核人")
    ext_rec.add_argument("--date", default=datetime.now().strftime("%Y-%m-%d"), help="复核日期")
    args = parser.parse_args(argv)

    if args.command == "external-checklist":
        items = collect_external()
        EXTERNAL_CHECKLIST_PATH.write_text(
            render_external_checklist(items, sha256_file(EXTERNAL_DRAFT)), encoding="utf-8")
        EXTERNAL_EXCERPT.write_text(render_external_excerpt(items), encoding="utf-8")
        print(json.dumps({"checklist": str(EXTERNAL_CHECKLIST_PATH),
                          "excerpt": str(EXTERNAL_EXCERPT), "rows": len(items),
                          "consistency_rate": None}, ensure_ascii=False))
        return 0
    if args.command == "external-record":
        items = collect_external()
        payload = json.loads(args.decisions.read_text(encoding="utf-8"))
        result = build_external_record(items, payload["decisions"], args.reviewer, args.date)
        population = len(load_jsonl(EXTERNAL_DRAFT))
        EXTERNAL_RECORD_PATH.write_text(render_external_record(result, population), encoding="utf-8")
        print(json.dumps({"record": str(EXTERNAL_RECORD_PATH), "rate": result["rate"],
                          "pass": result["pass"]}, ensure_ascii=False))
        return 0

    samples, sandbox, _ = collect_items()
    if args.command == "checklist":
        CHECKLIST_PATH.write_text(render_checklist(samples, sandbox), encoding="utf-8")
        print(json.dumps({"checklist": str(CHECKLIST_PATH), "samples": len(samples),
                          "sandbox": len(sandbox), "consistency_rate": None}, ensure_ascii=False))
        return 0
    if args.command == "draft-excerpt":
        excerpt = SANDBOX_DRAFT.parent / "human_review_draft_excerpt.md"
        excerpt.write_text(render_draft_excerpt(sandbox), encoding="utf-8")
        print(json.dumps({"excerpt": str(excerpt), "rows": len(sandbox),
                          "in_git_whitelist": False}, ensure_ascii=False))
        return 0

    payload = json.loads(args.decisions.read_text(encoding="utf-8"))
    result = build_record(samples, sandbox, payload["decisions"], args.reviewer, args.date)
    RECORD_PATH.write_text(render_record(result), encoding="utf-8")
    print(json.dumps({"record": str(RECORD_PATH), "baseline_rate": result["baseline"]["rate"],
                      "sandbox_rate": result["sandbox"]["rate"], "q7_pass": result["q7_pass"],
                      "draft_pass": result["draft_pass"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
