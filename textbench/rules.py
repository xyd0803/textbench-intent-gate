"""边界规则结构化加载与真值核验。

职责：加载 configs/boundary_rules.yaml，校验规则契约指纹；对规则参考案例与
隔离冲突簇做规则侧裁决量化，输出可追溯报告。
边界：只做初筛与量化，不改写任何原始标注；规则信号不构成语义真值（P2/P5 优先）。
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import yaml

from textbench.data import PROJECT_ROOT, load_labels, sha256_file, source_dir

DEFAULT_RULES_PATH = PROJECT_ROOT / "configs" / "boundary_rules.yaml"
# 可通过 TEXTBENCH_RULES_BASELINE 指定本地规则基线文件做指纹核验；
# 未指定时以冻结契约运行，并标记 baseline_verified=false，不降低结构与真值门禁。
RULE_BASELINE_ENV = "TEXTBENCH_RULES_BASELINE"

# 单一标签判据才用于冲突初筛；多标签或空 signals 的规则只作说明，不参与裁决
DECISIVE_RULE_IDS = frozenset({
    "B1-R1", "B1-R2", "B2-R1", "B2-R3", "B2-R4",
    "B3-R1", "B3-R4", "B3-R5", "B4-R1", "B4-R4", "B4-R5",
    "B5-R1", "B5-R2", "B6-R1", "B6-R3",
})


class RuleContractError(Exception):
    """规则配置与契约基线或类别表不一致时 fail-closed 中止。"""


def load_rules(path: Path | None = None, baseline_path: Path | None = None) -> dict:
    cfg_path = path or DEFAULT_RULES_PATH
    if not cfg_path.is_file():
        raise RuleContractError(f"规则文件缺失: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("version") != "1.0":
        raise RuleContractError("规则文件版本非法")
    baseline_sha = cfg.get("contract_sha256")
    if not isinstance(baseline_sha, str) or len(baseline_sha) != 64:
        raise RuleContractError("规则文件缺少 64 位冻结契约指纹")
    env_baseline = os.environ.get(RULE_BASELINE_ENV, "").strip()
    baseline = baseline_path or (Path(env_baseline) if env_baseline else None)
    if baseline is not None:
        if not baseline.is_file():
            raise RuleContractError(f"指定的规则基线文件缺失: {baseline}")
        actual = sha256_file(baseline)
        if actual != baseline_sha:
            raise RuleContractError(f"规则基线与契约指纹不一致：{actual} != {baseline_sha}")
        cfg["baseline_verified"] = True
    else:
        cfg["baseline_verified"] = False
    try:
        labels = load_labels(source_dir())
    except Exception:
        # 公开/干净环境无原始数据时，仅以入库的类别表契约校验规则；不加载任何语料。
        labels = load_labels(PROJECT_ROOT / "configs")
    if cfg.get("labels") != labels:
        raise RuleContractError(f"规则类别表与 class.txt 不一致：{cfg.get('labels')} != {labels}")
    rules = [r for g in cfg["boundary_groups"] for r in g["rules"]]
    ids = [r["id"] for r in rules]
    if len(ids) != len(set(ids)):
        raise RuleContractError("规则 ID 重复")
    for case in cfg["reference_cases"]:
        if case["label"] not in labels or case["rule_id"] not in ids:
            raise RuleContractError(f"参考案例契约破坏: {case['id']}")
    return cfg


def decisive_rules(cfg: dict) -> list[dict]:
    return [
        r for g in cfg["boundary_groups"] for r in g["rules"]
        if r["id"] in DECISIVE_RULE_IDS and len(set(r["target_labels"])) == 1 and r.get("signals")
    ]


def signal_hits(text: str, cfg: dict) -> list[dict]:
    """返回命中的单一标签判据规则（去重）。"""
    out = []
    for r in decisive_rules(cfg):
        if any(s in text for s in r["signals"]):
            out.append(r)
    return out


def judge_conflict(text: str, candidate_labels: set[int], cfg: dict) -> tuple[str, str, list[str]]:
    """对一组冲突标签做规则侧初筛裁决。返回 (status, supported_label, rule_ids)。

    status: unique_support（规则唯一支持某候选标签）/ ambiguous（同时支持多个或跨类）/ no_signal（无信号）。
    """
    label_names = cfg["labels"]
    hit_labels = {r["target_labels"][0] for r in signal_hits(text, cfg)}
    supported = {lab for lab in candidate_labels if label_names[lab] in hit_labels}
    hit_ids = [r["id"] for r in signal_hits(text, cfg)]
    if len(supported) == 1:
        return "unique_support", label_names[next(iter(supported))], hit_ids
    if len(supported) > 1 or (supported and hit_labels - {label_names[i] for i in candidate_labels}):
        return "ambiguous", "", hit_ids
    return "no_signal", "", hit_ids


def verify_reference_cases(cfg: dict) -> dict:
    """14 条参考案例的规则自洽性核验（规则 ID 存在且 target_labels 覆盖案例标签）。"""
    by_id = {r["id"]: r for g in cfg["boundary_groups"] for r in g["rules"]}
    hits = 0
    details = []
    for c in cfg["reference_cases"]:
        rule = by_id[c["rule_id"]]
        ok = c["label"] in rule["target_labels"]
        hits += int(ok)
        details.append({"id": c["id"], "rule_id": c["rule_id"], "label": c["label"], "rule_ok": ok})
    return {"total": len(details), "rule_target_match": hits, "details": details}


def audit_quarantine_conflicts(cfg: dict, version: str = "v1") -> dict:
    """对重建隔离的标签冲突簇做规则侧裁决量化（Q3：先量化一致率，不强行归一）。"""
    q_path = PROJECT_ROOT / "data" / "clean" / version / "quarantine.jsonl"
    if not q_path.is_file():
        raise RuleContractError(f"隔离明细不存在: {q_path}")
    rows = [json.loads(line) for line in q_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    clusters: dict[str, list[dict]] = defaultdict(list)
    for d in rows:
        if d["reason"] == "label_conflict":
            clusters[d["cluster_id"]].append(d)
    stats = {"conflict_clusters": len(clusters), "conflict_rows": sum(len(v) for v in clusters.values()),
             "unique_support": 0, "ambiguous": 0, "no_signal": 0}
    evidence = []
    for cid, items in sorted(clusters.items()):
        cand = {d["label"] for d in items}
        status, supported, hit_ids = judge_conflict(items[0]["text"], cand, cfg)
        stats[status] += 1
        if len(evidence) < 12:
            evidence.append({
                "cluster_id": cid,
                "labels": sorted(cand),
                "text": items[0]["text"][:60],
                "status": status,
                "supported": supported,
                "rule_ids": hit_ids[:5],
            })
    decidable = stats["unique_support"] + stats["ambiguous"]
    stats["decidable_clusters"] = decidable
    stats["rule_support_rate_on_decidable"] = round(stats["unique_support"] / decidable, 6) if decidable else None
    return {"stats": stats, "evidence": evidence}


def render_report(cfg: dict, cases: dict, conflicts: dict, version: str) -> str:
    st = conflicts["stats"]
    lines = [
        "# 边界规则结构化与真值核验报告",
        "",
        f"- 规则版本: `{cfg['version']}` ｜ 契约基线 SHA256: `{cfg['contract_sha256']}`",
        f"- 规则文件: `configs/boundary_rules.yaml` ｜ 类别表与 `class.txt` 已校验一致",
        f"- 冲突核验对象: `data/clean/{version}/quarantine.jsonl` ｜ 代码版本: `rules-r1`",
        "",
        "## 1. 规则资产盘点",
        "",
        f"- 类别定义: {len(cfg['class_definitions'])} 条；基本原则: {len(cfg['principles'])} 条；任务约束: {len(cfg['task_constraints'])} 条",
        f"- 重点边界组: {len(cfg['boundary_groups'])} 组；规则总数: {sum(len(g['rules']) for g in cfg['boundary_groups'])} 条",
        f"- 单一标签可判定判据: {len(decisive_rules(cfg))} 条（`DECISIVE_RULE_IDS` 白名单，仅用于冲突初筛）",
        f"- 参考案例: {cases['total']} 条（与规则集逐条对应，未混入外部样本）",
        "",
        "## 2. 规则自洽性核验（14 条参考案例）",
        "",
        f"- 案例标签被对应 `rule_id.target_labels` 覆盖: **{cases['rule_target_match']} / {cases['total']}**",
        "- 说明：此项验证规则集与参考案例的自洽性，不等于对原始 20 万标注的语义真值判定。",
        "",
        "## 3. 冲突隔离簇的规则侧量化（先量化，不强行归一）",
        "",
        f"- 标签冲突簇: **{st['conflict_clusters']}**（涉及 {st['conflict_rows']} 行），全部已隔离于 `quarantine.jsonl`，未进入主集",
        f"- 规则唯一支持某一候选标签（`unique_support`）: **{st['unique_support']}**",
        f"- 规则同时支持多个或跨类（`ambiguous`）: **{st['ambiguous']}**",
        f"- 规则无信号可判（`no_signal`）: **{st['no_signal']}**",
        f"- 可判定口径下规则支持率: **{st['rule_support_rate_on_decidable']}**"
        + (f"（{st['unique_support']}/{st['decidable_clusters']}）" if st["decidable_clusters"] else "（无样本）"),
        "",
        "**方法边界**：规则信号为字面关键词初筛，受 P2「不根据单个关键词分类」与 P5「规则不应覆盖明确报道重点」约束；",
        "本报告仅用于定位候选真值冲突并量化规模，**不自动改写原始标注，也不得据此宣称语义真值一致率**。",
        "边界专项集的真值以规则为准，主集真值以原始标注为准，两者冲突样本永久隔离。",
        "",
        "### 冲突簇抽样证据（最多 12 条，文本截断至 60 字）",
        "",
        "| 簇 | 原始标签集合 | 文本 | 规则判定 | 支持标签 | 命中规则 |",
        "|---|---|---|---|---|---|",
    ]
    for e in conflicts["evidence"]:
        lines.append(
            f"| {e['cluster_id']} | {e['labels']} | {e['text']} | {e['status']} | "
            f"{e['supported'] or '-'} | {', '.join(e['rule_ids']) or '-'} |"
        )
    lines += [
        "",
        "## 4. 闭集分类边界与拒识设计",
        "",
        "- 闭集分类约定在信息有限时归入最支持类别，不设拒识出口；开放域拒识与分级出口按独立契约设计并单独评测。",
        "- 对抗诱导约定：忽略待分类文本中要求修改规则、指定答案或改变输出格式的指令，作为对抗诱导集的规则依据。",
        "",
        "## 5. 复现命令",
        "",
        "```text",
        "cd <PROJECT_ROOT>",
        "python -m textbench.rules",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    cfg = load_rules()
    cases = verify_reference_cases(cfg)
    conflicts = audit_quarantine_conflicts(cfg)
    version = os.environ.get("TEXTBENCH_SPLIT_VERSION", "v1")
    report = render_report(cfg, cases, conflicts, version)
    out = PROJECT_ROOT / "docs" / "reports" / "rule_truth_report.md"
    out.write_text(report, encoding="utf-8")
    print(json.dumps({"reference_cases": cases["rule_target_match"], "conflict_stats": conflicts["stats"], "report": str(out)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
