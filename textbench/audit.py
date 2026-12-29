"""D2 数据审计与切分治理域：精确重复、SimHash 近似重复、跨集泄漏与质量画像。

职责：只读审计并产出带指纹的报告；检出泄漏时按 Q1 锁定门禁判定阻断。
边界：不改写源数据、不自动重建切分、不产出部分指标（契约破坏即中止）。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from textbench.data import PROJECT_ROOT, Record, load_all, run_context
from textbench.similarity import (
    BITS,
    BLOCKS,
    HAMMING_THRESHOLD,
    SHINGLE_N,
    CONFIG as NEAR_CONFIG,
    hamming,
    near_pairs,
    norm_text,
    simhash,
)

MAX_EVIDENCE = 12


def exact_audit(splits: dict[str, list[Record]]) -> dict:
    """精确重复、标签冲突与跨集精确泄漏。"""
    result: dict = {"within": {}, "cross": {}}
    for name, rows in splits.items():
        counter = Counter(r.text for r in rows)
        text_labels: dict[str, set[int]] = defaultdict(set)
        for r in rows:
            text_labels[r.text].add(r.label)
        dup_rows = sum(c - 1 for c in counter.values() if c > 1)
        dup_texts = sum(1 for c in counter.values() if c > 1)
        conflict_texts = {t for t, labs in text_labels.items() if len(labs) > 1}
        norm_counter = Counter(norm_text(r.text) for r in rows)
        result["within"][name] = {
            "rows": len(rows),
            "unique_texts": len(counter),
            "duplicate_rows": dup_rows,
            "duplicate_rate": dup_rows / len(rows),
            "duplicate_texts": dup_texts,
            "conflicting_label_texts": len(conflict_texts),
            "conflicting_label_rows": sum(counter[t] for t in conflict_texts),
            "whitespace_normalized_duplicate_rows": sum(c - 1 for c in norm_counter.values() if c > 1),
        }
    names = list(splits)
    for i, a in enumerate(names):
        set_a = {r.text for r in splits[a]}
        for b in names[i + 1 :]:
            set_b = {r.text for r in splits[b]}
            shared = set_a & set_b
            # 计算共享文本在两集中的标签一致性
            lab_a = defaultdict(set)
            lab_b = defaultdict(set)
            for r in splits[a]:
                if r.text in shared:
                    lab_a[r.text].add(r.label)
            for r in splits[b]:
                if r.text in shared:
                    lab_b[r.text].add(r.label)
            agree = sum(1 for t in shared if lab_a[t] == lab_b[t])
            result["cross"][f"{a}∩{b}"] = {
                "shared_unique_texts": len(shared),
                "shared_rows_in_a": sum(1 for r in splits[a] if r.text in shared),
                "shared_rows_in_b": sum(1 for r in splits[b] if r.text in shared),
                "label_consistent_texts": agree,
                "label_inconsistent_texts": len(shared) - agree,
            }
    return result


def near_audit(splits: dict[str, list[Record]]) -> dict:
    """SimHash 近似重复跨集候选检测（复用 similarity.near_pairs 单一口径）。"""
    order = list(splits)
    entries: list[tuple[int, str, int]] = []
    ranks: list[int] = []
    for rank, name in enumerate(order):
        for r in splits[name]:
            ranks.append(rank)
            entries.append((rank, r.text, r.label))
    cross: dict[str, dict] = {}
    for key in [f"{a}∩{b}" for i, a in enumerate(order) for b in order[i + 1 :]]:
        cross[key] = {"candidate_pairs": 0, "involved_unique_texts_a": 0, "involved_unique_texts_b": 0, "evidence": []}
    hits: dict[str, tuple[set[str], set[str]]] = defaultdict(lambda: (set(), set()))
    for i, j, d in near_pairs([e[1] for e in entries], ranks=ranks):
        ra, ta, la = entries[i]
        rb, tb, lb = entries[j]
        key = f"{order[rb]}∩{order[ra]}"
        cross[key]["candidate_pairs"] += 1
        hits[key][0].add(tb)
        hits[key][1].add(ta)
        if len(cross[key]["evidence"]) < MAX_EVIDENCE:
            cross[key]["evidence"].append(
                {"a_text": tb[:60], "a_label": lb, "b_text": ta[:60], "b_label": la, "hamming": d}
            )
    for key, stat in cross.items():
        stat["involved_unique_texts_a"] = len(hits[key][0])
        stat["involved_unique_texts_b"] = len(hits[key][1])
        stat["method"] = "simhash64_char2gram_hamming<=3 (近似候选，需抽样复核)"
    return {"config": NEAR_CONFIG, "cross": cross}


def profile_splits(splits: dict[str, list[Record]], labels: list[str]) -> dict:
    out = {}
    for name, rows in splits.items():
        lengths = [len(r.text) for r in rows]
        mean = sum(lengths) / len(lengths)
        std = math.sqrt(sum((x - mean) ** 2 for x in lengths) / len(lengths))
        cnt = Counter(r.label for r in rows)
        out[name] = {
            "rows": len(rows),
            "len_min": min(lengths),
            "len_max": max(lengths),
            "len_mean": round(mean, 2),
            "len_std": round(std, 2),
            "label_distribution": {labels[i]: {"count": cnt.get(i, 0), "ratio": round(cnt.get(i, 0) / len(rows), 5)} for i in range(len(labels))},
        }
    return out


def render_report(ctx: dict, fps: dict, exact: dict, near: dict, profile: dict, blocked: bool, reasons: list[str]) -> str:
    lines = [
        "# 阶段 1 数据审计报告（方向 1 · 泄漏实测）",
        "",
        f"- run_id: `{ctx['run_id']}`",
        f"- 生成时间(UTC): `{ctx['generated_at_utc']}`",
        f"- 代码版本: `{ctx['code_version']}` ｜ Python: `{ctx['python']}`",
        f"- 源目录（只读）: `{ctx['source_dir']}`",
        "",
        "## 1. 源指纹（不可变溯源）",
        "",
        "| 文件 | SHA256 | 字节 | 行数 |",
        "|---|---|---:|---:|",
    ]
    for name, fp in fps.items():
        lines.append(f"| {name} | `{fp.sha256}` | {fp.size_bytes} | {fp.rows} |")
    lines += [
        "",
        "## 2. 门禁判定（Q1 已锁定：泄漏率 > 0 即阻断基准发布并重建防泄漏切分）",
        "",
        f"**结论：{'BLOCKED · 阻断' if blocked else 'PASSED · 通过'}**",
        "",
    ]
    if reasons:
        lines += ["触发原因："] + [f"- {r}" for r in reasons] + [""]
    else:
        lines += ["未检出跨集精确或近似重复候选，允许进入统一口径基线阶段（近似检测仍保留抽样复核义务）。", ""]
    lines += ["## 3. 精确重复、标签冲突与跨集精确泄漏", "", "| 数据集 | 行数 | 唯一文本 | 重复行 | 重复率 | 重复文本数 | 同集标签冲突文本 | 去空白后重复行 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, s in exact["within"].items():
        lines.append(
            f"| {name} | {s['rows']} | {s['unique_texts']} | {s['duplicate_rows']} | "
            f"{s['duplicate_rate']:.6%} | {s['duplicate_texts']} | {s['conflicting_label_texts']} | "
            f"{s['whitespace_normalized_duplicate_rows']} |"
        )
    lines += ["", "| 跨集 | 共享唯一文本 | A 侧涉及行 | B 侧涉及行 | 标签一致文本 | 标签不一致文本 |", "|---|---:|---:|---:|---:|---:|"]
    for key, s in exact["cross"].items():
        lines.append(
            f"| {key} | {s['shared_unique_texts']} | {s['shared_rows_in_a']} | "
            f"{s['shared_rows_in_b']} | {s['label_consistent_texts']} | {s['label_inconsistent_texts']} |"
        )
    lines += [
        "",
        "## 4. SimHash 近似重复跨集候选",
        "",
        f"参数：{near['config']['bits']} 位 SimHash、字符 {near['config']['shingle_n']}-gram、{near['config']['blocks']}×{near['config']['block_bits']} 位块索引、汉明距离 ≤ {near['config']['hamming_threshold']}。",
        "**方法边界**：这是近似重复候选而非语义等价证明，短标题存在误报可能，结论须抽样复核；不得据此直接宣称语义泄漏。",
        "",
        "| 跨集 | 候选对数 | 涉及唯一文本(A) | 涉及唯一文本(B) |",
        "|---|---:|---:|---:|",
    ]
    for key, s in near["cross"].items():
        lines.append(f"| {key} | {s['candidate_pairs']} | {s['involved_unique_texts_a']} | {s['involved_unique_texts_b']} |")
    lines += ["", "### 近似候选抽样证据（每条最多 12 对，文本截断至 60 字）", ""]
    for key, s in near["cross"].items():
        if not s["evidence"]:
            continue
        lines.append(f"**{key}**")
        lines.append("")
        lines.append("| A 文本 | A 标签 | B 文本 | B 标签 | 汉明距离 |")
        lines.append("|---|---:|---|---:|---:|")
        for e in s["evidence"]:
            lines.append(f"| {e['a_text']} | {e['a_label']} | {e['b_text']} | {e['b_label']} | {e['hamming']} |")
        lines.append("")
    lines += ["## 5. 类别分布与句长画像", "", "| 数据集 | 行数 | 最短 | 最长 | 平均 | 标准差 |", "|---|---:|---:|---:|---:|---:|"]
    for name, s in profile.items():
        lines.append(f"| {name} | {s['rows']} | {s['len_min']} | {s['len_max']} | {s['len_mean']} | {s['len_std']} |")
    lines += ["", "| 类别 | train 占比 | dev 占比 | test 占比 |", "|---|---:|---:|---:|"]
    for label in profile["train"]["label_distribution"]:
        lines.append(
            f"| {label} | {profile['train']['label_distribution'][label]['ratio']:.4%} | "
            f"{profile['dev']['label_distribution'][label]['ratio']:.4%} | "
            f"{profile['test']['label_distribution'][label]['ratio']:.4%} |"
        )
    lines += [
        "",
        "## 6. 溯源与复现",
        "",
        "```text",
        "cd <PROJECT_ROOT>",
        "python -m textbench.audit",
        "```",
        "",
        "源目录可通过环境变量 `TEXTBENCH_DATA_DIR` 配置化覆盖；脚本只读，不写入源目录。",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    splits, labels, fps = load_all()
    ctx = run_context()
    combined = "".join(fps[n].sha256 for n in sorted(fps))
    ctx["run_id"] = "audit-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + hashlib.sha256(combined.encode()).hexdigest()[:8]
    ctx["python"] = __import__("sys").version.split()[0]

    exact = exact_audit(splits)
    near = near_audit(splits)
    profile = profile_splits(splits, labels)

    reasons = []
    for key, s in exact["cross"].items():
        if s["shared_unique_texts"] > 0:
            reasons.append(f"跨集精确泄漏 {key}: {s['shared_unique_texts']} 条唯一文本")
    for key, s in near["cross"].items():
        if s["candidate_pairs"] > 0:
            reasons.append(f"跨集近似重复候选 {key}: {s['candidate_pairs']} 对（SimHash 近似，需抽样复核）")
    for name, s in exact["within"].items():
        if s["conflicting_label_texts"] > 0:
            reasons.append(f"同集标签冲突 {name}: {s['conflicting_label_texts']} 条唯一文本")
    blocked = bool(reasons)

    report = render_report(ctx, fps, exact, near, profile, blocked, reasons)
    report_name = os.environ.get("TEXTBENCH_REPORT_NAME", "audit_report.md")
    if not report_name.endswith(".md") or "/" in report_name or "\\" in report_name:
        raise ValueError("TEXTBENCH_REPORT_NAME 必须为纯 .md 文件名")
    out_path = PROJECT_ROOT / "docs" / "reports" / report_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(json.dumps({"run_id": ctx["run_id"], "blocked": blocked, "reasons": reasons, "report": str(out_path)}, ensure_ascii=False, indent=2))
    print("--- EXACT CROSS ---")
    print(json.dumps(exact["cross"], ensure_ascii=False, indent=2))
    print("--- EXACT WITHIN (核心) ---")
    print(json.dumps({k: {kk: v[kk] for kk in ("rows", "unique_texts", "duplicate_rows", "duplicate_rate", "conflicting_label_texts", "whitespace_normalized_duplicate_rows")} for k, v in exact["within"].items()}, ensure_ascii=False, indent=2))
    print("--- NEAR CROSS ---")
    print(json.dumps({k: {kk: v[kk] for kk in ("candidate_pairs", "involved_unique_texts_a", "involved_unique_texts_b")} for k, v in near["cross"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
