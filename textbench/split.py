"""D2 防泄漏切分重建（按等价簇原子分配，Q1 门禁解除路径）。

职责：基于共享相似度口径构建等价簇，隔离标签冲突与超大簇，分层按簇去重切分，
产出带谱系与指纹的不可变制品（data/clean/v<N>/）与可读报告。
边界：源目录只读；不覆盖既有版本；不修改标签；不入库大体量数据（Q4）。
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from textbench.data import PROJECT_ROOT, Record, load_all, sha256_file, source_dir
from textbench.similarity import CONFIG as NEAR_CONFIG, near_pairs, norm_text

CODE_VERSION = "stage1-split-r1"
DEFAULT_SEED = 20261226
DEFAULT_DEV_RATIO = 0.05
DEFAULT_TEST_RATIO = 0.05
DEFAULT_MAX_CLUSTER_SIZE = 100
SPLIT_NAMES = ("train", "dev", "test")


class SplitContractError(Exception):
    """切分契约破坏或产物冲突时抛出，调用方必须 fail-closed 中止。"""


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def config_of(seed: int, dev_ratio: float, test_ratio: float, max_cluster_size: int) -> dict:
    return {
        "code_version": CODE_VERSION,
        "seed": seed,
        "dev_ratio": dev_ratio,
        "test_ratio": test_ratio,
        "max_cluster_size": max_cluster_size,
        "similarity": NEAR_CONFIG,
        "exact_key": "norm_text(去全部空白并strip)",
        "representative_rule": "min(source_rank, source_line_no)",
    }


def config_fingerprint(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def build_clusters(flat: list[tuple[int, str, Record]], all_pairs: bool = True) -> dict[str, list[int]]:
    """按精确键 + SimHash 候选构建连通分量，返回 cluster_id -> 索引列表。"""
    uf = UnionFind(len(flat))
    exact_groups: dict[str, list[int]] = defaultdict(list)
    for i, (_, _, rec) in enumerate(flat):
        exact_groups[norm_text(rec.text)].append(i)
    for group in exact_groups.values():
        for i in group[1:]:
            uf.union(group[0], i)
    ranks = [item[0] for item in flat] if not all_pairs else None
    for i, j, _ in near_pairs([item[2].text for item in flat], ranks=ranks):
        uf.union(i, j)

    components: dict[int, list[int]] = defaultdict(list)
    for i in range(len(flat)):
        components[uf.find(i)].append(i)
    ordered = sorted(
        components.values(),
        key=lambda idxs: min((flat[i][0], flat[i][2].line_no) for i in idxs),
    )
    return {f"C{k:06d}": idxs for k, idxs in enumerate(ordered, start=1)}


def assign_clusters(
    clusters: dict[str, list[int]],
    flat: list[tuple[int, str, Record]],
    config: dict,
) -> tuple[dict[str, str], dict[str, dict]]:
    """隔离冲突/超大簇，对有效簇按标签分层确定性切分。"""
    cid_by_idx: dict[int, str] = {}
    for cid, idxs in clusters.items():
        for i in idxs:
            cid_by_idx[i] = cid

    valid_by_label: dict[int, list[str]] = defaultdict(list)
    quarantine: dict[str, dict] = {}
    cluster_stats = {"total": len(clusters), "label_conflict": 0, "oversized_cluster": 0, "valid": 0, "max_size": 0}

    for cid, idxs in clusters.items():
        labels = {flat[i][2].label for i in idxs}
        size = len(idxs)
        cluster_stats["max_size"] = max(cluster_stats["max_size"], size)
        if len(labels) > 1:
            quarantine[cid] = {"reason": "label_conflict", "labels": sorted(labels), "size": size, "indices": idxs}
            cluster_stats["label_conflict"] += 1
        elif size > config["max_cluster_size"]:
            quarantine[cid] = {"reason": "oversized_cluster", "labels": sorted(labels), "size": size, "indices": idxs}
            cluster_stats["oversized_cluster"] += 1
        else:
            cluster_stats["valid"] += 1
            valid_by_label[next(iter(labels))].append(cid)

    assignment: dict[str, str] = {}
    dev_ratio, test_ratio = config["dev_ratio"], config["test_ratio"]
    for label in sorted(valid_by_label):
        cids = sorted(valid_by_label[label])
        # 分层内按 (seed, label) 确定性打乱，保证同配置重跑分配完全一致
        random.Random(config["seed"] * 100 + label).shuffle(cids)
        n = len(cids)
        n_dev = round(n * dev_ratio)
        n_test = round(n * test_ratio)
        for k, cid in enumerate(cids):
            if k < n_dev:
                assignment[cid] = "dev"
            elif k < n_dev + n_test:
                assignment[cid] = "test"
            else:
                assignment[cid] = "train"

    return assignment, {"quarantine": quarantine, "cluster_stats": cluster_stats}


def run(version: str | None = None) -> dict:
    """执行一次不可变重建，返回摘要（同时写报告与 manifest）。"""
    version = version or os.environ.get("TEXTBENCH_SPLIT_VERSION", "v1")
    if not version.startswith("v") or not version[1:].isdigit():
        raise SplitContractError(f"非法版本号: {version}")
    seed = int(os.environ.get("TEXTBENCH_SPLIT_SEED", DEFAULT_SEED))
    max_cluster_size = int(os.environ.get("TEXTBENCH_MAX_CLUSTER_SIZE", DEFAULT_MAX_CLUSTER_SIZE))
    config = config_of(seed, DEFAULT_DEV_RATIO, DEFAULT_TEST_RATIO, max_cluster_size)
    cfg_fp = config_fingerprint(config)

    splits, labels, src_fps = load_all()
    flat: list[tuple[int, str, Record]] = [
        (rank, name, rec) for rank, name in enumerate(SPLIT_NAMES) for rec in splits[name]
    ]
    clusters = build_clusters(flat)
    assignment, meta = assign_clusters(clusters, flat, config)
    quarantine = meta["quarantine"]

    out_dir = PROJECT_ROOT / "data" / "clean" / version
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SplitContractError(f"产物目录已存在且非空，拒绝覆盖以保不可变: {out_dir}（请改用新版本号）")
    out_dir.mkdir(parents=True, exist_ok=True)

    split_rows: dict[str, list[dict]] = {name: [] for name in SPLIT_NAMES}
    q_rows: list[dict] = []
    for cid, idxs in clusters.items():
        if cid in quarantine:
            info = quarantine[cid]
            for i in idxs:
                src_rank, src_name, rec = flat[i]
                q_rows.append(
                    {
                        "cluster_id": cid,
                        "reason": info["reason"],
                        "source_split": src_name,
                        "source_line_no": rec.line_no,
                        "label": rec.label,
                        "text": rec.text,
                        "text_md5": hashlib.md5(rec.text.encode("utf-8")).hexdigest(),
                        "norm_text_md5": hashlib.md5(norm_text(rec.text).encode("utf-8")).hexdigest(),
                    }
                )
            continue
        target = assignment[cid]
        i = min(idxs, key=lambda k: (flat[k][0], flat[k][2].line_no))
        src_rank, src_name, rec = flat[i]
        split_rows[target].append(
            {
                "cluster_id": cid,
                "source_split": src_name,
                "source_line_no": rec.line_no,
                "label": rec.label,
                "text": rec.text,
                "text_md5": hashlib.md5(rec.text.encode("utf-8")).hexdigest(),
            }
        )

    # 确定性排序：同输入指纹 + 同配置指纹 -> 字节级一致
    for name in SPLIT_NAMES:
        split_rows[name].sort(key=lambda d: (d["label"], SPLIT_NAMES.index(d["source_split"]), d["source_line_no"]))
        (out_dir / f"{name}.txt").write_text(
            "".join(f"{d['text']}\t{d['label']}\n" for d in split_rows[name]), encoding="utf-8"
        )
    q_rows.sort(key=lambda d: (d["cluster_id"], d["source_line_no"]))
    (out_dir / "quarantine.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in q_rows), encoding="utf-8"
    )
    # 配套类别表与停用词表（只读字节复制，保证审计器可直接指向重建目录）
    src = source_dir()
    for aux in ("class.txt", "stopwords.txt"):
        (out_dir / aux).write_bytes((src / aux).read_bytes())

    output_files = {}
    for name in ("train.txt", "dev.txt", "test.txt", "quarantine.jsonl", "class.txt", "stopwords.txt"):
        p = out_dir / name
        output_files[name] = {
            "sha256": sha256_file(p),
            "size_bytes": p.stat().st_size,
            "rows": sum(1 for _ in p.open("r", encoding="utf-8")),
        }
    combined = "".join(output_files[n]["sha256"] for n in sorted(output_files))
    artifact_fp = hashlib.sha256(combined.encode()).hexdigest()
    run_id = "split-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + artifact_fp[:8]

    manifest = {
        "run_id": run_id,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "version": version,
        "artifact_fingerprint": artifact_fp,
        "config": config,
        "config_fingerprint": cfg_fp,
        "source_fingerprints": {n: fp.sha256 for n, fp in src_fps.items()},
        "cluster_stats": meta["cluster_stats"],
        "quarantine_reasons": dict(Counter(d["reason"] for d in q_rows)),
        "split_rows": {name: len(split_rows[name]) for name in SPLIT_NAMES},
        "label_distribution": {
            name: {labels[i]: sum(1 for d in split_rows[name] if d["label"] == i) for i in range(len(labels))}
            for name in SPLIT_NAMES
        },
        "output_files": output_files,
        "lineage_fields": ["cluster_id", "source_split", "source_line_no", "label", "text_md5"],
    }
    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report = render_report(manifest, src_fps, split_rows, q_rows, out_dir)
    report_path = PROJECT_ROOT / "docs" / "reports" / "split_rebuild_report.md"
    report_path.write_text(report, encoding="utf-8")
    return manifest


def render_report(
    manifest: dict,
    src_fps: dict,
    split_rows: dict[str, list[dict]],
    q_rows: list[dict],
    out_dir: Path,
) -> str:
    m = manifest
    st = m["cluster_stats"]
    total_src = sum(fp.rows for name, fp in src_fps.items() if name.endswith(".txt") and name != "class.txt" and name != "stopwords.txt")
    total_out = sum(m["split_rows"].values())
    lines = [
        "# 阶段 1 · 防泄漏切分重建报告",
        "",
        f"- run_id: `{m['run_id']}`",
        f"- 生成时间(UTC): `{m['generated_at_utc']}`",
        f"- 产物版本: `{m['version']}` ｜ 目录: `{out_dir}`（不入库，Q4）",
        f"- 配置指纹: `{m['config_fingerprint']}` ｜ 制品指纹: `{m['artifact_fingerprint']}`",
        f"- 方案依据: `textbench/split.py` ｜ 门禁依据: Q1（泄漏率 > 0 即阻断）",
        "",
        "## 1. 源指纹（只读，不可变溯源）",
        "",
        "| 文件 | SHA256 | 行数 |",
        "|---|---|---:|",
    ]
    for name, fp in src_fps.items():
        lines.append(f"| {name} | `{fp.sha256}` | {fp.rows} |")
    lines += [
        "",
        "## 2. 切分配置（锁定参数）",
        "",
        f"- 固定种子: `{m['config']['seed']}`；dev/test 比例: `{m['config']['dev_ratio']:.0%}` / `{m['config']['test_ratio']:.0%}`",
        f"- 超大簇保护阈值: `{m['config']['max_cluster_size']}`；代表规则: `{m['config']['representative_rule']}`",
        f"- 精确键: `{m['config']['exact_key']}`",
        f"- 近似键: SimHash{m['config']['similarity']['bits']} / 字符 {m['config']['similarity']['shingle_n']}-gram / "
        f"{m['config']['similarity']['blocks']}×{m['config']['similarity']['block_bits']} 位块索引 / 汉明 ≤ {m['config']['similarity']['hamming_threshold']}",
        "- 审计与切分共享 `textbench/similarity.py`，保证单一口径，避免口径漂移。",
        "",
        "## 3. 簇统计与样本账本",
        "",
        f"- 等价簇总数: **{st['total']}**（最大簇规模: {st['max_size']}）",
        f"- 有效簇: **{st['valid']}**；标签冲突隔离簇: **{st['label_conflict']}**；超大簇隔离: **{st['oversized_cluster']}**",
        f"- 隔离原因分布: `{m['quarantine_reasons']}`；隔离明细行数: **{len(q_rows)}**",
        f"- 源总行数: {total_src} → 主集有效行数: **{total_out}**（每簇保留 1 条代表，消除同集重复与权重偏置）",
        "",
        "| split | 行数 | 占比 |",
        "|---|---:|---:|",
    ]
    for name in SPLIT_NAMES:
        n = m["split_rows"][name]
        lines.append(f"| {name} | {n} | {n / total_out:.4%} |")
    lines += [
        "",
        "| 类别 | train | dev | test |",
        "|---|---:|---:|---:|",
    ]
    labels = list(next(iter(m["label_distribution"].values())).keys())
    for lab in labels:
        lines.append(
            f"| {lab} | {m['label_distribution']['train'][lab]} | "
            f"{m['label_distribution']['dev'][lab]} | {m['label_distribution']['test'][lab]} |"
        )
    lines += [
        "",
        "## 4. 隔离样本抽样（最多 12 条，文本截断至 60 字）",
        "",
        "| 簇 | 原因 | 源集 | 标签 | 文本 |",
        "|---|---|---|---:|---|",
    ]
    for d in q_rows[:12]:
        lines.append(f"| {d['cluster_id']} | {d['reason']} | {d['source_split']} | {d['label']} | {d['text'][:60]} |")
    lines += [
        "",
        "## 5. 谱系与制品指纹",
        "",
        "每条主集记录由 `cluster_id + source_split + source_line_no + label + text_md5` 溯源到源行；",
        "隔离明细见同目录 `quarantine.jsonl`（含 `reason` 与 `norm_text_md5`），完整配置与输出文件指纹见 `split_manifest.json`。",
        "",
        "| 产物 | SHA256 | 字节 | 行数 |",
        "|---|---|---:|---:|",
    ]
    for name, info in m["output_files"].items():
        lines.append(f"| {name} | `{info['sha256']}` | {info['size_bytes']} | {info['rows']} |")
    lines += [
        "",
        "## 6. 门禁验收（需以相同审计口径复跑确认）",
        "",
        "验收标准：跨集精确泄漏 = 0、跨集 SimHash 近似候选 = 0、同集标签冲突 = 0、同集精确重复行 = 0、同指纹重跑一致。",
        "复跑结果另存 `docs/reports/audit_report_clean_v1.md`，不改写原始门禁证据 `docs/reports/audit_report.md`。",
        "",
        "```text",
        "cd <PROJECT_ROOT>",
        "python -m textbench.split",
        "TEXTBENCH_DATA_DIR=data/clean/v1 TEXTBENCH_REPORT_NAME=audit_report_clean_v1.md \\",
        "  python -m textbench.audit",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    manifest = run()
    print(json.dumps({
        "run_id": manifest["run_id"],
        "version": manifest["version"],
        "artifact_fingerprint": manifest["artifact_fingerprint"],
        "cluster_stats": manifest["cluster_stats"],
        "split_rows": manifest["split_rows"],
        "quarantine_reasons": manifest["quarantine_reasons"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
