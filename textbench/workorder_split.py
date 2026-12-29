"""L2 S4 · 工单簇级原子切分与六项泄漏审计（不可变制品）。

职责：
1. 以 exact + SimHash64(<=3) + template_id / device_group 的 Union-Find 等价簇为原子单位；
2. 标签冲突簇与超大簇整簇隔离，不改写标注；
3. 按 stratum 分层确定性分配 60/10/10/10/10（train/dev_calib/dev_holdout/test/stress）；
4. 独立复用 audit_cluster_leakage 做 6 项零泄漏门禁，任一 >0 即 FAIL；
5. 写入版本化目录与 SHA256 清单，不覆盖历史。

边界：不做训练、校准或回测；不改动新闻域冻结资产。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textbench.data import PROJECT_ROOT
from textbench.workorder_data import (
    audit_cluster_leakage,
    build_clusters,
    load_contracts,
    norm_text,
)

SOURCE_JSONL = PROJECT_ROOT / "data" / "workorder" / "v1" / "full" / "workorders.jsonl"
OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v1" / "split"
CODE_VERSION = "workorder-split-r1"
SEED = 20261229
SPLITS = ("train", "dev_calib", "dev_holdout", "test", "stress")
RATIOS = (0.60, 0.10, 0.10, 0.10, 0.10)
MAX_CLUSTER_SIZE = 24  # 超大簇整簇隔离，不截断或改写


def load_source(path: Path = SOURCE_JSONL) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def stratum_of(row: dict[str, Any]) -> str:
    return row["label_id"] if row["tier"] == "id" else row["tier"].upper()


def _largest_remainder(total: int, ratios: tuple[float, ...]) -> list[int]:
    raw = [total * r for r in ratios]
    base = [int(x) for x in raw]
    rem = total - sum(base)
    order = sorted(range(len(ratios)), key=lambda i: (raw[i] - base[i], -i), reverse=True)
    for i in order[:rem]:
        base[i] += 1
    return base


def split_by_cluster(rows: list[dict[str, Any]], seed: int = SEED,
                     ratios: tuple[float, ...] = RATIOS,
                     min_calib_clusters: dict[str, int] | None = None) -> dict[str, Any]:
    """按簇原子分层分配；冲突/超大簇整簇隔离。"""
    groups = build_clusters(rows)
    clusters: list[dict[str, Any]] = []
    quarantine_uids: set[str] = set()
    quarantined_clusters: list[dict[str, Any]] = []
    for cid, idxs in sorted(groups.items()):
        members = [rows[i] for i in idxs]
        labels = {stratum_of(r) for r in members}
        oversize = len(members) > MAX_CLUSTER_SIZE
        if len(labels) > 1 or oversize:
            reason = "label_conflict" if len(labels) > 1 else "oversize_cluster"
            quarantine_uids.update(r["uid"] for r in members)
            quarantined_clusters.append({"cluster_id": cid, "size": len(members), "reason": reason})
            continue
        clusters.append({"cluster_id": cid, "stratum": next(iter(labels)),
                         "size": len(members), "uids": [r["uid"] for r in members]})
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in clusters:
        by_stratum[c["stratum"]].append(c)
    split_of: dict[str, str] = {r["uid"]: "quarantine" for r in rows if r["uid"] in quarantine_uids}
    cluster_split: dict[str, str] = {}
    for stratum, clist in sorted(by_stratum.items()):
        rng = random.Random(seed + sum(ord(c) for c in stratum))
        shuffled = sorted(clist, key=lambda c: c["cluster_id"])
        rng.shuffle(shuffled)
        # 覆盖率保证：每 stratum 至少 1 簇进入每个 split（簇数 >=5 时），其余按给定比例分配
        if len(shuffled) >= len(SPLITS):
            alloc = [1] * len(SPLITS)
            extra = _largest_remainder(len(shuffled) - len(SPLITS), ratios)
            alloc = [a + b for a, b in zip(alloc, extra)]
        else:
            alloc = _largest_remainder(len(shuffled), ratios)
        # 校准集最小簇数保障（如每类 calib >=30 条需 >=3 簇），只从 train 借簇，不拆簇
        guard = (min_calib_clusters or {}).get(stratum, 0)
        if guard > alloc[1]:
            need = guard - alloc[1]
            take = min(need, max(0, alloc[0] - 1))
            alloc[0] -= take
            alloc[1] += take
        cursor = 0
        for split, count in zip(SPLITS, alloc):
            for c in shuffled[cursor:cursor + count]:
                cluster_split[c["cluster_id"]] = split
                for uid in c["uids"]:
                    split_of[uid] = split
            cursor += count
    return {"split_of": split_of, "cluster_split": cluster_split,
            "quarantined_clusters": quarantined_clusters, "clusters_total": len(groups),
            "clusters_assigned": len(cluster_split)}


def run_split(rows: list[dict[str, Any]], seed: int = SEED,
              ratios: tuple[float, ...] = RATIOS,
              min_calib_clusters: dict[str, int] | None = None) -> dict[str, Any]:
    """执行切分 + 六项零泄漏审计，返回账本与 split 行集合。"""
    classes, cost, _, fp = load_contracts()
    res = split_by_cluster(rows, seed, ratios=ratios, min_calib_clusters=min_calib_clusters)
    split_of = res["split_of"]
    audit = audit_cluster_leakage(rows, split_of)
    six = {
        "exact_cross": audit["exact_cross"],
        "near_cross": audit["near_cross"],
        "template_cross": audit["template_cross"],
        "device_cross": audit["device_cross"],
        "label_conflict_within": audit["label_conflict_within"],
        "duplicate_exact": audit["duplicate_exact"],
    }
    # audit_cluster_leakage 的 exact_cross 需显式按 split 校验（duplicate_exact 已覆盖同文本重复）
    exact_cross = 0
    owners: dict[str, str] = {}
    for r in rows:
        k = norm_text(r["text"])
        s = split_of[r["uid"]]
        if k in owners and owners[k] != s:
            exact_cross += 1
        else:
            owners[k] = s
    six["exact_cross"] = exact_cross

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_split[split_of[r["uid"]]].append(r)
    for name in by_split:
        by_split[name].sort(key=lambda x: x["uid"])

    split_sizes = {name: len(by_split.get(name, [])) for name in (*SPLITS, "quarantine")}
    stratum_by_split = {
        name: dict(Counter(stratum_of(r) for r in by_split.get(name, [])))
        for name in (*SPLITS, "quarantine")
    }
    cluster_by_split = dict(Counter(res["cluster_split"].values()))
    calib_per_class = {c["id"]: stratum_by_split["dev_calib"].get(c["id"], 0) for c in classes["classes"]}
    min_calib = cost["threshold_shift"]["min_calib_per_class"]
    ok = all(v == 0 for v in six.values()) and len(res["quarantined_clusters"]) == 0
    return {
        "run_id": f"workorder-split-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION,
        "source_rows": len(rows),
        "seed": seed,
        "splits": SPLITS,
        "ratios": list(ratios),
        "contract_fingerprints": fp["contracts"],
        "clusters_total": res["clusters_total"],
        "clusters_assigned": res["clusters_assigned"],
        "quarantined_clusters": res["quarantined_clusters"],
        "max_cluster_size_allowed": MAX_CLUSTER_SIZE,
        "split_sizes": split_sizes,
        "stratum_by_split": stratum_by_split,
        "cluster_by_split": cluster_by_split,
        "dev_calib_per_class": calib_per_class,
        "min_calib_per_class_required": min_calib,
        "calib_sufficient_for_per_class_shift": all(v >= min_calib for v in calib_per_class.values()),
        "leakage_audit": six,
        "overall_status": "PASS" if ok else "FAIL",
        "by_split": dict(by_split),
    }


def write_artifacts(result: dict[str, Any], out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """写不可变 split 制品与 SHA256 清单；已存在且完整则拒绝覆盖。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "split_manifest.json"
    if manifest_path.is_file():
        raise FileExistsError(f"不可变制品已存在，拒绝覆盖: {manifest_path}（请新建版本目录）")
    files: dict[str, Any] = {}
    for name in (*SPLITS, "quarantine"):
        rows = result["by_split"].get(name, [])
        p = out_dir / f"{name}.jsonl"
        content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
        # 用 write_bytes 保证 SHA256 与落盘字节一致（Windows 文本模式会做 CRLF 转换）
        p.write_bytes(content.encode("utf-8"))
        files[p.name] = {"rows": len(rows), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    audit_copy = {k: v for k, v in result.items() if k != "by_split"}
    (out_dir / "split_audit.json").write_text(
        json.dumps(audit_copy, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    manifest = {"run_id": result["run_id"], "code_version": result["code_version"],
                "seed": result["seed"], "overall_status": result["overall_status"],
                "leakage_audit": result["leakage_audit"],
                "split_sizes": result["split_sizes"],
                "calib_sufficient_for_per_class_shift": result["calib_sufficient_for_per_class_shift"],
                "files": files}
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 S4 · 工单簇级原子切分与六项零泄漏审计")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=str, default=str(OUT_DIR))
    args = p.parse_args(argv)
    result = run_split(load_source(), args.seed)
    manifest = write_artifacts(result, Path(args.out))
    print(json.dumps({"run_id": result["run_id"], "overall_status": result["overall_status"],
                      "split_sizes": result["split_sizes"],
                      "leakage_audit": result["leakage_audit"],
                      "calib_sufficient_for_per_class_shift": result["calib_sufficient_for_per_class_shift"],
                      "manifest": str(Path(args.out) / "split_manifest.json"),
                      "files": manifest["files"]}, ensure_ascii=False, indent=2))
    return 0 if result["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
