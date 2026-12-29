"""L2 · 工单验证域数据契约、指纹校验、谱系与簇级防泄漏审计。

职责：
1. 校验三份工单契约 YAML 的冻结 SHA256 指纹（fail-closed）；
2. 字段谱系、PII 与标签契约校验（复用 8 类 PII 检测）；
3. 精确键 + SimHash64 + template_id / device_group 强约束的 Union-Find 等价簇；
4. 跨集泄漏审计与新闻域负向碰撞索引（真实语料只以哈希/n-gram 索引参与，不出域）。

边界：不生成文本、不做训练、不改写任何新闻域冻结资产。
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from textbench.data import PROJECT_ROOT, sha256_file
from textbench.llm_pipeline import desensitize
from textbench.similarity import hamming, near_pairs, norm_text, simhash

CONTRACT_DIR = PROJECT_ROOT / "configs"
FINGERPRINT_FILE = CONTRACT_DIR / "workorder_contract_fingerprints.json"
CONTRACT_FILES = (
    "workorder_classes.yaml",
    "workorder_cost_matrix.yaml",
    "workorder_synth_templates.yaml",
    "workorder_synth_templates_full.yaml",
)
FIELDS = (
    "uid", "source_tier", "source_id", "template_id", "device_group", "text",
    "label_id", "label_name", "tier", "ood_signals", "pii_hit", "cost_weight",
    "lineage_sha256", "review_status",
)
LINEAGE_CORE = (
    "source_tier", "source_id", "template_id", "device_group", "text",
    "label_id", "tier", "ood_signals",
)


class WorkOrderContractError(Exception):
    """工单契约/门禁破坏时抛出，调用方必须 fail-closed。"""


def load_contracts() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """加载并校验四份契约的冻结指纹；任何不一致立即 fail-closed。"""
    fp = json.loads(FINGERPRINT_FILE.read_text(encoding="utf-8"))
    contracts: dict[str, dict[str, Any]] = {}
    for name in CONTRACT_FILES:
        path = CONTRACT_DIR / name
        actual = sha256_file(path)
        expected = fp["contracts"].get(name)
        if actual != expected:
            raise WorkOrderContractError(
                f"契约指纹不一致 fail-closed: {name} expected={expected} actual={actual}"
            )
        contracts[name] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return (contracts["workorder_classes.yaml"],
            contracts["workorder_cost_matrix.yaml"],
            contracts["workorder_synth_templates.yaml"], fp)


def make_lineage(row: dict[str, Any]) -> str:
    payload = {k: row.get(k) for k in LINEAGE_CORE}
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def validate_row(row: dict[str, Any], classes: dict[str, Any]) -> list[str]:
    """单条记录契约校验；返回错误列表，空列表代表通过。"""
    errors: list[str] = []
    missing = [k for k in FIELDS if k not in row]
    if missing:
        return [f"缺字段: {missing}"]
    if row["lineage_sha256"] != make_lineage(row):
        errors.append("lineage_sha256 不匹配")
    valid_labels = {c["id"] for c in classes["classes"]} | {c["id"] for c in classes["non_id_labels"]}
    if row["label_id"] not in valid_labels:
        errors.append(f"非法 label_id: {row['label_id']}")
    text = row["text"]
    lo = classes["length_contract"]["min_chars"]
    hi = classes["length_contract"]["max_chars"]
    if not (lo <= len(text) <= hi):
        errors.append(f"长度越界: {len(text)}")
    clean, hits = desensitize(text)
    if clean != text or hits or row["pii_hit"]:
        errors.append(f"PII 命中: {hits or row['pii_hit']}")
    if row["tier"] not in {"id", "ood", "clarify", "adversarial"}:
        errors.append(f"非法 tier: {row['tier']}")
    if row["tier"] == "id" and row["label_id"] not in {c["id"] for c in classes["classes"]}:
        errors.append("id 层必须使用 8 类真值标签")
    if row["tier"] in {"ood", "clarify", "adversarial"} and row["label_id"] not in {"UNKNOWN_QUEUE", "AMBIGUOUS"}:
        errors.append("非 id 层不得使用 8 类真值标签")
    if row["review_status"] != "pending_human_review":
        errors.append("未抽检记录必须为 pending_human_review")
    return errors


def tri_grams(text: str) -> set[str]:
    s = norm_text(text)
    return {s[i:i + 3] for i in range(max(0, len(s) - 2))}


def build_gram_index(candidates: list[tuple[str, set[str]]]) -> dict[str, list[int]]:
    """3-gram 倒排索引，避免对 15722 条负向样本做全量两两比较。"""
    index: dict[str, list[int]] = defaultdict(list)
    for i, (_, grams) in enumerate(candidates):
        for g in grams:
            index[g].append(i)
    return dict(index)


def max_jaccard(text: str, candidates: list[tuple[str, set[str]]],
                index: dict[str, list[int]] | None = None) -> tuple[float, str | None]:
    """与负向候选集比较最大 3-gram Jaccard，返回 (值, 命中文本哈希)。"""
    g = tri_grams(text)
    if not g:
        return 0.0, None
    if index is None:
        idxs = range(len(candidates))
    else:
        pool: set[int] = set()
        for gram in g:
            pool.update(index.get(gram, ()))
        idxs = pool
    best, best_h = 0.0, None
    for i in idxs:
        other_text, other_g = candidates[i]
        if not other_g:
            continue
        inter = len(g & other_g)
        if inter == 0:
            continue
        j = inter / len(g | other_g)
        if j > best:
            best, best_h = j, hashlib.sha256(other_text.encode("utf-8")).hexdigest()[:16]
    return best, best_h


def build_negative_index(sample_limit: int = 15722) -> tuple[set[str], list[tuple[str, set[str]]], dict[str, Any]]:
    """构建新闻域负向碰撞索引：全量精确键 + 确定性分层抽样 3-gram。

    新闻文本仅用于本进程内哈希与 n-gram 索引，不进入任何生成 prompt，不写回工单数据。
    """
    clean_dir = PROJECT_ROOT / "data" / "clean" / "v1"
    bench_dir = PROJECT_ROOT / "data" / "benchmark" / "v5"
    exact: set[str] = set()
    all_texts: list[str] = []
    for name in ("train.txt", "dev.txt", "test.txt"):
        p = clean_dir / name
        if not p.is_file():
            raise WorkOrderContractError(f"缺少新闻主集文件: {p}")
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if "\t" in line:
                t = line.rsplit("\t", 1)[0]
                exact.add(norm_text(t))
                all_texts.append(t)
    for p in sorted(bench_dir.glob("*.jsonl")):
        if p.name == "quarantine.jsonl":
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            t = obj.get("text") or obj.get("title") or ""
            if t:
                exact.add(norm_text(t))
                all_texts.append(t)
    step = max(1, len(all_texts) // sample_limit)
    sampled = all_texts[::step][:sample_limit]
    cand = [(t, tri_grams(t)) for t in sampled]
    return exact, cand, {"exact_rows": len(exact), "sampled_rows": len(cand)}


class UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_clusters(rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    """按 exact + SimHash64(<=3) + template_id + device_group 构建等价簇。"""
    uf = UnionFind(len(rows))
    by_exact: dict[str, int] = {}
    by_template: dict[str, int] = {}
    by_device: dict[str, int] = {}
    for i, r in enumerate(rows):
        k = norm_text(r["text"])
        if k in by_exact:
            uf.union(by_exact[k], i)
        else:
            by_exact[k] = i
        tk, dk = r["template_id"], r["device_group"]
        if tk in by_template:
            uf.union(by_template[tk], i)
        else:
            by_template[tk] = i
        if dk in by_device:
            uf.union(by_device[dk], i)
        else:
            by_device[dk] = i
    for a, b, _ in near_pairs([r["text"] for r in rows]):
        uf.union(a, b)
    groups: dict[str, list[int]] = defaultdict(list)
    for i in range(len(rows)):
        groups[f"wo-cluster-{uf.find(i):04d}"].append(i)
    return dict(groups)


def audit_cluster_leakage(rows: list[dict[str, Any]], split_of: dict[str, str]) -> dict[str, Any]:
    """审计跨 split 的精确/近似/模板/设备/标签冲突泄漏。"""
    splits = sorted(set(split_of.values()))
    out: dict[str, Any] = {
        "exact_cross": 0, "near_cross": 0, "template_cross": 0,
        "device_cross": 0, "label_conflict_within": 0, "duplicate_exact": 0,
        "splits": splits,
    }
    seen: dict[str, str] = {}
    for r in rows:
        k = norm_text(r["text"])
        if k in seen:
            out["duplicate_exact"] += 1
        else:
            seen[k] = r["uid"]
    for field, key in (("template_id", "template_cross"), ("device_group", "device_cross")):
        owners: dict[str, str] = {}
        for r in rows:
            v = r[field]
            s = split_of[r["uid"]]
            if v in owners and owners[v] != s:
                out[key] += 1
            else:
                owners[v] = s
    near = near_pairs([r["text"] for r in rows],
                      ranks=[splits.index(split_of[r["uid"]]) for r in rows])
    out["near_cross"] = len(near)
    by_split_label: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in rows:
        if r["tier"] == "id":
            by_split_label[(split_of[r["uid"]], norm_text(r["text"]))].add(r["label_id"])
    out["label_conflict_within"] = sum(1 for v in by_split_label.values() if len(v) > 1)
    return out


def cluster_audit(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """模板簇规模与内部相似度审计（同簇近似是防泄漏设计的预期证据）。"""
    groups = build_clusters(rows)
    sizes = [len(v) for v in groups.values()]
    texts = [r["text"] for r in rows]
    all_near = near_pairs(texts)
    idx_cluster: list[str | None] = [None] * len(rows)
    for cid, idx in groups.items():
        for i in idx:
            idx_cluster[i] = cid
    within = sum(1 for a, b, _ in all_near if idx_cluster[a] == idx_cluster[b])
    cross = len(all_near) - within
    return {
        "clusters": len(groups),
        "min_size": min(sizes) if sizes else 0,
        "max_size": max(sizes) if sizes else 0,
        "near_within_cluster": within,
        "near_cross_cluster": cross,
    }
