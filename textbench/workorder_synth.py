"""L2 · 合规合成工单引擎与 S2 500 条烟测三道门禁。

职责：
1. P2 确定性合成：标签由 class_id 契约锁定，模板簇按配额分配，slot 填充与别名覆盖；
2. 三道门禁：一致性（字段/谱系/PII/长度）→ 碰撞（内部/跨簇/新闻域负向）→ 分布（配额/长尾/簇规模/长度）；
3. 产出 JSONL 与账本报告（data/workorder/v1/smoke/，不入库）。

边界：P3 大模型模拟接口仅预留（generate_llm_enhanced），烟测默认不调用任何外部模型；
真实新闻语料仅以哈希与 3-gram 索引参与负向碰撞检测，绝不进入生成 prompt。
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from textbench.data import PROJECT_ROOT
from textbench.llm_pipeline import desensitize
from textbench.workorder_data import (
    CONTRACT_DIR,
    build_clusters,
    build_gram_index,
    build_negative_index,
    cluster_audit,
    load_contracts,
    make_lineage,
    max_jaccard,
    norm_text,
    validate_row,
)

OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v1" / "smoke"
FULL_OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v1" / "full"
CODE_VERSION = "workorder-smoke-r1"
FULL_CODE_VERSION = "workorder-full-r1"
SEED = 20261229

# 500 条烟测配额：ID 350（长尾 3.27:1）+ OOD 75 + Clarify 50 + Adversarial 25
SMOKE_ID_QUOTAS = {
    "EQ_REPAIR": 72, "QUAL_DEFECT": 62, "PROC_ANOMALY": 52,
    "MAINT_ROUTINE": 44, "SPARE_CONSUMABLE": 38,
    "FACILITY_UTILITY": 34, "METROLOGY": 26, "SAFETY_HAZARD": 22,
}
SMOKE_TIER_QUOTAS = {"ood": 75, "clarify": 50, "adversarial": 25}
MAX_JACCARD_LIMIT = 0.55
CLUSTER_MIN, CLUSTER_MAX = 3, 12
SLOT_RE = re.compile(r"\{([a-z_]+)\}")


def _distribute(total: int, buckets: int) -> list[int]:
    base, rem = divmod(total, buckets)
    return [base + (1 if i < rem else 0) for i in range(buckets)]


def _render(variant: str, rng: random.Random, slots: dict[str, list[str]],
            aliases: list[str], params: list[str] | None = None) -> str:
    mapping = {k: rng.choice(v) for k, v in slots.items()}
    if aliases:
        mapping["alias"] = rng.choice(aliases)
    if params:
        mapping["param"] = rng.choice(params)
    text = SLOT_RE.sub(lambda m: mapping.get(m.group(1), m.group(0)), variant)
    return text.strip()


def _cluster_quota(clusters: list[dict[str, Any]], total: int) -> dict[str, int]:
    counts = _distribute(total, len(clusters))
    return {c["id"]: n for c, n in zip(clusters, counts)}


def generate_rows(scale: str = "smoke", seed: int = SEED) -> list[dict[str, Any]]:
    """生成确定性 P2 合成工单（smoke=500 / full=1200）；异常隔离计数，绝不放宽门禁。"""
    if scale not in {"smoke", "full"}:
        raise ValueError(f"未知 scale: {scale}")
    classes, _, templates, _ = load_contracts()
    slots = templates["slots"]
    by_class = {c["id"]: c for c in classes["classes"]}
    if scale == "smoke":
        clusters = templates["clusters"]
        id_quotas, tier_quotas = SMOKE_ID_QUOTAS, SMOKE_TIER_QUOTAS
        code_version, uid_prefix = CODE_VERSION, "wo-smoke"
    else:
        # load_contracts() 已校验 full 扩展契约的冻结 SHA256
        ext = yaml.safe_load((CONTRACT_DIR / "workorder_synth_templates_full.yaml").read_text(encoding="utf-8"))
        clusters = templates["clusters"] + ext["clusters"]
        id_quotas, tier_quotas = ext["full_id_quotas"], ext["full_tier_quotas"]
        code_version, uid_prefix = FULL_CODE_VERSION, "wo-full"
    quotas: dict[str, int] = {}
    for cid, q in id_quotas.items():
        quotas.update(_cluster_quota([c for c in clusters if c["class_id"] == cid], q))
    for tier, q in tier_quotas.items():
        quotas.update(_cluster_quota([c for c in clusters if c["tier"] == tier], q))

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    quarantined = 0
    for cluster in clusters:
        cid = cluster["id"]
        need = quotas.get(cid, 0)
        aliases = by_class[cluster["class_id"]]["aliases"] if cluster["tier"] == "id" else []
        params = templates.get("param_by_class", {}).get(cluster["class_id"])
        options = cluster["variants"]
        produced = 0
        for attempt in range(need * 40 + 40):
            if produced >= need:
                break
            t = _render(options[attempt % len(options)], rng, slots, aliases, params)
            k = norm_text(t)
            if k in seen:
                continue
            clean, hits = desensitize(t)
            if hits or clean != t:
                quarantined += 1
                continue
            lo = classes["length_contract"]["min_chars"]
            hi = classes["length_contract"]["max_chars"]
            if not (lo <= len(t) <= hi):
                quarantined += 1
                continue
            label_id = cluster["class_id"]
            row = {
                "uid": f"{uid_prefix}-{len(rows) + 1:04d}",
                "source_tier": "P2",
                "source_id": f"code_version:{code_version};seed:{seed}",
                "template_id": cid,
                "device_group": cluster["device_group"],
                "text": t,
                "label_id": label_id,
                "label_name": by_class[label_id]["name"] if label_id in by_class else "兜底/待澄清",
                "tier": cluster["tier"],
                "ood_signals": list(cluster.get("ood_signals", [])),
                "pii_hit": [],
                "cost_weight": by_class[label_id]["cost_weight"] if label_id in by_class else 0.0,
                "lineage_sha256": "",
                "review_status": "pending_human_review",
            }
            row["lineage_sha256"] = make_lineage(row)
            if validate_row(row, classes):
                quarantined += 1
                continue
            seen.add(k)
            rows.append(row)
            produced += 1
        if produced != need:
            raise RuntimeError(f"模板簇 {cid} 生成不足: {produced}/{need}（隔离 {quarantined}）")
    if quarantined:
        print(f"[warn] 生成期隔离 {quarantined} 条候选，账本如实计数", file=sys.stderr)
    return rows


def generate_smoke(seed: int = SEED) -> list[dict[str, Any]]:
    return generate_rows("smoke", seed)


def generate_full(seed: int = SEED) -> list[dict[str, Any]]:
    return generate_rows("full", seed)


def run_gates(rows: list[dict[str, Any]], scale: str = "smoke") -> dict[str, Any]:
    """执行三道门禁并返回账本；任何一项 FAIL 均不得进入后续标定。"""
    if scale not in {"smoke", "full"}:
        raise ValueError(f"未知 scale: {scale}")
    classes, _, templates, fp = load_contracts()
    if scale == "smoke":
        id_quotas, tier_quotas = SMOKE_ID_QUOTAS, SMOKE_TIER_QUOTAS
        code_version, run_prefix = CODE_VERSION, "workorder-smoke"
        next_stage = "S3 扩至 1200–2000 条 + ≥80 条人工抽检；S4 簇级原子切分；S5 独立重标定"
    else:
        ext = yaml.safe_load((CONTRACT_DIR / "workorder_synth_templates_full.yaml").read_text(encoding="utf-8"))
        id_quotas, tier_quotas = ext["full_id_quotas"], ext["full_tier_quotas"]
        code_version, run_prefix = FULL_CODE_VERSION, "workorder-full"
        next_stage = "S3 人工抽检 ≥80 条落账（Wilson 下界）；S4 簇级原子切分审计；S5 独立重标定；S6 回测与跨场景对照"
    # 门禁 1：一致性
    errs = [(r["uid"], validate_row(r, classes)) for r in rows]
    bad = [(u, e) for u, e in errs if e]
    pii_total = sum(len(r["pii_hit"]) for r in rows)
    gate1 = {
        "status": "PASS" if not bad and pii_total == 0 else "FAIL",
        "rows": len(rows),
        "schema_errors": len(bad),
        "pii_hits": pii_total,
        "lineage_verified": all(not e for _, e in errs),
        "length_min": min(len(r["text"]) for r in rows),
        "length_max": max(len(r["text"]) for r in rows),
        "length_avg": round(sum(len(r["text"]) for r in rows) / len(rows), 2),
    }

    # 门禁 2：碰撞（内部 + 新闻域负向）
    exact_seen: dict[str, str] = {}
    exact_dup = 0
    for r in rows:
        k = norm_text(r["text"])
        if k in exact_seen:
            exact_dup += 1
        else:
            exact_seen[k] = r["uid"]
    ca = cluster_audit(rows)
    negative_exact, negative_cand, neg_meta = build_negative_index()
    gram_index = build_gram_index(negative_cand)
    news_exact_hits = sum(1 for k in exact_seen if k in negative_exact)
    max_j, max_hit = 0.0, None
    for r in rows:
        j, h = max_jaccard(r["text"], negative_cand, gram_index)
        if j > max_j:
            max_j, max_hit = j, h
    gate2 = {
        "status": "PASS" if (exact_dup == 0 and ca["near_cross_cluster"] == 0
                             and news_exact_hits == 0 and max_j <= MAX_JACCARD_LIMIT) else "FAIL",
        "internal_exact_duplicates": exact_dup,
        "near_within_cluster": ca["near_within_cluster"],
        "near_cross_cluster": ca["near_cross_cluster"],
        "news_exact_collisions": news_exact_hits,
        "news_max_3gram_jaccard": round(max_j, 6),
        "news_max_jaccard_sha16": max_hit,
        "jaccard_limit": MAX_JACCARD_LIMIT,
        "negative_index": neg_meta,
        "note": "同簇近似为模板重复簇的预期证据；跨簇近似与新闻域碰撞容忍度 0",
    }

    # 门禁 3：分布合理性
    tier_counts = dict(Counter(r["tier"] for r in rows))
    class_counts = dict(Counter(r["label_id"] for r in rows if r["tier"] == "id"))
    expected_tier = {"id": sum(id_quotas.values()), **tier_quotas}
    clusters_map = build_clusters(rows)
    sizes = [len(v) for v in clusters_map.values()]
    aliases_used = set()
    alias_re = re.compile("|".join(re.escape(a) for a in
                                  sorted({a for c in classes["classes"] for a in c["aliases"]},
                                         key=len, reverse=True)))
    for r in rows:
        aliases_used.update(alias_re.findall(r["text"]))
    tail_ratio = round(max(class_counts.values()) / min(class_counts.values()), 2) if class_counts else 0
    dist_ok = (tier_counts == expected_tier and class_counts == id_quotas
               and min(sizes) >= CLUSTER_MIN and max(sizes) <= CLUSTER_MAX
               and len(aliases_used) >= 30)
    gate3 = {
        "status": "PASS" if dist_ok else "FAIL",
        "tier_counts": tier_counts,
        "expected_tier": expected_tier,
        "class_counts": class_counts,
        "head_tail_ratio": tail_ratio,
        "clusters": len(sizes),
        "cluster_size_min": min(sizes),
        "cluster_size_max": max(sizes),
        "cluster_size_bounds": [CLUSTER_MIN, CLUSTER_MAX],
        "aliases_observed": len(aliases_used),
        "alias_min_required": 30,
    }
    overall = "PASS" if all(g["status"] == "PASS" for g in (gate1, gate2, gate3)) else "FAIL"
    return {
        "run_id": f"{run_prefix}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "scale": scale,
        "code_version": code_version,
        "contract_fingerprints": fp["contracts"],
        "compliance": classes["compliance"],
        "overall_status": overall,
        "gate_1_consistency": gate1,
        "gate_2_collision": gate2,
        "gate_3_distribution": gate3,
        "cluster_audit": ca,
        "go_no_go": "GO" if overall == "PASS" else "NO-GO（隔离修复后复跑，不放宽门禁）",
        "next_stage": next_stage,
    }


def write_outputs(rows: list[dict[str, Any]], gates: dict[str, Any],
                  out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "workorders.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ledger = out_dir / ("full_validation.json" if gates.get("scale") == "full" else "smoke_validation.json")
    ledger.write_text(json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return jsonl, ledger


def generate_llm_enhanced(*_args: Any, **_kwargs: Any) -> None:
    """P3 预留接口：S3 扩量时复用 llm_pipeline.py 适配器，标签仍由模板契约锁定。

    烟测阶段禁止调用：无外部 API 凭据即 fail-closed，不进入 S2 门禁。
    """
    raise RuntimeError("P3 LLM 增强仅在 S3 扩量阶段启用；烟测仅用 P2 确定性合成")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 · 合规合成工单与三道门禁（smoke=500 / full=1200）")
    p.add_argument("--scale", choices=["smoke", "full"], default="smoke")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args(argv)
    out = Path(args.out) if args.out else (FULL_OUT_DIR if args.scale == "full" else OUT_DIR)
    rows = generate_rows(args.scale, args.seed)
    gates = run_gates(rows, args.scale)
    j, l = write_outputs(rows, gates, out)
    ledger_name = "full_validation.json" if args.scale == "full" else "smoke_validation.json"
    print(json.dumps({"run_id": gates["run_id"], "scale": args.scale,
                      "overall_status": gates["overall_status"], "rows": len(rows),
                      "gate_1": gates["gate_1_consistency"]["status"],
                      "gate_2": gates["gate_2_collision"]["status"],
                      "gate_3": gates["gate_3_distribution"]["status"],
                      "go_no_go": gates["go_no_go"],
                      "jsonl": str(j), "ledger": str(out / ledger_name)},
                     ensure_ascii=False, indent=2))
    return 0 if gates["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
