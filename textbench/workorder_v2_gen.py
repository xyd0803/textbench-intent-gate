"""L2 v2 · V1 P2 合规合成 2000 条与三道门禁（不覆盖任何 v1 冻结产物）。

职责：
1. 校验 5 份冻结契约 SHA256（v1 四份 + v2 新增 66 簇），fail-closed；
2. 按既定 Q1 配额（ID 1400 / OOD 300 / Clarify 200 / Adversarial 100）确定性合成；
3. 执行三道门禁：一致性 / 碰撞（内部、跨簇、新闻域负向） / 分布（配额、簇规模 3–12、别名 ≥30）；
4. 产出 data/workorder/v2/generated/ 与 docs/reports/workorder_v2_generation.md。

边界：零真实企业工单、零新闻语料出域；V1 仅 P2，本轮不调用外部大模型（P3 延后）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from textbench.data import PROJECT_ROOT, sha256_file
from textbench.llm_pipeline import desensitize
from textbench.workorder_data import (
    CONTRACT_DIR, FINGERPRINT_FILE,
    build_clusters, build_gram_index, build_negative_index,
    cluster_audit, load_contracts, make_lineage, max_jaccard,
    norm_text, validate_row,
)
from textbench.workorder_synth import CLUSTER_MAX, CLUSTER_MIN, MAX_JACCARD_LIMIT, SLOT_RE, _distribute

V2_CONTRACT = "workorder_synth_templates_v2.yaml"
OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v2" / "generated"
REPORT = PROJECT_ROOT / "docs" / "reports" / "workorder_v2_generation.md"
CODE_VERSION = "workorder-v2-p2-r1"
UID_PREFIX = "wo-v2"
SEED = 20261229
ROWS_TOTAL = 2000

# 非 ID 簇的中性前后缀槽位：不引入任何 ID 类 signals/aliases，仅扩充表述唯一性
NEUTRAL_SLOTS: dict[str, list[str]] = {
    "neutral_prefix": ["", "最新消息：", "待办：", "系统提示：", "备注：", "经办留言："],
    "neutral_tail": ["", "，请相关同事查收", "，待经办人核对", "，信息以系统为准",
                     "，烦请按流程办理", "，工作日内核复", "，已同步相关部门"],
}

# 类目专属参数池（v2 覆盖全部 8 类，避免跨类槽位噪声）
PARAM_BY_CLASS_V2: dict[str, list[str]] = {
    "EQ_REPAIR": ["温升超限 12℃", "油压掉至 4MPa", "轴承温升 18℃", "振动值 6.2mm/s", "液压压力下降 0.6MPa"],
    "QUAL_DEFECT": ["尺寸超差 0.3mm", "不良率 3.2%", "公差超出上限 0.15mm", "外观划伤 2 处", "毛刺高度 0.2mm"],
    "PROC_ANOMALY": ["炉温偏高 15℃", "压力波动 0.4MPa", "节拍变慢 12 秒", "流量低于下限 8%", "曲线偏离配方上限"],
    "SAFETY_HAZARD": ["现场已设警示带", "作业区已临时封控", "相邻工位已停机", "待安环到场复核"],
    "MAINT_ROUTINE": ["周计划第 3 项", "本月定保第 2 轮", "润滑点共 6 处", "滤网更换周期已到"],
    "SPARE_CONSUMABLE": ["安全库存余 2 件", "预计本周耗尽", "申领数量 4 套", "备用密封件不足"],
    "METROLOGY": ["有效期剩 5 天", "检定周期 12 个月", "扭矩复核值待录", "卡尺编号待核对"],
    "FACILITY_UTILITY": ["供气压力下降 0.3MPa", "回路电流波动 6A", "送风量下降 15%", "车间温升 4℃"],
}


def load_v2_contract() -> tuple[dict[str, Any], dict[str, str]]:
    """校验 v1 四份 + v2 一份共 5 份契约指纹，失败即 fail-closed。"""
    _, _, _, fp = load_contracts()
    path = CONTRACT_DIR / V2_CONTRACT
    actual = sha256_file(path)
    expected = fp["contracts"].get(V2_CONTRACT)
    if actual != expected:
        raise RuntimeError(f"v2 契约指纹不一致 fail-closed: {V2_CONTRACT} expected={expected} actual={actual}")
    return yaml.safe_load(path.read_text(encoding="utf-8")), fp["contracts"]


def _render(variant: str, rng: Any, slots: dict[str, list[str]],
            aliases: list[str], params: list[str] | None = None) -> str:
    mapping = {k: rng.choice(v) for k, v in slots.items()}
    if aliases:
        mapping["alias"] = rng.choice(aliases)
    if params:
        mapping["param"] = rng.choice(params)
    return SLOT_RE.sub(lambda m: mapping.get(m.group(1), m.group(0)), variant).strip()


def _cluster_quota(clusters: list[dict[str, Any]], total: int) -> dict[str, int]:
    counts = _distribute(total, len(clusters))
    return {c["id"]: n for c, n in zip(clusters, counts)}


def generate_v2(seed: int = SEED) -> tuple[list[dict[str, Any]], int]:
    """生成 2000 条确定性 P2 合成工单；异常隔离计数，绝不放宽门禁。"""
    import random

    classes, _, templates, _ = load_contracts()
    ext, _ = load_v2_contract()
    clusters = templates["clusters"] + yaml.safe_load(
        (CONTRACT_DIR / "workorder_synth_templates_full.yaml").read_text(encoding="utf-8")
    )["clusters"] + ext["clusters"]
    slots = {**templates["slots"], **ext.get("slots_v2", {}), **NEUTRAL_SLOTS}
    by_class = {c["id"]: c for c in classes["classes"]}
    id_quotas, tier_quotas = ext["v2_id_quotas"], ext["v2_tier_quotas"]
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
        is_id = cluster["tier"] == "id"
        aliases = by_class[cluster["class_id"]]["aliases"] if is_id else ["异常"]
        params = PARAM_BY_CLASS_V2.get(cluster["class_id"]) if is_id else ["数据待核"]
        options = (cluster["variants"] if is_id
                   else [f"{{neutral_prefix}}{v}{{neutral_tail}}" for v in cluster["variants"]])
        produced = 0
        for attempt in range(need * 60 + 60):
            if produced >= need:
                break
            t = _render(options[attempt % len(options)], rng, slots, aliases, params)
            if SLOT_RE.search(t):
                quarantined += 1
                continue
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
                "uid": f"{UID_PREFIX}-{len(rows) + 1:04d}",
                "source_tier": "P2",
                "source_id": f"code_version:{CODE_VERSION};seed:{seed}",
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
            raise RuntimeError(f"v2 模板簇 {cid} 生成不足: {produced}/{need}（隔离 {quarantined}）")
    if quarantined:
        print(f"[warn] 生成期隔离 {quarantined} 条候选，账本如实计数", file=sys.stderr)
    return rows, quarantined


def run_gates(rows: list[dict[str, Any]], quarantined: int) -> dict[str, Any]:
    classes, _, _, _ = load_contracts()
    ext, fps = load_v2_contract()
    id_quotas, tier_quotas = ext["v2_id_quotas"], ext["v2_tier_quotas"]

    errs = [(r["uid"], validate_row(r, classes)) for r in rows]
    bad = [(u, e) for u, e in errs if e]
    pii_total = sum(len(r["pii_hit"]) for r in rows)
    gate1 = {
        "status": "PASS" if not bad and pii_total == 0 and len(rows) == ROWS_TOTAL else "FAIL",
        "rows": len(rows), "schema_errors": len(bad), "pii_hits": pii_total,
        "lineage_verified": all(not e for _, e in errs),
        "quarantined_during_generation": quarantined,
        "length_min": min(len(r["text"]) for r in rows),
        "length_max": max(len(r["text"]) for r in rows),
        "length_avg": round(sum(len(r["text"]) for r in rows) / len(rows), 2),
        "length_contract": classes["length_contract"],
    }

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
    }

    tier_counts = dict(Counter(r["tier"] for r in rows))
    class_counts = dict(Counter(r["label_id"] for r in rows if r["tier"] == "id"))
    expected_tier = {"id": sum(id_quotas.values()), **tier_quotas}
    clusters_map = build_clusters(rows)
    sizes = [len(v) for v in clusters_map.values()]
    aliases_used: set[str] = set()
    alias_re = re.compile("|".join(re.escape(a) for a in
                                  sorted({a for c in classes["classes"] for a in c["aliases"]},
                                         key=len, reverse=True)))
    for r in rows:
        aliases_used.update(alias_re.findall(r["text"]))
    dist_ok = (tier_counts == expected_tier and class_counts == id_quotas
               and min(sizes) >= CLUSTER_MIN and max(sizes) <= CLUSTER_MAX
               and len(aliases_used) >= 30)
    gate3 = {
        "status": "PASS" if dist_ok else "FAIL",
        "tier_counts": tier_counts, "expected_tier": expected_tier,
        "class_counts": class_counts, "expected_class_counts": id_quotas,
        "head_tail_ratio": round(max(class_counts.values()) / min(class_counts.values()), 2)
        if class_counts else 0,
        "clusters": len(sizes), "cluster_size_min": min(sizes), "cluster_size_max": max(sizes),
        "cluster_size_bounds": [CLUSTER_MIN, CLUSTER_MAX],
        "aliases_observed": len(aliases_used), "alias_min_required": 30,
    }
    overall = "PASS" if all(g["status"] == "PASS" for g in (gate1, gate2, gate3)) else "FAIL"
    return {
        "run_id": f"workorder-v2-gen-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION,
        "contract_fingerprints": fps,
        "compliance": classes["compliance"],
        "confirmed_decisions": {
            "quota": "Q1_均衡_1.33:1", "gate": "H2=R1+R2",
            "zero_domain_signal": "Reject-OOD", "v1_route": "P2_only",
        },
        "overall_status": overall,
        "gate_1_consistency": gate1,
        "gate_2_collision": gate2,
        "gate_3_distribution": gate3,
        "cluster_audit": ca,
        "go_no_go": "GO" if overall == "PASS" else "NO-GO（隔离修复后复跑，不放宽门禁）",
        "next_stage": "V2 ≥80 条人工抽检落账 → V3 簇级原子切分 → V4 强硬闸版本化重标定 → V5 回测",
    }


def write_outputs(rows: list[dict[str, Any]], gates: dict[str, Any],
                  out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl = out_dir / "workorders.jsonl"
    jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    ledger = out_dir / "v2_validation.json"
    ledger.write_text(json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return jsonl, ledger


def render_report(g: dict[str, Any]) -> str:
    g1, g2, g3 = g["gate_1_consistency"], g["gate_2_collision"], g["gate_3_distribution"]
    lines = [
        "# L2 v2 · V1 P2 合规合成 2000 条与三道门禁账本",
        "",
        f"> run_id：`{g['run_id']}` ｜ 代码版本：`{g['code_version']}` ｜ 判定：**{g['overall_status']} / {g['go_no_go']}**",
        f"> 本轮契约：Q1 均衡 1.33:1 + H2=R1+R2 + `domain_signal_zero_hit` 判 Reject-OOD + V1 仅 P2",
        "> **口径声明**：全部为 P2 合规合成验证域，零真实企业工单、零新闻语料出域；"
        "v1 冻结产物与新闻域策略均未改动；本轮尚未抽检、切分、重标定与回测，**不报任何工单域性能指标**。",
        "",
        "## 1. 冻结契约（5 份 SHA256）",
        "",
        "| 契约 | SHA256 |",
        "|---|---|",
    ]
    for k, v in g["contract_fingerprints"].items():
        lines.append(f"| `{k}` | `{v}` |")
    lines += [
        "",
        "## 2. 三道门禁实测",
        "",
        "| 门禁 | 标准 | 实测 | 判定 |",
        "|---|---|---|---|",
        f"| G1 一致性 | 14 字段、谱系匹配、PII 0、15–120 字、2000 条 | "
        f"{g1['rows']} 条；schema 错 {g1['schema_errors']}、PII {g1['pii_hits']}；"
        f"长度 {g1['length_min']}–{g1['length_max']}（均值 {g1['length_avg']}）；生成期隔离 {g1['quarantined_during_generation']} | "
        f"**{g1['status']}** |",
        f"| G2 碰撞 | 内部精确 0、跨簇近邻 0、新闻域精确 0、Jaccard ≤{g2['jaccard_limit']} | "
        f"内部精确 {g2['internal_exact_duplicates']}、跨簇近邻 {g2['near_cross_cluster']}、"
        f"新闻域精确 {g2['news_exact_collisions']}、最大 3-gram Jaccard **{g2['news_max_3gram_jaccard']}** | "
        f"**{g2['status']}** |",
        f"| G3 分布 | Q1 配额精确、簇规模 3–12、别名 ≥30 | "
        f"ID {g3['tier_counts'].get('id')} / OOD {g3['tier_counts'].get('ood')} / "
        f"Clarify {g3['tier_counts'].get('clarify')} / Adv {g3['tier_counts'].get('adversarial')}；"
        f"头尾比 {g3['head_tail_ratio']}:1；{g3['clusters']} 簇规模 {g3['cluster_size_min']}–{g3['cluster_size_max']}；"
        f"别名 {g3['aliases_observed']} 组 | **{g3['status']}** |",
        "",
        "## 3. Q1 逐类配额核对",
        "",
        "| 类目 | 目标 | 实测 |",
        "|---|---:|---:|",
    ]
    for cls, q in g3["expected_class_counts"].items():
        lines.append(f"| `{cls}` | {q} | {g3['class_counts'].get(cls, 0)} |")
    lines += [
        "",
        "## 4. 历史快照（本轮对应 V2，后续迭代见 V3–V5 与 P3/P4 报告）",
        "",
        f"- {g['next_stage']}",
        "- 新闻域冻结策略 `m3-routing-v1`（0.639 / 0.5065）与工单 v1 策略 `6c4af1be...aacb` 不变。",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 v2 · V1 P2 合规合成 2000 条与三道门禁")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out", type=str, default=str(OUT_DIR))
    args = p.parse_args(argv)
    rows, quarantined = generate_v2(args.seed)
    gates = run_gates(rows, quarantined)
    j, l = write_outputs(rows, gates, Path(args.out))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(render_report(gates), encoding="utf-8")
    print(json.dumps({
        "run_id": gates["run_id"], "overall_status": gates["overall_status"],
        "rows": len(rows), "gate_1": gates["gate_1_consistency"]["status"],
        "gate_2": gates["gate_2_collision"]["status"],
        "gate_3": gates["gate_3_distribution"]["status"],
        "go_no_go": gates["go_no_go"], "jsonl": str(j), "ledger": str(l),
        "report": str(REPORT),
    }, ensure_ascii=False, indent=2))
    return 0 if gates["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
