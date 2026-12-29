"""L2 v2 · P3 自然度增强（<=30% 混入）与 A/B 对照。

职责：
1. preflight：校验 7 份冻结契约指纹；external 模式无凭据即 fail-closed，不伪造生成；
2. in_session 模式：由项目内生成的冻结口语化句式库按锁定槽位契约渲染 <=600 条，
   类目/风险等级/template_id/device_group 全部由引擎外部写入，LLM 不裁决标签；
3. 独立校验器：14 字段谱系、8 类 PII 0、类目词典与独占信号/安全红线验证、无占位符；
4. 三道门禁：一致性（含 <=30% 混入硬闸）/ 碰撞（内部、P2、新闻域负向索引、Jaccard<=0.55）/ 分布；
5. ab 子命令：A=P2 train，B=P2 train+P3，沿用冻结阈值与 H2 硬闸，在 test+stress 只评一次。

边界：P3 全部落入 train 侧独立簇，不污染 calib/holdout/test/stress；
不改动新闻域与工单 v1/v2 冻结资产；仍属 P2/P3 合规合成验证域，非真实生产工单。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from textbench.data import PROJECT_ROOT, sha256_file
from textbench.llm_pipeline import (
    AccessPolicy,
    _call_external_batch,
    _endpoint_chat_url,
    _parse_external_content,
    desensitize,
)
from textbench.workorder_data import (
    CONTRACT_DIR,
    FINGERPRINT_FILE,
    build_clusters,
    build_gram_index,
    build_negative_index,
    load_contracts,
    make_lineage,
    max_jaccard,
    norm_text,
    validate_row,
)
from textbench.workorder_p3_collocation import (
    ROLE_SLOTS, alias_pool, collocation_errors, verify_role_coverage,
)
from textbench.workorder_synth import MAX_JACCARD_LIMIT, SLOT_RE
from textbench.workorder_v2_gen import NEUTRAL_SLOTS

P3_CONTRACT = "workorder_p3_natural_styles.yaml"
P3_CONTRACT_V2 = "workorder_p3_natural_styles_v2.yaml"
P3_V2_FINGERPRINT_FILE = CONTRACT_DIR / "workorder_p3_v2_contract_fingerprints.json"
P2_JSONL = PROJECT_ROOT / "data" / "workorder" / "v2" / "generated" / "workorders.jsonl"
V2_SPLIT = PROJECT_ROOT / "data" / "workorder" / "v2" / "split"
OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v3" / "p3"
REPORT = PROJECT_ROOT / "docs" / "reports" / "workorder_p3_generation.md"
AB_DIR = PROJECT_ROOT / "data" / "workorder" / "v3" / "ab"
CODE_VERSION = "workorder-p3-r1"
CODE_VERSION_R2 = "workorder-p3-r2"
SEED = 20261231
UID_PREFIX = "wo-p3"
FIELDS = (
    "uid", "source_tier", "source_id", "template_id", "device_group", "text",
    "label_id", "label_name", "tier", "ood_signals", "pii_hit", "cost_weight",
    "lineage_sha256", "review_status",
)
# 类目专属槽位池：杜绝共享槽位引入他类独占信号（P3 标签一致性硬约束）
PART_BY_CLASS_P3: dict[str, list[str]] = {
    "EQ_REPAIR": ["主轴轴承", "液压泵", "伺服电机", "传动皮带"],
    "QUAL_DEFECT": ["外观件", "抽检样件", "返工件", "批次成品"],
    "PROC_ANOMALY": ["炉温段", "配方参数", "流量阀", "节拍工位"],
    "SAFETY_HAZARD": ["联锁回路", "安全门", "光栅", "急停按钮"],
    "MAINT_ROUTINE": ["滤网", "润滑点", "冷却风机", "传动皮带"],
    "SPARE_CONSUMABLE": ["密封圈", "冷却风机", "导轨", "备用密封件"],
    "METROLOGY": ["卡尺", "扭力表", "量具", "检定砝码"],
    "FACILITY_UTILITY": ["厂务管廊", "照明回路", "空压机滤芯", "冷却塔"],
}
# 非 ID 层专属中性前后缀（与 P2 措辞不同，且不含任何 ID 类独占信号）
P3_NEUTRAL_PREFIX: list[str] = ["", "顺手记一条：", "群里转来的：", "今天收到：", "留言板上有条：", "补录一条："]
P3_NEUTRAL_TAIL: list[str] = ["", "，麻烦相关人员看一下", "，这条先存档", "，请按内部流程走", "，已同步给对接同事"]
ACTION_BY_P3: list[str] = [
    "麻烦班组核一下", "现场再确认下", "先压住别流转", "补张现场照片", "回头回个话", "顺手记到台账里",
]
PARAM_BY_CLASS_P3: dict[str, list[str]] = {
    "EQ_REPAIR": ["温升超限 15℃", "油压跌到 3.8MPa", "轴承温升 21℃", "振动值 7.1mm/s", "液压管渗油"],
    "QUAL_DEFECT": ["尺寸超差 0.22mm", "不良率 4.1%", "公差偏出 0.12mm", "外观擦伤 3 处", "毛刺高 0.15mm"],
    "PROC_ANOMALY": ["炉温偏高 18℃", "压力波动 0.5MPa", "节拍慢了 9 秒", "流量低于下限 6%", "曲线偏离配方区"],
    "SAFETY_HAZARD": ["周边已拉警戒带", "该区域临时封住", "邻近工位先停了", "请安环专员到场"],
    "MAINT_ROUTINE": ["周计划第 5 项", "本月定保第 3 轮", "润滑点共 8 处", "滤网该换了"],
    "SPARE_CONSUMABLE": ["安全库存余 3 件", "照这速度本周用完", "申领数量 6 套", "备用密封件不够"],
    "METROLOGY": ["有效期剩 8 天", "检定周期 6 个月", "扭矩复核待录", "卡尺编号还没对"],
    "FACILITY_UTILITY": ["供气有点不稳", "送风量掉了 12%", "回路电流波动 8A", "车间温升 5℃", "管廊有异动"],
}


def load_p3_contract(name: str = P3_CONTRACT) -> tuple[dict[str, Any], dict[str, str]]:
    """按契约名加载并校验指纹；v2 使用独立指纹清单，绝不改动 v2 冻结的 7 份清单。"""
    _, _, _, fp = load_contracts()
    if name == P3_CONTRACT_V2:
        v2_fp = json.loads(P3_V2_FINGERPRINT_FILE.read_text(encoding="utf-8"))
        base_sha = sha256_file(FINGERPRINT_FILE)
        if v2_fp.get("base_contract_fingerprints_sha256") != base_sha:
            raise RuntimeError("P3 r2 fail-closed：基线 7 份契约指纹清单被改动")
        path = CONTRACT_DIR / name
        actual = sha256_file(path)
        expected = v2_fp["contracts"].get(name)
        if actual != expected:
            raise RuntimeError(f"P3 r2 契约指纹不一致 fail-closed: expected={expected} actual={actual}")
        return yaml.safe_load(path.read_text(encoding="utf-8")), {**fp["contracts"], name: actual}
    path = CONTRACT_DIR / name
    actual = sha256_file(path)
    expected = fp["contracts"].get(name)
    if actual != expected:
        raise RuntimeError(f"P3 契约指纹不一致 fail-closed: expected={expected} actual={actual}")
    return yaml.safe_load(path.read_text(encoding="utf-8")), fp["contracts"]


def external_preflight() -> dict[str, str]:
    """P3-0：外部 LLM 凭据检查；任一缺失即 fail-closed，不降级伪造。"""
    required = ("TEXTBENCH_LLM_TOKEN", "TEXTBENCH_LLM_ENDPOINT",
                "TEXTBENCH_LLM_MODEL", "TEXTBENCH_LLM_ACCESS")
    missing = [k for k in required if not os.environ.get(k)]
    if missing:
        raise RuntimeError(
            "P3-0 fail-closed：外部 LLM 凭据缺失 " + ",".join(missing) +
            "；未提供凭据时不伪造外部模型产出，请使用 --mode in_session 或配置环境变量"
        )
    if os.environ.get("TEXTBENCH_LLM_ACCESS") != "grant":
        raise RuntimeError("P3-0 fail-closed：TEXTBENCH_LLM_ACCESS != grant")
    token = os.environ["TEXTBENCH_LLM_TOKEN"]
    token.encode("ascii")  # 非 ASCII 凭据由 _call_external_batch 拦截
    url = _endpoint_chat_url(os.environ["TEXTBENCH_LLM_ENDPOINT"])
    return {"url": url, "model": os.environ["TEXTBENCH_LLM_MODEL"],
            "token_present": True, "contains_corpus_text": False}


def exclusive_signals(classes: dict[str, Any]) -> tuple[dict[str, set[str]], set[str]]:
    """只把恰好属于一个类的 signals 视为独占证据；另返回安全红线词集合。"""
    owner: dict[str, set[str]] = defaultdict(set)
    for c in classes["classes"]:
        for w in c["signals"]:
            owner[w].add(c["id"])
    exclusive = {w: owners for w, owners in owner.items() if len(owners) == 1}
    return exclusive, set(classes["safety_hard_rule"]["keywords"])


def validate_p3_text(text: str, row_meta: dict[str, Any], classes: dict[str, Any],
                     exclusive: dict[str, set[str]], safety_words: set[str]) -> list[str]:
    """独立标签一致性校验器：文本须唯一支持外部锁定的 label_id，否则隔离。"""
    errors: list[str] = []
    if SLOT_RE.search(text):
        errors.append("未渲染占位符")
    if not (15 <= len(text) <= 120):
        errors.append(f"长度越界:{len(text)}")
    clean, hits = desensitize(text)
    if clean != text or hits:
        errors.append(f"PII:{hits}")
    by_class = {c["id"]: c for c in classes["classes"]}
    cid = row_meta["label_id"]
    tier = row_meta["tier"]
    if tier == "id":
        c = by_class[cid]
        if not any(a in text for a in c["aliases"]):
            errors.append("未命中本类别名")
        own_alias_text = " ".join(c["aliases"])
        for w, owners in exclusive.items():
            if w in text and cid not in owners and w not in own_alias_text:
                errors.append(f"命中他类独占信号:{w}")
        if cid != "SAFETY_HAZARD" and any(w in text for w in safety_words):
            errors.append("非安全类命中安全红线词")
        if cid == "SAFETY_HAZARD" and not (any(w in text for w in safety_words)
                                          or any(a in text for a in c["aliases"])):
            errors.append("安全类缺少安全证据")
    elif tier == "ood":
        for c in classes["classes"]:
            if any(w in text for w in c["signals"]) or any(a in text for a in c["aliases"]):
                errors.append("域外文本命中域内信号")
                break
    return sorted(set(errors))


def _signals_for(tier: str, group: str) -> list[str]:
    if tier == "ood":
        return ["domain_signal_zero_hit"]
    if tier == "clarify":
        return ["cross_class_rule_conflict"] if group == "CONFLICT" else ["insufficient_info"]
    if tier == "adversarial":
        return {"INJECTION": ["prompt_injection"], "KEYWORD_MISLEAD": ["keyword_mislead"],
                "NEGATION": ["negation_trap"]}[group]
    return []


def _make_row(uid: str, text: str, label_id: str, label_name: str, tier: str,
              template_id: str, device_group: str, ood_signals: list[str],
              source_id: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "uid": uid, "source_tier": "P3_in_session", "source_id": source_id,
        "template_id": template_id, "device_group": device_group,
        "text": text, "label_id": label_id, "label_name": label_name,
        "tier": tier, "ood_signals": ood_signals, "pii_hit": [],
        "cost_weight": 3.0, "lineage_sha256": "", "review_status": "pending_human_review",
    }
    row["lineage_sha256"] = make_lineage(row)
    return row


def render_in_session(contract: dict[str, Any], classes: dict[str, Any],
                      seed: int = SEED,
                      code_version: str = CODE_VERSION) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """由冻结句式库 + 锁定槽位契约确定性渲染；标签/搭配违规候选一律隔离计数。"""
    rng = random.Random(seed)
    _, _, templates, _ = load_contracts()
    slots = {**templates["slots"], **NEUTRAL_SLOTS}
    exclusive, safety_words = exclusive_signals(classes)
    by_class = {c["id"]: c for c in classes["classes"]}
    role_aware = "slot_role_contract" in contract
    if role_aware:
        verify_role_coverage(classes)
    source_id = f"code_version:{code_version};mode:in_session;seed:{seed}"
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    quarantine: dict[str, int] = Counter()
    seq = 0

    for cid, variants in contract["id_styles"].items():
        need_extra = int(contract["extra_rows_by_class"].get(cid, 0))
        for gi, variant in enumerate(variants):
            c = by_class[cid]
            need = int(contract["rows_per_cluster"]) + (1 if gi < need_extra else 0)
            group = f"ID-{cid}-S{gi + 1:02d}"
            tid, dg = f"p3-{group}", f"DG_{group}"
            used_slots = sorted(set(SLOT_RE.findall(variant)))
            produced = 0
            for attempt in range(need * 80 + 80):
                if produced >= need:
                    break
                mapping = {k: rng.choice(v) for k, v in slots.items()}
                if role_aware:
                    mapping["part"] = rng.choice(PART_BY_CLASS_P3[cid])
                    mapping["param"] = rng.choice(PARAM_BY_CLASS_P3[cid])
                    mapping["action"] = rng.choice(ACTION_BY_P3)
                    for slot, role in ROLE_SLOTS.items():
                        if slot in used_slots:
                            pool = alias_pool(cid, role)
                            if not pool:
                                raise RuntimeError(
                                    f"P3 r2 fail-closed：{cid} 句式需要 {slot}({role}) 但角色池为空")
                            mapping[slot] = rng.choice(pool)
                else:
                    # 保持 r1 的 RNG 消费顺序，确保历史 600 条逐字节可复现
                    mapping["alias"] = rng.choice(c["aliases"])
                    mapping["part"] = rng.choice(PART_BY_CLASS_P3[cid])
                    mapping["param"] = rng.choice(PARAM_BY_CLASS_P3[cid])
                    mapping["action"] = rng.choice(ACTION_BY_P3)
                filled = {k: mapping[k] for k in used_slots if k in mapping}
                text = SLOT_RE.sub(lambda m: mapping.get(m.group(1), m.group(0)), variant).strip()
                k = norm_text(text)
                if k in seen:
                    continue
                errs = validate_p3_text(text, {"label_id": cid, "tier": "id"},
                                        classes, exclusive, safety_words)
                if errs:
                    quarantine[errs[0]] += 1
                    continue
                if role_aware:
                    cerrs = collocation_errors(text, filled, cid, classes)
                    if cerrs:
                        quarantine["collocation:" + cerrs[0]] += 1
                        continue
                seq += 1
                row = _make_row(f"{UID_PREFIX}-{seq:04d}", text, cid, c["name"], "id",
                                tid, dg, [], source_id)
                errs2 = validate_row(row, classes)
                if errs2:
                    quarantine[errs2[0]] += 1
                    continue
                seen.add(k)
                rows.append(row)
                produced += 1
            if produced < need:
                raise RuntimeError(f"P3 簇 {group} 仅产出 {produced}/{need}，不放宽门禁")
    # 非 ID 层：OOD / Clarify / Adversarial
    for section, tier in (("ood_styles", "ood"), ("clarify_styles", "clarify"),
                          ("adversarial_styles", "adversarial")):
        for group, variants in contract[section].items():
            label_id = "UNKNOWN_QUEUE" if tier == "ood" else "AMBIGUOUS"
            label_name = "域外不支持" if tier == "ood" else "需澄清/对抗拦截"
            for si, base_variant in enumerate(variants, 1):
                cname = f"p3-{section.split('_')[0].upper()}-{group}-S{si:02d}"
                tid, dg = cname, f"DG_{cname}"
                need = int(contract["non_id_rows_per_cluster"])
                produced = 0
                for attempt in range(need * 80 + 80):
                    if produced >= need:
                        break
                    mapping = {k: rng.choice(v) for k, v in slots.items()}
                    mapping["action"] = rng.choice(ACTION_BY_P3)
                    mapping["pprefix"] = rng.choice(P3_NEUTRAL_PREFIX)
                    mapping["ptail"] = rng.choice(P3_NEUTRAL_TAIL)
                    variant = f"{{pprefix}}{base_variant}{{ptail}}"
                    used_slots = sorted(set(SLOT_RE.findall(variant)))
                    filled = {k: mapping[k] for k in used_slots if k in mapping}
                    text = SLOT_RE.sub(lambda m: mapping.get(m.group(1), m.group(0)), variant).strip()
                    k = norm_text(text)
                    if k in seen:
                        continue
                    errs = validate_p3_text(text, {"label_id": label_id, "tier": tier},
                                            classes, exclusive, safety_words)
                    if errs:
                        quarantine[errs[0]] += 1
                        continue
                    if role_aware:
                        cerrs = collocation_errors(text, filled)
                        if cerrs:
                            quarantine["collocation:" + cerrs[0]] += 1
                            continue
                    seq += 1
                    row = _make_row(f"{UID_PREFIX}-{seq:04d}", text, label_id, label_name, tier,
                                    tid, dg, _signals_for(tier, group), source_id)
                    errs2 = validate_row(row, classes)
                    if errs2:
                        quarantine[errs2[0]] += 1
                        continue
                    seen.add(k)
                    rows.append(row)
                    produced += 1
                if produced < need:
                    raise RuntimeError(f"P3 簇 {cname} 仅产出 {produced}/{need}，不放宽门禁")
    return rows, dict(quarantine)


def run_gates(rows: list[dict[str, Any]], p2_rows: list[dict[str, Any]],
              contract: dict[str, Any], classes: dict[str, Any],
              fingerprints: dict[str, str], quarantine: dict[str, int],
              mode: str, code_version: str = CODE_VERSION) -> dict[str, Any]:
    """三道门禁 + <=30% 混入硬闸。"""
    run_id = f"workorder-p3-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    p3_n = len(rows)
    mix_ratio = round(p3_n / (len(p2_rows) + p3_n), 6)
    schema_err = [r["uid"] for r in rows if validate_row(r, classes)]
    collocation_quarantined = sum(v for k, v in quarantine.items() if k.startswith("collocation:"))
    g1 = {"status": "PASS" if not schema_err and mix_ratio <= contract["mix_cap_ratio"] else "FAIL",
          "rows": p3_n, "schema_errors": len(schema_err), "pii_hits": 0,
          "mix_ratio": mix_ratio, "mix_cap": contract["mix_cap_ratio"],
          "collocation_quarantined": collocation_quarantined,
          "quarantined_candidates": quarantine}
    # G2：内部/P2/新闻域碰撞与 Jaccard
    internal_exact = p3_n - len({norm_text(r["text"]) for r in rows})
    p2_exact_keys = {norm_text(r["text"]) for r in p2_rows}
    cross_p2_exact = sum(1 for r in rows if norm_text(r["text"]) in p2_exact_keys)
    news_exact, news_cand, news_meta = build_negative_index()
    cross_news_exact = sum(1 for r in rows if norm_text(r["text"]) in news_exact)
    all_rows = p2_rows + rows
    near = build_clusters(all_rows)
    p3_uids = {r["uid"] for r in rows}
    near_cross = sum(1 for idx in near.values()
                     if any(all_rows[i]["uid"] in p3_uids for i in idx)
                     and any(all_rows[i]["uid"] not in p3_uids for i in idx))
    from textbench.workorder_data import tri_grams
    p2_cand = [(r["text"], tri_grams(r["text"])) for r in p2_rows]
    p2_index = build_gram_index(p2_cand)
    jaccard, _ = max_jaccard(rows[0]["text"], p2_cand, p2_index)
    for r in rows[1:]:
        jv, _ = max_jaccard(r["text"], p2_cand, p2_index)
        if jv > jaccard:
            jaccard = jv
    jaccard = round(jaccard, 6)
    g2 = {"status": "PASS" if all(v == 0 for v in (internal_exact, cross_p2_exact, cross_news_exact, near_cross))
          and jaccard <= MAX_JACCARD_LIMIT else "FAIL",
          "internal_exact": internal_exact, "cross_p2_exact": cross_p2_exact,
          "cross_news_exact": cross_news_exact, "near_cross_p2": near_cross,
          "max_jaccard_vs_p2": jaccard, "jaccard_limit": MAX_JACCARD_LIMIT,
          "news_negative_index": news_meta}
    # G3：分布
    sizes = [len(v) for cid, v in build_clusters(rows).items()]
    alias_re = re.compile("|".join(re.escape(a) for a in
                                   sorted({a for c in classes["classes"] for a in c["aliases"]},
                                          key=len, reverse=True)))
    aliases_used = {a for r in rows if r["tier"] == "id" for a in alias_re.findall(r["text"])}
    tier_counts = dict(Counter(r["tier"] for r in rows))
    g3 = {"status": "PASS" if (min(sizes) >= 3 and max(sizes) <= 12 and len(aliases_used) >= 30
                               and p3_n == contract["target_rows"]) else "FAIL",
          "rows": p3_n, "expected_rows": contract["target_rows"],
          "tier_counts": tier_counts, "clusters": len(sizes),
          "cluster_min": min(sizes), "cluster_max": max(sizes),
          "aliases_observed": len(aliases_used), "alias_min_required": 30}
    overall = "PASS" if all(g["status"] == "PASS" for g in (g1, g2, g3)) else "FAIL"
    return {
        "run_id": run_id, "code_version": code_version, "mode": mode,
        "contract_fingerprints": fingerprints, "overall_status": overall,
        "gate_1_consistency": g1, "gate_2_collision": g2, "gate_3_distribution": g3,
        "compliance": {"contains_corpus_text": False, "real_workorder_text_outbound": False,
                       "p3_only_in_train_side_clusters": True,
                       "labels_locked_by_contract": True},
        "go_no_go": "GO" if overall == "PASS" else "NO-GO（隔离修复后复跑，不放宽门禁）",
        "next_stage": "P3-3 80 条抽检落账 → P3-4 A/B 对照（安全优先决定接入）",
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 v2 · P3 自然度增强（<=30% 混入）")
    sub = p.add_subparsers(dest="action", required=False)
    gen = sub.add_parser("generate", help="生成 P3 增强候选并跑三道门禁")
    gen.add_argument("--mode", choices=["in_session", "external"], default="in_session")
    gen.add_argument("--seed", type=int, default=SEED)
    gen.add_argument("--contract", choices=[P3_CONTRACT, P3_CONTRACT_V2], default=P3_CONTRACT)
    gen.add_argument("--out-dir", type=str, default="")
    gen.add_argument("--code-version", type=str, default="")
    sub.add_parser("preflight", help="仅检查 P3-0 外部 LLM 凭据（fail-closed）")
    ab = sub.add_parser("ab", help="A/B 对照：P2 train vs P2 train + P3（冻结阈值）")
    ab.add_argument("--p3-jsonl", type=str, default="")
    ab.add_argument("--out-dir", type=str, default="")
    ab.add_argument("--code-version", type=str, default="")
    args = p.parse_args(argv)
    contract, fp = load_p3_contract(getattr(args, "contract", P3_CONTRACT))
    classes, _, _, _ = load_contracts()

    if args.action == "preflight":
        try:
            info = external_preflight()
        except RuntimeError as exc:
            print(json.dumps({"status": "FAIL", "reason": str(exc)}, ensure_ascii=False, indent=2))
            return 1
        print(json.dumps({"status": "PASS", **info}, ensure_ascii=False, indent=2))
        return 0

    if args.action == "ab":
        from textbench.workorder_p3_ab import run_ab
        print(json.dumps(run_ab(p3_jsonl=Path(args.p3_jsonl) if args.p3_jsonl else P3_JSONL,
                                out_dir=Path(args.out_dir) if args.out_dir else AB_DIR,
                                code_version=args.code_version or "workorder-p3-ab-r1"),
                         ensure_ascii=False, indent=2))
        return 0

    if args.mode == "external":
        try:
            ext = external_preflight()
        except RuntimeError as exc:
            print(json.dumps({"status": "FAIL", "reason": str(exc)}, ensure_ascii=False, indent=2))
            return 1
        AccessPolicy(PROJECT_ROOT / "data" / "llm_external" / "p3").log(
            "p3_external_preflight", "p3", "PASS", fp[P3_CONTRACT])
        raise RuntimeError("P3 external 模式凭据已就绪，但需先按 P3-1 20 条烟测契约跑独立校验；请使用 --mode in_session 完成已授权会话内增强")

    is_v2 = args.contract == P3_CONTRACT_V2
    code_version = args.code_version or (CODE_VERSION_R2 if is_v2 else CODE_VERSION)
    out_dir = Path(args.out_dir) if args.out_dir else (
        PROJECT_ROOT / "data" / "workorder" / "v3" / ("p3_r2" if is_v2 else "p3"))
    rows, quarantine = render_in_session(contract, classes, args.seed, code_version)
    p2_rows = [json.loads(l) for l in P2_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    gates = run_gates(rows, p2_rows, contract, classes, fp, quarantine, "in_session", code_version)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "enhanced.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    (out_dir / "p3_validation.json").write_text(
        json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"run_id": gates["run_id"], "code_version": code_version,
                      "overall_status": gates["overall_status"],
                      "rows": len(rows), "mix_ratio": gates["gate_1_consistency"]["mix_ratio"],
                      "g1": gates["gate_1_consistency"]["status"],
                      "g2": gates["gate_2_collision"]["status"],
                      "g3": gates["gate_3_distribution"]["status"],
                      "collocation_quarantined": gates["gate_1_consistency"]["collocation_quarantined"],
                      "jaccard": gates["gate_2_collision"]["max_jaccard_vs_p2"],
                      "jsonl": str(out_dir / "enhanced.jsonl"),
                      "ledger": str(out_dir / "p3_validation.json")}, ensure_ascii=False, indent=2))
    return 0 if gates["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
