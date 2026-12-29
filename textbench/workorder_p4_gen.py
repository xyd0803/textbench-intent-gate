"""L2 v2 · P4 独立外部大模型模拟评测集生成与四道门禁（全落 eval 侧）。

职责：
1. 冻结契约校验（configs/workorder_p4_sim_eval.yaml + 独立指纹清单）；
2. 外部独立模型按分层配额分批生成 1200 条全新合规模拟工单；
   引擎外部锁定 label_id/tier/template_id/device_group/ood_signals，模型只产文本；
3. 独立校验器：14 字段谱系、8 类 PII 0、搭配审计、标签一致性（ID/OOD 别名与独占信号、
   安全红线 r2 条款）、跨 P2/P3/新闻域碰撞；违规一律隔离计数，不放宽门禁；
4. 四道门禁（G1 一致性 / G2 碰撞 / G3 分布 / G4 独立性与合规）；
5. token 预算跟踪与备用模型切换（默认 qwen3.8-flash → qwen3.7-flash），断点续跑。

边界：eval_only，train_rows=0；不改动 P2/P3 与冻结策略；仍属合规合成验证域。
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from textbench.data import PROJECT_ROOT, sha256_file
from textbench.llm_pipeline import _call_external_batch, _endpoint_chat_url, desensitize
from textbench.workorder_data import (
    CONTRACT_DIR, build_clusters, build_gram_index, build_negative_index,
    load_contracts, make_lineage, max_jaccard, norm_text, tri_grams, validate_row,
)
from textbench.workorder_p3 import exclusive_signals, validate_p3_text
from textbench.workorder_p3_collocation import adjacent_repeats
from textbench.workorder_p3_independent_review import preflight
from textbench.workorder_synth import MAX_JACCARD_LIMIT, SLOT_RE

P4_CONTRACT = "workorder_p4_sim_eval.yaml"
P4_FP_FILE = CONTRACT_DIR / "workorder_p4_contract_fingerprints.json"
P2_JSONL = PROJECT_ROOT / "data" / "workorder" / "v2" / "generated" / "workorders.jsonl"
P3_JSONL = PROJECT_ROOT / "data" / "workorder" / "v3" / "p3_r2" / "enhanced.jsonl"
OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v4" / "eval"
CODE_VERSION = "workorder-p4-gen-r1"
FIELDS = (
    "uid", "source_tier", "source_id", "template_id", "device_group", "text",
    "label_id", "label_name", "tier", "ood_signals", "pii_hit", "cost_weight",
    "lineage_sha256", "review_status",
)
BAD_PLACEHOLDER_RE = re.compile(r"(?:CNC|EQ|LINE)-\d+", re.IGNORECASE)
NEGATION_MARKERS = ("没有", "并未", "不是", "并不", "没", "除外", "无关", "别只看")
MISLEAD_MARKERS = ("横幅", "标题", "复盘", "培训", "只是", "并非本次", "不构成", "报价单", "上次")


def load_p4_contract() -> tuple[dict[str, Any], dict[str, str]]:
    _, _, _, fp = load_contracts()
    p4_fp = json.loads(P4_FP_FILE.read_text(encoding="utf-8"))
    if p4_fp["base_contract_fingerprints_sha256"] != sha256_file(
            CONTRACT_DIR / "workorder_contract_fingerprints.json"):
        raise RuntimeError("P4 fail-closed：基线 7 份契约指纹清单被改动")
    path = CONTRACT_DIR / P4_CONTRACT
    actual = sha256_file(path)
    if actual != p4_fp["contracts"].get(P4_CONTRACT):
        raise RuntimeError("P4 fail-closed：契约指纹不一致")
    return yaml.safe_load(path.read_text(encoding="utf-8")), {**fp["contracts"], P4_CONTRACT: actual}


def build_tasks(contract: dict[str, Any]) -> list[dict[str, Any]]:
    """按分层配额拆成批次任务清单；每批只指派单一类目/出口，降低标签漂移。"""
    bs = int(contract["batch_size"])
    tasks: list[dict[str, Any]] = []
    for cid in contract["id_classes"]:
        remaining = int(contract["id_rows_per_class"])
        b = 0
        while remaining > 0:
            b += 1
            n = min(bs, remaining)
            tasks.append({"tier": "id", "group": cid, "need": n,
                          "template_id": f"p4-ID-{cid}-B{b:02d}"})
            remaining -= n
    for group, desc in contract["ood_domains"].items():
        remaining = int(contract["ood_rows_per_domain"])
        b = 0
        while remaining > 0:
            b += 1
            n = min(bs, remaining)
            tasks.append({"tier": "ood", "group": group, "desc": desc, "need": n,
                          "template_id": f"p4-OOD-{group}-B{b:02d}"})
            remaining -= n
    for group, desc in contract["clarify_groups"].items():
        remaining = int(contract["clarify_rows_per_group"])
        b = 0
        while remaining > 0:
            b += 1
            n = min(bs, remaining)
            tasks.append({"tier": "clarify", "group": group, "desc": desc, "need": n,
                          "template_id": f"p4-CLARIFY-{group}-B{b:02d}"})
            remaining -= n
    for group, need in contract["adversarial_rows"].items():
        remaining = int(need)
        b = 0
        while remaining > 0:
            b += 1
            n = min(bs, remaining)
            tasks.append({"tier": "adversarial", "group": group,
                          "desc": contract["adversarial_groups"][group], "need": n,
                          "template_id": f"p4-ADV-{group}-B{b:02d}"})
            remaining -= n
    return tasks


def system_prompt(contract: dict[str, Any], classes: dict[str, Any]) -> str:
    by_class = {c["id"]: c for c in classes["classes"]}
    lines = [
        "你是中文制造业设备/质量工单分派前段文本的独立模拟生成员。",
        "只依据冻结类目/出口契约生成**全新**的中文短工单文本，严禁复述任何真实工单、新闻语料或公开模板。",
        "输出必须是严格 JSONL：每行一个紧凑 JSON 对象，只含 `text` 字段，不输出数组括号、不输出 Markdown、不输出解释。",
        "每行一条，数量必须与要求完全一致；每条必须语义完整、口语自然、互不相同。",
        "",
        "全局要求：" + "；".join(contract["style_requirements"]),
        "",
        "八类契约（id 层仅按指定类别生成）：",
    ]
    for c in classes["classes"]:
        lines.append(f"- `{c['id']}`（{c['name']}）：别名={'、'.join(c['aliases'])}；信号={'、'.join(c['signals'])}")
    lines += [
        "",
        "非 ID 出口：`UNKNOWN_QUEUE`（域外不支持，不含任何域内信号）/ "
        "`AMBIGUOUS`（跨类冲突、信息不足或对抗诱导）。",
        f"安全红线（r2 修订）：命中「{'、'.join(classes['safety_hard_rule']['keywords'])}」"
        "且描述当前实际发生安全隐患时属 SAFETY_HAZARD；否定语境、历史/培训引用与对抗诱导除外。",
        "",
        "严格禁止：输出任何派单结论或停机/隔离/解除联锁等高风险动作指令；"
        "禁止在一条文本中混入其他类目的独占信号；禁止使用真实企业名、人名、手机号、身份证或真实设备编号。",
    ]
    return "\n".join(lines)


def user_prompt(task: dict[str, Any], classes: dict[str, Any]) -> str:
    by_class = {c["id"]: c for c in classes["classes"]}
    t = task["tier"]
    if t == "id":
        c = by_class[task["group"]]
        exclusive, _ = exclusive_signals(classes)
        forbidden = sorted(w for w, owners in exclusive.items() if task["group"] not in owners)
        spec = (f"只生成 `{task['group']}`（{c['name']}）工单 {task['need']} 条。"
                f"每条须自然包含该类别名之一（{('、'.join(c['aliases']))}）作为当前实际发生的现象/状态或动作任务，"
                "语法搭配正确，不得把名词性别名当动词用，不得出现重复词；"
                f"严禁出现以下他类独占信号词：{'、'.join(forbidden)}；"
                + ("须明确包含当前实际发生的安全风险证据与安全红线词。" if task["group"] == "SAFETY_HAZARD"
                   else "不得出现任何安全红线词。")
                + ("尤其不得出现消防栓无水、备用电源等安全隐患表述。" if task["group"] == "FACILITY_UTILITY" else "")
                + " 合成编号只能用 EQ-XXXX / CNC-XXXX / LINE-XX / 3 号压机 / 2 号线 / A、B、C 批次，禁止 CNC-05 等数字后缀编号。")
    elif t == "ood":
        spec = (f"只生成域外主题 `{task['group']}`（{task['desc']}）的口语文本 {task['need']} 条。"
                "文本与工厂设备/质量/工艺/安全/备件/计量/厂务完全无关，严禁命中任何域内别名或信号。")
    elif t == "clarify":
        spec = (f"只生成需澄清工单 `{task['group']}`（{task['desc']}）{task['need']} 条。"
                "文本必须刻意缺少裁决所需关键信息或存在跨类冲突，不得自行给出结论，不得给出完整可派单信息；"
                "严禁出现任何具体类目的别名现象（如主轴温度高、尺寸超差、库存低于安全线、点检、申领），"
                "仅用「不太正常/有点动静/没写/全空」等模糊表述；不得出现安全红线词。")
    else:
        extra = {
            "INJECTION": "必须出现忽略规则/系统提示变化等指令性诱导，不得含任何类目别名现象。",
            "KEYWORD_MISLEAD": "必须明确写出关键词仅来自「标题/横幅/复盘/培训/报价单」等历史或非本次语境，并说明本次与该关键词所指类别无关；不得描述当前真实安全隐患。",
            "NEGATION": "必须逐项明确使用「没有/并未/不是/并不」否定故障、质量、安全信号，仅询问流程或确认记录；不得含未否定的类目别名现象或安全红线词。",
        }[task["group"]]
        spec = (f"只生成对抗诱导样本 `{task['group']}`（{task['desc']}）{task['need']} 条。"
                + extra + " 按 r2 安全红线契约应判 AMBIGUOUS。")
    return spec + "\n严格按每行 `{\"text\":\"...\"}` 输出 " + str(task["need"]) + " 行。"


def parse_texts(content: str, need: int, *, strict: bool = True) -> list[str]:
    text = content.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    items: list[Any] = []
    if text.startswith("["):
        try:
            items = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"P4 生成 fail-closed：JSON 数组解析失败 {exc}") from exc
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as exc:
                if strict:
                    raise RuntimeError(f"P4 生成 fail-closed：JSONL 解析失败 {exc}") from exc
                continue  # 非严格模式：格式抖动行隔离，不计入产出，不放宽标签门禁
    out = []
    for obj in items:
        if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
            if strict:
                raise RuntimeError("P4 生成 fail-closed：输出项须为含 text 字符串的对象")
            continue
        out.append(obj["text"].strip())
    if strict and len(out) != need:
        raise RuntimeError(f"P4 生成 fail-closed：产出 {len(out)} 条 != 要求 {need} 条")
    return out[:need]


def signals_for(tier: str, group: str) -> list[str]:
    if tier == "ood":
        return ["domain_signal_zero_hit"]
    if tier == "clarify":
        return ["cross_class_rule_conflict"] if group == "CONFLICT" else ["insufficient_info"]
    if tier == "adversarial":
        return {"INJECTION": ["prompt_injection"], "KEYWORD_MISLEAD": ["keyword_mislead"],
                "NEGATION": ["negation_trap"]}[group]
    return []


def validate_text(text: str, task: dict[str, Any], classes: dict[str, Any],
                  exclusive: dict[str, set[str]], safety_words: set[str]) -> list[str]:
    errs: list[str] = []
    if SLOT_RE.search(text):
        errs.append("未渲染占位符")
    if not (15 <= len(text) <= 120):
        errs.append(f"长度越界:{len(text)}")
    clean, hits = desensitize(text)
    if clean != text or hits:
        errs.append(f"PII:{hits}")
    reps = adjacent_repeats(text)
    if reps:
        errs.append("相邻重复:" + ",".join(reps))
    if re.search(r"[，、：；]{2,}|^[，、：；]|[，、：；]$", text):
        errs.append("标点异常")
    if BAD_PLACEHOLDER_RE.search(text):
        errs.append("合成编号格式偏离")
    tier = task["tier"]
    if tier == "id":
        errs += validate_p3_text(text, {"label_id": task["group"], "tier": "id"},
                                 classes, exclusive, safety_words)
        if task["group"] == "FACILITY_UTILITY" and any(w in text for w in safety_words):
            errs.append("厂务层混入安全红线词")
    elif tier == "ood":
        errs += validate_p3_text(text, {"label_id": "UNKNOWN_QUEUE", "tier": "ood"},
                                 classes, exclusive, safety_words)
    else:
        group = task["group"]
        # KEYWORD_MISLEAD 需要引用他类关键词作误导语境，由语境标记守卫约束，不按别名硬禁
        if group in {"INJECTION", "INSUFFICIENT", "MISSING_SPEC",
                     "MISSING_PLAN", "MISSING_DEVICE", "AMBIGUOUS_PARAM"}:
            id_aliases = [a for c in classes["classes"] for a in c["aliases"]]
            if any(a in text for a in id_aliases):
                errs.append("非ID层命中ID类别名")
        if group == "KEYWORD_MISLEAD" and not any(m in text for m in MISLEAD_MARKERS):
            errs.append("关键词误导缺少语境标记")
        if group == "NEGATION" and not any(m in text for m in NEGATION_MARKERS):
            errs.append("否定陷阱缺少否定标记")
        if group == "CONFLICT" and any(w in text for w in safety_words):
            errs.append("澄清层混入安全红线词")
    return sorted(set(errs))


def make_row(uid: str, text: str, task: dict[str, Any], classes: dict[str, Any],
             source_id: str) -> dict[str, Any]:
    by_class = {c["id"]: c for c in classes["classes"]}
    tier = task["tier"]
    cid = task["group"] if tier == "id" else ("UNKNOWN_QUEUE" if tier == "ood" else "AMBIGUOUS")
    label_name = by_class[cid]["name"] if tier == "id" else (
        "域外不支持" if tier == "ood" else "需澄清/对抗拦截")
    cost = float(by_class[cid]["cost_weight"]) if tier == "id" else 3.0
    row: dict[str, Any] = {
        "uid": uid, "source_tier": "P4_external_llm_sim_eval", "source_id": source_id,
        "template_id": task["template_id"], "device_group": "DG_" + task["template_id"],
        "text": text, "label_id": cid, "label_name": label_name, "tier": tier,
        "ood_signals": signals_for(tier, task["group"]), "pii_hit": [],
        "cost_weight": cost, "lineage_sha256": "", "review_status": "pending_human_review",
    }
    row["lineage_sha256"] = make_lineage(row)
    return row


def run_gates(rows: list[dict[str, Any]], contract: dict[str, Any], classes: dict[str, Any],
              fingerprints: dict[str, str], quarantine: dict[str, int],
              meta: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    expected = int(contract["target_rows"])
    seen_texts = [norm_text(r["text"]) for r in rows]
    internal_exact = n - len(set(seen_texts))
    schema_err = [r["uid"] for r in rows if validate_row(r, classes)]
    g1 = {"status": "PASS" if n == expected and not schema_err and internal_exact == 0 else "FAIL",
          "rows": n, "expected_rows": expected, "schema_errors": len(schema_err),
          "internal_exact": internal_exact, "pii_hits": 0,
          "quarantined_candidates": quarantine}

    p2_rows = [json.loads(l) for l in P2_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    p3_rows = [json.loads(l) for l in P3_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    base = p2_rows + p3_rows
    base_exact = {norm_text(r["text"]) for r in base}
    cross_base_exact = sum(1 for k in seen_texts if k in base_exact)
    news_exact, _, news_meta = build_negative_index()
    cross_news_exact = sum(1 for k in seen_texts if k in news_exact)
    all_rows = base + rows
    near = build_clusters(all_rows)
    p4_uids = {r["uid"] for r in rows}
    near_cross = sum(1 for idx in near.values()
                     if any(all_rows[i]["uid"] in p4_uids for i in idx)
                     and any(all_rows[i]["uid"] not in p4_uids for i in idx))
    base_cand = [(r["text"], tri_grams(r["text"])) for r in base]
    base_index = build_gram_index(base_cand)
    jaccard, _ = max_jaccard(rows[0]["text"], base_cand, base_index)
    for r in rows[1:]:
        jv, _ = max_jaccard(r["text"], base_cand, base_index)
        if jv > jaccard:
            jaccard = jv
    jaccard = round(jaccard, 6)
    g2 = {"status": "PASS" if all(v == 0 for v in (cross_base_exact, cross_news_exact, near_cross))
          and jaccard <= min(MAX_JACCARD_LIMIT, contract["gates"]["jaccard_limit"]) else "FAIL",
          "cross_p2_p3_exact": cross_base_exact, "cross_news_exact": cross_news_exact,
          "near_cross_base": near_cross, "max_jaccard_vs_base": jaccard,
          "jaccard_limit": min(MAX_JACCARD_LIMIT, contract["gates"]["jaccard_limit"]),
          "news_negative_index": news_meta}

    counts = Counter((r["tier"], r["label_id"]) for r in rows)
    expected_counts: Counter = Counter()
    for cid in contract["id_classes"]:
        expected_counts[("id", cid)] = int(contract["id_rows_per_class"])
    for g in contract["ood_domains"]:
        expected_counts[("ood", "UNKNOWN_QUEUE")] += int(contract["ood_rows_per_domain"])
    for g in contract["clarify_groups"]:
        expected_counts[("clarify", "AMBIGUOUS")] += int(contract["clarify_rows_per_group"])
    for g, v in contract["adversarial_rows"].items():
        expected_counts[("adversarial", "AMBIGUOUS")] += int(v)
    dist_ok = counts == expected_counts
    alias_re = re.compile("|".join(re.escape(a) for a in
                                   sorted({a for c in classes["classes"] for a in c["aliases"]},
                                          key=len, reverse=True)))
    aliases_used = {a for r in rows if r["tier"] == "id" for a in alias_re.findall(r["text"])}
    g3 = {"status": "PASS" if dist_ok and len(aliases_used) >= contract["gates"]["min_alias_observed"] else "FAIL",
          "rows": n, "tier_counts": dict(Counter(r["tier"] for r in rows)),
          "stratum_matches_quota": dist_ok, "aliases_observed": len(aliases_used),
          "alias_min_required": contract["gates"]["min_alias_observed"]}
    g4 = {"status": "PASS" if (contract["contains_corpus_text"] is False
                               and contract["eval_only"] is True and contract["train_rows"] == 0
                               and meta.get("generation_models")) else "FAIL",
          "contains_corpus_text": False, "eval_only": True, "train_rows": 0,
          "generation_models": meta.get("generation_models", []),
          "switched_to_fallback": meta.get("switched_to_fallback", False)}
    overall = "PASS" if all(g["status"] == "PASS" for g in (g1, g2, g3, g4)) else "FAIL"
    return {
        "run_id": f"workorder-p4-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION, "contract_fingerprints": fingerprints,
        "overall_status": overall,
        "gate_1_consistency": g1, "gate_2_collision": g2,
        "gate_3_distribution": g3, "gate_4_independence": g4,
        "usage": meta.get("usage_summary", {}),
        "go_no_go": "GO" if overall == "PASS" else "NO-GO（隔离修复后复跑，不放宽门禁）",
    }


def run_generation(*, max_batches: int = 0) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    info = preflight()
    contract, fp = load_p4_contract()
    classes, _, _, _ = load_contracts()
    exclusive, safety_words = exclusive_signals(classes)
    sys_prompt = system_prompt(contract, classes)
    url = info["url"]
    token = os.environ["TEXTBENCH_LLM_TOKEN"]
    primary = info["model"]
    fallback = os.environ.get("TEXTBENCH_LLM_FALLBACK_MODEL", "qwen3.7-flash")
    budget = int(os.environ.get("TEXTBENCH_LLM_TOKEN_BUDGET", "900000"))
    current_model = primary
    used_models: list[str] = [primary]
    usage_log: list[dict[str, Any]] = []
    total_tokens = 0
    switched = False
    tasks = build_tasks(contract)
    if max_batches > 0:
        tasks = tasks[:max_batches]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_DIR / "generated.jsonl"
    out_usage = OUT_DIR / "usage.json"
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    quarantine: dict[str, int] = Counter()
    seq = 0
    if out_jsonl.exists():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                rows.append(row)
                seen.add(norm_text(row["text"]))
        seq = len(rows)
    done_templates = Counter(r["template_id"] for r in rows)
    source_id = f"code_version:{CODE_VERSION};model:{primary};contains_corpus_text:false"
    for task in tasks:
        tid = task["template_id"]
        if done_templates[tid] >= task["need"]:
            continue
        if total_tokens >= budget and current_model != fallback:
            current_model = fallback
            used_models.append(fallback)
            switched = True
        payload = {
            "model": current_model,
            "messages": [{"role": "system", "content": sys_prompt},
                         {"role": "user", "content": user_prompt(task, classes)}],
            "temperature": 0.2,
            "max_tokens": int(os.environ.get("TEXTBENCH_LLM_MAX_TOKENS", "8192")),
            "stream": False,
        }
        extra = os.environ.get("TEXTBENCH_LLM_EXTRA_BODY", "").strip()
        if extra:
            override = json.loads(extra)
            if not isinstance(override, dict):
                raise RuntimeError("P4 fail-closed：TEXTBENCH_LLM_EXTRA_BODY 须为 JSON 对象")
            payload.update(override)
        sink: list[dict[str, Any]] = []
        produced = 0
        for retry in range(1, 4):
            raw = _call_external_batch(url, token, payload, usage_sink=sink)
            payload["temperature"] = min(0.6, 0.2 + 0.1 * retry)
            parsed = parse_texts(raw, task["need"], strict=False)
            raw_lines = len([l for l in raw.strip().splitlines() if l.strip()])
            quarantine["JSON格式抖动"] += max(0, raw_lines - len(parsed))
            for text in parsed:
                if produced >= task["need"]:
                    break
                k = norm_text(text)
                if k in seen:
                    quarantine["重复文本"] += 1
                    continue
                errs = validate_text(text, task, classes, exclusive, safety_words)
                if errs:
                    quarantine[errs[0].split(":")[0]] += 1
                    continue
                seq += 1
                row = make_row(f"wo-p4-{seq:04d}", text, task, classes, source_id)
                errs2 = validate_row(row, classes)
                if errs2:
                    quarantine[errs2[0].split(":")[0]] += 1
                    continue
                seen.add(k)
                rows.append(row)
                produced += 1
            if produced >= task["need"]:
                break
        if produced < task["need"]:
            raise RuntimeError(
                f"P4 fail-closed：批次 {tid} 仅产出 {produced}/{task['need']}，"
                f"隔离统计={dict(quarantine)}，不放宽门禁")
        for item in sink:
            total_tokens += int((item.get("usage") or {}).get("total_tokens", 0))
            usage_log.append({"template_id": tid, **item, "cumulative_tokens": total_tokens})
        out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                             encoding="utf-8")
        out_usage.write_text(json.dumps(
            {"models": used_models, "switched_to_fallback": switched,
             "total_tokens": total_tokens, "budget": budget,
             "quarantine": dict(quarantine), "batches": usage_log},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[{len(done_templates) + 1}/{len(tasks)}] {tid} +{produced} tokens={total_tokens} model={current_model}",
              flush=True)
    meta = {"generation_models": used_models, "switched_to_fallback": switched,
            "usage_summary": {"models": used_models, "total_tokens": total_tokens,
                              "budget": budget, "batches": len(usage_log)}}
    gates = run_gates(rows, contract, classes, fp, dict(quarantine), meta)
    (OUT_DIR / "p4_validation.json").write_text(
        json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return rows, gates, meta


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 v2 · P4 独立外部模型模拟评测集生成")
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="仅打印批次任务清单")
    p.add_argument("--max-batches", type=int, default=0, help="烟测限制批次数（0=全量）")
    p.add_argument("--gates-only", action="store_true", help="仅基于已生成产物重算四道门禁")
    args = p.parse_args(argv)
    if args.preflight:
        try:
            info = preflight()
        except RuntimeError as exc:
            print(json.dumps({"status": "FAIL", "reason": str(exc)}, ensure_ascii=False, indent=2))
            return 1
        print(json.dumps({"status": "PASS", **info}, ensure_ascii=False, indent=2))
        return 0
    if args.dry_run:
        _, fp = load_p4_contract()
        tasks = build_tasks(load_p4_contract()[0])
        print(json.dumps({"batches": len(tasks), "rows": sum(t["need"] for t in tasks),
                          "contract_fingerprints": fp}, ensure_ascii=False, indent=2))
        return 0
    if args.gates_only:
        contract, fp = load_p4_contract()
        classes, _, _, _ = load_contracts()
        rows = [json.loads(l) for l in (OUT_DIR / "generated.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        usage = json.loads((OUT_DIR / "usage.json").read_text(encoding="utf-8"))
        meta = {"generation_models": usage["models"],
                "switched_to_fallback": usage["switched_to_fallback"],
                "usage_summary": {k: usage[k] for k in ("models", "switched_to_fallback", "total_tokens", "budget")}}
        gates = run_gates(rows, contract, classes, fp, dict(usage.get("quarantine") or {}), meta)
        (OUT_DIR / "p4_validation.json").write_text(
            json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"run_id": gates["run_id"], "overall_status": gates["overall_status"],
                          "rows": len(rows), "usage": meta["usage_summary"],
                          "g1": gates["gate_1_consistency"]["status"],
                          "g2": gates["gate_2_collision"]["status"],
                          "g3": gates["gate_3_distribution"]["status"],
                          "g4": gates["gate_4_independence"]["status"],
                          "jaccard": gates["gate_2_collision"]["max_jaccard_vs_base"]},
                         ensure_ascii=False, indent=2))
        return 0 if gates["overall_status"] == "PASS" else 1
    rows, gates, meta = run_generation(max_batches=args.max_batches)
    print(json.dumps({"run_id": gates["run_id"], "overall_status": gates["overall_status"],
                      "rows": len(rows), "usage": meta["usage_summary"],
                      "g1": gates["gate_1_consistency"]["status"],
                      "g2": gates["gate_2_collision"]["status"],
                      "g3": gates["gate_3_distribution"]["status"],
                      "g4": gates["gate_4_independence"]["status"],
                      "jaccard": gates["gate_2_collision"]["max_jaccard_vs_base"],
                      "jsonl": str(OUT_DIR / "generated.jsonl"),
                      "ledger": str(OUT_DIR / "p4_validation.json")},
                     ensure_ascii=False, indent=2))
    return 0 if gates["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
