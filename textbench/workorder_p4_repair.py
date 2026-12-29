"""L2 v2 · P4 定向隔离修复（基于独立复核 76/80 FAIL 暴露的四类缺陷）。

只隔离违规行并按分层配额补生成替代行；不重跑已达标批次，不放宽任何门禁。
违规证据写入 quarantined_rows.jsonl，可追溯；修复后须重跑四道门禁与 80 条独立复核。
"""

from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textbench.llm_pipeline import _call_external_batch
from textbench.workorder_data import load_contracts, make_lineage, norm_text, validate_row
from textbench.workorder_p3 import exclusive_signals
from textbench.workorder_p3_independent_review import preflight
from textbench.workorder_p4_gen import (
    BAD_PLACEHOLDER_RE, OUT_DIR, make_row, load_p4_contract, parse_texts, run_gates,
    system_prompt, user_prompt, validate_text,
)

CODE_VERSION = "workorder-p4-repair-r1"
QUARANTINE_FILE = OUT_DIR / "quarantined_rows.jsonl"
MAX_RETRY_ROUNDS = 10


def _task_from_row(row: dict[str, Any]) -> dict[str, Any]:
    parts = row["template_id"].split("-")
    tier = {"ID": "id", "OOD": "ood", "CLARIFY": "clarify", "ADV": "adversarial"}[parts[1]]
    group = "-".join(parts[2:-1])
    return {"tier": tier, "group": group, "template_id": row["template_id"], "need": 1}


def normalize_placeholder(text: str) -> str:
    """将偏离契约的数字设备编号确定性还原为合成占位符（不改标签信号）。"""
    mapping = {"CNC": "CNC-XXXX", "EQ": "EQ-XXXX", "LINE": "LINE-XX"}
    return BAD_PLACEHOLDER_RE.sub(lambda m: mapping[m.group(0).split("-")[0].upper()], text)


def _expected_counts(contract: dict[str, Any]) -> Counter:
    exp: Counter = Counter()
    for cid in contract["id_classes"]:
        exp[("id", cid)] = int(contract["id_rows_per_class"])
    for g in contract["ood_domains"]:
        exp[("ood", g)] += int(contract["ood_rows_per_domain"])
    for g in contract["clarify_groups"]:
        exp[("clarify", g)] += int(contract["clarify_rows_per_group"])
    for g, v in contract["adversarial_rows"].items():
        exp[("adversarial", g)] += int(v)
    return exp


def _refill(task: dict[str, Any], need: int, classes: dict[str, Any],
            contract: dict[str, Any], seen: set[str], source_id: str,
            url: str, token: str, model: str, usage_sink: list[dict]) -> list[dict[str, Any]]:
    exclusive, safety_words = exclusive_signals(classes)
    sys_p = system_prompt(contract, classes)
    out: list[dict[str, Any]] = []
    for rnd in range(1, MAX_RETRY_ROUNDS + 1):
        remaining = need - len(out)
        if remaining <= 0:
            break
        ask = min(40, remaining * 2)
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": sys_p},
                         {"role": "user", "content": user_prompt({**task, "need": ask}, classes)}],
            "temperature": 0.2 + 0.1 * (rnd - 1),
            "max_tokens": 4096, "stream": False,
        }
        extra = os.environ.get("TEXTBENCH_LLM_EXTRA_BODY", "").strip()
        if extra:
            payload.update(json.loads(extra))
        raw = _call_external_batch(url, token, payload, usage_sink=usage_sink)
        for text in parse_texts(raw, ask, strict=False):
            k = norm_text(text)
            if k in seen:
                continue
            errs = validate_text(text, task, classes, exclusive, safety_words)
            if errs:
                continue
            row = make_row("wo-p4-tmp", text, task, classes, source_id)
            if validate_row(row, classes):
                continue
            seen.add(k)
            out.append(row)
            if len(out) >= need:
                break
    if len(out) < need:
        raise RuntimeError(f"P4 repair fail-closed：{task['template_id']} 仅补齐 {len(out)}/{need}")
    return out


def run_repair() -> dict[str, Any]:
    info = preflight()
    contract, fp = load_p4_contract()
    classes, _, _, _ = load_contracts()
    exclusive, safety_words = exclusive_signals(classes)
    rows = [json.loads(l) for l in (OUT_DIR / "generated.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    clean: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    q_reasons: Counter = Counter()
    seen_norm: set[str] = set()
    normalized = 0
    for r in rows:
        task = _task_from_row(r)
        errs = validate_text(r["text"], task, classes, exclusive, safety_words)
        # 合规占位符规范化：仅将数字设备编号还原为契约占位符，不改任何类目信号
        if "合成编号格式偏离" in errs:
            cand = normalize_placeholder(r["text"])
            cand_errs = validate_text(cand, task, classes, exclusive, safety_words)
            if not cand_errs and norm_text(cand) not in seen_norm:
                r = {**r, "text": cand}
                r["lineage_sha256"] = make_lineage(r)
                errs = []
                normalized += 1
        if errs or validate_row(r, classes):
            q_reasons[errs[0].split(":")[0] if errs else "谱系校验"] += 1
            quarantined.append({**r, "quarantine_reason": errs or ["谱系校验"],
                                "quarantined_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")})
        else:
            clean.append(r)
            seen_norm.add(norm_text(r["text"]))
    QUARANTINE_FILE.write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in quarantined) + "\n", encoding="utf-8")
    seen = set(seen_norm)
    have = Counter((_task_from_row(r)["tier"], _task_from_row(r)["group"]) for r in clean)
    deficits = _expected_counts(contract) - have
    source_id = f"code_version:{CODE_VERSION};model:{info['model']};contains_corpus_text:false"
    usage_sink: list[dict[str, Any]] = []
    url = info["url"]
    token = os.environ["TEXTBENCH_LLM_TOKEN"]
    model = info["model"]
    by_group: dict[str, list[dict[str, Any]]] = {}
    for (tier, group), missing in sorted(deficits.items()):
        for m in range(missing):
            by_group.setdefault(group, []).append({"tier": tier, "group": group, "need": 1})
    for group, slots in by_group.items():
        template_id = next(r["template_id"] for r in rows if _task_from_row(r)["group"] == group)
        desc_map = {**contract["ood_domains"], **contract["clarify_groups"],
                    **contract["adversarial_groups"]}
        task = {"tier": slots[0]["tier"], "group": group, "template_id": template_id,
                "need": len(slots), "desc": desc_map.get(group, "")}
        filled = _refill(task, len(slots), classes, contract, seen, source_id,
                         url, token, model, usage_sink)
        for r in filled:
            r["template_id"] = template_id
            r["device_group"] = "DG_" + template_id
            r["lineage_sha256"] = make_lineage(r)
            clean.append(r)
    # 统一重编号与谱系
    clean.sort(key=lambda r: (r["tier"], r["template_id"], r["text"]))
    for i, r in enumerate(clean, 1):
        r["uid"] = f"wo-p4-{i:04d}"
        r["lineage_sha256"] = make_lineage(r)
    (OUT_DIR / "generated.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in clean) + "\n", encoding="utf-8")
    usage_path = OUT_DIR / "usage.json"
    usage = json.loads(usage_path.read_text(encoding="utf-8"))
    usage["repair"] = {
        "run_id": f"workorder-p4-repair-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "normalized_placeholders": normalized,
        "quarantined": len(quarantined), "quarantine_reasons": dict(q_reasons),
        "refilled": sum(deficits.values()), "repair_tokens": sum(
            int((x.get("usage") or {}).get("total_tokens", 0)) for x in usage_sink),
        "total_tokens": usage.get("total_tokens", 0) + sum(
            int((x.get("usage") or {}).get("total_tokens", 0)) for x in usage_sink),
    }
    usage_path.write_text(json.dumps(usage, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta = {"generation_models": usage["models"], "switched_to_fallback": usage["switched_to_fallback"],
            "usage_summary": {"models": usage["models"], "total_tokens": usage["repair"]["total_tokens"],
                              "budget": usage["budget"], "repair": usage["repair"]}}
    gates = run_gates(clean, contract, classes, fp, dict(q_reasons), meta)
    (OUT_DIR / "p4_validation.json").write_text(
        json.dumps(gates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"normalized_placeholders": normalized,
            "quarantined": len(quarantined), "quarantine_reasons": dict(q_reasons),
            "refilled": sum(deficits.values()), "rows": len(clean),
            "repair_tokens": usage["repair"]["repair_tokens"],
            "gates": gates["overall_status"], "g1": gates["gate_1_consistency"]["status"],
            "g2": gates["gate_2_collision"]["status"], "g3": gates["gate_3_distribution"]["status"],
            "g4": gates["gate_4_independence"]["status"]}


if __name__ == "__main__":
    print(json.dumps(run_repair(), ensure_ascii=False, indent=2))
