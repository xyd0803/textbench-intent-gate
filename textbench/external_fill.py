"""M2 · 外部草稿定向补类别与全量重验（不废弃已通过门禁的草稿）。

用途：当三道门禁中「边界集类别占比均衡」因模型偏好而 FAIL 时，
仅针对缺失/偏低类别定向补生成，并合并后对全量草稿重跑三道门禁。
与主线共用隔离、脱敏、校验口径，不降低任何门禁阈值。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textbench.data import PROJECT_ROOT, load_labels, sha256_file
from textbench.llm_pipeline import (
    DEFAULT_MODEL,
    MAX_EXTERNAL_ROWS,
    MIN_LEN,
    MAX_LEN,
    SEED,
    SPORTS_SIGNALS,
    VERSION,
    AccessPolicy,
    DistributionValidator,
    GovernanceError,
    _call_external_batch,
    _endpoint_chat_url,
    _parse_external_records,
    _records_from_items,
    build_external_payload,
    external_output_paths,
    render_report,
    validate,
)
from textbench.rules import load_rules

FILL_BATCH_SIZE = 4
MAX_FILL_ROUNDS = 4
CODE_VERSION = "stage3-llm-pipeline-r1"


def _rules_signals(rules_cfg: dict, labels: list[str]) -> dict[str, list[str]]:
    by_id = {r["id"]: r for g in rules_cfg["boundary_groups"] for r in g["rules"]}
    mapping = {
        "finance": "B1-R2", "realty": "B5-R1", "stocks": "B1-R1", "education": "B6-R1",
        "science": "B3-R1", "society": "B2-R3", "politics": "B2-R1", "sports": "B6-R2",
        "game": "B4-R1", "entertainment": "B4-R5",
    }
    return {name: (SPORTS_SIGNALS if name == "sports" else list(by_id[rid].get("signals") or []))
            for name, rid in mapping.items()}


def build_fill_payload(rules_cfg: dict, labels: list[str],
                       class_targets: dict[str, int]) -> dict:
    """构造定向补类载荷：仅允许输出指定类别的 boundary 样本，并显式给出必含信号。"""
    payload = build_external_payload(rules_cfg, labels,
                                     targets={"boundary": sum(class_targets.values())})
    signals = _rules_signals(rules_cfg, labels)
    spec = {name: {"count": n, "required_signals": signals[name]}
            for name, n in class_targets.items()}
    schema = json.loads(payload["messages"][1]["content"])
    schema["boundary_class_targets"] = spec
    schema["only_dataset"] = "boundary"
    payload["messages"][1]["content"] = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    payload["messages"][0]["content"] += (
        " 本批为定向补类：只输出 dataset=boundary 且 label_name 属于 boundary_class_targets 的对象，"
        "每条 text 必须包含该类别 required_signals 中的至少一个信号，不得输出其它类别或 ood/adversarial。"
    )
    return payload


def _validation_corpus() -> list[str]:
    real_root = PROJECT_ROOT / "data" / "clean" / "v1"
    bench_root = PROJECT_ROOT / "data" / "benchmark" / "v5"
    texts: list[str] = []
    for fn in ("train.txt", "dev.txt", "test.txt"):
        lines = (real_root / fn).read_text(encoding="utf-8").splitlines()
        step = max(1, len(lines) // (6000 if fn == "train.txt" else 2000))
        texts.extend(line.rsplit("\t", 1)[0] for line in lines[::step])
    for fn in ("boundary.jsonl", "ood.jsonl", "adversarial.jsonl", "perturbation.jsonl"):
        lines = (bench_root / fn).read_text(encoding="utf-8").splitlines()
        step = max(1, len(lines) // 1000)
        texts.extend(json.loads(line)["text"] for line in lines[::step])
    return texts


def _select_by_class(rows: list[dict], target: dict[str, int], seq_start: int) -> list[dict]:
    """按每类配额精确截断，超额样本丢弃；重编全局唯一 id。"""
    by_class: dict[str, list[dict]] = {k: [] for k in target}
    for r in rows:
        if r["label_name"] in by_class and len(by_class[r["label_name"]]) < target[r["label_name"]]:
            by_class[r["label_name"]].append(r)
    kept = [r for name in sorted(by_class) for r in by_class[name]]
    for j, r in enumerate(kept):
        r["id"] = f"fill-ext-{seq_start + j + 1:06d}"
    return kept


def fill_classes(class_targets: dict[str, int], *,
                 batch_size: int = FILL_BATCH_SIZE, transport=None) -> list[dict]:
    """定向补生成并逐批落盘；断点续跑 + 差额补跑，严格按类别配额截断。"""
    if os.environ.get("TEXTBENCH_LLM_ALLOW") != "1":
        raise GovernanceError("外部 LLM 未授权：需 TEXTBENCH_LLM_ALLOW=1")
    endpoint = os.environ.get("TEXTBENCH_LLM_ENDPOINT", "").strip()
    token = os.environ.get("TEXTBENCH_LLM_TOKEN", "").strip()
    if not endpoint or not token:
        raise GovernanceError("外部 LLM 缺少端点或凭据（仅允许环境变量）")
    rules_cfg = load_rules()
    labels = load_labels(PROJECT_ROOT / "data" / "clean" / "v1")
    url = _endpoint_chat_url(endpoint)
    diag_dir = PROJECT_ROOT / "data" / "llm_external" / VERSION
    plan: list[str] = []
    for name in sorted(class_targets):
        plan.extend([name] * int(class_targets[name]))
    if not plan or len(plan) > MAX_EXTERNAL_ROWS:
        raise GovernanceError(f"定向补类目标条数异常: {len(plan)}")

    if transport is not None:
        out: list[dict] = []
        for i in range(0, len(plan), batch_size):
            chunk = plan[i:i + batch_size]
            target = dict(Counter(chunk))
            content = _call_external_batch(url, token, build_fill_payload(rules_cfg, labels, target), transport)
            items, _ = _parse_external_records(content)
            rows, _ = _records_from_items(items, labels, {"boundary": sum(target.values())}, 1)
            out.extend(_select_by_class(rows, target, len(out)))
        return out

    batch_dir = diag_dir / "fill_batches"
    signature = hashlib.sha256(json.dumps(
        {"class_targets": class_targets, "batch_size": batch_size,
         "model": os.environ.get("TEXTBENCH_LLM_MODEL", DEFAULT_MODEL), "url": url},
        sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    plan_file = batch_dir / "plan.json"
    reset = os.environ.get("TEXTBENCH_LLM_RESET_BATCHES") == "1"
    if plan_file.is_file() and not reset:
        prev = json.loads(plan_file.read_text(encoding="utf-8"))
        if prev.get("signature") != signature:
            raise GovernanceError("定向补类计划与已落盘批次不一致 fail-closed；如需重跑请设 TEXTBENCH_LLM_RESET_BATCHES=1")
    elif reset and batch_dir.is_dir():
        for old in batch_dir.glob("batch_*.jsonl"):
            old.unlink()
    batch_dir.mkdir(parents=True, exist_ok=True)
    plan_file.write_text(json.dumps({"signature": signature, "class_targets": class_targets,
                                     "total": len(plan)}, ensure_ascii=False, indent=2), encoding="utf-8")

    out: list[dict] = []
    pending = list(plan)
    batch_idx = 0
    retry_rounds = 0
    while pending and retry_rounds <= MAX_FILL_ROUNDS:
        chunk = pending[:batch_size]
        pending = pending[batch_size:]
        batch_idx += 1
        target = dict(Counter(chunk))
        bf = batch_dir / f"batch_{batch_idx:03d}.jsonl"
        if bf.is_file():
            cached = [json.loads(l) for l in bf.read_text(encoding="utf-8").splitlines() if l.strip()]
            out.extend(cached)
            print(f"[fill {batch_idx}] resume {len(cached)} rows", flush=True)
            continue
        content = _call_external_batch(url, token, build_fill_payload(rules_cfg, labels, target))
        items, dropped = _parse_external_records(content, diag_dir, allow_tail_truncation=True)
        rows, _ = _records_from_items(items, labels, {"boundary": sum(target.values())}, len(out) + 1)
        kept = _select_by_class(rows, target, len(out))
        bf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + ("\n" if kept else ""),
                      encoding="utf-8")
        out.extend(kept)
        got_by_class = Counter(r["label_name"] for r in kept)
        short = [name for name, n in target.items() for _ in range(max(0, n - got_by_class[name]))]
        if short:
            pending.extend(short)
            retry_rounds += 1
        print(f"[fill {batch_idx}] want={sum(target.values())} got={len(kept)} "
              f"dropped_tail={dropped} short={len(short)} pending={len(pending)}", flush=True)
    if pending:
        raise GovernanceError(f"定向补类达重试上限，仍有 {len(pending)} 条未补齐；已完成批次已落盘，可断点续跑")
    return out


def build_scale_payload(rules_cfg: dict, labels: list[str],
                        batch_spec: dict[str, Any]) -> dict:
    """构造按 dataset 与 boundary 类别配额的混合载荷，严格防超额与类别失衡。"""
    targets = {"boundary": sum(batch_spec.get("boundary", {}).values()),
               "ood": int(batch_spec.get("ood", 0)),
               "adversarial": int(batch_spec.get("adversarial", 0))}
    payload = build_external_payload(rules_cfg, labels, targets={k: v for k, v in targets.items() if v})
    signals = _rules_signals(rules_cfg, labels)
    schema = json.loads(payload["messages"][1]["content"])
    schema["dataset_targets"] = targets
    schema["boundary_class_targets"] = {
        name: {"count": n, "required_signals": signals[name]}
        for name, n in batch_spec.get("boundary", {}).items()
    }
    payload["messages"][1]["content"] = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
    payload["messages"][0]["content"] += (
        " 本批严格按 dataset_targets 与 boundary_class_targets 配额输出（不得超额、不得少出）："
        "boundary 每条必须命中所属类别 required_signals；ood 不得命中任何域内信号、label 固定 -1、label_name 为 OOD；"
        "adversarial 保留主议题类别不变，可含噪声关键词或指令注入前缀。"
    )
    return payload


def _unit_to_spec(units: list[str]) -> dict[str, Any]:
    spec: dict[str, Any] = {"boundary": {}, "ood": 0, "adversarial": 0}
    for u in units:
        if u.startswith("boundary:"):
            name = u.split(":", 1)[1]
            spec["boundary"][name] = spec["boundary"].get(name, 0) + 1
        else:
            spec[u] = spec.get(u, 0) + 1
    return spec


def _select_by_spec(rows: list[dict], spec: dict[str, Any], seq_start: int,
                    prefix: str = "scale-ext") -> list[dict]:
    """按 dataset 与 boundary 类别配额精确截断，超额丢弃并重编唯一 id。"""
    slots: list[tuple[str, str | None]] = []
    for name in sorted(spec.get("boundary", {})):
        slots.extend([("boundary", name)] * spec["boundary"][name])
    for ds in ("ood", "adversarial"):
        slots.extend([(ds, None)] * int(spec.get(ds, 0)))
    quotas: Counter = Counter(slots)
    got: Counter = Counter()
    kept: list[dict] = []
    for r in rows:
        key = ("boundary", r["label_name"]) if r["dataset"] == "boundary" else (r["dataset"], None)
        if quotas[key] > got[key]:
            got[key] += 1
            kept.append(r)
    for j, r in enumerate(kept):
        r["id"] = f"{prefix}-{seq_start + j + 1:06d}"
    return kept


def scale_generation(target_total: int, *, batch_size: int = 6, transport=None,
                     existing_records: list[dict] | None = None,
                     batch_subdir: str = "scale_batches") -> list[dict]:
    """按目标总量定向扩量：按类配额 + 逐批落盘 + 断点续跑 + 差额补跑。"""
    if target_total < 355 or target_total > MAX_EXTERNAL_ROWS:
        raise GovernanceError(f"扩量目标越界 fail-closed: {target_total}")
    if os.environ.get("TEXTBENCH_LLM_ALLOW") != "1":
        raise GovernanceError("外部 LLM 未授权：需 TEXTBENCH_LLM_ALLOW=1")
    endpoint = os.environ.get("TEXTBENCH_LLM_ENDPOINT", "").strip()
    token = os.environ.get("TEXTBENCH_LLM_TOKEN", "").strip()
    if not endpoint or not token:
        raise GovernanceError("外部 LLM 缺少端点或凭据（仅允许环境变量）")
    rules_cfg = load_rules()
    labels = load_labels(PROJECT_ROOT / "data" / "clean" / "v1")
    url = _endpoint_chat_url(endpoint)
    diag_dir = PROJECT_ROOT / "data" / "llm_external" / VERSION

    # 目标配比：boundary 47.5% / ood 35% / adversarial 17.5%，boundary 10 类均分
    b_target = round(target_total * 0.475)
    o_target = round(target_total * 0.35)
    a_target = target_total - b_target - o_target
    per_class = b_target // len(labels)
    class_targets = {name: per_class + (1 if i < b_target % len(labels) else 0)
                     for i, name in enumerate(labels)}

    if existing_records is None:
        draft = diag_dir / "accepted_draft.jsonl"
        existing = [json.loads(l) for l in draft.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        existing = existing_records
    exist_b = Counter(r["label_name"] for r in existing if r["dataset"] == "boundary")
    exist_o = sum(1 for r in existing if r["dataset"] == "ood")
    exist_a = sum(1 for r in existing if r["dataset"] == "adversarial")
    units: list[str] = []
    for name, want in class_targets.items():
        units.extend([f"boundary:{name}"] * max(0, want - exist_b[name]))
    units.extend(["ood"] * max(0, o_target - exist_o))
    units.extend(["adversarial"] * max(0, a_target - exist_a))

    batch_dir = diag_dir / batch_subdir
    plan_file = batch_dir / "plan.json"
    if transport is None:
        # 签名只锚定目标计划（不含模型），使额度耗尽后轮换模型可无缝断点续跑；
        # 实际使用的模型按序记入 model_history 供审计追溯。
        signature = hashlib.sha256(json.dumps(
            {"target_total": target_total, "batch_size": batch_size, "units": units, "url": url},
            sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        model_now = os.environ.get("TEXTBENCH_LLM_MODEL", DEFAULT_MODEL)
        legacy_signature = hashlib.sha256(json.dumps(
            {"target_total": target_total, "batch_size": batch_size, "units": units,
             "model": model_now, "url": url},
            sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
        reset = os.environ.get("TEXTBENCH_LLM_RESET_BATCHES") == "1"
        history: list[str] = []
        if plan_file.is_file() and not reset:
            prev = json.loads(plan_file.read_text(encoding="utf-8"))
            if prev.get("signature") not in (signature, legacy_signature):
                raise GovernanceError("扩量计划与已落盘批次不一致 fail-closed；如需重跑请设 TEXTBENCH_LLM_RESET_BATCHES=1")
            units = prev["units"]
            history = list(prev.get("model_history") or ([model_now] if prev.get("signature") == legacy_signature else []))
        elif reset and batch_dir.is_dir():
            for old in batch_dir.glob("batch_*.jsonl"):
                old.unlink()
        if model_now not in history:
            history.append(model_now)
        batch_dir.mkdir(parents=True, exist_ok=True)
        plan_file.write_text(json.dumps({"signature": signature, "target_total": target_total,
                                         "batch_size": batch_size, "units": units,
                                         "model_history": history},
                                        ensure_ascii=False, indent=2), encoding="utf-8")

    out: list[dict] = []
    pending = list(units)
    batch_idx = 0
    retry_rounds = 0
    max_retry_rounds = 8
    while pending and retry_rounds <= max_retry_rounds:
        chunk = pending[:batch_size]
        pending = pending[batch_size:]
        batch_idx += 1
        spec = _unit_to_spec(chunk)
        bf = batch_dir / f"batch_{batch_idx:03d}.jsonl"
        if transport is None and bf.is_file():
            cached = [json.loads(l) for l in bf.read_text(encoding="utf-8").splitlines() if l.strip()]
            out.extend(cached)
            print(f"[scale {batch_idx}] resume {len(cached)} rows", flush=True)
            continue
        content = _call_external_batch(url, token, build_scale_payload(rules_cfg, labels, spec), transport)
        items, dropped = _parse_external_records(
            content, diag_dir if transport is None else None, allow_tail_truncation=True)
        allowed = {"boundary": sum(spec["boundary"].values()), "ood": spec["ood"],
                   "adversarial": spec["adversarial"]}
        rows, _ = _records_from_items(items, labels, allowed, 1)
        kept = _select_by_spec(rows, spec, len(out))
        if transport is None:
            bf.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + ("\n" if kept else ""),
                          encoding="utf-8")
        out.extend(kept)
        got = Counter(("boundary", r["label_name"]) if r["dataset"] == "boundary" else (r["dataset"], None)
                      for r in kept)
        need = Counter()
        for u in chunk:
            key = ("boundary", u.split(":", 1)[1]) if u.startswith("boundary:") else (u, None)
            need[key] += 1
        short = [k for key, n in need.items() for k in
                 ([f"boundary:{key[1]}"] if key[0] == "boundary" else [key[0]]) * max(0, n - got[key])]
        if short:
            pending.extend(short)
            retry_rounds += 1
        print(f"[scale {batch_idx}] want={len(chunk)} got={len(kept)} "
              f"dropped_tail={dropped} short={len(short)} pending={len(pending)}", flush=True)
    if pending:
        raise GovernanceError(f"扩量补跑达上限（{max_retry_rounds} 轮），仍有 {len(pending)} 条未补齐；"
                              "已完成批次已落盘，重跑可断点续跑")
    return out


def _collect_canonical_records(root: Path) -> list[dict]:
    """真相源 = 主轮 llm-v1-* 草稿 + 所有批次文件；按来源分配全局唯一 id，幂等无碰撞。"""
    records: list[dict] = []
    draft = root / "accepted_draft.jsonl"
    if draft.is_file():
        for line in draft.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if str(rec.get("id", "")).startswith("llm-v1-"):
                records.append(rec)
    subs = ["fill_batches"] + sorted(p.name for p in root.glob("scale_batches*"))
    for sub in subs:
        bdir = root / sub
        if not bdir.is_dir():
            continue
        tag = "extfill" if sub == "fill_batches" else f"ext{sub}"
        for bf in sorted(bdir.glob("batch_*.jsonl")):
            bno = bf.stem.split("_")[-1]
            for ridx, line in enumerate(bf.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                rec = json.loads(line)
                rec["id"] = f"{tag}-b{bno}-r{ridx:03d}"
                records.append(rec)
    return records


def merge_and_revalidate(history_name: str = "llm_external_validation_before_fill.md") -> dict[str, Any]:
    """按唯一真相源重建全量草稿并重跑三道门禁，幂等且修正跨轮 id 碰撞（不降低阈值）。"""
    root, report_md_path = external_output_paths(True)
    rules_cfg = load_rules()
    labels = load_labels(PROJECT_ROOT / "data" / "clean" / "v1")
    merged = _collect_canonical_records(root)
    draft = root / "accepted_draft.jsonl"
    validator = DistributionValidator(_validation_corpus())
    accepted, quarantined, stats = validate(merged, labels, rules_cfg, validator)
    draft.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in accepted) + "\n", encoding="utf-8")
    (root / "quarantine.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in quarantined) + "\n", encoding="utf-8")
    artifact_sha = sha256_file(draft)
    models_used: list[str] = []
    for pf in sorted(root.glob("*/plan.json")):
        try:
            for m in (json.loads(pf.read_text(encoding="utf-8")).get("model_history") or []):
                if m not in models_used:
                    models_used.append(m)
        except json.JSONDecodeError:
            continue
    report = {
        "run_id": "llm-pipeline-fill-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + artifact_sha[:8],
        "code_version": CODE_VERSION,
        "generator": "http_llm",
        "external_llm_called": True,
        "model": models_used[-1] if models_used else os.environ.get("TEXTBENCH_LLM_MODEL", DEFAULT_MODEL),
        "model_history": models_used,
        "seed": SEED,
        "rules_sha256": rules_cfg["contract_sha256"],
        "labels_sha256": hashlib.sha256("".join(labels).encode()).hexdigest(),
        "real_texts_sampled_for_validation_only": 15722,
        "generator_read_real_corpus": False,
        "artifact_fingerprint": artifact_sha,
        "quarantine_file_sha256": sha256_file(root / "quarantine.jsonl"),
        "generated_rows": len(merged),
        "accepted_rows": len(accepted),
        "quarantined_rows": len(quarantined),
        "constraints": {"length": [MIN_LEN, MAX_LEN], "max_3gram_jaccard": 0.55,
                        "class_share": [0.05, 0.15]},
        "stats": stats,
        "review_status": "pending_human_review",
        "promoted": False,
        "dir_mode": oct(root.stat().st_mode & 0o777),
        "note": "合并定向补类/扩量草稿后对全量重跑三道门禁，阈值未放宽",
    }
    (root / "validation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    AccessPolicy(root).log("validate", "pipeline", stats["status"], artifact_sha)
    history = report_md_path.with_name(history_name)
    if report_md_path.is_file() and not history.is_file():
        history.write_text(report_md_path.read_text(encoding="utf-8"), encoding="utf-8")
    render_report(report, report_md_path)
    return {"status": stats["status"], "accepted": len(accepted), "quarantined": len(quarantined),
            "class_shares": stats["class_shares"], "ood_domains": stats["ood_domains"],
            "max_3gram_jaccard": stats["max_3gram_jaccard"], "report_md": str(report_md_path)}


MODEL_FALLBACK_CONFIG = PROJECT_ROOT / "configs" / "llm_model_fallback.json"


def load_model_sequence(config_path: Path = MODEL_FALLBACK_CONFIG) -> list[str]:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    seq = [cfg["primary"]] + list(cfg["fallback_sequence"])
    if not seq or len(set(seq)) != len(seq):
        raise GovernanceError("模型轮换序列为空或重复 fail-closed")
    return seq


def run_with_model_rotation(target_total: int, *, batch_subdir: str = "scale_batches",
                            config_path: Path = MODEL_FALLBACK_CONFIG,
                            revalidate_history: str = "llm_external_validation_before_scale.md",
                            runner=None) -> dict[str, Any]:
    """额度耗尽时按配置顺序切换模型并断点续跑；非额度错误立即 fail-closed。"""
    seq = load_model_sequence(config_path)
    runner = runner or scale_generation
    exhausted: list[str] = []
    prev_model = os.environ.get("TEXTBENCH_LLM_MODEL")
    try:
        for model in seq:
            os.environ["TEXTBENCH_LLM_MODEL"] = model
            try:
                runner(target_total, batch_subdir=batch_subdir)
                return merge_and_revalidate(revalidate_history)
            except GovernanceError as exc:
                if not getattr(exc, "quota_exhausted", False):
                    raise
                exhausted.append(model)
                print(f"[rotation] model={model} 额度/账户被拒，切换下一个模型（已落盘批次保留）", flush=True)
        raise GovernanceError(f"全部 {len(seq)} 个候选模型额度均耗尽 {exhausted}；已落盘批次保留，可断点续跑")
    finally:
        if prev_model is None:
            os.environ.pop("TEXTBENCH_LLM_MODEL", None)
        else:
            os.environ["TEXTBENCH_LLM_MODEL"] = prev_model


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="M2 定向补类与全量重验")
    parser.add_argument("--targets", default='{"sports":15,"entertainment":15,"society":10,"education":10}',
                        help="按类别补生成数量的 JSON")
    parser.add_argument("--revalidate-only", action="store_true", help="仅合并重验，不再调用 LLM")
    parser.add_argument("--target-total", type=int, default=0, help="扩量目标总条数（先 700–1000 验证稳定性）")
    parser.add_argument("--scale-only", action="store_true", help="仅合并扩量批次并重验")
    parser.add_argument("--batch-subdir", default="scale_batches", help="扩量批次目录名（分轮保留证据）")
    parser.add_argument("--rotate-models", action="store_true",
                        help="额度耗尽时按 configs/llm_model_fallback.json 依次切换模型续跑")
    args = parser.parse_args(argv)
    if args.scale_only:
        print(json.dumps(merge_and_revalidate("llm_external_validation_before_scale.md"), ensure_ascii=False, indent=2))
        return 0
    if args.target_total:
        if args.rotate_models:
            result = run_with_model_rotation(args.target_total, batch_subdir=args.batch_subdir)
        else:
            scale_generation(args.target_total, batch_subdir=args.batch_subdir)
            result = merge_and_revalidate("llm_external_validation_before_scale.md")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    if not args.revalidate_only:
        targets = json.loads(args.targets)
        fill_classes(targets)
    print(json.dumps(merge_and_revalidate(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
