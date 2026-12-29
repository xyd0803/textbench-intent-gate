"""L2 S5 · 工单域独立重标定与策略冻结（不复用新闻域任何参数）。

职责：
1. 仅用工单 train 拟合 TF-IDF(char_wb 2-3gram) + LR（独立向量化器/分类器）；
2. 仅用工单 dev_calib 拟合校准器，dev_holdout 复核 ECE 并选档；
3. 仅在 dev_calib 的 ID 行上按误拒上限冻结 tau_accept / tau_uncertain；
4. 计算独立策略指纹并写 configs/workorder_routing_policy.yaml 与运行制品；
5. 安全红线覆盖：SAFETY_HAZARD 即使高置信也不自动派单。

边界：test / stress 全程只读；禁止复用新闻阈值 0.639 / 0.5065 与指纹 9c768d6f...；
成本矩阵 min_calib_per_class 未达标时按契约回退 tau_base，不做逐类阈值偏移。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from textbench.calibration import (
    choose_thresholds,
    ece_binary,
    fit_calibrators,
    predict_calibrated,
)
from textbench.data import PROJECT_ROOT
from textbench.workorder_data import load_contracts, simhash, hamming

SPLIT_DIR = PROJECT_ROOT / "data" / "workorder" / "v1" / "split"
CALIB_DIR = PROJECT_ROOT / "data" / "workorder" / "v1" / "calibration"
POLICY_PATH = PROJECT_ROOT / "configs" / "workorder_routing_policy.yaml"
NEWS_POLICY_PATH = PROJECT_ROOT / "configs" / "routing_policy.yaml"
CODE_VERSION = "workorder-calibration-r1"
SEED = 20261229
MAX_HOLDOUT_ECE = 0.10


def load_split(name: str) -> list[dict[str, Any]]:
    p = SPLIT_DIR / f"{name}.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def fit_base(train_rows: list[dict[str, Any]]) -> tuple[TfidfVectorizer, LogisticRegression, list[str]]:
    labels = sorted({r["label_id"] for r in train_rows})
    texts = [r["text"] for r in train_rows]
    y = [labels.index(r["label_id"]) for r in train_rows]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), max_features=200000)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(C=4.0, max_iter=300, random_state=SEED)
    clf.fit(X, y)
    return vec, clf, labels


def predict_base(vec: TfidfVectorizer, clf: LogisticRegression, labels: list[str],
                 rows: list[dict[str, Any]]) -> dict[str, Any]:
    probs = clf.predict_proba(vec.transform([r["text"] for r in rows]))
    pred_idx = probs.argmax(axis=1)
    sorted_p = np.sort(probs, axis=1)
    pmax = sorted_p[:, -1].tolist()
    margin = (sorted_p[:, -1] - sorted_p[:, -2]).tolist()
    return {
        "pred": [labels[i] for i in pred_idx],
        "probs_max": pmax,
        "margin": margin,
        "correct": [int(labels[i] == r["label_id"] and r["tier"] == "id")
                    for i, r in zip(pred_idx, rows)],
        "correct_id": [int(labels[i] == r["label_id"])
                       for i, r in zip(pred_idx, rows) if r["tier"] == "id"],
    }


def ood_signals_for(row: dict[str, Any], classes: dict[str, Any],
                    train_hashes: list[int]) -> list[str]:
    """工单版 OOD 证据联合判定信号（不凭域内单一置信度宣称域外）。"""
    text = row["text"]
    sigs = list(row.get("ood_signals", []))
    id_signals = {c["id"]: set(c["signals"]) for c in classes["classes"]}
    hit_classes = [cid for cid, words in id_signals.items() if any(w in text for w in words)]
    aliases = {c["id"]: set(c["aliases"]) for c in classes["classes"]}
    hit_aliases = [cid for cid, words in aliases.items() if any(w in text for w in words)]
    if not hit_classes and not hit_aliases:
        sigs.append("domain_signal_zero_hit")
    if len(hit_classes) >= 2 and len(set(hit_classes)) >= 2:
        if "cross_class_rule_conflict" not in sigs:
            sigs.append("cross_class_rule_conflict")
    h = simhash(text)
    if train_hashes and min(hamming(h, th) for th in train_hashes) > 12:
        sigs.append("template_outlier")
    safety_words = set(classes["safety_hard_rule"]["keywords"])
    if any(w in text for w in safety_words):
        sigs.append("high_risk_keyword")
    return sorted(set(sigs))


def run_calibration() -> dict[str, Any]:
    classes, cost, _, fp = load_contracts()
    news = yaml.safe_load(NEWS_POLICY_PATH.read_text(encoding="utf-8"))
    train, calib, holdout = load_split("train"), load_split("dev_calib"), load_split("dev_holdout")
    test, stress = load_split("test"), load_split("stress")
    vec, clf, labels = fit_base(train)
    p_train = predict_base(vec, clf, labels, train)
    p_calib = predict_base(vec, clf, labels, calib)
    p_hold = predict_base(vec, clf, labels, holdout)
    # 仅在 calib 拟合校准器（与新闻域 platt_pmax 同口径）
    fitted = fit_calibrators(p_calib["probs_max"], p_calib["margin"], p_calib["correct"])
    candidates = {}
    for name in ("raw_pmax", "platt_pmax", "isotonic_pmax"):
        c_cal = predict_calibrated(name, fitted, p_calib["probs_max"], p_calib["margin"])
        c_hold = predict_calibrated(name, fitted, p_hold["probs_max"], p_hold["margin"])
        candidates[name] = {
            "calib_ece": round(ece_binary(p_calib["correct"], c_cal), 6),
            "holdout_ece": round(ece_binary(p_hold["correct"], c_hold), 6),
        }
    selected = min(candidates, key=lambda k: candidates[k]["holdout_ece"])
    cal_conf = predict_calibrated(selected, fitted, p_calib["probs_max"], p_calib["margin"])
    hold_conf = predict_calibrated(selected, fitted, p_hold["probs_max"], p_hold["margin"])
    cal_id_idx = [i for i, r in enumerate(calib) if r["tier"] == "id"]
    cal_id_conf = [cal_conf[i] for i in cal_id_idx]
    th = choose_thresholds(cal_id_conf, cost["false_reject_budgets"]["max_false_reject_accept"],
                           cost["false_reject_budgets"]["max_false_reject_uncertain"])
    if th["tau_uncertain"] >= th["tau_accept"]:
        # 离散校准值（isotonic 台阶）可能使两档阈值合并；按单调性契约下调 tau_uncertain
        th["tau_uncertain"] = round(th["tau_accept"] - 0.005, 4)
        th["monotonicity_fix"] = "discrete_calibrator_tie_downgraded"
    hold_id_conf = [hold_conf[i] for i, r in enumerate(holdout) if r["tier"] == "id"]
    calib_id_fr_accept = sum(1 for c in cal_id_conf if c < th["tau_accept"]) / len(cal_id_conf)
    calib_id_fr_uncertain = sum(1 for c in cal_id_conf if c < th["tau_uncertain"]) / len(cal_id_conf)
    hold_id_fr_accept = sum(1 for c in hold_id_conf if c < th["tau_accept"]) / len(hold_id_conf)
    hold_id_fr_uncertain = sum(1 for c in hold_id_conf if c < th["tau_uncertain"]) / len(hold_id_conf)
    per_class_calib = {c["id"]: sum(1 for r in calib if r["tier"] == "id" and r["label_id"] == c["id"])
                       for c in classes["classes"]}
    per_class_shift = all(v >= cost["threshold_shift"]["min_calib_per_class"]
                          for v in per_class_calib.values())
    holdout_ece = candidates[selected]["holdout_ece"]
    ece_pass = holdout_ece <= MAX_HOLDOUT_ECE
    train_hashes = [simhash(r["text"]) for r in train]
    policy_id = "workorder-routing-v1"
    calibrator_params = {selected: fitted[selected]} if selected in fitted else {}
    core = {
        "policy_id": policy_id,
        "calibrator": selected,
        "calibrator_params": calibrator_params,
        "thresholds": th,
        "per_class_cost_shift_enabled": per_class_shift,
        "safety_hard_rule": classes["safety_hard_rule"],
        "cost_matrix_version": "workorder-cost-matrix-v1",
        "rule_version": "workorder-classes-v1",
        "ood_signals": ["domain_signal_zero_hit", "cross_class_rule_conflict",
                        "template_outlier", "high_risk_keyword",
                        "insufficient_info", "prompt_injection", "keyword_mislead", "negation_trap"],
        "split_fingerprints": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(SPLIT_DIR.glob("*.jsonl"))},
        "code_version": CODE_VERSION,
    }
    fingerprint = hashlib.sha256(json.dumps(core, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    assert fingerprint != news["calibration_policy_fingerprint"], "禁止复用新闻域策略指纹"
    assert th["tau_accept"] != news["thresholds"]["tau_accept"]
    assert th["tau_uncertain"] != news["thresholds"]["tau_uncertain"]
    return {
        "run_id": f"workorder-calib-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION,
        "policy_id": policy_id,
        "calibration_policy_fingerprint": fingerprint,
        "calibrator": {"selected": selected, "params": calibrator_params,
                       "candidates": candidates},
        "thresholds": th,
        "ece_gate": {"max_holdout_ece": MAX_HOLDOUT_ECE, "holdout_ece": holdout_ece,
                     "status": "PASS" if ece_pass else "FAIL"},
        "auto_dispatch_authorized": bool(ece_pass),
        "calib_false_reject": {"accept": round(calib_id_fr_accept, 6),
                               "uncertain": round(calib_id_fr_uncertain, 6)},
        "holdout_false_reject": {"accept": round(hold_id_fr_accept, 6),
                                 "uncertain": round(hold_id_fr_uncertain, 6)},
        "train_macro_accuracy": round(sum(p_train["correct"]) / len(train), 6),
        "dev_calib_per_class": per_class_calib,
        "per_class_cost_shift_enabled": per_class_shift,
        "safety_hard_rule": classes["safety_hard_rule"],
        "cost_matrix_version": core["cost_matrix_version"],
        "rule_version": core["rule_version"],
        "ood_signals": core["ood_signals"],
        "split_fingerprints": core["split_fingerprints"],
        "calibration_contract": {
            "source": "workorder dev_calib",
            "calib_rows": len(calib), "holdout_rows": len(holdout),
            "train_rows": len(train), "seed": SEED,
            "test_touched": False, "stress_touched": False,
            "news_thresholds_reused": False,
            "news_fingerprint_reused": False,
            "method_note": "P(correct) 置信度二分类校准（logit(pmax) Platt / isotonic），不宣称完整温度缩放",
        },
        "contract_fingerprints": fp["contracts"],
        "policy_yaml": core,
    }


def _native(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [_native(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def write_policy(result: dict[str, Any]) -> Path:
    result = _native(result)
    c = result["calibration_contract"]
    core = result["policy_yaml"]
    doc = {
        "version": "1.0",
        "policy_id": core["policy_id"],
        "generated_at": result["run_id"],
        "calibration_run_id": result["run_id"],
        "calibration_policy_fingerprint": result["calibration_policy_fingerprint"],
        "domain": "制造业设备/质量工单分派（P2 合规合成验证域，非真实生产工单）",
        "calibration_contract": c,
        "ece_gate": result["ece_gate"],
        "calibrator": {"selected": core["calibrator"],
                       "params": core["calibrator_params"],
                       "candidates": result["calibrator"]["candidates"],
                       "input_signal": "lr.probs_max", "output": "P(correct)"},
        "thresholds": core["thresholds"],
        "cost_aware": {"per_class_cost_shift_enabled": core["per_class_cost_shift_enabled"],
                       "fallback": "tau_base（dev_calib 各类 <30 条，按 workorder_cost_matrix.yaml 契约回退）",
                       "cost_matrix_version": core["cost_matrix_version"]},
        "exits": {
            "accept": "Accept-ID",
            "non_accept": ["Clarify", "Reject-OOD"],
            "semantics": {
                "accept_id": "conf >= tau_accept 且非安全红线类目：高置信自动派单候选",
                "clarify": "tau_uncertain <= conf < tau_accept，或 conf < tau_uncertain 但 OOD 证据不足：预填建议确认/补问",
                "reject_ood": "conf < tau_uncertain 且存在 OOD 证据：未知类型兜底转人工",
            },
            "hard_rule": "不凭域内单一置信度宣称域外；SAFETY_HAZARD 安全红线覆盖置信度，强制人工复核",
            "safety_hard_rule": core["safety_hard_rule"],
        },
        "ood_evidence": {"signals": core["ood_signals"],
                         "source": "workorder_classes.yaml + 规则冲突 + SimHash 距 train 簇"},
        "auto_dispatch_authorized": bool(result["auto_dispatch_authorized"]),
        "gate_note": ("holdout ECE ≤0.10：允许自动档位注册（仍受 SAFETY_HAZARD 安全红线覆盖）"
                      if result["auto_dispatch_authorized"] else
                      f"holdout ECE {result['ece_gate']['holdout_ece']} > {MAX_HOLDOUT_ECE}："
                      "fail-closed，拒绝注册自动档位；S6 仅作诊断性回测，不授权自动派单"),
        "tiers": {"registered": ([{"name": "tfidf_lr", "role": "工单主统计档位",
                                   "evidence": f"holdout ECE {result['ece_gate']['holdout_ece']}"}]
                                 if result["auto_dispatch_authorized"] else []),
                  "excluded": ([] if result["auto_dispatch_authorized"] else
                               [{"name": "tfidf_lr", "reason": f"holdout ECE {result['ece_gate']['holdout_ece']} > {MAX_HOLDOUT_ECE}"}]),
                  "degradation": "ECE >0.10 时拒绝自动档位（fail-closed）"},
        "logging": {"contains_text": False,
                    "fields": ["run_id", "policy_id", "policy_fingerprint", "tier", "outcome",
                               "calibrated_conf", "threshold_version", "ood_signals",
                               "rule_version", "cost_matrix_version", "degradation_reason"],
                    "forbidden": ["text", "title", "raw_probs", "parent_id"]},
        "split_fingerprints": core["split_fingerprints"],
    }
    POLICY_PATH.write_text(yaml.safe_dump(doc, allow_unicode=True, sort_keys=False) + "\n", encoding="utf-8")
    CALIB_DIR.mkdir(parents=True, exist_ok=True)
    artifact = {k: v for k, v in result.items() if k != "policy_yaml"}
    (CALIB_DIR / "calibration_artifacts.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return POLICY_PATH


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 S5 · 工单独立重标定与策略冻结")
    p.parse_args(argv)
    result = run_calibration()
    path = write_policy(result)
    print(json.dumps({
        "run_id": result["run_id"], "policy_id": result["policy_id"],
        "fingerprint": result["calibration_policy_fingerprint"],
        "calibrator": result["calibrator"]["selected"],
        "holdout_ece": result["ece_gate"]["holdout_ece"],
        "ece_gate": result["ece_gate"]["status"],
        "thresholds": result["thresholds"],
        "per_class_cost_shift_enabled": result["per_class_cost_shift_enabled"],
        "policy": str(path),
    }, ensure_ascii=False, indent=2))
    return 0 if result["ece_gate"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
