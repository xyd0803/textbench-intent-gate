"""L2 v2 · V4 H2 硬闸 + 逐类代价偏移独立重标定与策略冻结。

职责：
1. 仅用工单 v2 train 拟合 TF-IDF(char_wb 2-3gram) + LR（独立参数，与新闻域完全隔离）；
2. 仅用 dev_calib 拟合校准器，dev_holdout 复核 ECE 并选档（口径与 v1 一致，如实披露选型偏倚）；
3. 按 workorder_cost_matrix.yaml 公式在 calib 上估计逐类 E_cost(c) 与 tau_accept(c)，
   仅在每类 calib >=30 时启用；SAFETY_HAZARD 始终强制人工复核；
4. 叠加已确认的 H2 硬闸（R1 强 OOD 证据闸 + R2 安全关键词闸），废止 template_outlier；
5. 冻结 workorder-routing-v2 与独立指纹，禁复用新闻 0.639/0.5065 与工单 v1 阈值/指纹；
6. holdout ECE >0.10 时 fail-closed，拒绝注册自动派单档位。

边界：test / stress 全程只读；不修改新闻域公共函数或 v1 冻结策略；决策日志不含原文。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from textbench.calibration import (
    choose_thresholds,
    ece_binary,
    fit_calibrators,
    predict_calibrated,
)
from textbench.data import PROJECT_ROOT, sha256_file
from textbench.routing import decide
from textbench.workorder_data import load_contracts
from textbench.workorder_v2_split import OUT_DIR as SPLIT_DIR, preflight as split_preflight

CALIB_DIR = PROJECT_ROOT / "data" / "workorder" / "v2" / "calibration"
POLICY_PATH = PROJECT_ROOT / "configs" / "workorder_routing_policy_v2.yaml"
V1_POLICY_PATH = PROJECT_ROOT / "configs" / "workorder_routing_policy.yaml"
NEWS_POLICY_PATH = PROJECT_ROOT / "configs" / "routing_policy.yaml"
CODE_VERSION = "workorder-v2-calibration-r1"
MAX_HOLDOUT_ECE = 0.10

# R1 强 OOD 证据（dev_holdout 评审确认：拦 OOD/Clarify/Adv 全部，ID 净误伤 3/133）
STRONG_OOD_EVIDENCE = frozenset({
    "domain_signal_zero_hit",
    "insufficient_info",
    "prompt_injection",
    "negation_trap",
})
# R4：废止 template_outlier（高误报 / 传空则永不触发）
DEPRECATED_SIGNALS = frozenset({"template_outlier"})


def load_v2_cost() -> dict[str, Any]:
    """加载并指纹校验 v2 成本矩阵（修正 v1 公式符号，不覆盖 v1 冻结契约）。"""
    name = "workorder_cost_matrix_v2.yaml"
    path = PROJECT_ROOT / "configs" / name
    fp = json.loads((PROJECT_ROOT / "configs" / "workorder_contract_fingerprints.json").read_text(encoding="utf-8"))
    actual = sha256_file(path)
    expected = fp["contracts"].get(name)
    if actual != expected:
        raise RuntimeError(f"v2 成本矩阵指纹不一致 fail-closed: expected={expected} actual={actual}")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_split(name: str) -> list[dict[str, Any]]:
    p = SPLIT_DIR / f"{name}.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def ood_signals_v2(row: dict[str, Any], classes: dict[str, Any]) -> list[str]:
    """v2 OOD 证据信号：不含 template_outlier，不把 cross_class_rule_conflict 作为硬闸。"""
    text = row["text"]
    sigs = [s for s in row.get("ood_signals", []) if s not in DEPRECATED_SIGNALS]
    id_signals = {c["id"]: set(c["signals"]) for c in classes["classes"]}
    aliases = {c["id"]: set(c["aliases"]) for c in classes["classes"]}
    hit_classes = any(any(w in text for w in words) for words in id_signals.values())
    hit_aliases = any(any(w in text for w in words) for words in aliases.values())
    if not hit_classes and not hit_aliases:
        sigs.append("domain_signal_zero_hit")
    if any(w in text for w in classes["safety_hard_rule"]["keywords"]):
        sigs.append("high_risk_keyword")
    return sorted(set(sigs))


def decide_h2(policy: dict[str, Any], *, calibrated_conf: float,
              ood_signals: list[str], pred_label: str,
              tau_accept_c: float) -> dict[str, Any]:
    """H2 硬闸包装：复用公共 decide() 后叠加 R1/R2，不改公共函数。"""
    row_policy = dict(policy)
    row_policy["thresholds"] = {**policy["thresholds"], "tau_accept": tau_accept_c}
    base = decide(row_policy, calibrated_conf=calibrated_conf, ood_signals=ood_signals)
    outcome = base.outcome
    reasons = list(base.reasons)
    sigs = set(ood_signals)
    if outcome == "Accept-ID" and (sigs & STRONG_OOD_EVIDENCE):
        outcome = "Reject-OOD" if "domain_signal_zero_hit" in sigs else "Clarify"
        reasons.append("R1_strong_ood_evidence_gate")
    if outcome == "Accept-ID" and "high_risk_keyword" in sigs:
        outcome = "HumanReview-Safety"
        reasons.append("R2_safety_keyword_gate")
    if outcome == "Accept-ID" and pred_label == "SAFETY_HAZARD":
        outcome = "HumanReview-Safety"
        reasons.append("safety_hard_rule_override")
    return {"outcome": outcome, "reasons": reasons, "base_outcome": base.outcome,
            "tau_accept_c": round(tau_accept_c, 6)}


def estimate_per_class_shift(calib_rows: list[dict[str, Any]], probs: np.ndarray,
                             labels: list[str], cost: dict[str, Any]) -> dict[str, Any]:
    """在 calib 上按 E_cost(c)=Σ_j P(j|c)·C(c,j) 估计逐类 tau_accept(c)，禁在 test 估计。"""
    ts = cost["threshold_shift"]
    tau_base = float(ts.get("tau_base_override", 0.0))  # 由调用方注入标定后的 tau_base
    lam, lo, hi = float(ts["lambda"]), float(ts["tau_lo"]), float(ts["tau_hi"])
    matrix = cost["matrix"]
    label_idx = {c: i for i, c in enumerate(labels)}
    e_cost: dict[str, float] = {}
    for c in labels:
        idxs = [i for i, r in enumerate(calib_rows) if r["tier"] == "id" and r["label_id"] == c]
        if not idxs:
            raise RuntimeError(f"逐类代价偏移 fail-closed：calib 缺少类目 {c}")
        p_given_c = probs[idxs].mean(axis=0)
        e_cost[c] = round(float(sum(p_given_c[label_idx[j]] * matrix[c].get(j, 10)
                                    for j in labels)), 6)
    e_bar = round(float(np.mean(list(e_cost.values()))), 6)
    tau_by_class = {
        c: round(float(np.clip(tau_base + lam * (e_cost[c] - e_bar) / e_bar, lo, hi)), 6)
        for c in labels
    }
    return {"tau_base": round(tau_base, 6), "lambda": lam, "tau_lo": lo, "tau_hi": hi,
            "e_bar": e_bar, "e_cost": e_cost, "tau_accept_by_class": tau_by_class,
            "monotonic_with_cost": all(
                e_cost[a] > e_cost[b] or tau_by_class[a] >= tau_by_class[b]
                for a in labels for b in labels)}


def replay_holdout(holdout: list[dict[str, Any]], confs: list[float],
                   probs: np.ndarray, labels: list[str], classes: dict[str, Any],
                   cost: dict[str, Any], policy: dict[str, Any],
                   tau_by_class: dict[str, float]) -> dict[str, Any]:
    """仅在 dev_holdout 只读回放 H2 与逐类偏移；不回选阈值，不接触 test/stress。"""
    sigs = [ood_signals_v2(r, classes) for r in holdout]
    preds = [labels[i] for i in probs.argmax(axis=1)]
    outcomes = [decide_h2(policy, calibrated_conf=c, ood_signals=sg, pred_label=pred,
                          tau_accept_c=tau_by_class.get(pred, float(policy["thresholds"]["tau_accept"])))
                for c, sg, pred in zip(confs, sigs, preds)]
    id_idx = [i for i, r in enumerate(holdout) if r["tier"] == "id"]
    ood_idx = [i for i, r in enumerate(holdout) if r["tier"] == "ood"]
    amb_idx = [i for i, r in enumerate(holdout) if r["tier"] in {"clarify", "adversarial"}]
    acc = [i for i, o in enumerate(outcomes) if o["outcome"] == "Accept-ID"]
    id_acc = [i for i in acc if holdout[i]["tier"] == "id"]
    id_wrong = [i for i in id_acc if preds[i] != holdout[i]["label_id"]]
    ood_acc = [i for i in acc if holdout[i]["tier"] == "ood"]
    amb_acc = [i for i in acc if holdout[i]["tier"] in {"clarify", "adversarial"}]
    matrix = cost["matrix"]
    loss = (sum(matrix.get(holdout[i]["label_id"], {}).get(preds[i], 10) for i in id_wrong)
            + 10 * len(ood_acc) + 5 * len(amb_acc))
    safety_leak = sum(1 for i in acc if holdout[i]["tier"] == "id"
                      and holdout[i]["label_id"] == "SAFETY_HAZARD" and preds[i] != "SAFETY_HAZARD")
    return {
        "id_rows": len(id_idx), "id_accuracy": round(len(id_acc) / max(1, len(id_idx)), 6),
        "id_false_reject_rate": round(1 - len(id_acc) / max(1, len(id_idx)), 6),
        "id_misroute_rate_in_accept": round(len(id_wrong) / max(1, len(id_acc)), 6),
        "ood_miss_rate": round(len(ood_acc) / max(1, len(ood_idx)), 6),
        "clarify_adversarial_accept_rate": round(len(amb_acc) / max(1, len(amb_idx)), 6),
        "high_risk_leak": safety_leak, "cost_weighted_loss": loss,
        "human_review_rate": round(1 - len(acc) / max(1, len(holdout)), 6),
        "outcome_counts": dict(Counter(o["outcome"] for o in outcomes)),
        "gate_hit_counts": dict(Counter(
            r for o in outcomes for r in o["reasons"] if r.startswith("R") or r.endswith("override"))),
        "id_accuracy_denominator_note": "仅以 tier=id 行作分母（修正 v1 口径 bug）",
    }


def run_calibration() -> dict[str, Any]:
    split_preflight()
    classes, _, _, fp = load_contracts()
    cost = load_v2_cost()
    news = yaml.safe_load(NEWS_POLICY_PATH.read_text(encoding="utf-8"))
    v1 = yaml.safe_load(V1_POLICY_PATH.read_text(encoding="utf-8"))
    train, calib, holdout = load_split("train"), load_split("dev_calib"), load_split("dev_holdout")
    # 仅校验 test/stress 存在，不读取内容、不参与任何拟合或选型
    assert (SPLIT_DIR / "test.jsonl").is_file() and (SPLIT_DIR / "stress.jsonl").is_file()
    # 口径修正（R5/R6）：8 类分类器仅用 ID 行拟合；非 ID 层由 OOD 证据硬闸处理
    train_id = [r for r in train if r["tier"] == "id"]
    cal_id = [r for r in calib if r["tier"] == "id"]
    hold_id = [r for r in holdout if r["tier"] == "id"]

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    labels = sorted({r["label_id"] for r in train_id})
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), max_features=200000)
    X_tr = vec.fit_transform([r["text"] for r in train_id])
    clf = LogisticRegression(C=4.0, max_iter=300, random_state=20261230)
    clf.fit(X_tr, [labels.index(r["label_id"]) for r in train_id])

    def predict(rows: list[dict[str, Any]]) -> dict[str, Any]:
        probs = clf.predict_proba(vec.transform([r["text"] for r in rows]))
        pred_idx = probs.argmax(axis=1)
        sorted_p = np.sort(probs, axis=1)
        return {
            "probs": probs, "pred": [labels[i] for i in pred_idx],
            "probs_max": sorted_p[:, -1].tolist(),
            "margin": (sorted_p[:, -1] - sorted_p[:, -2]).tolist(),
            "correct": [int(labels[i] == r["label_id"] and r["tier"] == "id")
                        for i, r in zip(pred_idx, rows)],
        }

    p_train, p_cal, p_hold = predict(train), predict(calib), predict(holdout)
    p_cal_id, p_hold_id = predict(cal_id), predict(hold_id)
    fitted = fit_calibrators(p_cal_id["probs_max"], p_cal_id["margin"], p_cal_id["correct"])
    candidates = {}
    for name in ("raw_pmax", "platt_pmax", "isotonic_pmax"):
        c_cal = predict_calibrated(name, fitted, p_cal_id["probs_max"], p_cal_id["margin"])
        c_hold = predict_calibrated(name, fitted, p_hold_id["probs_max"], p_hold_id["margin"])
        candidates[name] = {
            "calib_ece": round(ece_binary(p_cal_id["correct"], c_cal), 6),
            "holdout_ece": round(ece_binary(p_hold_id["correct"], c_hold), 6),
        }
    selected = min(candidates, key=lambda k: candidates[k]["holdout_ece"])
    cal_id_conf = predict_calibrated(selected, fitted, p_cal_id["probs_max"], p_cal_id["margin"])
    hold_conf = predict_calibrated(selected, fitted, p_hold["probs_max"], p_hold["margin"])
    th = choose_thresholds(cal_id_conf, cost["false_reject_budgets"]["max_false_reject_accept"],
                           cost["false_reject_budgets"]["max_false_reject_uncertain"])
    if th["tau_uncertain"] >= th["tau_accept"]:
        th["tau_uncertain"] = round(th["tau_accept"] - 0.005, 4)
        th["monotonicity_fix"] = "discrete_calibrator_tie_downgraded"
    per_class_calib = {c["id"]: sum(1 for r in calib if r["tier"] == "id" and r["label_id"] == c["id"])
                       for c in classes["classes"]}
    per_class_shift = all(v >= cost["threshold_shift"]["min_calib_per_class"]
                          for v in per_class_calib.values())
    ts = dict(cost["threshold_shift"])
    ts["tau_base_override"] = th["tau_accept"]
    shift = estimate_per_class_shift(cal_id, p_cal_id["probs"], labels,
                                     {**cost, "threshold_shift": ts}) if per_class_shift else {
        "tau_base": th["tau_accept"], "enabled": False,
        "fallback": "tau_base（dev_calib 存在类目 <30 条，按契约回退）",
        "tau_accept_by_class": {c: th["tau_accept"] for c in labels},
    }
    holdout_ece = candidates[selected]["holdout_ece"]
    ece_pass = holdout_ece <= MAX_HOLDOUT_ECE
    policy_id = "workorder-routing-v2"
    core = {
        "policy_id": policy_id,
        "calibrator": selected,
        "calibrator_params": {selected: fitted[selected]} if selected in fitted else {},
        "thresholds": th,
        "per_class_cost_shift": shift,
        "per_class_cost_shift_enabled": per_class_shift,
        "h2_hard_gates": {
            "R1_strong_ood_evidence": sorted(STRONG_OOD_EVIDENCE),
            "R2_high_risk_keyword": True,
            "domain_signal_zero_hit_outcome": "Reject-OOD",
            "deprecated_signals": sorted(DEPRECATED_SIGNALS),
            "cross_class_rule_conflict_hard_gate": False,
        },
        "safety_hard_rule": classes["safety_hard_rule"],
        "cost_matrix_version": "workorder-cost-matrix-v2",
        "rule_version": "workorder-classes-v1",
        "cost_matrix_fingerprint": fp["contracts"]["workorder_cost_matrix_v2.yaml"],
        "split_fingerprints": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sorted(SPLIT_DIR.glob("*.jsonl"))},
        "code_version": CODE_VERSION,
    }
    fingerprint = hashlib.sha256(json.dumps(core, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
    assert fingerprint != news["calibration_policy_fingerprint"], "禁止复用新闻域策略指纹"
    assert fingerprint != v1["calibration_policy_fingerprint"], "禁止复用工单 v1 策略指纹"
    assert th["tau_accept"] not in {news["thresholds"]["tau_accept"], v1["thresholds"]["tau_accept"]}
    assert th["tau_uncertain"] not in {news["thresholds"]["tau_uncertain"], v1["thresholds"]["tau_uncertain"]}
    hold_replay = replay_holdout(holdout, hold_conf, p_hold["probs"], labels, classes, cost,
                                 {**core, "calibration_policy_fingerprint": fingerprint},
                                 shift["tau_accept_by_class"])
    def id_acc_of(p: dict[str, Any], rows: list[dict[str, Any]]) -> float:
        idx = [i for i, r in enumerate(rows) if r["tier"] == "id"]
        return round(sum(p["correct"][i] for i in idx) / max(1, len(idx)), 6)

    return {
        "run_id": f"workorder-v2-calib-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION, "policy_id": policy_id,
        "calibration_policy_fingerprint": fingerprint,
        "calibrator": {"selected": selected, "params": core["calibrator_params"],
                       "candidates": candidates},
        "thresholds": th, "per_class_cost_shift": shift,
        "per_class_cost_shift_enabled": per_class_shift,
        "ece_gate": {"max_holdout_ece": MAX_HOLDOUT_ECE, "holdout_ece": holdout_ece,
                     "status": "PASS" if ece_pass else "FAIL"},
        "auto_dispatch_authorized": bool(ece_pass),
        "id_train_accuracy": id_acc_of(p_train, train),
        "id_dev_calib_accuracy": id_acc_of(p_cal, calib),
        "id_dev_holdout_accuracy": id_acc_of(p_hold, holdout),
        "dev_calib_per_class": per_class_calib,
        "holdout_h2_replay": hold_replay,
        "h2_hard_gates": core["h2_hard_gates"],
        "contract_fingerprints": fp["contracts"],
        "calibration_contract": {
            "source": "workorder v2 dev_calib", "train_rows": len(train),
            "calib_rows": len(calib), "holdout_rows": len(holdout),
            "test_touched": False, "stress_touched": False,
            "news_thresholds_reused": False, "v1_thresholds_reused": False,
            "calibrator_selected_on": "dev_holdout ECE（选型用 holdout，阈值不用 holdout 回选）",
            "method_note": "P(correct) 置信度二分类校准，不宣称完整温度缩放",
            "cost_formula_revision": "v1 公式 (E_bar - E_cost) 符号与「代价越高越保守」相反；v2 改为 (E_cost - E_bar)，tau_hi 扩至 0.98 以容纳 tau_base，v1 契约与策略均不覆盖",
        },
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
    core = result["policy_yaml"]
    doc = {
        "version": "2.0",
        "policy_id": core["policy_id"],
        "generated_at": result["run_id"],
        "calibration_run_id": result["run_id"],
        "calibration_policy_fingerprint": result["calibration_policy_fingerprint"],
        "domain": "制造业设备/质量工单分派（P2 合规合成 v2 验证域，非真实生产工单）",
        "calibration_contract": result["calibration_contract"],
        "ece_gate": result["ece_gate"],
        "calibrator": {"selected": core["calibrator"],
                       "params": core["calibrator_params"],
                       "candidates": result["calibrator"]["candidates"],
                       "input_signal": "lr.probs_max", "output": "P(correct)"},
        "thresholds": core["thresholds"],
        "cost_aware": {
            "per_class_cost_shift_enabled": core["per_class_cost_shift_enabled"],
            "detail": result["per_class_cost_shift"],
            "cost_matrix_version": core["cost_matrix_version"],
        },
        "h2_hard_gates": core["h2_hard_gates"],
        "exits": {
            "accept": "Accept-ID",
            "non_accept": ["Clarify", "Reject-OOD", "HumanReview-Safety"],
            "semantics": {
                "accept_id": "conf >= tau_accept(c) 且未命中任何硬闸：高置信自动派单候选",
                "clarify": "强 OOD 证据（非零域内信号）或置信度中间带：预填建议确认/补问",
                "reject_ood": "domain_signal_zero_hit 或低置信+有 OOD 证据：未知类型兜底转人工",
                "human_review_safety": "R2 安全关键词或 SAFETY_HAZARD 类目：强制人工复核，不自动派单",
            },
            "hard_rule": "安全 > 指标；推理期安全关键词闸较标注期更保守属有意设计",
            "safety_hard_rule": core["safety_hard_rule"],
        },
        "auto_dispatch_authorized": bool(result["auto_dispatch_authorized"]),
        "gate_note": ("holdout ECE <=0.10：允许自动档位注册（仍受 H2 硬闸与 SAFETY_HAZARD 覆盖）"
                      if result["auto_dispatch_authorized"] else
                      f"holdout ECE {result['ece_gate']['holdout_ece']} > {MAX_HOLDOUT_ECE}："
                      "fail-closed，拒绝注册自动档位；V5 仅诊断性回测"),
        "tiers": {"registered": ([{"name": "tfidf_lr_h2", "role": "工单 v2 主统计档位",
                                   "evidence": f"holdout ECE {result['ece_gate']['holdout_ece']}"}]
                                 if result["auto_dispatch_authorized"] else []),
                  "excluded": ([] if result["auto_dispatch_authorized"] else
                               [{"name": "tfidf_lr_h2", "reason": f"holdout ECE {result['ece_gate']['holdout_ece']} > {MAX_HOLDOUT_ECE}"}]),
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
    (CALIB_DIR / "calibration_artifacts.json").write_text(
        json.dumps({k: v for k, v in result.items() if k != "policy_yaml"},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return POLICY_PATH


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 v2 V4 · H2 硬闸 + 逐类代价偏移独立重标定")
    p.parse_args(argv)
    result = run_calibration()
    path = write_policy(result)
    print(json.dumps({
        "run_id": result["run_id"], "policy_id": result["policy_id"],
        "fingerprint": result["calibration_policy_fingerprint"],
        "calibrator": result["calibrator"]["selected"],
        "candidates": result["calibrator"]["candidates"],
        "holdout_ece": result["ece_gate"]["holdout_ece"],
        "ece_gate": result["ece_gate"]["status"],
        "thresholds": result["thresholds"],
        "per_class_cost_shift_enabled": result["per_class_cost_shift_enabled"],
        "tau_accept_by_class": result["per_class_cost_shift"].get("tau_accept_by_class"),
        "id_accuracies": {"train": result["id_train_accuracy"],
                          "dev_calib": result["id_dev_calib_accuracy"],
                          "dev_holdout": result["id_dev_holdout_accuracy"]},
        "holdout_h2_replay": result["holdout_h2_replay"],
        "policy": str(path),
    }, ensure_ascii=False, indent=2))
    return 0 if result["ece_gate"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
