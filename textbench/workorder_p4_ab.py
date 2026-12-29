"""L2 v2 · P4 一次性 A/B 评测与先定后评裁决（P10）。

职责：
1. 前置 fail-closed：P4 四道门禁 PASS、冻结策略指纹与校准制品一致；
2. 在冻结 workorder-routing-v2 下，对 A（P2 train 854）与 B-r2（+P3 r2 600）
   于 1680 条评测集（P2 test 256 + stress 224 + P4 1200）各只读一次、只评一次；
3. 按 P4 契约预注册的先定后评判据 + 配对 bootstrap 95% 置信下界裁决，不回选阈值。

边界：P4 全量 eval-only；不改动新闻域、P2/P3 与冻结策略；仅对合成验证域有效。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from textbench.calibration import predict_calibrated
from textbench.data import PROJECT_ROOT
from textbench.workorder_data import load_contracts
from textbench.workorder_p3_ab import _fit, _load
from textbench.workorder_p4_gen import OUT_DIR as P4_DIR, load_p4_contract
from textbench.workorder_v2_backtest import metrics
from textbench.workorder_v2_calibration import (
    POLICY_PATH, decide_h2, load_v2_cost, ood_signals_v2,
)

P4_JSONL = P4_DIR / "generated.jsonl"
P4_LEDGER = P4_DIR / "p4_validation.json"
P4_ARBITRATION = P4_DIR / "review" / "human_arbitration.json"
P3_R2 = PROJECT_ROOT / "data" / "workorder" / "v3" / "p3_r2" / "enhanced.jsonl"
OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v4" / "ab"
CODE_VERSION = "workorder-p4-ab-r1"
BOOTSTRAP_N = 2000
SEED = 20261229


def _score(train: list[dict[str, Any]], hold: list[dict[str, Any]],
           policy: dict[str, Any], art: dict[str, Any],
           classes: dict[str, Any], cost: dict[str, Any]) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    vec, clf, labels = _fit(train)
    probs = clf.predict_proba(vec.transform([r["text"] for r in hold]))
    preds = [labels[i] for i in probs.argmax(axis=1)]
    sp = np.sort(probs, axis=1)
    confs = predict_calibrated(policy["calibrator"]["selected"], art["calibrator"]["params"],
                               sp[:, -1].tolist(), (sp[:, -1] - sp[:, -2]).tolist())
    sigs = [ood_signals_v2(r, classes) for r in hold]
    tbc = policy["cost_aware"]["detail"]["tau_accept_by_class"]
    outcomes = [decide_h2(policy, calibrated_conf=c, ood_signals=sg, pred_label=p,
                          tau_accept_c=tbc.get(p, float(policy["thresholds"]["tau_accept"])))["outcome"]
                for c, sg, p in zip(confs, sigs, preds)]
    m = metrics(hold, preds, outcomes, cost)
    matrix = cost["matrix"]
    row_loss = np.zeros(len(hold), dtype=float)
    row_misroute = np.zeros(len(hold), dtype=float)
    for i, (r, p, o) in enumerate(zip(hold, preds, outcomes)):
        if o != "Accept-ID":
            continue
        if r["tier"] == "id":
            if p != r["label_id"]:
                row_loss[i] = matrix.get(r["label_id"], {}).get(p, 10)
                row_misroute[i] = 1.0
        elif r["tier"] == "ood":
            row_loss[i] = 10.0
        else:
            row_loss[i] = 5.0
    return m, row_loss, row_misroute


def _ci_lower(delta: np.ndarray, n: int = BOOTSTRAP_N, seed: int = SEED) -> float:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n, len(delta)))
    return round(float(np.quantile(delta[idx].mean(axis=1), 0.025)), 6)


def run_p4_ab() -> dict[str, Any]:
    contract, _ = load_p4_contract()
    rule = contract["pre_registered_decision_rule"]
    ledger = json.loads(P4_LEDGER.read_text(encoding="utf-8"))
    if ledger["overall_status"] != "PASS":
        raise RuntimeError("P4 A/B fail-closed：P4 四道门禁未 PASS")
    if not P4_ARBITRATION.exists():
        raise RuntimeError("P4 A/B fail-closed：人工契约仲裁账本缺失，抽检前置未满足")
    arb = json.loads(P4_ARBITRATION.read_text(encoding="utf-8"))
    if (arb.get("verdict") != "PASS" or arb.get("unlocks_p4_ab") is not True
            or arb.get("consistent_after_arbitration") != 80
            or arb.get("p4_run_id") != ledger["run_id"]):
        raise RuntimeError("P4 A/B fail-closed：人工契约仲裁未 PASS 或批次不匹配")
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    art = json.loads((PROJECT_ROOT / "data" / "workorder" / "v2" / "calibration"
                      / "calibration_artifacts.json").read_text(encoding="utf-8"))
    if policy["calibration_policy_fingerprint"] != rule["frozen_policy_fingerprint"] \
            or policy["calibration_policy_fingerprint"] != art["calibration_policy_fingerprint"]:
        raise RuntimeError("P4 A/B fail-closed：冻结策略指纹与预注册判据不一致")
    classes, _, _, _ = load_contracts()
    cost = load_v2_cost()
    train = _load("train")
    p3 = [json.loads(l) for l in P3_R2.read_text(encoding="utf-8").splitlines() if l.strip()]
    p4 = [json.loads(l) for l in P4_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]
    hold = _load("test") + _load("stress") + p4  # 每个评测集只读一次
    a, a_loss, a_mis = _score(train, hold, policy, art, classes, cost)
    b, b_loss, b_mis = _score(train + p3, hold, policy, art, classes, cost)
    delta_cost = a_loss - b_loss
    delta_mis_pp = (a_mis - b_mis) * 100.0
    ci_cost = _ci_lower(delta_cost)
    ci_mis_pp = _ci_lower(delta_mis_pp)
    safety = {
        "ood_miss_not_worse": b["ood_miss_rate"] <= a["ood_miss_rate"],
        "high_risk_leak_not_worse": b["high_risk_leak"] <= a["high_risk_leak"],
        "cost_loss_not_worse": b["cost_weighted_loss"] <= a["cost_weighted_loss"],
        "id_misroute_not_worse": b["id_misroute_rate_in_accept"] <= a["id_misroute_rate_in_accept"],
    }
    delta_cost_total = round(float(delta_cost.sum()), 6)
    delta_cost_ci_total = round(ci_cost * len(hold), 6)
    pre_reg = {
        "delta_cost_total": delta_cost_total,
        "delta_cost_ci95_lower_total": delta_cost_ci_total,
        "delta_cost_mean_per_row": round(float(delta_cost.mean()), 6),
        "delta_cost_ci95_lower_per_row": ci_cost,
        "min_cost_improvement": rule["min_cost_improvement"],
        "cost_gate_pass": (delta_cost_total >= rule["min_cost_improvement"]
                           and delta_cost_ci_total > 0),
        "delta_misroute_pp": round(float(delta_mis_pp.mean()), 6),
        "delta_misroute_pp_ci95_lower": ci_mis_pp,
        "min_misroute_improvement_pp": rule["min_id_misroute_improvement_pp"],
        "misroute_gate_pass": (float(delta_mis_pp.mean()) >= rule["min_id_misroute_improvement_pp"]
                               and ci_mis_pp > 0),
    }
    passed = all(safety.values()) and pre_reg["cost_gate_pass"] and pre_reg["misroute_gate_pass"]
    result = {
        "run_id": f"workorder-p4-ab-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION,
        "policy_id": policy["policy_id"],
        "policy_fingerprint": policy["calibration_policy_fingerprint"],
        "eval_rows": len(hold), "eval_breakdown": {"test": 256, "stress": 224, "p4_eval": len(p4)},
        "arbitration_gate": {
            "run_id": arb["run_id"], "verdict": arb["verdict"],
            "independent_model": "75_of_80_wilson_0.861899_FAIL",
            "arbitrated_items": arb["arbitrated_items"], "upheld": arb["upheld"],
            "overridden": arb["overridden"],
            "consistent_after_arbitration": arb["consistent_after_arbitration"],
            "wilson_lower_95": arb["wilson_lower_95"],
            "independence": arb["independence"],
            "contains_text": False,
        },
        "threshold_reselection": False, "evaluated_once_only": True,
        "A_P2_train": {"train_rows": len(train), "metrics": a},
        "B_P2_train_plus_P3_r2": {"train_rows": len(train) + len(p3), "metrics": b},
        "safety_first_gate": safety,
        "pre_registered_decision_rule": pre_reg,
        "verdict": "B_RECOMMENDED_VERSIONED_REVIEW" if passed else "KEEP_A_NO_ADOPTION",
        "note": "先定后评、P10 只评一次；仅对 P2/P3/P4 合规合成验证域有效，不代表真实生产工单",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "ab_comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_p4_ab(), ensure_ascii=False, indent=2))
