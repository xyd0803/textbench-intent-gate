"""L2 v2 · V5 冻结策略下 S0/S1/S2 回测（test + stress 只评一次，不回选）。

职责：
1. 前置 fail-closed：V4 策略指纹与冻结制品一致、V2 抽检 PASS、V3 切分六项零泄漏 PASS；
2. 在冻结的 workorder-routing-v2 下，对 test / stress 各只读一次，重放 S0/S1/S2 快照；
3. 输出 ID 准确率（仅 ID 分母）、误拒/误派、OOD 漏拒、高风险漏放、代价加权损失与人工负担率；
4. 只记元数据账本，不写回策略、不回选阈值、不与新闻域混算。

边界：test/stress 全程不参与拟合、校准、选型与阈值调整；不改动 v1 与新闻域冻结资产。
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from textbench.calibration import predict_calibrated
from textbench.data import PROJECT_ROOT
from textbench.routing import decide
from textbench.workorder_data import load_contracts
from textbench.workorder_v2_calibration import (
    CALIB_DIR,
    CODE_VERSION as CALIB_VERSION,
    POLICY_PATH,
    decide_h2,
    load_split,
    load_v2_cost,
    ood_signals_v2,
)

OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v2" / "backtest"
CODE_VERSION = "workorder-v2-backtest-r1"
SPLIT_DIR = PROJECT_ROOT / "data" / "workorder" / "v2" / "split"


def preflight() -> dict[str, Any]:
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    art = json.loads((CALIB_DIR / "calibration_artifacts.json").read_text(encoding="utf-8"))
    split = json.loads((SPLIT_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    rec = (PROJECT_ROOT / "docs" / "reports" / "workorder_v2_human_review_record.md").read_text(encoding="utf-8")
    if "| 结论 | **PASS**" not in rec or "80 / 80 条一致" not in rec:
        raise RuntimeError("V5 fail-closed：V2 抽检落账未 PASS")
    if split.get("overall_status") != "PASS" or any(split["leakage_audit"].values()):
        raise RuntimeError("V5 fail-closed：V3 切分六项零泄漏未 PASS")
    if policy["calibration_policy_fingerprint"] != art["calibration_policy_fingerprint"]:
        raise RuntimeError("V5 fail-closed：V4 策略指纹与制品不一致")
    if not policy["auto_dispatch_authorized"]:
        raise RuntimeError("V5 fail-closed：V4 未授权自动派单档位")
    if any(split["files"][k]["sha256"] != hashlib.sha256((SPLIT_DIR / k).read_bytes()).hexdigest()
           for k in ("test.jsonl", "stress.jsonl")):
        raise RuntimeError("V5 fail-closed：test/stress 制品指纹不一致")
    return {"policy_id": policy["policy_id"],
            "fingerprint": policy["calibration_policy_fingerprint"],
            "calibration_run_id": art["run_id"], "split_run_id": split["run_id"],
            "calibrator": policy["calibrator"]["selected"],
            "calibrator_params": policy["calibrator"]["params"]}


def fit_frozen_model(train: list[dict[str, Any]]) -> tuple[TfidfVectorizer, LogisticRegression, list[str]]:
    train_id = [r for r in train if r["tier"] == "id"]
    labels = sorted({r["label_id"] for r in train_id})
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), max_features=200000)
    X = vec.fit_transform([r["text"] for r in train_id])
    clf = LogisticRegression(C=4.0, max_iter=300, random_state=20261230)
    clf.fit(X, [labels.index(r["label_id"]) for r in train_id])
    return vec, clf, labels


def score_split(rows: list[dict[str, Any]], vec: TfidfVectorizer,
                clf: LogisticRegression, labels: list[str],
                policy: dict[str, Any], art: dict[str, Any],
                classes: dict[str, Any], cost: dict[str, Any]) -> dict[str, Any]:
    probs = clf.predict_proba(vec.transform([r["text"] for r in rows]))
    pred_idx = probs.argmax(axis=1)
    preds = [labels[i] for i in pred_idx]
    sp = np.sort(probs, axis=1)
    confs = predict_calibrated(policy["calibrator"]["selected"], art["calibrator"]["params"],
                               sp[:, -1].tolist(), (sp[:, -1] - sp[:, -2]).tolist())
    sigs = [ood_signals_v2(r, classes) for r in rows]
    tbc = policy["cost_aware"]["detail"]["tau_accept_by_class"]
    s0 = ["Accept-ID"] * len(rows)
    s1_policy = {**policy, "thresholds": {"tau_accept": 0.5, "tau_uncertain": 0.5}}
    s1 = [decide(s1_policy, calibrated_conf=c, ood_signals=()).outcome for c in confs]
    s2 = [decide_h2(policy, calibrated_conf=c, ood_signals=sg, pred_label=p,
                    tau_accept_c=tbc.get(p, float(policy["thresholds"]["tau_accept"])))["outcome"]
          for c, sg, p in zip(confs, sigs, preds)]
    return {
        "rows": len(rows), "preds": preds, "confs": confs, "sigs": sigs,
        "snapshots": {"S0_closed_set": s0, "S1_single_threshold_0.5": s1,
                      "S2_frozen_v2_h2": s2},
    }


def metrics(rows: list[dict[str, Any]], preds: list[str], outcomes: list[str],
            cost: dict[str, Any]) -> dict[str, Any]:
    matrix = cost["matrix"]
    id_idx = [i for i, r in enumerate(rows) if r["tier"] == "id"]
    ood_idx = [i for i, r in enumerate(rows) if r["tier"] == "ood"]
    amb_idx = [i for i, r in enumerate(rows) if r["tier"] in {"clarify", "adversarial"}]
    acc = [i for i, o in enumerate(outcomes) if o == "Accept-ID"]
    id_acc = [i for i in acc if rows[i]["tier"] == "id"]
    id_wrong = [i for i in id_acc if preds[i] != rows[i]["label_id"]]
    ood_acc = [i for i in acc if rows[i]["tier"] == "ood"]
    amb_acc = [i for i in acc if rows[i]["tier"] in {"clarify", "adversarial"}]
    loss = (sum(matrix.get(rows[i]["label_id"], {}).get(preds[i], 10) for i in id_wrong)
            + 10 * len(ood_acc) + 5 * len(amb_acc))
    safety_leak = sum(1 for i in acc if rows[i]["tier"] == "id"
                      and rows[i]["label_id"] == "SAFETY_HAZARD" and preds[i] != "SAFETY_HAZARD")
    return {
        "rows": len(rows), "id_rows": len(id_idx),
        "id_accuracy": round(len(id_acc) / max(1, len(id_idx)), 6),
        "id_false_reject_rate": round(1 - len(id_acc) / max(1, len(id_idx)), 6),
        "id_misroute_rate_in_accept": round(len(id_wrong) / max(1, len(id_acc)), 6),
        "ood_miss_rate": round(len(ood_acc) / max(1, len(ood_idx)), 6),
        "clarify_adversarial_accept_rate": round(len(amb_acc) / max(1, len(amb_idx)), 6),
        "high_risk_leak": safety_leak,
        "cost_weighted_loss": loss,
        "human_review_rate": round(1 - len(acc) / max(1, len(rows)), 6),
        "outcome_counts": dict(Counter(outcomes)),
        "id_accuracy_denominator_note": "仅以 tier=id 行作分母",
    }


def run_backtest() -> dict[str, Any]:
    pre = preflight()
    classes, _, _, fp = load_contracts()
    cost = load_v2_cost()
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    art = json.loads((CALIB_DIR / "calibration_artifacts.json").read_text(encoding="utf-8"))
    train = load_split("train")
    vec, clf, labels = fit_frozen_model(train)
    eval_rows = {name: load_split(name) for name in ("test", "stress")}  # 每个 split 只读一次
    per_split: dict[str, Any] = {}
    for name in ("test", "stress"):
        per_split[name] = score_split(eval_rows[name], vec, clf, labels, policy, art, classes, cost)
    all_rows = eval_rows["test"] + eval_rows["stress"]
    combined = {"preds": per_split["test"]["preds"] + per_split["stress"]["preds"],
                "snapshots": {k: per_split["test"]["snapshots"][k] + per_split["stress"]["snapshots"][k]
                              for k in ("S0_closed_set", "S1_single_threshold_0.5", "S2_frozen_v2_h2")}}
    snap_metrics = {k: metrics(all_rows, combined["preds"], v, cost)
                    for k, v in combined["snapshots"].items()}
    per_split_metrics = {
        name: {k: metrics(eval_rows[name], d["preds"], v, cost)
               for k, v in d["snapshots"].items()}
        for name, d in per_split.items()
    }
    return {
        "run_id": f"workorder-v2-backtest-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION, "calibration_code_version": CALIB_VERSION,
        "preflight": pre, "contract_fingerprints": fp["contracts"],
        "evaluated_once_only": True, "test_touched_for_selection": False,
        "threshold_reselection": False, "news_domain_mixed": False,
        "snapshots": {"S0_closed_set": "强制 Accept-ID（闭集基线，无拒识）",
                      "S1_single_threshold_0.5": "单阈值 0.5，无 OOD 证据、无硬闸",
                      "S2_frozen_v2_h2": "冻结 workorder-routing-v2 + H2 硬闸 + 逐类代价偏移"},
        "combined_test_stress": snap_metrics,
        "per_split": per_split_metrics,
        "verdict": "FROZEN_EVALUATION_ONLY_NO_THRESHOLD_RESELECTION",
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 v2 V5 · 冻结策略 S0/S1/S2 回测")
    p.parse_args(argv)
    result = run_backtest()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "backtest_comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "run_id": result["run_id"], "policy_id": result["preflight"]["policy_id"],
        "fingerprint": result["preflight"]["fingerprint"],
        "verdict": result["verdict"],
        "combined": result["combined_test_stress"],
        "per_split": result["per_split"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
