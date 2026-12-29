"""L2 v2 · P3-4 A/B 对照（A=P2 train，B=P2 train+P3，冻结阈值不变）。

职责：
1. 在同一进程内对 A/B 分别拟合 8 类 TF-IDF+LR，沿用冻结 workorder-routing-v2 的
   校准器、阈值、逐类偏移与 H2 硬闸；
2. 在 test+stress 480 条上各只读一次、只评一次，不回选阈值、不改策略；
3. 按「安全 > 指标」给出是否替换 A 的判定：OOD 漏拒、高风险漏放、代价损失、
   接受档内误派率四项均不劣于 A 才允许替换，否则保留 A。

边界：P3 全部落入 train 侧独立簇；新闻域与工单 v1/v2 冻结资产不变。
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
from textbench.workorder_v2_backtest import OUT_DIR as BT_DIR, metrics
from textbench.workorder_v2_calibration import (
    POLICY_PATH, decide_h2, load_v2_cost, ood_signals_v2,
)
from textbench.workorder_v2_split import OUT_DIR as SPLIT_DIR

P3_JSONL = PROJECT_ROOT / "data" / "workorder" / "v3" / "p3" / "enhanced.jsonl"
OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v3" / "ab"
CODE_VERSION = "workorder-p3-ab-r1"


def _load(name: str) -> list[dict[str, Any]]:
    p = SPLIT_DIR / f"{name}.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _fit(train: list[dict[str, Any]]) -> tuple[TfidfVectorizer, LogisticRegression, list[str]]:
    tid = [r for r in train if r["tier"] == "id"]
    labels = sorted({r["label_id"] for r in tid})
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), max_features=200000)
    X = vec.fit_transform([r["text"] for r in tid])
    clf = LogisticRegression(C=4.0, max_iter=300, random_state=20261230)
    clf.fit(X, [labels.index(r["label_id"]) for r in tid])
    return vec, clf, labels


def _eval(train: list[dict[str, Any]], hold_rows: list[dict[str, Any]],
          policy: dict[str, Any], art: dict[str, Any],
          classes: dict[str, Any], cost: dict[str, Any]) -> dict[str, Any]:
    vec, clf, labels = _fit(train)
    probs = clf.predict_proba(vec.transform([r["text"] for r in hold_rows]))
    preds = [labels[i] for i in probs.argmax(axis=1)]
    sp = np.sort(probs, axis=1)
    confs = predict_calibrated(policy["calibrator"]["selected"], art["calibrator"]["params"],
                               sp[:, -1].tolist(), (sp[:, -1] - sp[:, -2]).tolist())
    sigs = [ood_signals_v2(r, classes) for r in hold_rows]
    tbc = policy["cost_aware"]["detail"]["tau_accept_by_class"]
    outcomes = [decide_h2(policy, calibrated_conf=c, ood_signals=sg, pred_label=p,
                          tau_accept_c=tbc.get(p, float(policy["thresholds"]["tau_accept"])))["outcome"]
                for c, sg, p in zip(confs, sigs, preds)]
    return metrics(hold_rows, preds, outcomes, cost)


def run_ab(*, p3_jsonl: Path = P3_JSONL, out_dir: Path = OUT_DIR,
           code_version: str = CODE_VERSION) -> dict[str, Any]:
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    art = json.loads((PROJECT_ROOT / "data" / "workorder" / "v2" / "calibration"
                      / "calibration_artifacts.json").read_text(encoding="utf-8"))
    p3_gate = json.loads((p3_jsonl.parent / "p3_validation.json").read_text(encoding="utf-8"))
    if p3_gate["overall_status"] != "PASS":
        raise RuntimeError("P3 A/B fail-closed：P3 三道门禁未 PASS")
    if policy["calibration_policy_fingerprint"] != art["calibration_policy_fingerprint"]:
        raise RuntimeError("P3 A/B fail-closed：冻结策略指纹与制品不一致")
    classes, _, _, _ = load_contracts()
    cost = load_v2_cost()
    train = _load("train")
    p3 = [json.loads(l) for l in p3_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    # test / stress 每个只读一次
    hold = _load("test") + _load("stress")
    a = _eval(train, hold, policy, art, classes, cost)
    b = _eval(train + p3, hold, policy, art, classes, cost)
    safe = (b["ood_miss_rate"] <= a["ood_miss_rate"]
            and b["high_risk_leak"] <= a["high_risk_leak"]
            and b["cost_weighted_loss"] <= a["cost_weighted_loss"]
            and b["id_misroute_rate_in_accept"] <= a["id_misroute_rate_in_accept"])
    verdict = "B_RECOMMENDED" if safe else "KEEP_A_B_NOT_FULLY_POSITIVE"
    result = {
        "run_id": f"workorder-p3-ab-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": code_version,
        "p3_source": str(p3_jsonl),
        "policy_id": policy["policy_id"],
        "policy_fingerprint": policy["calibration_policy_fingerprint"],
        "threshold_reselection": False, "evaluated_once_only": True,
        "p3_rows": len(p3), "p3_train_ratio": round(len(p3) / (len(train) + len(p3)), 6),
        "A_P2_train": {"train_rows": len(train), "metrics": a},
        "B_P2_train_plus_P3": {"train_rows": len(train) + len(p3), "metrics": b},
        "safety_first_gate": {"ood_miss_not_worse": b["ood_miss_rate"] <= a["ood_miss_rate"],
                              "high_risk_leak_not_worse": b["high_risk_leak"] <= a["high_risk_leak"],
                              "cost_loss_not_worse": b["cost_weighted_loss"] <= a["cost_weighted_loss"],
                              "id_misroute_not_worse": b["id_misroute_rate_in_accept"] <= a["id_misroute_rate_in_accept"]},
        "verdict": verdict,
        "note": "冻结策略与阈值不变；仅比较 train 侧加入 P3 自然度增强的边际效果；仍属合成验证域",
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ab_comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_ab(), ensure_ascii=False, indent=2))
