"""L2 S6 · 冻结策略下 S0/S1/S2 快照回测（test + stress 只评一次）。

职责：
1. 复用 S5 冻结的 workorder-routing-v1 策略与校准器参数；
2. 在 test + stress 上只评一次，重放 S0（闭集）/S1（单阈值 τ=0.5 诊断）/S2（冻结分级策略 + 安全红线）；
3. 计算域内误拒/误派、OOD 拒识/漏拒、代价加权损失、人工负担与高风险漏放数；
4. 策略未获自动派单授权（ECE gate FAIL）时，结果显式标为 DIAGNOSTIC_ONLY_NO_AUTO_DISPATCH。

边界：不回选阈值、不改冻结策略、不触碰新闻域资产。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from textbench.calibration import ece_binary, predict_calibrated
from textbench.data import PROJECT_ROOT
from textbench.routing import decide
from textbench.workorder_calibration import (
    fit_base, load_split, ood_signals_for, predict_base,
)
from textbench.workorder_data import load_contracts

POLICY_PATH = PROJECT_ROOT / "configs" / "workorder_routing_policy.yaml"
OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v1" / "backtest"
CODE_VERSION = "workorder-backtest-r1"


def _metrics(rows: list[dict[str, Any]], preds: list[str], outcomes: list[str],
             confs: list[float], cost: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    matrix = cost["matrix"]
    id_idx = [i for i, r in enumerate(rows) if r["tier"] == "id"]
    ood_idx = [i for i, r in enumerate(rows) if r["tier"] == "ood"]
    amb_idx = [i for i, r in enumerate(rows) if r["tier"] in {"clarify", "adversarial"}]
    accepted = [i for i, o in enumerate(outcomes) if o == "Accept-ID"]
    id_accept = [i for i in accepted if rows[i]["tier"] == "id"]
    id_wrong = [i for i in id_accept if preds[i] != rows[i]["label_id"]]
    ood_accept = [i for i in accepted if rows[i]["tier"] == "ood"]
    amb_accept = [i for i in accepted if rows[i]["tier"] in {"clarify", "adversarial"}]
    ece = (round(ece_binary([int(preds[i] == rows[i]["label_id"]) for i in id_idx],
                            [confs[i] for i in id_idx]), 6) if id_idx else 0.0)
    cost_loss = sum(matrix.get(rows[i]["label_id"], {}).get(preds[i], 10) for i in id_wrong)
    cost_loss += 10 * len(ood_accept) + 5 * len(amb_accept)
    safety_leaks = sum(1 for i in accepted
                       if rows[i]["tier"] == "id" and rows[i]["label_id"] == "SAFETY_HAZARD"
                       and preds[i] != "SAFETY_HAZARD")
    sample = [{"uid": rows[i]["uid"], "tier": rows[i]["tier"], "true": rows[i]["label_id"],
               "pred": preds[i], "conf": round(confs[i], 4), "outcome": outcomes[i]}
              for i in range(min(5, n))]
    return {
        "rows": n,
        "accept_id_rate": round(len(accepted) / n, 6) if n else 0.0,
        "id_rows": len(id_idx),
        "id_accept_rate": round(len(id_accept) / len(id_idx), 6) if id_idx else 0.0,
        "id_false_reject_rate": round(1 - len(id_accept) / len(id_idx), 6) if id_idx else 0.0,
        "id_misroute_rate": round(len(id_wrong) / len(id_accept), 6) if id_accept else 0.0,
        "id_ece": ece,
        "ood_rows": len(ood_idx),
        "ood_reject_rate": round(1 - len(ood_accept) / len(ood_idx), 6) if ood_idx else 0.0,
        "ood_miss_reject_rate": round(len(ood_accept) / len(ood_idx), 6) if ood_idx else 0.0,
        "ambiguous_rows": len(amb_idx),
        "ambiguous_accept_rate": round(len(amb_accept) / len(amb_idx), 6) if amb_idx else 0.0,
        "outcome_counts": dict(Counter(outcomes)),
        "cost_weighted_loss": cost_loss,
        "human_burden_rate": round(1 - len(accepted) / n, 6) if n else 0.0,
        "safety_leak_count": safety_leaks,
        "sample_decisions": sample,
    }


def run_backtest() -> dict[str, Any]:
    classes, cost, _, contract_fp = load_contracts()
    policy = yaml.safe_load(POLICY_PATH.read_text(encoding="utf-8"))
    train = load_split("train")
    test, stress = load_split("test"), load_split("stress")
    rows = test + stress
    assert all(r["uid"].startswith("wo-full-") for r in rows)
    vec, clf, labels = fit_base(train)
    p = predict_base(vec, clf, labels, rows)
    cal_name = policy["calibrator"]["selected"]
    confs = predict_calibrated(cal_name, policy["calibrator"]["params"], p["probs_max"], p["margin"])
    sigs = [ood_signals_for(r, classes, []) for r in rows]

    # S0 闭集基线
    s0_out = ["Accept-ID"] * len(rows)
    # S1 单阈值 τ=0.5（诊断）
    s1_out = ["Accept-ID" if c >= 0.5 else "Reject-OOD" for c in confs]
    # S2 冻结分级策略 + 安全红线人工闸
    s2_out, safety_hits = [], 0
    for c, sg, pred in zip(confs, sigs, p["pred"]):
        d = decide(policy, calibrated_conf=c, ood_signals=sg, tier="tfidf_lr")
        if d.outcome == "Accept-ID" and pred == "SAFETY_HAZARD":
            s2_out.append("HumanReview-Safety")
            safety_hits += 1
        else:
            s2_out.append(d.outcome)
    snapshots = {
        "S0": {"name": "闭集基线（永远输出类目）", "outcomes": s0_out},
        "S1": {"name": "单阈值 τ=0.5（诊断）", "outcomes": s1_out},
        "S2": {"name": "冻结分级策略 + 安全红线人工闸", "outcomes": s2_out},
    }
    metrics = {k: _metrics(rows, p["pred"], v["outcomes"], confs, cost) for k, v in snapshots.items()}
    authorized = bool(policy.get("auto_dispatch_authorized", False))
    verdict = ("PASS_AUTHORIZED" if authorized and metrics["S2"]["safety_leak_count"] == 0
               else "DIAGNOSTIC_ONLY_NO_AUTO_DISPATCH")
    return {
        "run_id": f"workorder-backtest-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION,
        "policy_id": policy["policy_id"],
        "policy_fingerprint": policy["calibration_policy_fingerprint"],
        "auto_dispatch_authorized": authorized,
        "gate_note": policy.get("gate_note"),
        "evaluated_once": {"test": len(test), "stress": len(stress), "total": len(rows)},
        "calibrator": cal_name,
        "thresholds": policy["thresholds"],
        "snapshots": metrics,
        "safety_hard_rule_hits": safety_hits,
        "contract_fingerprints": contract_fp,
        "verdict": verdict,
        "no_threshold_reselection": True,
        "cross_scenario_note": "与新闻标题域异数据、异策略，不混算、不做跨域显著性检验",
    }


def write_outputs(result: dict[str, Any], out_dir: Path = OUT_DIR) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "backtest_comparison.json"
    p.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 S6 · 工单冻结策略 S0/S1/S2 回测")
    p.parse_args(argv)
    result = run_backtest()
    out = write_outputs(result)
    print(json.dumps({"run_id": result["run_id"], "verdict": result["verdict"],
                      "policy_fingerprint": result["policy_fingerprint"],
                      "S0": result["snapshots"]["S0"],
                      "S1": result["snapshots"]["S1"],
                      "S2": result["snapshots"]["S2"],
                      "safety_hard_rule_hits": result["safety_hard_rule_hits"],
                      "output": str(out)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
