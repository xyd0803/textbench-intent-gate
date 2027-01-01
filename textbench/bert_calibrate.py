"""B4 · BERT 独立校准、独立阈值标定与同口径分级路由仿真（预注册协议 docs/16 §5）。

纪律（与 M3 同构，逐条对应）：
- 校准集划分复用 M3 的 freeze_calibration_indices（seed=20261226，10 类 × 200），
  与 LR 校准集为同一批 dev 行（校验 calib_indices_sha256 零偏差）；
- 独立拟合 BERT 自己的校准器（Platt / Isotonic），不复用 LR 校准器与阈值 0.639/0.5065；
- 校准器选型仅看校准集 / dev holdout 数据（holdout ECE 最低，平手按序），
  test 与四类基准集全程不参与选型；
- 阈值仅按「域内误拒率上限」（5% / 2% 预算）在冻结校准集标定；
- 分级出口仿真与 LR 冻结策略 S2_test_ood（test 9928 + ood 5799）同口径对照；
- 口径差异如实留账：BERT 推理缓存仅含 probs_max（无完整概率分布），
  故无 margin 特征（platt_pmax_margin 不可得）、OOD 证据不含 boundary_conflict 信号。

本模块不训练、不微调、不回选阈值；B5 裁决按 docs/16 §6 门槛由本脚本一并出初筛表
（单种子初筛；3 种子终裁需补种子 42/7 后另出）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from textbench.benchmark_eval import load_benchmark
from textbench.calibration import (
    CALIB_PER_CLASS,
    CALIB_SEED,
    brier,
    choose_thresholds,
    ece_binary,
    freeze_calibration_indices,
    logit,
    predict_calibrated,
)
from textbench.data import PROJECT_ROOT, load_all
from textbench.m4_routing import _signal_maps, ood_signals_for
from textbench.routing import decide
from textbench.rules import load_rules

CODE_VERSION = "b4-bert-calibration-r1"
BERT_DEV_PREDS = PROJECT_ROOT / "data" / "bert" / "bert_dev_preds.json"
BERT_TEST_PREDS = PROJECT_ROOT / "data" / "bert" / "bert_preds.json"
LR_BASELINE_PREDS = PROJECT_ROOT / "data" / "clean" / "v1" / "baseline_preds.json"
M3_ARTIFACTS = PROJECT_ROOT / "data" / "m3" / "v1" / "calibration_artifacts.json"
B3_REPORT = PROJECT_ROOT / "docs" / "reports" / "bert_b3_metrics.json"
ARTIFACT_DIR = PROJECT_ROOT / "data" / "bert"
REPORT_PATH = PROJECT_ROOT / "docs" / "reports" / "bert_b4_calibration.json"

# LR 冻结策略 S2_test_ood 同口径锚点（docs/reports/backtest_comparison.md，历史冻结，只读引用）
LR_S2_TEST_OOD = {"accept_id": 0.891922, "reject_ood": 0.662873, "os_harmonic": 0.760526,
                  "false_reject_rate": 0.053787, "false_accept_rate": 0.337127}
# B5 预注册门槛（docs/16 §6；本轮为单种子初筛，3 种子终裁另补）
B5_GATE = {"mcnemar_p": 0.05, "macro_f1_gain_pp": 0.5, "calibrated_ece": 0.01,
           "false_reject": 0.06, "ood_miss_reject": 0.34}
# BERT 无完整概率分布：margin 恒置 1.0（永不触发 boundary_conflict），显式留账
MARGIN_UNAVAILABLE = 1.0


def _slice(vals: list[Any], idx: list[int]) -> list[Any]:
    return [vals[i] for i in idx]


def fit_bert_calibrators(pmax_cal: list[float], correct_cal: list[int]) -> dict[str, Any]:
    """仅用冻结校准集拟合 BERT 校准器；无 margin 特征，仅 Platt(pmax) 与 Isotonic(pmax)。"""
    y = np.asarray(correct_cal, dtype=int)
    x1 = np.asarray([[logit(p)] for p in pmax_cal], dtype=float)
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    platt.fit(x1, y)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    iso.fit(np.asarray(pmax_cal, dtype=float), y)
    return {
        "platt_pmax": {"coef": platt.coef_[0].tolist(), "intercept": float(platt.intercept_[0])},
        "isotonic_pmax": {"X_thresholds": iso.X_thresholds_.tolist(),
                          "y_thresholds": iso.y_thresholds_.tolist()},
    }


def _metrics(y_correct: list[int], conf: list[float]) -> dict[str, float]:
    return {"ece": round(ece_binary(y_correct, conf), 6),
            "brier": round(brier(y_correct, conf), 6)}


def macro_f1(y_true: list[int], y_pred: list[int], n_classes: int) -> float:
    f1s = []
    for c in range(n_classes):
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        f1s.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return sum(f1s) / len(f1s)


def simulate_routing(conf_test: list[float], pred_test: list[int], y_test: list[int],
                     texts_test: list[str],
                     conf_ood: list[float], pred_ood: list[int], y_ood: list[int],
                     texts_ood: list[str],
                     policy: dict[str, Any], rules_cfg: dict[str, Any],
                     tier: str) -> dict[str, Any]:
    """与 m4_routing.simulate 同口径的 test+ood 仿真；BERT 无 margin，OOD 证据不含 boundary_conflict。"""
    decisive, conflict = _signal_maps(rules_cfg)

    def _run(conf: list[float], pred: list[int], y: list[int], texts: list[str], is_ood: bool):
        outcomes: dict[str, int] = {"Accept-ID": 0, "Clarify": 0, "Reject-OOD": 0}
        n_accept = n_accept_correct = n_reject = 0
        for i in range(len(conf)):
            sigs = ood_signals_for(texts[i], MARGIN_UNAVAILABLE, decisive, conflict)
            dec = decide(policy, calibrated_conf=conf[i], ood_signals=sigs, tier=tier)
            outcomes[dec.outcome] += 1
            if dec.outcome == "Accept-ID":
                n_accept += 1
                if pred[i] == y[i]:
                    n_accept_correct += 1
            elif dec.outcome == "Reject-OOD":
                n_reject += 1
        n = len(conf)
        return {"rows": n, "outcomes": outcomes,
                "accept_id": round(n_accept_correct / n, 6) if not is_ood else None,
                "reject_ood": round(n_reject / n, 6) if is_ood else None,
                "false_reject_rate": round((outcomes["Clarify"] + outcomes["Reject-OOD"]) / n, 6)
                                     if not is_ood else None,
                "false_accept_rate": round(1 - n_reject / n, 6) if is_ood else None}

    test_res = _run(conf_test, pred_test, y_test, texts_test, is_ood=False)
    ood_res = _run(conf_ood, pred_ood, y_ood, texts_ood, is_ood=True)
    a, r = test_res["accept_id"], ood_res["reject_ood"]
    os_h = round(2 * a * r / (a + r), 6) if (a + r) else 0.0
    return {"test": test_res, "ood": ood_res,
            "S2_test_ood": {"accept_id": a, "reject_ood": r, "os_harmonic": os_h,
                            "false_reject_rate": test_res["false_reject_rate"],
                            "false_accept_rate": ood_res["false_accept_rate"]}}


def posthoc_diagnostic(params: dict[str, Any], pmax_dev: list[float], ypred_dev: list[int],
                       y_dev_true: list[int], calib_idx: list[int], holdout_idx: list[int],
                       pmax_ood: list[float]) -> dict[str, Any]:
    """Post-hoc 诊断（不影响预注册选型与裁决）：三个校准器下 OOD 进入 Reject 判定区的上限。

    动机：g3 失败后回答「换校准器能否达标」——若任何合法校准器都无法把 OOD 置信度
    压入 conf < tau_uncertain 判定区，则失败为结构性而非选型问题。
    """
    holdout_correct = [int(a == b) for a, b in zip(_slice(ypred_dev, holdout_idx), _slice(y_dev_true, holdout_idx))]
    out: dict[str, Any] = {
        "purpose": "回答 g3 失败是否为校准器选型问题；post-hoc 性质，不参与选型与裁决",
        "raw_pmax_split": {
            "holdout_in_domain": _pct_summary(pmax_dev, holdout_idx),
            "ood": _pct_summary(pmax_ood, None),
        },
        "per_calibrator": {},
    }
    for cal in ("raw_pmax", "platt_pmax", "isotonic_pmax"):
        calib_conf = predict_calibrated(cal, params, _slice(pmax_dev, calib_idx), [0.5] * len(calib_idx))
        th = choose_thresholds(calib_conf)
        tu = th["tau_uncertain"]
        hold_conf = predict_calibrated(cal, params, _slice(pmax_dev, holdout_idx), [0.5] * len(holdout_idx))
        ood_conf = predict_calibrated(cal, params, pmax_ood, [0.5] * len(pmax_ood))
        out["per_calibrator"][cal] = {
            "tau_accept": th["tau_accept"], "tau_uncertain": tu,
            "holdout_ece": round(ece_binary(holdout_correct, hold_conf), 6),
            "holdout_below_tau_uncertain": round(sum(1 for c in hold_conf if c < tu) / len(hold_conf), 6),
            "ood_below_tau_uncertain_max_reject_ceiling": round(sum(1 for c in ood_conf if c < tu) / len(ood_conf), 6),
        }
    return out


def _pct_summary(vals: list[float], idx: list[int] | None) -> dict[str, float]:
    a = np.asarray(_slice(vals, idx) if idx is not None else vals, dtype=float)
    return {"p10": round(float(np.percentile(a, 10)), 6), "p50": round(float(np.percentile(a, 50)), 6),
            "p90": round(float(np.percentile(a, 90)), 6), "below_0p5": round(float((a < 0.5).mean()), 6)}


def run_b4() -> dict[str, Any]:
    # 1) 加载三方 dev 数据并校验逐条一致（fail-closed）
    bert = json.loads(BERT_DEV_PREDS.read_text(encoding="utf-8"))
    lr = json.loads(LR_BASELINE_PREDS.read_text(encoding="utf-8"))
    splits, labels, _ = load_all(PROJECT_ROOT / "data" / "clean" / "v1")
    y_dev_true_ref = [r.label for r in splits["dev"]]
    lr_dev = lr["tiers"]["lr"]
    bt = bert["tiers"]["bert"]
    assert lr_dev["y_true"]["dev"] == y_dev_true_ref, "LR dev y_true 与 dev.txt 不一致，fail-closed"
    assert bt["y_true"]["dev"] == y_dev_true_ref, "BERT dev y_true 与 dev.txt 不一致，fail-closed"

    # 2) M3 同款校准集划分（同 seed 同逻辑 → 同一批行），与 M3 索引指纹比对
    calib_idx, holdout_idx = freeze_calibration_indices(y_dev_true_ref, labels)
    m3 = json.loads(M3_ARTIFACTS.read_text(encoding="utf-8"))
    idx_fp = hashlib.sha256(json.dumps(calib_idx).encode()).hexdigest()
    assert idx_fp == m3["calib_indices_sha256"], "校准集索引与 M3 不一致，fail-closed"

    # 3) 链路一致性 sanity：BERT dev 重算 macro-F1 应与 B2 epoch5 记录逐位一致
    y_dev, ypred_dev = bt["y_true"]["dev"], bt["y_pred"]["dev"]
    dev_f1 = macro_f1(y_dev, ypred_dev, len(labels))
    ckpt_dev_f1 = bert["ckpt"]["dev_f1_macro"]
    sanity_pass = abs(dev_f1 - ckpt_dev_f1) < 5e-7
    if not sanity_pass:
        raise AssertionError(f"dev 链路一致性失败: 重算 {dev_f1} vs ckpt {ckpt_dev_f1}")

    # 4) BERT 独立校准器：校准集拟合，holdout 选型（不复用 LR 校准器）
    pmax_dev = bt["probs_max"]["dev"]
    calib_correct = [int(a == b) for a, b in zip(_slice(ypred_dev, calib_idx), _slice(y_dev_true_ref, calib_idx))]
    holdout_correct = [int(a == b) for a, b in zip(_slice(ypred_dev, holdout_idx), _slice(y_dev_true_ref, holdout_idx))]
    params = fit_bert_calibrators(_slice(pmax_dev, calib_idx), calib_correct)
    names = ["raw_pmax", "platt_pmax", "isotonic_pmax"]
    table: dict[str, dict] = {}
    for name in names:
        n_cal, n_hold = len(calib_idx), len(holdout_idx)
        cal_conf = predict_calibrated(name, params, _slice(pmax_dev, calib_idx), [0.5] * n_cal)
        hold_conf = predict_calibrated(name, params, _slice(pmax_dev, holdout_idx), [0.5] * n_hold)
        table[name] = {"calib": _metrics(calib_correct, cal_conf),
                       "holdout": _metrics(holdout_correct, hold_conf)}
    selected = min(names, key=lambda n: (table[n]["holdout"]["ece"], names.index(n)))

    # 5) 独立阈值标定（仅冻结校准集，5%/2% 误拒预算；不复用 LR 0.639/0.5065）
    calib_conf = predict_calibrated(selected, params, _slice(pmax_dev, calib_idx), [0.5] * len(calib_idx))
    thresholds = choose_thresholds(calib_conf)
    n_cal = len(calib_conf)
    thresholds["calib_false_reject_accept"] = round(
        sum(1 for c in calib_conf if c < thresholds["tau_accept"]) / n_cal, 6)
    thresholds["calib_false_reject_uncertain"] = round(
        sum(1 for c in calib_conf if c < thresholds["tau_uncertain"]) / n_cal, 6)
    holdout_conf = predict_calibrated(selected, params, _slice(pmax_dev, holdout_idx), [0.5] * len(holdout_idx))
    n_hold = len(holdout_conf)
    thresholds["holdout_false_reject_accept"] = round(
        sum(1 for c in holdout_conf if c < thresholds["tau_accept"]) / n_hold, 6)
    thresholds["holdout_false_reject_uncertain"] = round(
        sum(1 for c in holdout_conf if c < thresholds["tau_uncertain"]) / n_hold, 6)

    pol_fp = hashlib.sha256(json.dumps(
        {"selected": selected, "params": params, "thresholds": thresholds},
        sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    policy = {"policy_id": "bert-routing-b4-candidate",
              "calibration_policy_fingerprint": pol_fp,
              "thresholds": {"tau_accept": thresholds["tau_accept"],
                             "tau_uncertain": thresholds["tau_uncertain"]}}

    # 6) 同口径分级路由仿真（test + ood；评测集本回合只读一次，不回选阈值）
    bench = load_benchmark("v5")
    test_rows, ood_rows = splits["test"], bench["ood"]
    y_test = [r.label for r in test_rows]
    y_ood = [r["label"] for r in ood_rows]
    texts_test = [r.text for r in test_rows]
    texts_ood = [r["text"] for r in ood_rows]
    bp = json.loads(BERT_TEST_PREDS.read_text(encoding="utf-8"))
    t3 = bp["tiers"]["bert"]
    assert t3["y_true"]["test"] == y_test, "BERT test y_true 与 test.txt 不一致，fail-closed"
    assert t3["y_true"]["ood"] == y_ood, "BERT ood y_true 与 benchmark 不一致，fail-closed"
    conf_test = predict_calibrated(selected, params, t3["probs_max"]["test"], [0.5] * len(t3["probs_max"]["test"]))
    conf_ood = predict_calibrated(selected, params, t3["probs_max"]["ood"], [0.5] * len(t3["probs_max"]["ood"]))
    sim = simulate_routing(conf_test, t3["y_pred"]["test"], y_test, texts_test,
                           conf_ood, t3["y_pred"]["ood"], y_ood, texts_ood,
                           policy, load_rules(), tier="bert_lr5e-5")

    # 7) B5 初筛判定（单种子；门槛见 docs/16 §6；B3 指标从冻结报告读取）
    b3 = json.loads(B3_REPORT.read_text(encoding="utf-8"))
    mc_p = float(b3["test"]["mcnemar"]["p_value"])
    f1_gain_pp = float(b3["test"]["bootstrap_f1_diff_bert_minus_lr"]["point_diff"]) * 100
    gate = {
        "g1_mcnemar_and_f1": {"p_value": mc_p, "f1_gain_pp": round(f1_gain_pp, 4),
                              "thresholds": {"p": B5_GATE["mcnemar_p"], "f1_gain_pp": B5_GATE["macro_f1_gain_pp"]},
                              "pass": mc_p < B5_GATE["mcnemar_p"] and f1_gain_pp >= B5_GATE["macro_f1_gain_pp"]},
        "g2_calibrated_ece": {"holdout_ece": table[selected]["holdout"]["ece"],
                              "threshold": B5_GATE["calibrated_ece"],
                              "pass": table[selected]["holdout"]["ece"] <= B5_GATE["calibrated_ece"]},
        "g3_rejection_sim": {"false_reject_rate": sim["S2_test_ood"]["false_reject_rate"],
                             "ood_miss_reject_rate": sim["S2_test_ood"]["false_accept_rate"],
                             "thresholds": {"false_reject": B5_GATE["false_reject"],
                                            "ood_miss_reject": B5_GATE["ood_miss_reject"]},
                             "pass": sim["S2_test_ood"]["false_reject_rate"] <= B5_GATE["false_reject"]
                                     and sim["S2_test_ood"]["false_accept_rate"] <= B5_GATE["ood_miss_reject"]},
    }
    verdict = "KEEP_BERT_CANDIDATE" if all(g["pass"] for g in gate.values()) else "KEEP_LR"
    verdict_note = (
        "单种子（20261231）初筛通过；按 docs/16 §6『3 种子口径』，终裁需补种子 42/7 重复 B2-B4 后取均值判定；"
        "补齐前不替换主档位、不改冻结策略 configs/routing_policy.yaml"
        if verdict == "KEEP_BERT_CANDIDATE"
        else "初筛未全过 → KEEP_LR：BERT 作为对照档位留账，主叙事与冻结策略不变")

    now = datetime.now(timezone.utc)
    return {
        "run_id": "b4-bert-calibration-" + now.strftime("%Y%m%dT%H%M%SZ"),
        "code_version": CODE_VERSION,
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol_fingerprint": bert["train_protocol_fingerprint"],
        "dev_preds_run_id": bert["run_id"],
        "ckpt": bert["ckpt"],
        "calib": {"seed": CALIB_SEED, "per_class": CALIB_PER_CLASS,
                  "rows": len(calib_idx), "holdout_rows": len(holdout_idx),
                  "indices_sha256": idx_fp, "same_indices_as_m3": True},
        "sanity": {"dev_macro_f1_recomputed": round(dev_f1, 7),
                   "ckpt_dev_f1_macro": ckpt_dev_f1, "pass": sanity_pass},
        "calibrators": params, "metrics": table, "selected_calibrator": selected,
        "thresholds": thresholds,
        "policy": {"policy_id": policy["policy_id"], "policy_fingerprint": pol_fp,
                   "tau_accept": thresholds["tau_accept"],
                   "tau_uncertain": thresholds["tau_uncertain"],
                   "note": "候选策略，仅留账；不写入 configs/routing_policy.yaml，不替换 m3-routing-v1"},
        "routing_sim": sim,
        "lr_anchor_s2_test_ood": LR_S2_TEST_OOD,
        "posthoc_diagnostic": posthoc_diagnostic(params, pmax_dev, ypred_dev, y_dev_true_ref,
                                                 calib_idx, holdout_idx, t3["probs_max"]["ood"]),
        "scope_deviations": [
            "BERT 推理缓存仅含 probs_max（无完整概率分布）：margin 特征不可得，platt_pmax_margin 校准器不可得",
            "OOD 证据信号仅 domain_signal_zero_hit / cross_class_rule_conflict（纯文本+规则）；boundary_conflict（margin<0.10）不可得",
            "LR 侧同口径数字引自 docs/reports/backtest_comparison.md 历史冻结值，未重算",
        ],
        "b5_gate": {"gate": gate, "verdict": verdict, "note": verdict_note,
                    "seed_status": "single_seed_20261231_screening",
                    "test_touched_only_once": True},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="B4 BERT 独立校准与同口径路由仿真")
    ap.parse_args(argv)
    res = run_b4()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "run_id": res["run_id"],
        "sanity": res["sanity"],
        "selected_calibrator": res["selected_calibrator"],
        "holdout": res["metrics"][res["selected_calibrator"]]["holdout"],
        "tau_accept": res["thresholds"]["tau_accept"],
        "tau_uncertain": res["thresholds"]["tau_uncertain"],
        "S2_test_ood_bert": res["routing_sim"]["S2_test_ood"],
        "S2_test_ood_lr_anchor": res["lr_anchor_s2_test_ood"],
        "gates": {k: v["pass"] for k, v in res["b5_gate"]["gate"].items()},
        "verdict": res["b5_gate"]["verdict"],
        "note": res["b5_gate"]["note"],
        "report": str(REPORT_PATH),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
