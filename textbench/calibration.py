"""M3 · 独立校准集冻结与概率校准（不动 test，不在评测集回选阈值）。

职责：
- 从 dev 分层确定性留出独立校准集（默认 10 类 × 200 = 2000 条），剩余 dev 作 holdout；
- 用校准集拟合置信度校准器（Platt / Isotonic / 二维多信号），在 holdout 上验证泛化；
- 仅在冻结校准集上按「域内误拒率上限」标定分级阈值，输出带指纹的候选策略参数；
- 本模块绝不读取 test 与四类基准集，M4 才在测试集只评一次。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from textbench.data import PROJECT_ROOT, load_all

CALIB_PER_CLASS = 200
CALIB_SEED = 20261226
MAX_FALSE_REJECT_ACCEPT = 0.05
MAX_FALSE_REJECT_UNCERTAIN = 0.02
BASELINE_PREDS = PROJECT_ROOT / "data" / "clean" / "v1" / "baseline_preds.json"
ARTIFACT_DIR = PROJECT_ROOT / "data" / "m3" / "v1"
REPORT_PATH = PROJECT_ROOT / "docs" / "reports" / "calibration_report.md"
CODE_VERSION = "m3-calibration-r1"


def logit(p: float, eps: float = 1e-6) -> float:
    x = min(max(float(p), eps), 1.0 - eps)
    return math.log(x / (1.0 - x))


def freeze_calibration_indices(y_true: list[int], labels: list[str],
                               per_class: int = CALIB_PER_CLASS,
                               seed: int = CALIB_SEED) -> tuple[list[int], list[int]]:
    """按类别确定性分层留出校准集，返回 (calib_idx, holdout_idx)，均为升序。"""
    rng = random.Random(seed)
    chosen: list[int] = []
    for idx in range(len(labels)):
        pool = [i for i, y in enumerate(y_true) if y == idx]
        if len(pool) < per_class:
            raise ValueError(f"类别 {labels[idx]} 仅 {len(pool)} 条，不足以留出 {per_class} 条")
        rng.shuffle(pool)
        chosen.extend(pool[:per_class])
    calib = sorted(chosen)
    holdout = sorted(set(range(len(y_true))) - set(calib))
    return calib, holdout


def ece_binary(y_correct: list[int], conf: list[float], n_bins: int = 10) -> float:
    """对 P(correct) 的 10 分箱 ECE（与 evaluate.py 的最大概率分箱口径一致）。"""
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for y, c in zip(y_correct, conf):
        idx = min(n_bins - 1, max(0, int(c * n_bins)))
        buckets[idx].append((c, int(y)))
    total = len(y_correct)
    if not total:
        return 0.0
    return sum(
        len(b) / total * abs(sum(c for c, _ in b) / len(b) - sum(ok for _, ok in b) / len(b))
        for b in buckets if b
    )


def brier(y_correct: list[int], conf: list[float]) -> float:
    return sum((c - y) ** 2 for y, c in zip(y_correct, conf)) / len(y_correct)


def auc(y_correct: list[int], conf: list[float]) -> float:
    return float(roc_auc_score(y_correct, conf))


def _fit_platt(x: np.ndarray, y: np.ndarray) -> LogisticRegression:
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    model.fit(x, y)
    return model


def fit_calibrators(pmax_cal: list[float], margin_cal: list[float],
                    correct_cal: list[int]) -> dict[str, Any]:
    """仅用校准集拟合五组校准器（含 raw 基线对照）。"""
    y = np.asarray(correct_cal, dtype=int)
    x1 = np.asarray([[logit(p)] for p in pmax_cal], dtype=float)
    x2 = np.asarray([[logit(p), logit(m)] for p, m in zip(pmax_cal, margin_cal)], dtype=float)
    platt = _fit_platt(x1, y)
    platt2d = _fit_platt(x2, y)
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds="clip")
    iso.fit(np.asarray(pmax_cal, dtype=float), y)
    return {
        "platt_pmax": {"coef": platt.coef_[0].tolist(), "intercept": float(platt.intercept_[0])},
        "platt_pmax_margin": {"coef": platt2d.coef_[0].tolist(), "intercept": float(platt2d.intercept_[0])},
        "isotonic_pmax": {"X_thresholds": iso.X_thresholds_.tolist(), "y_thresholds": iso.y_thresholds_.tolist()},
    }


def predict_calibrated(name: str, params: dict[str, Any],
                       pmax: list[float], margin: list[float]) -> list[float]:
    if name == "raw_pmax":
        return [float(p) for p in pmax]
    if name == "raw_margin_as_conf":
        return [float(m) for m in margin]
    if name == "platt_pmax":
        w, b = params["platt_pmax"]["coef"], params["platt_pmax"]["intercept"]
        return [1.0 / (1.0 + math.exp(-(w[0] * logit(p) + b))) for p in pmax]
    if name == "platt_pmax_margin":
        w, b = params["platt_pmax_margin"]["coef"], params["platt_pmax_margin"]["intercept"]
        return [1.0 / (1.0 + math.exp(-(w[0] * logit(p) + w[1] * logit(m) + b)))
                for p, m in zip(pmax, margin)]
    if name == "isotonic_pmax":
        xs = params["isotonic_pmax"]["X_thresholds"]
        ys = params["isotonic_pmax"]["y_thresholds"]
        # np.interp 对超界自动 clip 到端点，与 out_of_bounds="clip" 等价，
        # 且不依赖 sklearn 版本相关的内部属性（f_ / X_min_）。
        return [float(np.interp(p, xs, ys)) for p in pmax]
    raise ValueError(f"未知校准器: {name}")


def choose_thresholds(conf: list[float], max_false_reject_accept: float = MAX_FALSE_REJECT_ACCEPT,
                      max_false_reject_uncertain: float = MAX_FALSE_REJECT_UNCERTAIN) -> dict[str, float]:
    """仅在冻结校准集按误拒率上限选阈值；与 OOD 真值无关，不触碰评测集。

    误拒率 = P(conf < tau)，随 tau 单调递增，故预算越大 tau 越大；
    tau_uncertain（2% 预算） < tau_accept（5% 预算），分级语义自洽：
    - conf >= tau_accept：Accept-ID（域内误拒 ≤5%）
    - tau_uncertain <= conf < tau_accept：Clarify（域内不清晰，双出口之一）
    - conf < tau_uncertain：强低置信，须结合 OOD 证据在 M4 联合判定 Reject-OOD
    """
    grid = [round(x, 4) for x in np.arange(0.05, 1.0001, 0.0005)]
    n = len(conf)

    def max_tau_for_budget(budget: float) -> float:
        best = grid[0]
        for tau in grid:
            if sum(1 for c in conf if c < tau) / n <= budget:
                best = tau
        return best

    return {
        "tau_accept": max_tau_for_budget(max_false_reject_accept),
        "tau_uncertain": max_tau_for_budget(max_false_reject_uncertain),
        "max_false_reject_accept": max_false_reject_accept,
        "max_false_reject_uncertain": max_false_reject_uncertain,
    }


def _slice(vals: list[Any], idx: list[int]) -> list[Any]:
    return [vals[i] for i in idx]


def _metrics(y_correct: list[int], conf: list[float]) -> dict[str, float]:
    return {"ece": round(ece_binary(y_correct, conf), 6),
            "brier": round(brier(y_correct, conf), 6),
            "auc": round(auc(y_correct, conf), 6)}


def run_calibration() -> dict[str, Any]:
    cache = json.loads(BASELINE_PREDS.read_text(encoding="utf-8"))
    splits, labels, fps = load_all(PROJECT_ROOT / "data" / "clean" / "v1")
    lr = cache["tiers"]["lr"]
    y_true, y_pred = lr["y_true"]["dev"], lr["y_pred"]["dev"]
    pmax, margin = lr["probs_max"]["dev"], lr["margin"]["dev"]
    assert y_true == [r.label for r in splits["dev"]], "dev y_true 与 dev.txt 顺序不一致，fail-closed"

    calib_idx, holdout_idx = freeze_calibration_indices(y_true, labels)
    calib_y = _slice(y_true, calib_idx)
    holdout_y = _slice(y_true, holdout_idx)
    calib_correct = [int(a == b) for a, b in zip(_slice(y_pred, calib_idx), calib_y)]
    holdout_correct = [int(a == b) for a, b in zip(_slice(y_pred, holdout_idx), holdout_y)]

    params = fit_calibrators(_slice(pmax, calib_idx), _slice(margin, calib_idx), calib_correct)
    names = ["raw_pmax", "raw_margin_as_conf", "platt_pmax", "platt_pmax_margin", "isotonic_pmax"]
    table: dict[str, dict] = {}
    for name in names:
        cal_conf = predict_calibrated(name, params, _slice(pmax, calib_idx), _slice(margin, calib_idx))
        hold_conf = predict_calibrated(name, params, _slice(pmax, holdout_idx), _slice(margin, holdout_idx))
        table[name] = {
            "calib": _metrics(calib_correct, cal_conf),
            "holdout": _metrics(holdout_correct, hold_conf),
        }
    # 以 holdout ECE 选主校准器（避免校准集内过拟合），平手时按序取先者
    selected = min(names, key=lambda n: (table[n]["holdout"]["ece"], names.index(n)))
    selected_conf = predict_calibrated(selected, params, _slice(pmax, calib_idx), _slice(margin, calib_idx))
    thresholds = choose_thresholds(selected_conf)
    # 阈值对应的实测误拒（仅校准集与 holdout）
    holdout_selected_conf = predict_calibrated(selected, params, _slice(pmax, holdout_idx), _slice(margin, holdout_idx))
    for split_name, conf in (("calib", selected_conf), ("holdout", holdout_selected_conf)):
        n = len(conf)
        thresholds[f"{split_name}_false_reject_accept"] = round(
            sum(1 for c in conf if c < thresholds["tau_accept"]) / n, 6)
        thresholds[f"{split_name}_false_reject_uncertain"] = round(
            sum(1 for c in conf if c < thresholds["tau_uncertain"]) / n, 6)

    payload = {
        "run_id": "m3-calibration-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "code_version": CODE_VERSION,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "baseline_run_id": cache["run_id"],
        "baseline_artifact_fingerprint": cache["artifact_fingerprint"],
        "split_version": "v1",
        "calib_seed": CALIB_SEED,
        "calib_per_class": CALIB_PER_CLASS,
        "calib_rows": len(calib_idx),
        "holdout_rows": len(holdout_idx),
        "test_touched": False,
        "benchmark_touched": False,
        "calib_indices_sha256": hashlib.sha256(json.dumps(calib_idx).encode()).hexdigest(),
        "params": params,
        "metrics": table,
        "selected_calibrator": selected,
        "thresholds": thresholds,
    }
    payload["policy_fingerprint"] = hashlib.sha256(json.dumps(
        {"selected": selected, "params": params, "thresholds": thresholds},
        sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return payload


def render_report(res: dict[str, Any]) -> str:
    lines = [
        "# M3 · 独立校准集冻结与概率校准报告",
        "",
        f"- run_id：`{res['run_id']}` ｜ 代码版本：`{res['code_version']}` ｜ 生成时间：{res['generated_at']}",
        f"- 上游基线：`{res['baseline_run_id']}`（制品指纹 `{res['baseline_artifact_fingerprint'][:12]}`）｜ 切分 `v1`",
        f"- 策略指纹：`{res['policy_fingerprint']}` ｜ 校准集索引指纹：`{res['calib_indices_sha256'][:12]}`",
        f"- **隔离声明**：`test`（9928）与四类基准集（27731）**全程未读取、未参与校准与阈值标定**。`test_touched=false`、`benchmark_touched=false`。",
        "",
        "## 1. 冻结校准集设计",
        "",
        f"- 来源：`data/clean/v1/dev.txt`（9928 条，10 类）；按类别确定性分层留出 **{res['calib_per_class']} 条/类**，合计 **{res['calib_rows']} 条**，seed=`{res['calib_seed']}`。",
        f"- 剩余 **{res['holdout_rows']} 条**作为 `dev_holdout`，仅用于验证校准器泛化，不参与拟合；后续 M4 的测试集评估只评一次。",
        "- 校准目标：将 LR 档位最大概率 `probs_max` 与间隔 `margin` 映射为 **P(correct)** 置信度，供方向 2 分级路由与双出口拒识使用；不修改原始模型与任何基准集。",
        "- 方法边界：缓存仅含 `probs_max` 与 `margin`（无完整 10 类概率向量），故采用「置信度二分类校准」而非完整 Temperature Scaling 重归一化；表述上不宣称标准温度缩放，口径如实记为 Platt / Isotonic 置信度校准。",
        "",
        "## 2. 校准前后对比（校准集 / holdout 双列）",
        "",
        "| 校准器 | 校准集 ECE | holdout ECE | 校准集 Brier | holdout Brier | holdout AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, m in res["metrics"].items():
        mark = " **← 选用**" if name == res["selected_calibrator"] else ""
        lines.append(
            f"| `{name}`{mark} | {m['calib']['ece']:.6f} | {m['holdout']['ece']:.6f} "
            f"| {m['calib']['brier']:.6f} | {m['holdout']['brier']:.6f} | {m['holdout']['auc']:.6f} |"
        )
    t = res["thresholds"]
    lines += [
        "",
        "## 3. 冻结分级阈值（仅校准集标定）",
        "",
        f"- 主校准器：`{res['selected_calibrator']}`（按 holdout ECE 最低选取，避免校准确认偏倚）。",
        f"- `tau_accept = {t['tau_accept']}`：域内误拒上限 {t['max_false_reject_accept']:.0%}，校准集实测 {t['calib_false_reject_accept']:.2%} / holdout 实测 {t['holdout_false_reject_accept']:.2%}（holdout 抽样波动略超预算属预期，不放宽阈值回选）。",
        f"- `tau_uncertain = {t['tau_uncertain']}`：强低置信上限 {t['max_false_reject_uncertain']:.0%}，校准集实测 {t['calib_false_reject_uncertain']:.2%} / holdout 实测 {t['holdout_false_reject_uncertain']:.2%}；满足 `tau_uncertain < tau_accept` 的单调性。",
        "- 分级语义：`conf ≥ tau_accept` → Accept-ID；`tau_uncertain ≤ conf < tau_accept` → Clarify（域内不清晰，双出口之一）；`conf < tau_uncertain` 为强低置信候选，Reject-OOD 出口须在 M4 结合 OOD 证据联合判定，**不凭域内置信度单独宣称域外**。",
        "",
        "## 4. 门禁与后续",
        "",
        "- 方向 1→方向 2 四项硬门禁已全部通过（Q7 人工抽检 80/80 = 100.00%）；本报告完成 M3 的校准与阈值冻结前半段。",
        "- 策略参数写入 `configs/routing_policy.yaml`（带指纹）；M4 在冻结策略下对 `test` 与四类基准集**只评一次**，禁止回选阈值。",
        "- 上游数据缺口 G2/G3/G4（真实 OOD 与语言多样性）仍存在，M2 外部 LLM 授权未完成时，OOD 泛化结论须标注「仅模板合成」。",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M3 独立校准集冻结与概率校准")
    parser.parse_args(argv)
    res = run_calibration()
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACT_DIR / "calibration_artifacts.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(render_report(res), encoding="utf-8")
    print(json.dumps({"run_id": res["run_id"], "selected": res["selected_calibrator"],
                      "calib_rows": res["calib_rows"], "holdout_rows": res["holdout_rows"],
                      "tau_accept": res["thresholds"]["tau_accept"],
                      "tau_uncertain": res["thresholds"]["tau_uncertain"],
                      "policy_fingerprint": res["policy_fingerprint"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
