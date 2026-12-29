"""M4 · 分级路由仿真（冻结策略下对 test 与四类基准集只评一次）。

职责：
- 以方向 1 统一口径（TF-IDF char_wb 2-3gram + LR C=4.0，seed=20261226）训练主档位，
  与 M3 校准所用基线严格同口径；
- 加载 M3 冻结策略 configs/routing_policy.yaml（指纹校验），不回选阈值；
- 对 test + boundary / perturbation / ood / adversarial 逐条产出 Accept-ID / Clarify / Reject-OOD
  决策，汇总 Accept-ID、Reject-OOD、OS、误拒/漏拒、Risk-Coverage、决策溯源样例（只记元数据）；
- 本模块不修改任何基准集、不调用外部 LLM、不写原文进入库报告。
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from textbench.baseline import LR_CONFIG, VEC_CONFIG
from textbench.benchmark_eval import load_benchmark
from textbench.data import PROJECT_ROOT, load_all
from textbench.routing import decide, load_policy
from textbench.rules import DECISIVE_RULE_IDS, load_rules

CODE_VERSION = "m4-routing-r1"
DATASETS = ("test", "boundary", "perturbation", "ood", "adversarial")
ARTIFACT_DIR = PROJECT_ROOT / "data" / "m4" / "v1"
REPORT_PATH = PROJECT_ROOT / "docs" / "reports" / "routing_simulation.md"
MARGIN_CONFLICT = 0.10


def _platt_conf(pmax: float, params: dict[str, Any]) -> float:
    w = params["calibrator"]["coef"][0]
    b = params["calibrator"]["intercept"]
    p = min(max(float(pmax), 1e-6), 1.0 - 1e-6)
    z = w * math.log(p / (1.0 - p)) + b
    return 1.0 / (1.0 + math.exp(-z))


def _signal_maps(rules_cfg: dict) -> tuple[list[str], dict[str, list[str]]]:
    by_id = {r["id"]: r for g in rules_cfg["boundary_groups"] for r in g["rules"]}
    decisive = [s for rid, r in by_id.items() if rid in DECISIVE_RULE_IDS
                for s in (r.get("signals") or [])]
    conflict = {s: r["target_labels"] for rid, r in by_id.items() if rid in DECISIVE_RULE_IDS
                for s in (r.get("signals") or [])}
    return decisive, conflict


def ood_signals_for(text: str, margin: float, decisive: list[str],
                    conflict: dict[str, list[str]]) -> list[str]:
    """只依据文本与模型信号构造 OOD 证据，不读取标签，避免泄漏。"""
    hits = [s for s in decisive if s in text]
    sigs: list[str] = []
    if not hits:
        sigs.append("domain_signal_zero_hit")
    target_sets = [set(conflict[s]) for s in hits if s in conflict]
    if target_sets:
        common = set.intersection(*target_sets)
        if not common:
            sigs.append("cross_class_rule_conflict")
    if margin < MARGIN_CONFLICT:
        sigs.append("boundary_conflict")
    return sorted(set(sigs))


def train_and_predict() -> tuple[dict[str, dict[str, Any]], list[str], dict[str, Any]]:
    splits, labels, _ = load_all(PROJECT_ROOT / "data" / "clean" / "v1")
    t0 = time.time()
    vec = TfidfVectorizer(**VEC_CONFIG)
    X = vec.fit_transform([r.text for r in splits["train"]])
    y = [r.label for r in splits["train"]]
    clf = LogisticRegression(**LR_CONFIG)
    clf.fit(X, y)
    fit_sec = round(time.time() - t0, 2)
    order = [list(clf.classes_).index(i) for i in range(len(labels))]

    bench = load_benchmark("v5")
    raw: dict[str, list[dict]] = {
        "test": [{"text": r.text, "label": r.label} for r in splits["test"]],
        **{ds: [{"text": r["text"], "label": r["label"]} for r in bench[ds]] for ds in DATASETS[1:]},
    }
    preds: dict[str, dict[str, Any]] = {}
    t1 = time.time()
    for ds, rows in raw.items():
        Xt = vec.transform([r["text"] for r in rows])
        proba = clf.predict_proba(Xt)[:, order]
        pred = proba.argmax(axis=1).tolist()
        preds[ds] = {
            "rows": len(rows),
            "y_true": [r["label"] for r in rows],
            "y_pred": pred,
            "probs_max": [round(float(max(p)), 6) for p in proba],
            "margin": [round(float(sorted(p)[-1] - sorted(p)[-2]), 6) for p in proba],
            "texts": [r["text"] for r in rows],
        }
    meta = {"code_version": CODE_VERSION, "fit_sec": fit_sec,
            "predict_sec": round(time.time() - t1, 2),
            "model": "tfidf_lr", "split_version": "v1", "bench_version": "v5",
            "config": {"vec": VEC_CONFIG, "lr": LR_CONFIG}}
    return preds, labels, meta


def simulate(preds: dict[str, dict[str, Any]], policy: dict[str, Any],
             rules_cfg: dict, labels: list[str]) -> dict[str, Any]:
    decisive, conflict = _signal_maps(rules_cfg)
    ta, tu = policy["thresholds"]["tau_accept"], policy["thresholds"]["tau_uncertain"]
    per_dataset: dict[str, dict[str, Any]] = {}
    traces: list[dict[str, Any]] = []
    for ds in DATASETS:
        d = preds[ds]
        outcomes: Counter = Counter()
        id_total = id_accept = id_accept_correct = id_false_reject = 0
        ood_total = ood_reject = ood_false_accept = 0
        risk_buckets: dict[str, dict[str, int]] = {
            "conf>=0.9": {"n": 0, "accept": 0, "err": 0},
            "0.8<=conf<0.9": {"n": 0, "accept": 0, "err": 0},
            f"{ta}<=conf<0.8": {"n": 0, "accept": 0, "err": 0},
            f"{tu}<=conf<{ta}": {"n": 0, "accept": 0, "err": 0},
            f"conf<{tu}": {"n": 0, "accept": 0, "err": 0},
        }
        for i in range(d["rows"]):
            conf = _platt_conf(d["probs_max"][i], policy)
            sigs = ood_signals_for(d["texts"][i], d["margin"][i], decisive, conflict)
            dec = decide(policy, calibrated_conf=conf, ood_signals=sigs, tier="tfidf_lr")
            outcomes[dec.outcome] += 1
            y, p = d["y_true"][i], d["y_pred"][i]
            is_ood = y == -1
            if is_ood:
                ood_total += 1
                if dec.outcome == "Reject-OOD":
                    ood_reject += 1
                elif dec.outcome == "Accept-ID":
                    ood_false_accept += 1
            else:
                id_total += 1
                if dec.outcome == "Accept-ID":
                    id_accept += 1
                    if p == y:
                        id_accept_correct += 1
                else:
                    id_false_reject += 1
            # Risk-Coverage：按校准置信度分档统计接受样本的错误率
            if conf >= 0.9:
                bk = "conf>=0.9"
            elif conf >= 0.8:
                bk = "0.8<=conf<0.9"
            elif conf >= ta:
                bk = f"{ta}<=conf<0.8"
            elif conf >= tu:
                bk = f"{tu}<=conf<{ta}"
            else:
                bk = f"conf<{tu}"
            risk_buckets[bk]["n"] += 1
            if dec.outcome == "Accept-ID":
                risk_buckets[bk]["accept"] += 1
                if (is_ood or p != y):
                    risk_buckets[bk]["err"] += 1
            if i < 2:
                traces.append({"dataset": ds, "outcome": dec.outcome,
                               "calibrated_conf": round(conf, 6), "ood_signals": list(dec.ood_signals),
                               "threshold_version": dec.threshold_version,
                               "policy_fingerprint": dec.policy_fingerprint})
        accept_id = id_accept_correct / id_total if id_total else 0.0
        reject_ood = ood_reject / ood_total if ood_total else 0.0
        os_h = 2 * accept_id * reject_ood / (accept_id + reject_ood) if (accept_id + reject_ood) else 0.0
        per_dataset[ds] = {
            "rows": d["rows"], "id_rows": id_total, "ood_rows": ood_total,
            "outcomes": dict(outcomes),
            "accept_id": round(accept_id, 6),
            "reject_ood": round(reject_ood, 6) if ood_total else None,
            "os_harmonic": round(os_h, 6) if ood_total else None,
            "false_reject_rate": round(id_false_reject / id_total, 6) if id_total else 0.0,
            "false_accept_rate": round(ood_false_accept / ood_total, 6) if ood_total else None,
            "clarify_rate": round(outcomes["Clarify"] / d["rows"], 6),
            "risk_coverage": {k: {"n": v["n"], "coverage": round(v["accept"] / d["rows"], 6),
                                  "risk": round(v["err"] / v["accept"], 6) if v["accept"] else 0.0}
                              for k, v in risk_buckets.items()},
        }
    # 汇总 ID（test+boundary+perturbation+adversarial）与 OOD 总体
    id_rows = sum(per_dataset[d]["id_rows"] for d in DATASETS)
    id_ok = sum(round(per_dataset[d]["accept_id"] * per_dataset[d]["id_rows"]) for d in DATASETS)
    ood_rows = sum(per_dataset[d]["ood_rows"] for d in DATASETS)
    ood_rej = sum(round((per_dataset[d]["reject_ood"] or 0) * per_dataset[d]["ood_rows"]) for d in DATASETS)
    accept_id = id_ok / id_rows if id_rows else 0.0
    reject_ood = ood_rej / ood_rows if ood_rows else 0.0
    os_h = 2 * accept_id * reject_ood / (accept_id + reject_ood) if (accept_id + reject_ood) else 0.0
    overall = {"id_rows": id_rows, "ood_rows": ood_rows,
               "accept_id": round(accept_id, 6), "reject_ood": round(reject_ood, 6),
               "os_harmonic": round(os_h, 6),
               "false_reject_rate": round(1 - sum(per_dataset[d]["outcomes"].get("Accept-ID", 0)
                                                  for d in DATASETS) / id_rows, 6) if id_rows else 0.0}
    return {"per_dataset": per_dataset, "overall": overall, "traces": traces,
            "tau_accept": ta, "tau_uncertain": tu}


def render_report(res: dict[str, Any], policy: dict[str, Any], meta: dict[str, Any]) -> str:
    lines = [
        "# M4 · 分级路由仿真报告（冻结策略，测试集只评一次）",
        "",
        f"- run_id：`m4-routing-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}` ｜ 代码版本：`{CODE_VERSION}`",
        f"- 策略：`{policy['policy_id']}` ｜ 策略指纹：`{policy['calibration_policy_fingerprint']}`",
        f"- 冻结阈值：`tau_accept={res['tau_accept']}`、`tau_uncertain={res['tau_uncertain']}`；"
        "**阈值来自 M3 冻结校准集，本轮未回选、未调参，test 与四类基准集只评一次**。",
        f"- 主档位：`tfidf_lr`（与 M3 校准同口径，fit {meta['fit_sec']}s / predict {meta['predict_sec']}s）",
        "- 出口定义（Q8 双出口）：`Accept-ID` / `Clarify`（域内不清晰）/ `Reject-OOD`（域外不支持，须强低置信 + OOD 证据）。",
        "",
        "## 1. 分层评测结果",
        "",
        "| 数据集 | 行数 | Accept-ID | Reject-OOD | OS | 误拒率 | 漏拒率(误接受) | Clarify 占比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        r = res["per_dataset"][ds]
        lines.append(
            f"| {ds} | {r['rows']} | {r['accept_id']:.4%} | "
            f"{'-' if r['reject_ood'] is None else f'{r['reject_ood']:.4%}'} | "
            f"{'-' if r['os_harmonic'] is None else f'{r['os_harmonic']:.4%}'} | "
            f"{r['false_reject_rate']:.4%} | "
            f"{'-' if r['false_accept_rate'] is None else f'{r['false_accept_rate']:.4%}'} | "
            f"{r['clarify_rate']:.4%} |"
        )
    o = res["overall"]
    lines += [
        f"| **汇总（ID / OOD）** | {o['id_rows']+o['ood_rows']} | **{o['accept_id']:.4%}** "
        f"| **{o['reject_ood']:.4%}** | **{o['os_harmonic']:.4%}** "
        f"| **{o['false_reject_rate']:.4%}** | **{1-o['reject_ood']:.4%}** | — |",
        "",
        "## 2. Risk-Coverage（按校准置信度分档）",
        "",
        "| 数据集 | 置信度区间 | 样本数 | 覆盖率(Accept 占比) | 接受样本错误率(Risk) |",
        "|---|---|---:|---:|---:|",
    ]
    for ds in DATASETS:
        for bk, v in res["per_dataset"][ds]["risk_coverage"].items():
            lines.append(f"| {ds} | `{bk}` | {v['n']} | {v['coverage']:.4%} | {v['risk']:.4%} |")
    lines += [
        "",
        "## 3. 决策溯源样例（只记元数据，不含原文）",
        "",
        "| 数据集 | 出口 | 校准置信度 | OOD 证据信号 | 策略指纹(前 8) |",
        "|---|---|---:|---|---|",
    ]
    for t in res["traces"]:
        lines.append(f"| {t['dataset']} | {t['outcome']} | {t['calibrated_conf']:.6f} "
                     f"| {','.join(t['ood_signals']) or '—'} | `{t['policy_fingerprint'][:8]}` |")
    lines += [
        "",
        "## 4. 成本-精度与结论边界",
        "",
        "- 档位注册见 `configs/routing_policy.yaml`：仅 `rule` 与 `tfidf_lr` 注册，`tfidf_rf`（ECE 0.4948）与未授权外部 LLM 排除；本仿真不调用实时 LLM。",
        "- `Clarify` 是域内不确定出口，按 P9/P10 避免无证据误拒；`Reject-OOD` 必须同时满足强低置信与 OOD 证据，不以域内单一置信度宣称域外。",
        "- 结论边界：OOD 集仍为受控模板合成（外部 LLM 扩量 751 条已 promote，但本轮测试集仿真严格按方向 1 冻结基准执行）；不宣称生产级安全，也不将本轮指标用于回选阈值。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    policy = load_policy()
    rules_cfg = load_rules()
    preds, labels, meta = train_and_predict()
    res = simulate(preds, policy, rules_cfg, labels)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "policy_id": policy["policy_id"],
               "policy_fingerprint": policy["calibration_policy_fingerprint"],
               "meta": meta, "result": res}
    (ARTIFACT_DIR / "routing_simulation.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(render_report(res, policy, meta), encoding="utf-8")
    print(json.dumps({"overall": res["overall"], "report": str(REPORT_PATH)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
