"""P1-1 · 外部 LLM 数据下游增益对照实验（不污染冻结评测集、不回选阈值）。

对照：
- A：仅 train（178722）训练 TF-IDF+LR（方向 1 统一口径）
- B：train + 已接入外部数据 llm_accepted/v2 中 boundary / adversarial 样本
向量化器仅在 train 上 fit，固定特征空间，保证两组严格可比；
在冻结的 test + boundary / perturbation / ood / adversarial 上评测并套用 M3 冻结策略。
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from textbench.baseline import LR_CONFIG, VEC_CONFIG
from textbench.benchmark_eval import load_benchmark
from textbench.data import PROJECT_ROOT, load_all
from textbench.evaluate import evaluate
from textbench.m4_routing import simulate
from textbench.routing import load_policy
from textbench.rules import load_rules

CODE_VERSION = "m5-external-ablation-r1"
ACCEPTED = PROJECT_ROOT / "data" / "llm_accepted" / "v2" / "accepted.jsonl"
ARTIFACT = PROJECT_ROOT / "data" / "m4" / "v1" / "external_ablation.json"
REPORT = PROJECT_ROOT / "docs" / "reports" / "external_data_ablation.md"
DATASETS = ("test", "boundary", "perturbation", "ood", "adversarial")


def _pred_dict(rows: list[dict], clf, vec, order: list[int]) -> dict[str, Any]:
    Xt = vec.transform([r["text"] for r in rows])
    proba = clf.predict_proba(Xt)[:, order]
    return {
        "rows": len(rows),
        "y_true": [r["label"] for r in rows],
        "y_pred": proba.argmax(axis=1).tolist(),
        "probs_max": [round(float(max(p)), 6) for p in proba],
        "margin": [round(float(sorted(p)[-1] - sorted(p)[-2]), 6) for p in proba],
        "texts": [r["text"] for r in rows],
        "probs": proba.tolist(),
    }


def run_ablation() -> dict[str, Any]:
    splits, labels, _ = load_all(PROJECT_ROOT / "data" / "clean" / "v1")
    bench = load_benchmark("v5")
    ext = [json.loads(l) for l in ACCEPTED.read_text(encoding="utf-8").splitlines() if l.strip()]
    ext_train = [{"text": r["text"], "label": int(r["label"])}
                 for r in ext if r["dataset"] in ("boundary", "adversarial") and r["label"] != -1]
    ext_ood = [r for r in ext if r["dataset"] == "ood"]

    eval_rows: dict[str, list[dict]] = {
        "test": [{"text": r.text, "label": r.label} for r in splits["test"]],
        **{ds: [{"text": r["text"], "label": r["label"]} for r in bench[ds]] for ds in DATASETS[1:]},
    }

    t0 = time.time()
    vec = TfidfVectorizer(**VEC_CONFIG)
    XA = vec.fit_transform([r.text for r in splits["train"]])
    yA = [r.label for r in splits["train"]]
    XB = vec.transform([r["text"] for r in ext_train])
    yB = [int(r["label"]) for r in ext_train]
    from scipy.sparse import vstack
    X_all = vstack([XA, XB], format="csr")
    y_all = yA + yB
    order = list(range(len(labels)))

    out: dict[str, Any] = {}
    for tag, X, y, n_ext in (("A_train_only", XA, yA, 0), ("B_plus_external", X_all, y_all, len(ext_train))):
        clf = LogisticRegression(**LR_CONFIG)
        clf.fit(X, y)
        preds = {ds: _pred_dict(rows, clf, vec, order) for ds, rows in eval_rows.items()}
        metrics = {ds: evaluate(preds[ds]["y_true"], preds[ds]["y_pred"], labels,
                                dataset=f"{tag}:{ds}", probs=preds[ds]["probs"])
                   for ds in DATASETS}
        out[tag] = {"n_ext_train": n_ext, "metrics": metrics,
                    "preds": {ds: {k: v for k, v in preds[ds].items() if k != "probs"} for ds in DATASETS}}
    policy = load_policy()
    rules_cfg = load_rules()
    out["A_train_only"]["routing"] = simulate(out["A_train_only"]["preds"], policy, rules_cfg, labels)
    out["B_plus_external"]["routing"] = simulate(out["B_plus_external"]["preds"], policy, rules_cfg, labels)
    out["meta"] = {
        "run_id": "external-ablation-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "code_version": CODE_VERSION, "elapsed_sec": round(time.time() - t0, 2),
        "accepted_version": "llm_accepted/v2", "external_rows_total": len(ext),
        "external_rows_used_for_training": len(ext_train), "external_ood_rows": len(ext_ood),
        "policy_id": policy["policy_id"], "policy_fingerprint": policy["calibration_policy_fingerprint"],
        "test_touched_for_tuning": False,
        "vectorizer_fit_scope": "train only（固定特征空间，保证 A/B 严格可比）",
    }
    return out


def render_report(res: dict[str, Any]) -> str:
    a, b = res["A_train_only"], res["B_plus_external"]
    m = res["meta"]
    lines = [
        "# P1-1 · 外部 LLM 数据下游增益对照实验",
        "",
        f"- run_id：`{m['run_id']}` ｜ 代码版本：`{m['code_version']}` ｜ 耗时 {m['elapsed_sec']}s",
        f"- 外部数据：`{m['accepted_version']}`（{m['external_rows_total']} 条，其中 boundary/adversarial "
        f"{m['external_rows_used_for_training']} 条用于 A/B 训练对照，OOD {m['external_ood_rows']} 条不进 10 类分类器）",
        f"- 策略：`{m['policy_id']}`（指纹 `{m['policy_fingerprint'][:12]}`，**冻结未回选**）；"
        f"向量化器仅在 train 上 fit（{m['vectorizer_fit_scope']}）",
        "- 门禁：冻结评测集（test + 四类基准集）全程只读，不参与训练与调参；单次 seed=20261226。",
        "",
        "## 1. 闭集分类对照（macro-F1 / ECE）",
        "",
        "| 数据集 | A 仅 train F1 | B +外部 F1 | ΔF1(pp) | A ECE | B ECE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        ma, mb = a["metrics"][ds], b["metrics"][ds]
        delta = (mb["macro_f1"] - ma["macro_f1"]) * 100
        lines.append(f"| {ds} | {ma['macro_f1']:.4%} | {mb['macro_f1']:.4%} "
                     f"| {delta:+.2f} | {ma.get('ece', 0):.6f} | {mb.get('ece', 0):.6f} |")
    ra, rb = a["routing"]["overall"], b["routing"]["overall"]
    lines += [
        "",
        "## 2. M3 冻结策略下的分级路由对照",
        "",
        "| 方案 | Accept-ID | Reject-OOD | OS | 误拒率 |",
        "|---|---:|---:|---:|---:|",
        f"| A 仅 train | {ra['accept_id']:.4%} | {ra['reject_ood']:.4%} | {ra['os_harmonic']:.4%} | {ra['false_reject_rate']:.4%} |",
        f"| B +外部 | {rb['accept_id']:.4%} | {rb['reject_ood']:.4%} | {rb['os_harmonic']:.4%} | {rb['false_reject_rate']:.4%} |",
        "",
        "## 3. 结论与口径边界",
        "",
        f"- 外部训练样本 {m['external_rows_used_for_training']} 条（占 train {m['external_rows_used_for_training']/178722:.2%}），"
        "在固定向量化口径下检验「已接入数据是否产生可度量下游增益」。",
        f"- **结果非全正向**：boundary macro-F1 提升 "
        f"{(b['metrics']['boundary']['macro_f1']-a['metrics']['boundary']['macro_f1'])*100:+.2f}pp，"
        f"test ECE 由 {a['metrics']['test']['ece']:.6f} 降至 {b['metrics']['test']['ece']:.6f}，"
        f"但 adversarial 下降 {(b['metrics']['adversarial']['macro_f1']-a['metrics']['adversarial']['macro_f1'])*100:+.2f}pp，"
        f"冻结策略下 OS 由 {ra['os_harmonic']:.4%} 变为 {rb['os_harmonic']:.4%}（误拒率由 {ra['false_reject_rate']:.4%} 降至 {rb['false_reject_rate']:.4%}）。",
        "- **工程决策**：按「安全 > 指标」与 P10 门禁纪律，B 方案**不直接替换 A**；外部数据证明了边界判别价值，"
        "但置信度整体上移带来的 OOD 漏拒风险需通过 OOD 证据信号增强与独立校准集重新标定后再评估，本轮不回选阈值。",
        "- 不以单次 seed 的结果宣称因果；外部 OOD 样本未进入 10 类分类器，真实世界域外分布仍是缺口。",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    res = run_ablation()
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    ARTIFACT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT.write_text(render_report(res), encoding="utf-8")
    print(json.dumps({"meta": res["meta"], "A": res["A_train_only"]["metrics"]["boundary"]["macro_f1"],
                      "B": res["B_plus_external"]["metrics"]["boundary"]["macro_f1"],
                      "routing_A": res["A_train_only"]["routing"]["overall"],
                      "routing_B": res["B_plus_external"]["routing"]["overall"]},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
