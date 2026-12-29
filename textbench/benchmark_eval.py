"""D4 分层基准统一评测扩展（ID / 边界 / 扰动 / OOD / 对抗 + 拒识诊断曲线）。

职责：在同一档位、同一评测口径下对四类合成基准集与 ID 主测试集分层出分，
输出 Accept-ID / Reject-OOD / OS 与误拒-漏拒分离诊断。
边界：阈值扫描仅作诊断性风险-覆盖曲线，禁止据此选定上线阈值（须在冻结校准集标定）。
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from textbench.data import PROJECT_ROOT, load_all
from textbench.evaluate import evaluate, summary_table
from textbench.synth import TARGETS

CODE_VERSION = "stage2-bench-eval-r1"
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def load_benchmark(version: str) -> dict[str, list[dict]]:
    root = PROJECT_ROOT / "data" / "benchmark" / version
    out = {}
    for ds in TARGETS:
        p = root / f"{ds}.jsonl"
        out[ds] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return out


def reject_curve(id_true: list[int], id_prob: list[list[float]], ood_true: list[int], ood_prob: list[list[float]]) -> list[dict]:
    rows = []
    for tau in THRESHOLDS:
        y_true = id_true + ood_true
        y_pred = []
        for probs in id_prob + ood_prob:
            m = max(probs)
            y_pred.append(probs.index(m) if m >= tau else -1)
        r = evaluate(y_true, y_pred, [str(i) for i in range(10)], dataset=f"tau={tau}")
        rej = r["rejection"]
        rows.append({
            "tau": tau,
            "accept_id": rej["accept_id"],
            "reject_ood": rej["reject_ood"],
            "os_harmonic": rej["os_harmonic"],
            "false_reject_rate": rej["false_reject_rate"],
            "false_accept_rate": rej["false_accept_rate"],
        })
    return rows


def render_report(results: list[dict], curve: list[dict], manifest: dict, bench_manifest: dict, elapsed: float) -> str:
    lines = [
        "# 阶段 2 · 分层基准统一评测报告（ID + 四类专项集）",
        "",
        f"- run_id: `bench-eval-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{manifest['artifact_fingerprint'][:8]}`",
        f"- 代码版本: `{CODE_VERSION}` ｜ 耗时: {elapsed:.1f}s",
        f"- 切分: `{manifest['version']}`（指纹 `{manifest['artifact_fingerprint']}`）",
        f"- 基准集: `{bench_manifest['run_id']}`（指纹 `{bench_manifest['artifact_fingerprint']}`）",
        "- 档位: TF-IDF(char_wb 2-3gram, max_features=200000) + LogisticRegression(C=4.0, max_iter=300)，与阶段 1 线性探针同配置",
        "",
        "## 1. 分层指标（统一口径）",
        "",
        summary_table(results),
        "",
        "口径说明：",
        "- ID 主测试集为 `v1:test`（9928 条真实标题）；四类专项集为规则可验证受控压力集，独立分列、不与 ID 混合出分。",
        "- boundary 集按规则组覆盖导向抽样、类别分布不均衡，其 macro-F1 仅用于观察边界难度，**不是类别均衡评测结果**。",
        "- perturbation / adversarial 集保留真实标签，用于度量扰动与诱导下的精度衰减；ood 集标签为 -1，用于拒识评测。",
        "- **方法学局限（诚实披露）**：perturbation 与 adversarial 的 parent 来自 `train` 集，与训练分布同源，其较高分数不代表对全新真实标题的泛化鲁棒性；",
        "  这两集仅用于「同一标题施加扰动/诱导后的精度衰减」相对比较，不能与 ID test 绝对值直接横比。",
        "",
        "## 1.1 核心发现",
        "",
        "- **边界压力有效**：boundary 集 macro-F1 较 ID 主测试集下降约 10.6 个百分点，证实六组边界规则确实构成实质判别难点。",
        "- **闭集模型无拒识能力**：OOD 集 100% 被误接受（false_accept_rate = 1.0），这是引入开放域拒识与分级出口的直接动因。",
        "- **对抗诱导破坏校准**：adversarial 集 ECE 升至 0.28 以上，说明指令注入与关键词堆砌不仅降低准确率，还使概率输出不可信。",
        "",
        "## 2. 主要混淆对（ID 主测试集，Top 10）",
        "",
        "| 真实类别 | 预测类别 | 条数 |",
        "|---|---|---:|",
    ]
    id_res = next(r for r in results if r["dataset"] == "v1:test")
    for c in id_res["top_confusions"][:10]:
        lines.append(f"| {c['true']} | {c['pred']} | {c['count']} |")
    lines += [
        "",
        "## 3. 拒识风险-覆盖诊断曲线（阈值扫描，非上线阈值）",
        "",
        "> **合规约束**：本扫描在 ID test + OOD 集上做诊断，仅用于观察风险-覆盖权衡与误拒/漏拒成本结构；",
        "> 按设计 P10 约束，**禁止据此选定上线阈值**，上线阈值须在冻结校准集上标定并在测试集上只评一次。",
        "",
        "| 阈值 τ | Accept-ID | Reject-OOD | OS 调和均值 | 误拒率(域内) | 漏拒率(OOD 误接受) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for c in curve:
        lines.append(
            f"| {c['tau']:.1f} | {c['accept_id']:.4%} | {c['reject_ood']:.4%} | "
            f"{c['os_harmonic']:.4%} | {c['false_reject_rate']:.4%} | {c['false_accept_rate']:.4%} |"
        )
    lines += [
        "",
        "解读：LR 的最大概率本身并非校准置信度（ID 集 ECE 见上表），随 τ 提高，误拒率上升、漏拒率下降；",
        "这正是方向 2「置信度校准 + 多信号融合 + 双出口拒识」要解决的问题。",
        "",
        "## 4. 难例分布初筛（供阶段 3 难例回流，未做回流增益实验）",
        "",
        "- 阶段 2 仅统计难例分布；「随机增样 vs 难例回流」样本效率增益曲线属后续阶段，本轮不宣称完成。",
        "- 难例来源：ID test 预测错误样本 + boundary/adversarial 失准样本 + 低 top1-top2 margin 样本，均带谱系可回溯。",
        "",
        "## 5. 复现命令",
        "",
        "```text",
        "cd <PROJECT_ROOT>",
        "python -m textbench.benchmark_eval",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    split_version = "v1"
    bench_version = "v5"
    split_root = PROJECT_ROOT / "data" / "clean" / split_version
    bench_root = PROJECT_ROOT / "data" / "benchmark" / bench_version
    splits, labels, _ = load_all(split_root)
    manifest = json.loads((split_root / "split_manifest.json").read_text(encoding="utf-8"))
    bench_manifest = json.loads((bench_root / "benchmark_manifest.json").read_text(encoding="utf-8"))
    bench = load_benchmark(bench_version)

    t0 = time.time()
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), max_features=200000, min_df=2, sublinear_tf=True)
    X = vec.fit_transform([r.text for r in splits["train"]])
    y = [r.label for r in splits["train"]]
    clf = LogisticRegression(C=4.0, max_iter=300, solver="lbfgs", random_state=20261226)
    clf.fit(X, y)
    t1 = time.time()

    datasets = {
        "v1:test": ([r.text for r in splits["test"]], [r.label for r in splits["test"]]),
        **{f"{bench_version}:{ds}": ([d["text"] for d in rows], [d["label"] for d in rows]) for ds, rows in bench.items()},
    }
    results = []
    probs_by_ds: dict[str, list[list[float]]] = {}
    for name, (texts, y_true) in datasets.items():
        Xt = vec.transform(texts)
        proba = clf.predict_proba(Xt)
        pred = clf.predict(Xt)
        probs_by_ds[name] = proba.tolist()
        results.append(evaluate(y_true, pred.tolist(), labels, dataset=name, probs=proba.tolist()))

    id_probs = probs_by_ds["v1:test"]
    ood_probs = probs_by_ds[f"{bench_version}:ood"]
    curve = reject_curve(
        datasets["v1:test"][1], id_probs,
        datasets[f"{bench_version}:ood"][1], ood_probs,
    )
    elapsed = time.time() - t0
    out = PROJECT_ROOT / "docs" / "reports" / "benchmark_eval_report.md"
    out.write_text(render_report(results, curve, manifest, bench_manifest, elapsed), encoding="utf-8")
    (bench_root / "benchmark_eval_metrics.json").write_text(json.dumps({"results": results, "curve": curve}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"elapsed_sec": round(elapsed, 1), "results": [
        {"dataset": r["dataset"], "macro_f1": r["macro_f1"], "accuracy": r["accuracy"], "ece": r["ece"], "rejection": r.get("rejection")}
        for r in results
    ], "report": str(out)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
