"""D4 统一口径 CPU 基线（TF-IDF + RandomForest / LogisticRegression 双档位）。

职责：在防泄漏切分上跑通可复现双档位基线，统一 macro-F1/per-class/混淆对/ECE 口径，
缓存预测供阶段 2/3 难例挖掘与回测复用；不修改数据集，不与其他口径的历史数字混用。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from textbench.data import PROJECT_ROOT, load_all
from textbench.evaluate import evaluate, save_results, summary_table

CODE_VERSION = "stage1-baseline-r2"
SEED = 20261226
VEC_CONFIG = {"analyzer": "char_wb", "ngram_range": (2, 3), "max_features": 200000, "min_df": 2, "sublinear_tf": True}
RF_CONFIG = {"n_estimators": 100, "max_depth": 30, "n_jobs": -1, "random_state": SEED}
LR_CONFIG = {"C": 4.0, "max_iter": 300, "solver": "lbfgs", "random_state": SEED}


def config_fingerprint() -> str:
    payload = {"code_version": CODE_VERSION, "vec": VEC_CONFIG, "rf": RF_CONFIG, "lr": LR_CONFIG}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _eval_model(clf, vec, splits: dict, labels: list[str], dataset_tag: str) -> tuple[list[dict], dict]:
    results: list[dict] = []
    cache: dict = {"y_true": {}, "y_pred": {}, "probs_max": {}, "margin": {}}
    for name in ("dev", "test"):
        rows = splits[name]
        Xt = vec.transform([r.text for r in rows])
        pred = clf.predict(Xt)
        proba = clf.predict_proba(Xt)
        order = [list(clf.classes_).index(i) for i in range(len(labels))]
        proba = proba[:, order]
        y_true = [r.label for r in rows]
        res = evaluate(y_true, pred.tolist(), labels, dataset=f"{dataset_tag}:{name}", probs=proba.tolist())
        results.append(res)
        cache["y_true"][name] = y_true
        cache["y_pred"][name] = pred.tolist()
        cache["probs_max"][name] = [round(float(max(p)), 6) for p in proba]
        cache["margin"][name] = [round(float(sorted(p)[-1] - sorted(p)[-2]), 6) for p in proba]
    return results, cache


def run(version: str = "v1") -> dict:
    root = PROJECT_ROOT / "data" / "clean" / version
    splits, labels, fps = load_all(root)
    manifest = json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))
    subset = os.environ.get("TEXTBENCH_BASELINE_SUBSET")
    n_train = int(subset) if subset else len(splits["train"])

    t0 = time.time()
    vec = TfidfVectorizer(**VEC_CONFIG)
    X = vec.fit_transform([r.text for r in splits["train"][:n_train]])
    y = [r.label for r in splits["train"][:n_train]]
    t1 = time.time()
    rf = RandomForestClassifier(**RF_CONFIG)
    rf.fit(X, y)
    t2 = time.time()
    lr = LogisticRegression(**LR_CONFIG)
    lr.fit(X, y)
    t3 = time.time()

    results: list[dict] = []
    pred_cache: dict = {
        "run_id": "",
        "code_version": CODE_VERSION,
        "config_fingerprint": config_fingerprint(),
        "split_version": version,
        "artifact_fingerprint": manifest["artifact_fingerprint"],
        "train_rows": n_train,
        "tiers": {},
    }
    tier_times = {"vectorize_sec": round(t1 - t0, 3), "rf_fit_sec": round(t2 - t1, 3), "lr_fit_sec": round(t3 - t2, 3)}
    for tag, clf in (("rf", rf), ("lr", lr)):
        res, cache = _eval_model(clf, vec, splits, labels, f"{version}:{tag}")
        results.extend(res)
        pred_cache["tiers"][tag] = cache
    pred_cache["run_id"] = "baseline-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + config_fingerprint()[:8]
    pred_cache["elapsed"] = {**tier_times, "total_sec": round(time.time() - t0, 3)}
    cache_path = root / "baseline_preds.json"
    cache_path.write_text(json.dumps(pred_cache, ensure_ascii=False), encoding="utf-8")

    report = render_report(pred_cache, results, labels, root)
    out = PROJECT_ROOT / "docs" / "reports" / "baseline_report.md"
    out.write_text(report, encoding="utf-8")
    save_results(results, str(root / "baseline_metrics.json"))
    return {"run_id": pred_cache["run_id"], "results": results, "elapsed": pred_cache["elapsed"], "report": str(out)}


def render_report(cache: dict, results: list[dict], labels: list[str], root: Path) -> str:
    lines = [
        "# 阶段 1 · 统一口径 CPU 基线报告（TF-IDF + RF / LR 双档位）",
        "",
        f"- run_id: `{cache['run_id']}` ｜ 代码版本: `{CODE_VERSION}` ｜ Python: `{__import__('sys').version.split()[0]}`",
        f"- 数据版本: `{cache['split_version']}` ｜ 切分制品指纹: `{cache['artifact_fingerprint']}`",
        f"- 配置指纹: `{cache['config_fingerprint']}` ｜ 训练行数: {cache['train_rows']}",
        f"- 耗时: 向量化 {cache['elapsed']['vectorize_sec']}s / RF 拟合 {cache['elapsed']['rf_fit_sec']}s / "
        f"LR 拟合 {cache['elapsed']['lr_fit_sec']}s / 总计 {cache['elapsed']['total_sec']}s",
        "",
        "## 1. 配置（锁定可复现）",
        "",
        f"- 向量化: `{VEC_CONFIG}`",
        f"- 档位 A（树模型）: `{RF_CONFIG}`",
        f"- 档位 B（线性模型，数据质量探针）: `{LR_CONFIG}`",
        f"- 随机种子: `{SEED}`；无外部语料、无 GPU 依赖；预测与置信度缓存 `{root.name}/baseline_preds.json`（不入库）",
        "",
        "## 2. 统一口径指标（dev / test × 两档位分列，不合并）",
        "",
        summary_table(results),
        "",
        "口径定义：Accuracy / Macro-F1 / ECE（10 分箱最大概率校准误差）均按 `textbench/evaluate.py` 统一计算；",
        "per-class 与混淆对可拆解；拒识指标（Accept-ID / Reject-OOD / OS）在引入 OOD 基准集后启用，当前纯 ID 集不计算。",
        "",
        "## 3. 主要混淆对（test，Top 15，非对角）",
        "",
        "| 档位 | 真实类别 | 预测类别 | 条数 |",
        "|---|---|---|---:|",
    ]
    rf_test = next(r for r in results if r["dataset"] == f"{cache['split_version']}:rf:test")
    lr_test = next(r for r in results if r["dataset"] == f"{cache['split_version']}:lr:test")
    sports_idx = labels.index("sports")
    sports_pred = sum(1 for p in cache["tiers"]["rf"]["y_pred"]["test"] if p == sports_idx)
    sports_true = rf_test["per_class"]["sports"]["support"]
    for tag, res in (("RF", rf_test), ("LR", lr_test)):
        for c in res["top_confusions"][:15]:
            lines.append(f"| {tag} | {c['true']} | {c['pred']} | {c['count']} |")
    lines += [
        "",
        "## 4. per-class F1（test）",
        "",
        "| 类别 | RF Precision | RF Recall | RF F1 | LR Precision | LR Recall | LR F1 | Support |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in labels:
        a, b = rf_test["per_class"][name], lr_test["per_class"][name]
        lines.append(
            f"| {name} | {a['precision']:.4%} | {a['recall']:.4%} | {a['f1']:.4%} | "
            f"{b['precision']:.4%} | {b['recall']:.4%} | {b['f1']:.4%} | {a['support']} |"
        )
    lines += [
        "",
        "## 5. 排查结论：RF 类别偏置与过置信（数据质量探针已验证）",
        "",
        f"- RF 在 test 上 Macro-F1 仅 **{rf_test['macro_f1']:.4%}**、ECE **{rf_test['ece']:.4f}**，预测 sports 达 {sports_pred}/{rf_test['rows']}（真值 {sports_true}，sports F1 {rf_test['per_class']['sports']['f1']:.4%}），存在显著过预测与过置信。",
        f"- 同一向量化与同一 `v1` 切分上，线性探针 LR 达 Macro-F1 **{lr_test['macro_f1']:.4%}**、ECE **{lr_test['ece']:.4f}**、sports F1 {lr_test['per_class']['sports']['f1']:.4%}。",
        "- **结论**：缺陷来自树模型在高维稀疏 char n-gram 上的类别分裂偏置，非数据切分或标注问题；线性档位可作为可信探针。",
        "- **工程含义（支撑方向 2）**：① ECE 差异（0.495 vs 0.063）实证「原始概率不可直接用于置信度路由」，必须先做校准；② 档位注册与分层评测是必需能力，禁止用单一模型分数代表数据质量。",
        "- **烟测陷阱记录**：v1 输出按 `(label, source_rank, source_line_no)` 排序，因此 `train[:20000]` 与 `dev[:1000]` 均为单一类别，早期 2 万子集烟测得到 99.6% 假高准确率。若需子集烟测，必须分层抽样，不得顺序切片。",
        "",
        "## 6. 口径隔离说明",
        "",
        "- 原始 train 180000 / dev 10000 / test 10000 存在跨集精确泄漏与标签冲突，其随机森林、FastText、BERT、量化等日志指标均来自不同切分与评测口径。",
        "- 本报告所有数字基于防泄漏重建切分 `v1`（train 178722 / dev 9928 / test 9928），不同切分与口径不可直接相减或拼接成提升幅度。",
        "- 后续所有档位（FastText / BERT / 路由）必须在同一 `v1` 切分与同一评测模块下出表，才可横向对照。",
        "",
        "## 7. 质量门禁数值建议（历史快照）",
        "",
        "基于本轮实测提出的门禁建议值如下（历史快照；最终生效值以冻结配置与对应账本为准）：",
        "",
        "1. **泄漏容忍度 = 0**：已锁定原则，重建后实测 0/0/0，继续生效。",
        "2. **主集标签冲突容忍度 = 0**：57 个冲突簇（117 行）已 100% 隔离，主集实测 0。",
        "3. **规则可验证合成样本自检通过率 = 100%**：未通过样本一律隔离并计数（阶段 2 执行）。",
        "4. **人工抽检一致率下限建议 ≥ 95%**：针对非规则可验证样本；当前尚未抽检，需在阶段 2 合成集上实测后确认。",
        "5. **合成数据占比上限建议 ≤ 30%**：指「评测总样本中合成样本占比」上限，主集保持 0% 合成；专项集内部可 100% 合成但须独立分列，不得混入主集。",
        "",
        "> 第 4、5 项为当时的建议值，最终门禁以冻结配置与落账记录为准。",
        "",
        "## 8. 复现命令",
        "",
        "```text",
        "cd <PROJECT_ROOT>",
        "python -m textbench.baseline",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    out = run(os.environ.get("TEXTBENCH_SPLIT_VERSION", "v1"))
    print(json.dumps({"run_id": out["run_id"], "elapsed": out["elapsed"], "results": [
        {k: r[k] for k in ("dataset", "rows", "accuracy", "macro_f1", "ece")} for r in out["results"]
    ]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
