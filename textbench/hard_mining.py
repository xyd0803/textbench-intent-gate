"""D5 难例回流与样本效率增益证据（只出候选，不自动回写标注）。

设计约束（P5/P10、防泄漏切分与三道门禁）：
- 未标注池来自 train 的分层留出，初始模型与参考模型均未在 pool 上训练；
- 难例打分只用模型信号（top1-top2 margin + 双线性档位分歧），严禁读取 test/dev/boundary/adversarial 标签；
- 评测集全程只读，仅用于对照出分，不参与候选选择；
- 产出候选清单与谱系，不改写主集、不自动回写标注，须人工复核后方可进入训练闭环。
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from textbench.data import PROJECT_ROOT, load_all, sha256_file
from textbench.evaluate import evaluate

SPLIT_VERSION = "v1"
BENCH_VERSION = "v5"
POOL_PER_CLASS = 2000
ROUND_BUDGET = 1000
ROUNDS = 3
SEED = 20261226
REFIT_MAX_ITER = 200
VEC_CONFIG = {"analyzer": "char_wb", "ngram_range": (2, 3), "max_features": 200000, "min_df": 2, "sublinear_tf": True}
PRIMARY_C = 4.0
REFERENCE_C = 0.5
EVAL_SETS = ("test", "boundary", "adversarial")


def _stratified_pool(rows: list, per_class: int, seed: int) -> tuple[list, list]:
    by_label: dict[int, list] = defaultdict(list)
    for r in rows:
        by_label[r.label].append(r)
    rng = random.Random(seed)
    pool, keep = [], []
    for label in sorted(by_label):
        items = list(by_label[label])
        rng.shuffle(items)
        if len(items) <= per_class:
            raise ValueError(f"类别 {label} 样本不足，无法划出 {per_class} 条未标注池")
        pool.extend(items[:per_class])
        keep.extend(items[per_class:])
    rng.shuffle(pool)
    rng.shuffle(keep)
    return pool, keep


def _top2_margin(proba: np.ndarray) -> np.ndarray:
    part = np.partition(proba, -2, axis=1)[:, -2:]
    return part[:, 1] - part[:, 0]


def _disagreement(p_a: np.ndarray, p_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mismatch = (p_a.argmax(axis=1) != p_b.argmax(axis=1)).astype(float)
    l1 = 0.5 * np.abs(p_a - p_b).sum(axis=1)
    return 0.5 * mismatch + 0.5 * l1, mismatch


def _fit_lr(X, y, c: float, max_iter: int = REFIT_MAX_ITER, warm: bool = False) -> LogisticRegression:
    clf = LogisticRegression(C=c, max_iter=max_iter, solver="lbfgs", random_state=SEED, warm_start=warm)
    clf.fit(X, y)
    return clf


def _eval_on(vec: TfidfVectorizer, clf: LogisticRegression, splits: dict, labels: list[str], tag: str) -> dict:
    out = {}
    for ds in EVAL_SETS:
        rows = splits[ds]
        X = vec.transform([r["text"] if isinstance(r, dict) else r.text for r in rows])
        y_true = [r["label"] if isinstance(r, dict) else r.label for r in rows]
        pred = clf.predict(X).tolist()
        proba = clf.predict_proba(X).tolist()
        res = evaluate(y_true, pred, labels, f"{tag}:{ds}", probs=proba)
        out[ds] = {
            "rows": res["rows"],
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "ece": res["ece"],
        }
    return out


def _sparse_concat(a, b):
    from scipy.sparse import vstack
    return vstack([a, b], format="csr")


def main() -> None:
    t0 = time.time()
    split_root = PROJECT_ROOT / "data" / "clean" / SPLIT_VERSION
    bench_root = PROJECT_ROOT / "data" / "benchmark" / BENCH_VERSION
    out_root = PROJECT_ROOT / "data" / "hard_mining" / "v1"
    out_root.mkdir(parents=True, exist_ok=True)

    splits, labels, fps = load_all(split_root)
    split_manifest = json.loads((split_root / "split_manifest.json").read_text(encoding="utf-8"))
    bench_manifest = json.loads((bench_root / "benchmark_manifest.json").read_text(encoding="utf-8"))

    for ds in EVAL_SETS:
        p = bench_root / f"{ds}.jsonl" if ds != "test" else None
        if p is not None:
            splits[ds] = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    pool, init_rows = _stratified_pool(splits["train"], POOL_PER_CLASS, SEED)
    vec = TfidfVectorizer(**VEC_CONFIG)
    X_init = vec.fit_transform([r.text for r in init_rows])
    y_init = [r.label for r in init_rows]
    primary = _fit_lr(X_init, y_init, PRIMARY_C)
    reference = _fit_lr(X_init, y_init, REFERENCE_C)

    X_pool = vec.transform([r.text for r in pool])
    p_primary = primary.predict_proba(X_pool)
    p_ref = reference.predict_proba(X_pool)
    margin = _top2_margin(p_primary)
    dis, mismatch = _disagreement(p_primary, p_ref)
    score = 0.6 * (1.0 - margin) + 0.4 * dis

    curve: dict[str, list[dict]] = {"random": [], "hard": []}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for strategy in ("random", "hard"):
            primary = _fit_lr(X_init, y_init, PRIMARY_C)
            rng = random.Random(SEED + (1 if strategy == "random" else 2))
            remaining = list(range(len(pool)))
            X_cur, y_cur = X_init, list(y_init)
            zero = _eval_on(vec, primary, splits, labels, f"r0:{strategy}")
            curve[strategy].append({"round": 0, "added": 0, "eval": zero})
            for rnd in range(1, ROUNDS + 1):
                if strategy == "random":
                    chosen = rng.sample(remaining, ROUND_BUDGET)
                else:
                    ranked = sorted(remaining, key=lambda i: (-score[i], i))
                    chosen = ranked[:ROUND_BUDGET]
                chosen_set = set(chosen)
                remaining = [i for i in remaining if i not in chosen_set]
                X_add = vec.transform([pool[i].text for i in chosen])
                y_add = [pool[i].label for i in chosen]
                X_cur = _sparse_concat(X_cur, X_add)
                y_cur = y_cur + y_add
                primary = _fit_lr(X_cur, y_cur, PRIMARY_C)
                ev = _eval_on(vec, primary, splits, labels, f"r{rnd}:{strategy}")
                curve[strategy].append({"round": rnd, "added": rnd * ROUND_BUDGET, "eval": ev})
    convergence_warnings = sum(1 for w in caught if "ConvergenceWarning" in w.category.__name__)

    # 候选清单（只出候选，不回写主集）
    ranked_all = sorted(range(len(pool)), key=lambda i: (-score[i], i))
    candidates = []
    for i in ranked_all[: ROUNDS * ROUND_BUDGET]:
        r = pool[i]
        candidates.append({
            "id": f"hm-v1-{i:06d}",
            "text": r.text,
            "label": r.label,
            "label_name": labels[r.label],
            "source_split": "train",
            "source_line_no": r.line_no,
            "text_md5": hashlib.md5(r.text.encode("utf-8")).hexdigest(),
            "margin": round(float(margin[i]), 6),
            "disagreement": round(float(dis[i]), 6),
            "top1_mismatch": int(mismatch[i]),
            "score": round(float(score[i]), 6),
            "status": "candidate_only",
            "human_review_required": True,
        })
    cand_path = out_root / "candidates.jsonl"
    cand_path.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in candidates) + "\n", encoding="utf-8")

    elapsed = round(time.time() - t0, 1)
    run_id = "hard-mining-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + hashlib.sha256(
        cand_path.read_bytes() + str(SEED).encode()
    ).hexdigest()[:8]
    manifest = {
        "run_id": run_id,
        "code_version": "stage3-hard-mining-r1",
        "seed": SEED,
        "split_version": SPLIT_VERSION,
        "split_artifact_fingerprint": split_manifest["artifact_fingerprint"],
        "benchmark_version": BENCH_VERSION,
        "benchmark_artifact_fingerprint": bench_manifest["artifact_fingerprint"],
        "pool_rows": len(pool),
        "init_train_rows": len(init_rows),
        "round_budget": ROUND_BUDGET,
        "rounds": ROUNDS,
        "vec_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in VEC_CONFIG.items()},
        "primary_c": PRIMARY_C,
        "reference_c": REFERENCE_C,
        "scoring": "0.6*(1 - top1_top2_margin) + 0.4*(0.5*top1_mismatch + 0.5*L1_distance)",
        "eval_sets": list(EVAL_SETS),
        "candidates_file_sha256": sha256_file(cand_path),
        "candidates_rows": len(candidates),
        "refit_max_iter": REFIT_MAX_ITER,
        "convergence_warning_count": convergence_warnings,
        "elapsed_sec": elapsed,
        "curve": curve,
    }
    (out_root / "hard_mining_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    render_report(manifest)
    print(json.dumps({
        "run_id": run_id,
        "elapsed_sec": elapsed,
        "pool_rows": len(pool),
        "init_rows": len(init_rows),
        "test_macro_f1_random": [round(x["eval"]["test"]["macro_f1"], 6) for x in curve["random"]],
        "test_macro_f1_hard": [round(x["eval"]["test"]["macro_f1"], 6) for x in curve["hard"]],
        "boundary_macro_f1_hard": [round(x["eval"]["boundary"]["macro_f1"], 6) for x in curve["hard"]],
        "adversarial_macro_f1_hard": [round(x["eval"]["adversarial"]["macro_f1"], 6) for x in curve["hard"]],
    }, ensure_ascii=False, indent=2))


def render_report(m: dict) -> str:
    lines = [
        "# 阶段 3 · 难例回流与样本效率增益证据",
        "",
        f"- run_id: `{m['run_id']}` ｜ 代码版本: `{m['code_version']}` ｜ 耗时: {m['elapsed_sec']}s ｜ seed: {m['seed']}",
        f"- 切分: `{m['split_version']}`（指纹 `{m['split_artifact_fingerprint']}`）｜ 基准集: `{m['benchmark_version']}`（指纹 `{m['benchmark_artifact_fingerprint']}`）",
        f"- 未标注池: {m['pool_rows']} 条（自 train 分层留出，初始模型未见）；初始训练集: {m['init_train_rows']} 条；每轮增样 {m['round_budget']} 条 × {m['rounds']} 轮",
        f"- 候选清单: `data/hard_mining/v1/candidates.jsonl`（{m['candidates_rows']} 条，SHA256 `{m['candidates_file_sha256']}`），状态 `candidate_only / human_review_required=true`",
        "",
        "## 1. 方法与防泄漏约束",
        "",
        "- 难例打分只用模型信号：主档位 LR(C=4.0) 的 top1-top2 margin 与参考档位 LR(C=0.5) 的分歧（top1 不一致 + 概率 L1 距离），公式为 `0.6*(1-margin) + 0.4*disagreement`。",
        "- 选用双线性档位而非 RF 作分歧源，原因是阶段 1 已实测 RF 存在类别偏置（sports 过预测 2.3 倍、ECE 0.495），避免把模型偏置当作难例信号。",
        "- 未标注池与初始训练集互斥；选择过程**不读取** `test` / `boundary` / `adversarial` 任何标签，评测集全程只读；两组策略使用同一初始训练集、同一向量化器与同一训练配置，每轮独立从头拟合。",
        "- 按设计 D5「只出候选不自动回写标注」，本实验仅在受控实验分支内使用候选标签模拟回流增益，**不改写主集、不改基准集、不宣称线上效果**。",
        "",
        "## 2. 样本效率增益曲线（冻结评测集，统一口径）",
        "",
        "| 增样数 | 随机·test F1 | 难例·test F1 | 增益(pp) | 难例·boundary F1 | 难例·adversarial F1 | 难例·test ECE |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rnd = {x["added"]: x for x in m["curve"]["random"]}
    for h in m["curve"]["hard"]:
        a = h["added"]
        r = rnd[a]
        dt = h["eval"]["test"]["macro_f1"] - r["eval"]["test"]["macro_f1"]
        lines.append(
            f"| {a} | {r['eval']['test']['macro_f1']:.4%} | {h['eval']['test']['macro_f1']:.4%} | {dt*100:+.2f} | "
            f"{h['eval']['boundary']['macro_f1']:.4%} | {h['eval']['adversarial']['macro_f1']:.4%} | {h['eval']['test']['ece']:.6f} |"
        )
    base_h = m["curve"]["hard"][0]["eval"]
    best_h = max(m["curve"]["hard"], key=lambda x: x["eval"]["test"]["macro_f1"])
    best_r = max(m["curve"]["random"], key=lambda x: x["eval"]["test"]["macro_f1"])
    lines += [
        "",
        "## 3. 结论与解读",
        "",
        f"- 难例回流最优 test macro-F1 **{best_h['eval']['test']['macro_f1']:.4%}**（增样 {best_h['added']} 条），随机增样最优 **{best_r['eval']['test']['macro_f1']:.4%}**（增样 {best_r['added']} 条）。",
        f"- 相对零增样基线（test {base_h['test']['macro_f1']:.4%} / boundary {base_h['boundary']['macro_f1']:.4%} / adversarial {base_h['adversarial']['macro_f1']:.4%}），"
        f"难例回流在最优轮的 test 增益 {(best_h['eval']['test']['macro_f1']-base_h['test']['macro_f1'])*100:+.2f}pp。",
        f"- **方法学排障（重要）**：初版采用 `warm_start + max_iter=40` 增量拟合，随机与难例两组均相对零增样异常下降约 3pp；经独立收敛诊断确认为 lbfgs 热启动未收敛伪影，而非样本效应，故改为**每轮从头训练（max_iter={m['refit_max_iter']}，两组策略同口径）**，累计 `ConvergenceWarning` = {m['convergence_warning_count']}。",
        "- **边界与诚实披露**：① 单一种子、单一模型族（线性）、未标注池来自 train，故结论限于「同分布增量标注效率」，不代表对真实全新分布的提升；② 难例高发区可能含原始标注噪音，直接回流有放大噪音风险，因此必须人工复核后再回写；③ 该曲线仅作方向 1 的样本效率证据，不是方向 2 路由策略或上线阈值依据。",
        "",
        "## 4. 复现命令",
        "",
        "```text",
        "cd <PROJECT_ROOT>",
        'python -m textbench.hard_mining',
        "```",
    ]
    text = "\n".join(lines) + "\n"
    (PROJECT_ROOT / "docs" / "reports" / "hard_mining_report.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    main()
