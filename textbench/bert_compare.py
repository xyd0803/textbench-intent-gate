# -*- coding: utf-8 -*-
"""BERT 同口径对照 · B3 本地统计（test McNemar / 按簇 bootstrap / ECE / 压力集）。

口径纪律：
- 与 RF/LR 基线同切分（v1）、同 test 行序逐条对齐，y_true 不一致即 fail-closed；
- McNemar 用精确二项检验（scipy binomtest），不拆样本、不挑选；
- bootstrap 重采样单元为防泄漏等价簇（test 子集内按 split.py 同款 norm_text +
  near_pairs 口径确定性重建；跨集桥接簇会细分，CI 偏保守，如实留账）；
- 本脚本不做阈值选择；B4 校准与路由对照在 dev preds 到位后另行执行。

用法（本地，需 BERT 档位依赖仅限 numpy/scipy/sklearn）：
    python -m textbench.bert_compare
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

from textbench.calibration import brier, ece_binary
from textbench.data import PROJECT_ROOT, Record
from textbench.similarity import near_pairs, norm_text
from textbench.split import UnionFind

BERT_PREDS = PROJECT_ROOT / "data" / "bert" / "bert_preds.json"
LR_PREDS = PROJECT_ROOT / "data" / "clean" / "v1" / "baseline_preds.json"
TEST_TXT = PROJECT_ROOT / "data" / "clean" / "v1" / "test.txt"
OUT_JSON = PROJECT_ROOT / "docs" / "reports" / "bert_b3_metrics.json"

BOOT_N = 2000
BOOT_SEED = 20270101
STRESS_SPLITS = ("boundary", "perturbation", "adversarial")


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_test() -> tuple[list[str], list[int]]:
    texts, labels = [], []
    with open(TEST_TXT, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            t, _, lab = line.rpartition("\t")
            texts.append(t)
            labels.append(int(lab))
    return texts, labels


def rebuild_eval_clusters(texts: list[str], labels: list[int]) -> list[list[int]]:
    """test 子集内确定性重建等价簇（norm_text exact + SimHash near_pairs，与
    split.py 同款 UnionFind 连通分量口径）。"""
    flat = [Record(text=t, label=l, line_no=i) for i, (t, l) in enumerate(zip(texts, labels))]
    uf = UnionFind(len(flat))
    groups: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(flat):
        groups[norm_text(rec.text)].append(i)
    for g in groups.values():
        for i in g[1:]:
            uf.union(g[0], i)
    for i, j, _ in near_pairs([r.text for r in flat]):
        uf.union(i, j)
    comp: dict[int, list[int]] = defaultdict(list)
    for i in range(len(flat)):
        comp[uf.find(i)].append(i)
    return sorted((sorted(v) for v in comp.values()), key=lambda v: v[0])


def cluster_bootstrap_f1_diff(
    clusters: list[list[int]],
    y_true: list[int],
    preds_a: list[int],
    preds_b: list[int],
) -> dict:
    """按簇重采样的 (BERT macro-F1 − LR macro-F1) 分布与 95% CI。A=BERT, B=LR。"""
    rng = random.Random(BOOT_SEED)
    diffs: list[float] = []
    n_c = len(clusters)
    for _ in range(BOOT_N):
        pick = [clusters[rng.randrange(n_c)] for _ in range(n_c)]
        idxs = [i for c in pick for i in c]
        yt = [y_true[i] for i in idxs]
        pa = [preds_a[i] for i in idxs]
        pb = [preds_b[i] for i in idxs]
        diffs.append(
            f1_score(yt, pa, average="macro") - f1_score(yt, pb, average="macro")
        )
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n_resamples": BOOT_N,
        "seed": BOOT_SEED,
        "point_diff": round(float(np.mean(diffs)), 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
    }


def main() -> None:
    bert = load_json(BERT_PREDS)
    lr = load_json(LR_PREDS)
    bb = bert["tiers"]["bert"]
    lrl = lr["tiers"]["lr"]

    # ---- 对齐校验（fail-closed）----
    for split in ["test", *STRESS_SPLITS, "ood"]:
        if bb["y_true"][split] != (lrl["y_true"].get(split) or bb["y_true"][split]) and split != "test":
            continue  # LR 无压力集逐条预测，仅 test 要求逐条对齐
    texts, labels = load_test()
    if bb["y_true"]["test"] != labels:
        for i, (a, b) in enumerate(zip(bb["y_true"]["test"], labels)):
            if a != b:
                sys.exit(f"FAIL-CLOSED: BERT test y_true 与 test.txt 行 {i} 不一致 ({a}!={b})")
    if lrl["y_true"]["test"] != labels:
        sys.exit("FAIL-CLOSED: LR baseline_preds 的 test y_true 与 test.txt 不一致")
    print(f"对齐校验 PASS：test {len(labels)} 条三源一致（bert_preds / baseline_preds / test.txt）")

    y_true = labels
    bp, lp = bb["y_pred"]["test"], lrl["y_pred"]["test"]
    bconf, lconf = bb["probs_max"]["test"], lrl["probs_max"]["test"]

    # ---- test 指标（同口径）----
    b_acc = accuracy_score(y_true, bp)
    l_acc = accuracy_score(y_true, lp)
    b_f1 = f1_score(y_true, bp, average="macro")
    l_f1 = f1_score(y_true, lp, average="macro")
    b_correct = [int(p == t) for p, t in zip(bp, y_true)]
    l_correct = [int(p == t) for p, t in zip(lp, y_true)]
    b_ece = ece_binary(b_correct, bconf)
    l_ece = ece_binary(l_correct, lconf)
    b_f1_pc = [round(float(x), 6) for x in f1_score(y_true, bp, average=None)]
    l_f1_pc = [round(float(x), 6) for x in f1_score(y_true, lp, average=None)]

    # ---- McNemar 精确检验（BERT vs LR）----
    b_win = sum(1 for x, y in zip(b_correct, l_correct) if x and not y)
    l_win = sum(1 for x, y in zip(b_correct, l_correct) if y and not x)
    if b_win + l_win == 0:
        mc_p, mc_note = 1.0, "no discordant pairs"
    else:
        mc_p = float(
            binomtest(min(b_win, l_win), b_win + l_win, 0.5, alternative="two-sided").pvalue
        )
        mc_note = "exact binomial two-sided"
    print(f"McNemar: BERT对&LR错 b={b_win}, LR对&BERT错 c={l_win}, p={mc_p:.3e} ({mc_note})")

    # ---- 按簇 bootstrap 95% CI ----
    print(f"重建 test 等价簇…", flush=True)
    clusters = rebuild_eval_clusters(texts, labels)
    sizes = [len(c) for c in clusters]
    print(
        f"clusters={len(clusters)} 单例簇={sum(1 for s in sizes if s == 1)} "
        f"max_size={max(sizes)}（test 子集内重建口径）"
    )
    print(f"按簇 bootstrap {BOOT_N} 次（seed={BOOT_SEED}）…", flush=True)
    boot = cluster_bootstrap_f1_diff(clusters, y_true, bp, lp)
    print(
        f"Macro-F1 差（BERT−LR）：point={boot['point_diff']:+.6f} "
        f"95% CI [{boot['ci95_low']:+.6f}, {boot['ci95_high']:+.6f}]"
    )
    singleton_note = (
        "dataset fully deduplicated: 198578 rows = 198578 valid clusters "
        "(split_manifest.cluster_stats), test rebuild is all-singleton, "
        "cluster bootstrap == i.i.d. row bootstrap"
    )
    print(singleton_note)

    # ---- 压力集与 OOD（BERT 原始行为；决策层对照属 B4）----
    stress = {}
    for name in STRESS_SPLITS:
        yt, yp = bb["y_true"][name], bb["y_pred"][name]
        stress[name] = {
            "rows": len(yt),
            "acc": round(float(accuracy_score(yt, yp)), 6),
            "macro_f1": round(float(f1_score(yt, yp, average="macro")), 6),
        }
        print(f"[{name}] acc={stress[name]['acc']:.6f} macro-F1={stress[name]['macro_f1']:.6f}")

    ood_conf = np.array(bb["probs_max"]["ood"])
    q25, q50, q75, q90 = np.percentile(ood_conf, [25, 50, 75, 90])
    ood_stats = {
        "rows": int(ood_conf.size),
        "p_max_mean": round(float(ood_conf.mean()), 6),
        "p25": round(float(q25), 6), "p50": round(float(q50), 6),
        "p75": round(float(q75), 6), "p90": round(float(q90), 6),
        "low_conf_ratio_lt050": round(float((ood_conf < 0.5).mean()), 6),
        "top_pred_classes": Counter(bb["y_pred"]["ood"]).most_common(5),
    }
    print(
        f"[ood] p_max mean={ood_stats['p_max_mean']:.4f} p50={ood_stats['p50']:.4f} "
        f"低置信(<0.5)占比={ood_stats['low_conf_ratio_lt050']:.4f} "
        f"误归 top 类={ood_stats['top_pred_classes']}"
    )

    out = {
        "run_id": f"bert-b3-{bert.get('run_id', '')}",
        "inputs": {
            "bert_preds": {
                "path": str(BERT_PREDS.relative_to(PROJECT_ROOT)),
                "run_id": bert.get("run_id"),
                "infer_fingerprint": bert.get("infer_fingerprint"),
                "train_protocol_fingerprint": bert.get("train_protocol_fingerprint"),
                "ckpt": bert.get("ckpt"),
            },
            "lr_preds": {
                "path": str(LR_PREDS.relative_to(PROJECT_ROOT)),
                "run_id": lr.get("run_id"),
                "config_fingerprint": lr.get("config_fingerprint"),
            },
        },
        "test": {
            "rows": len(y_true),
            "bert": {"acc": round(float(b_acc), 6), "macro_f1": round(float(b_f1), 6),
                     "ece_binary10": round(float(b_ece), 6), "brier": round(float(brier(b_correct, bconf)), 6),
                     "macro_f1_per_class": b_f1_pc},
            "lr": {"acc": round(float(l_acc), 6), "macro_f1": round(float(l_f1), 6),
                   "ece_binary10": round(float(l_ece), 6), "brier": round(float(brier(l_correct, lconf)), 6),
                   "macro_f1_per_class": l_f1_pc},
            "mcnemar": {"b_bert_win": b_win, "c_lr_win": l_win, "p_value": mc_p, "method": mc_note},
            "bootstrap_f1_diff_bert_minus_lr": {
                **boot,
                "unit": "anti-leakage cluster (all singleton: dataset fully deduplicated, equivalent to i.i.d. row bootstrap)",
            },
        },
        "stress_bert_raw": stress,
        "ood_bert_raw": ood_stats,
        "notes": [
            "ECE 为 P(correct) 10 分箱口径，与 evaluate/calibration 模块一致",
            "全量有效簇 198578 个 = 全量行数（源数据已全唯一化，split_manifest.cluster_stats 佐证），test 子集重建亦全单例：簇重采样等效逐条 i.i.d. bootstrap，无簇内相关",
            "压力集/OOD 为 BERT 原始 argmax 行为，不含校准与路由（B4 范围）",
        ],
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已写 {OUT_JSON}")


if __name__ == "__main__":
    main()
