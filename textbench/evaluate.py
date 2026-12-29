"""D4 统一评测口径（只看不改，指标可按集/类/混淆对/档位拆解）。

职责：统一计算 macro-F1、per-class、混淆对、ECE、拒识指标（Accept-ID/Reject-OOD/OS）。
边界：不参与训练与决策；不修改任何基准集；禁止在测试集上调阈值（方向 2 硬约束）。
"""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict

OOD_LABEL = -1


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def expected_calibration_error(y_true: list[int], probs: list[list[float]], n_bins: int = 10) -> float:
    """按最大预测概率分箱的 ECE；仅域内样本参与。"""
    buckets: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for y, p in zip(y_true, probs):
        if y == OOD_LABEL or not p:
            continue
        conf = max(p)
        idx = min(n_bins - 1, int(conf * n_bins))
        buckets[idx].append((conf, int(p.index(conf) == y)))
    total = sum(len(b) for b in buckets)
    if not total:
        return 0.0
    return sum(
        len(b) / total * abs(sum(c for c, _ in b) / len(b) - sum(ok for _, ok in b) / len(b))
        for b in buckets if b
    )


def evaluate(
    y_true: list[int],
    y_pred: list[int],
    labels: list[str],
    dataset: str,
    probs: list[list[float]] | None = None,
    confidence: list[float] | None = None,
) -> dict:
    """统一口径评测；域内 10 类与 OOD(-1) 严格分列。"""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true 与 y_pred 长度不一致")
    id_pairs = [(t, p) for t, p in zip(y_true, y_pred) if t != OOD_LABEL]
    ps: list[float] = []
    rs: list[float] = []
    fs: list[float] = []
    per_class: dict[str, dict] = {}
    for idx, name in enumerate(labels):
        tp = sum(1 for t, p in id_pairs if t == idx and p == idx)
        fp = sum(1 for t, p in id_pairs if t != idx and p == idx)
        fn = sum(1 for t, p in id_pairs if t == idx and p != idx)
        p, r, f = prf(tp, fp, fn)
        ps.append(p); rs.append(r); fs.append(f)
        per_class[name] = {"precision": round(p, 6), "recall": round(r, 6), "f1": round(f, 6), "support": tp + fn}
    acc = sum(1 for t, p in id_pairs if t == p) / len(id_pairs) if id_pairs else 0.0
    macro_f1 = sum(fs) / len(fs) if fs else 0.0
    supports = [v["support"] for v in per_class.values()]
    weighted_f1 = sum(f * s for f, s in zip(fs, supports)) / sum(supports) if sum(supports) else 0.0

    conf_counts: dict[tuple[int, int], int] = defaultdict(int)
    for t, p in id_pairs:
        if t != p:
            conf_counts[(t, p)] += 1
    top_confusions = [
        {"true": labels[t], "pred": labels[p], "count": c}
        for (t, p), c in sorted(conf_counts.items(), key=lambda x: -x[1])[:15]
    ]

    out: dict = {
        "dataset": dataset,
        "rows": len(y_true),
        "id_rows": len(id_pairs),
        "ood_rows": len(y_true) - len(id_pairs),
        "accuracy": round(acc, 6),
        "macro_f1": round(macro_f1, 6),
        "macro_precision": round(sum(ps) / len(ps), 6) if ps else 0.0,
        "macro_recall": round(sum(rs) / len(rs), 6) if rs else 0.0,
        "weighted_f1": round(weighted_f1, 6),
        "per_class": per_class,
        "top_confusions": top_confusions,
    }
    if probs is not None:
        out["ece"] = round(expected_calibration_error(y_true, probs), 6)
        out["mean_max_prob"] = round(
            sum(max(p) for y, p in zip(y_true, probs) if y != OOD_LABEL and p) / len(id_pairs), 6
        ) if id_pairs else None
    if confidence is not None:
        out["mean_confidence"] = round(sum(confidence) / len(confidence), 6) if confidence else None

    # 拒识指标（P9 一等公民）：仅在存在 OOD 样本或显式拒识时统计
    has_ood = out["ood_rows"] > 0 or any(p == OOD_LABEL for p in y_pred)
    if has_ood:
        id_correct_accept = sum(1 for t, p in id_pairs if t == p)
        id_false_reject = sum(1 for t, p in id_pairs if p == OOD_LABEL)
        ood_rows = [(t, p) for t, p in zip(y_true, y_pred) if t == OOD_LABEL]
        ood_correct_reject = sum(1 for t, p in ood_rows if p == OOD_LABEL)
        accept_id = id_correct_accept / len(id_pairs) if id_pairs else 0.0
        reject_ood = ood_correct_reject / len(ood_rows) if ood_rows else 0.0
        os_score = 2 * accept_id * reject_ood / (accept_id + reject_ood) if (accept_id + reject_ood) else 0.0
        out["rejection"] = {
            "accept_id": round(accept_id, 6),
            "reject_ood": round(reject_ood, 6),
            "os_harmonic": round(os_score, 6),
            "false_reject_rate": round(id_false_reject / len(id_pairs), 6) if id_pairs else 0.0,
            "false_accept_rate": round((len(ood_rows) - ood_correct_reject) / len(ood_rows), 6) if ood_rows else 0.0,
            "ood_rows": len(ood_rows),
        }
    return out


def summary_table(results: list[dict]) -> str:
    lines = [
        "| 数据集 | 行数 | ID 行数 | OOD 行数 | Accuracy | Macro-F1 | ECE | Accept-ID | Reject-OOD | OS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        rej = r.get("rejection", {})
        lines.append(
            f"| {r['dataset']} | {r['rows']} | {r['id_rows']} | {r['ood_rows']} | "
            f"{r['accuracy']:.4%} | {r['macro_f1']:.4%} | "
            f"{r.get('ece', '-')} | {rej.get('accept_id', '-')} | {rej.get('reject_ood', '-')} | {rej.get('os_harmonic', '-')} |"
        )
    return "\n".join(lines)


def save_results(results: list[dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
