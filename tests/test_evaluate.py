"""统一评测口径测试：macro-F1、ECE、拒识指标。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from textbench.evaluate import evaluate, expected_calibration_error

LABELS = ["a", "b"]


def test_macro_f1_and_confusion():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 1, 1]
    r = evaluate(y_true, y_pred, LABELS, "unit:id")
    assert r["accuracy"] == 0.75
    assert abs(r["macro_f1"] - (2 / 3 + 0.8) / 2) < 1e-6
    assert r["top_confusions"][0] == {"true": "a", "pred": "b", "count": 1}


def test_ece_and_rejection_metrics():
    probs = [[0.9, 0.1], [0.8, 0.2], [0.9, 0.1]]
    assert abs(expected_calibration_error([0, 0, 0], probs, n_bins=10) - 0.1333333333333333) < 1e-9
    assert expected_calibration_error([0, 0], [[1.0, 0.0], [1.0, 0.0]], n_bins=10) == 0.0
    y_true = [0, 0, -1, -1]
    y_pred = [0, -1, -1, 0]
    r = evaluate(y_true, y_pred, LABELS, "unit:rej")
    assert r["rejection"]["accept_id"] == 0.5
    assert r["rejection"]["reject_ood"] == 0.5
    assert r["rejection"]["os_harmonic"] == 0.5
    assert r["rejection"]["false_reject_rate"] == 0.5
    assert r["rejection"]["false_accept_rate"] == 0.5
