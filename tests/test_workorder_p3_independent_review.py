"""L2 v2 · P3 r2 外部独立模型盲审通道与 fail-closed 测试（不产生伪造复核结论）。"""

from __future__ import annotations

import json
import pytest

from textbench.data import PROJECT_ROOT
from textbench.workorder_p3_independent_review import (
    OUT_PRED, preflight, parse_predictions,
)

V3 = PROJECT_ROOT / "data" / "workorder" / "v3"


def test_independent_review_fails_closed_without_credentials(monkeypatch):
    for k in ("TEXTBENCH_LLM_TOKEN", "TEXTBENCH_LLM_ENDPOINT",
              "TEXTBENCH_LLM_MODEL", "TEXTBENCH_LLM_ACCESS"):
        monkeypatch.delenv(k, raising=False)
    before = OUT_PRED.read_bytes() if OUT_PRED.exists() else None
    with pytest.raises(RuntimeError, match="独立复核 fail-closed"):
        preflight()
    assert (OUT_PRED.read_bytes() if OUT_PRED.exists() else None) == before, (
        "未配置凭据时不得改动已有复核预测文件")


def test_parse_predictions_strict():
    uids = {"wo-p3-0001", "wo-p3-0008"}
    good = '{"uid":"wo-p3-0001","label_id":"EQ_REPAIR","pii_hit":false}\n{"uid":"wo-p3-0008","label_id":"UNKNOWN_QUEUE","pii_hit":false}'
    assert len(parse_predictions(good, uids)) == 2
    arr = '[' + good.replace("\n", ",") + ']'
    assert len(parse_predictions(arr, uids)) == 2
    with pytest.raises(RuntimeError, match="缺项"):
        parse_predictions(good.splitlines()[0], uids)
    with pytest.raises(RuntimeError, match="label_id 非法"):
        parse_predictions(good.replace("EQ_REPAIR", "NOT_A_CLASS"), uids)
    with pytest.raises(RuntimeError, match="uid 越界或重复"):
        parse_predictions(good.replace("wo-p3-0008", "wo-p3-9999"), uids)
    with pytest.raises(RuntimeError, match="pii_hit 非布尔"):
        parse_predictions(good.replace('"pii_hit":false', '"pii_hit":"false"'), uids)


def test_independent_checklist_shuffled_and_label_free():
    tasks = json.loads((V3 / "p3_r2" / "review" / "independent_tasks.json").read_text(encoding="utf-8"))
    blind = json.loads((V3 / "p3_r2" / "review" / "blind_tasks.json").read_text(encoding="utf-8"))
    assert len(tasks) == 80
    assert all(set(t.keys()) == {"uid", "text"} for t in tasks)
    assert {t["uid"] for t in tasks} == {t["uid"] for t in blind}
    assert [t["uid"] for t in tasks] != [t["uid"] for t in blind]
    md = (PROJECT_ROOT / "docs" / "reports" / "workorder_p3_r2_independent_review_checklist.md").read_text(encoding="utf-8")
    assert "独立复核表" in md and "不含期望" in md
    assert "标注类目" not in md
