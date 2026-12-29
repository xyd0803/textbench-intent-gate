"""L2 S3 · 1200 条 P2 合成、80 条留空抽检表与 P3 方案只读冻结制品测试。"""

from __future__ import annotations

import json
import re
import yaml
import pytest

from textbench.data import PROJECT_ROOT
from textbench.human_review import wilson_lower
from textbench.workorder_data import load_contracts
from textbench.workorder_review import (
    FULL_JSONL,
    OUT_MD,
    OUT_RECORD,
    SAMPLE_SIZE,
    STRATUM_QUOTAS,
    collect_checklist_rows,
    load_full_rows,
    render_record,
)
from textbench.workorder_synth import FULL_OUT_DIR, generate_full, run_gates


def test_s3_full_generation_and_three_gates():
    rows = generate_full()
    gates = run_gates(rows, "full")
    assert len(rows) == 1200
    assert gates["overall_status"] == "PASS" and gates["go_no_go"] == "GO"
    assert all(gates[k]["status"] == "PASS"
               for k in ("gate_1_consistency", "gate_2_collision", "gate_3_distribution"))
    g1, g2, g3 = gates["gate_1_consistency"], gates["gate_2_collision"], gates["gate_3_distribution"]
    assert g1["pii_hits"] == 0 and g1["schema_errors"] == 0
    assert g2["internal_exact_duplicates"] == 0 and g2["near_cross_cluster"] == 0
    assert g2["news_exact_collisions"] == 0 and g2["news_max_3gram_jaccard"] <= 0.55
    assert g3["tier_counts"] == {"id": 840, "ood": 180, "clarify": 120, "adversarial": 60}
    assert 3 <= g3["cluster_size_min"] <= g3["cluster_size_max"] <= 12
    assert g3["clusters"] == 105


def test_s3_full_artifact_matches_ledger():
    rows = load_full_rows()
    ledger = json.loads((FULL_OUT_DIR / "full_validation.json").read_text(encoding="utf-8"))
    assert rows == generate_full()
    assert ledger["overall_status"] == "PASS"
    assert ledger["gate_1_consistency"]["rows"] == len(rows) == 1200
    assert (PROJECT_ROOT / "docs" / "reports" / "workorder_full_validation.md").is_file()


def test_s3_checklist_is_stratified_and_blank():
    sampled = collect_checklist_rows(load_full_rows())
    assert len(sampled) == SAMPLE_SIZE == 80
    assert len({r["uid"] for r in sampled}) == 80
    text = OUT_MD.read_text(encoding="utf-8")
    table_rows = [l for l in text.splitlines() if "`wo-full-" in l]
    assert len(table_rows) == 80
    for line in table_rows:
        cols = [c.strip() for c in line.strip("|").split("|")]
        assert len(cols) == 10
        assert cols[6] == "" and cols[7] == "" and cols[8] == "" and cols[9] == ""
    assert sum(STRATUM_QUOTAS.values()) == 80
    assert round(wilson_lower(80, 80), 4) == 0.9542


def test_p3_is_design_only_and_contracts_unchanged():
    design = (PROJECT_ROOT / "docs" / "13_P3_工单自然度增强方案.md").read_text(encoding="utf-8")
    for token in ["contains_corpus_text: false", "标签锁定", "≤360", "三道门禁",
                  "断点续跑", "五模型轮换", "A/B 对照", "不放宽门禁"]:
        assert token in design, f"P3 方案缺少: {token}"
    assert "本轮未调用任何外部大模型" in design
    _, _, _, fp = load_contracts()
    assert len(fp["contracts"]) == 7  # v1 四份 + v2 模板簇 + v2 成本矩阵
    ext = yaml.safe_load((PROJECT_ROOT / "configs" / "workorder_synth_templates_full.yaml").read_text(encoding="utf-8"))
    assert sum(ext["full_id_quotas"].values()) == 840
    assert len(ext["clusters"]) == 41
    assert re.search(r"TEXTBENCH_LLM_TOKEN", design)


def test_s3_human_review_record_matches_confirmation():
    text, summary = render_record(k=80, n=80, pii_hits=0, reviewer="复核人A", independence="in_session")
    assert summary["verdict"] == "PASS"
    assert summary["wilson_lower_95"] == 0.954182
    assert summary["consistent"] == 80 and summary["pii_hits"] == 0
    assert "会话内确认" in text and "复核人A" in text
    on_disk = OUT_RECORD.read_text(encoding="utf-8")
    assert "80 / 80 条一致" in on_disk and "0.954182" in on_disk
    assert "会话内确认" in on_disk and "复核人A" in on_disk
    assert "workorder-full-20261229T011528Z" in on_disk


def test_s3_review_record_fails_closed_on_missing_or_unsafe_inputs():
    with pytest.raises(ValueError, match="复核人标识不得为空"):
        render_record(k=80, n=80, pii_hits=0, reviewer="  ", independence="in_session")
    with pytest.raises(ValueError, match="一致条数越界"):
        render_record(k=81, n=80, pii_hits=0, reviewer="复核人A", independence="in_session")
    _, bad_pii = render_record(k=80, n=80, pii_hits=1, reviewer="复核人A", independence="in_session")
    assert bad_pii["verdict"].startswith("FAIL")
    _, low = render_record(k=79, n=80, pii_hits=0, reviewer="复核人A", independence="in_session")
    assert low["verdict"].startswith("FAIL")
