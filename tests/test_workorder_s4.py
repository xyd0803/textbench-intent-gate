"""L2 S4 · 簇级原子切分六项零泄漏与不可变制品测试。"""

from __future__ import annotations

import json
import pytest

from textbench.data import PROJECT_ROOT
from textbench.workorder_split import (
    OUT_DIR,
    SPLITS,
    load_source,
    run_split,
    split_by_cluster,
)


def test_s4_six_zero_leakage_on_frozen_artifacts():
    rows = load_source()
    audit = json.loads((OUT_DIR / "split_audit.json").read_text(encoding="utf-8"))
    manifest = json.loads((OUT_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    assert audit["overall_status"] == manifest["overall_status"] == "PASS"
    assert audit["source_rows"] == len(rows) == 1200
    assert all(v == 0 for v in audit["leakage_audit"].values())
    assert set(audit["leakage_audit"]) == {
        "exact_cross", "near_cross", "template_cross",
        "device_cross", "label_conflict_within", "duplicate_exact",
    }
    assert audit["quarantined_clusters"] == []
    assert sum(manifest["files"][f"{s}.jsonl"]["rows"] for s in (*SPLITS, "quarantine")) == 1200
    assert all(v["sha256"] for v in manifest["files"].values())


def test_s4_every_stratum_covered_in_every_split():
    audit = json.loads((OUT_DIR / "split_audit.json").read_text(encoding="utf-8"))
    strata = set(audit["stratum_by_split"]["train"])
    assert len(strata) == 11
    for s in SPLITS:
        assert set(audit["stratum_by_split"][s]) == strata
    assert (PROJECT_ROOT / "docs" / "reports" / "workorder_split_audit.md").is_file()
    assert audit["calib_sufficient_for_per_class_shift"] is False


def test_s4_split_is_deterministic_and_immutable():
    res = run_split(load_source(), 20261229)
    on_disk = json.loads((OUT_DIR / "split_audit.json").read_text(encoding="utf-8"))
    assert res["overall_status"] == "PASS"
    assert res["split_sizes"] == on_disk["split_sizes"]
    assert res["stratum_by_split"] == on_disk["stratum_by_split"]
    assert res["leakage_audit"] == on_disk["leakage_audit"]
    from textbench.workorder_split import write_artifacts
    with pytest.raises(FileExistsError, match="拒绝覆盖"):
        write_artifacts(res, OUT_DIR)


def test_s4_conflict_cluster_is_quarantined():
    rows = load_source()[:30]
    # 人为制造同簇双标签，验证整簇隔离而非拆簇
    rows[0] = dict(rows[0], label_id="QUAL_DEFECT")
    res = split_by_cluster(rows, 20261229)
    q = res["split_of"]
    assert any(v == "quarantine" for v in q.values())
    assert len(res["quarantined_clusters"]) >= 1
