"""L2 v2 · V3 簇级原子切分与六项零泄漏审计（不可变制品）。

职责：
1. 前置 fail-closed：V1 三道门禁 PASS、V2 抽检落账 PASS、五份契约指纹一致；
2. 以 exact + SimHash64(<=3) + template_id / device_group 的 Union-Find 等价簇为原子单位；
3. 按 stratum 分层确定性分配 55/20/10/7.5/7.5（train/dev_calib/dev_holdout/test/stress），
   对 8 个 ID 类保证 dev_calib >=3 簇以满足每类 calib >=30 的契约要求（只从 train 借簇，不拆簇）；
4. 独立复用 audit_cluster_leakage 做六项零泄漏门禁，任一 >0 即 FAIL；
5. 写入 data/workorder/v2/split/ 与 SHA256 清单，不覆盖历史。

边界：不做训练、校准或回测；不触碰 test/stress；不改动 v1 与新闻域冻结资产。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from textbench.data import PROJECT_ROOT, sha256_file
from textbench.workorder_data import load_contracts
from textbench.workorder_split import (
    SPLITS,
    load_source,
    run_split,
    write_artifacts,
)

SOURCE_JSONL = PROJECT_ROOT / "data" / "workorder" / "v2" / "generated" / "workorders.jsonl"
V2_LEDGER = SOURCE_JSONL.parent / "v2_validation.json"
REVIEW_RECORD = PROJECT_ROOT / "docs" / "reports" / "workorder_v2_human_review_record.md"
OUT_DIR = PROJECT_ROOT / "data" / "workorder" / "v2" / "split"
CODE_VERSION = "workorder-v2-split-r1"
SEED_V2 = 20261230
# 目标行数 1100/400/200/150/150（2000 条），簇粒度 11–12，按簇原子近似
RATIOS_V2 = (0.55, 0.20, 0.10, 0.075, 0.075)
MIN_CALIB_CLUSTERS_PER_ID_CLASS = 3  # 3 簇 × 11 = 33 >= 30（契约 min_calib_per_class）


def preflight() -> dict[str, Any]:
    """V3 前置门禁：上游账本、抽检落账、五份契约指纹全部一致才放行。"""
    if not V2_LEDGER.is_file() or not REVIEW_RECORD.is_file():
        raise RuntimeError("V3 fail-closed：缺少 V1 生成账本或 V2 抽检落账记录")
    ledger = json.loads(V2_LEDGER.read_text(encoding="utf-8"))
    if ledger.get("overall_status") != "PASS" or ledger.get("go_no_go") != "GO":
        raise RuntimeError("V3 fail-closed：V1 三道门禁未 PASS")
    rec = REVIEW_RECORD.read_text(encoding="utf-8")
    if "| 结论 | **PASS**" not in rec or "80 / 80 条一致" not in rec:
        raise RuntimeError("V3 fail-closed：V2 抽检落账未 PASS")
    classes, cost, _, fp = load_contracts()
    actual = {name: sha256_file(PROJECT_ROOT / "configs" / name)
              for name in ledger["contract_fingerprints"]}
    if actual != ledger["contract_fingerprints"]:
        raise RuntimeError("V3 fail-closed：契约指纹与 V1 生成时不一致")
    # 版本化契约：主登记可追加新契约，但已登记的历史契约指纹必须逐项一致
    if any(fp["contracts"].get(k) != v for k, v in actual.items()):
        raise RuntimeError("V3 fail-closed：V1 生成时的契约指纹与主登记不一致")
    min_calib = cost["threshold_shift"]["min_calib_per_class"]
    if MIN_CALIB_CLUSTERS_PER_ID_CLASS * 11 < min_calib:
        raise RuntimeError("V3 fail-closed：最小校准簇数无法保证每类 calib 下限")
    return {"v1_run_id": ledger["run_id"], "source_rows": ledger["gate_1_consistency"]["rows"],
            "review_verdict": "PASS (80/80, Wilson 0.954182)",
            "contract_fingerprints": actual, "min_calib_per_class": min_calib}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="L2 v2 V3 · 簇级原子切分与六项零泄漏审计")
    p.add_argument("--seed", type=int, default=SEED_V2)
    p.add_argument("--out", type=str, default=str(OUT_DIR))
    args = p.parse_args(argv)
    pre = preflight()
    classes, _, _, _ = load_contracts()
    min_calib_clusters = {c["id"]: MIN_CALIB_CLUSTERS_PER_ID_CLASS for c in classes["classes"]}
    rows = load_source(SOURCE_JSONL)
    result = run_split(rows, seed=args.seed, ratios=RATIOS_V2,
                       min_calib_clusters=min_calib_clusters)
    result["code_version"] = CODE_VERSION
    result["preflight"] = pre
    result["min_calib_clusters_per_id_class"] = min_calib_clusters
    # 每类 calib 达标属于硬闸，未达标即 fail-closed，不放宽
    if not result["calib_sufficient_for_per_class_shift"]:
        result["overall_status"] = "FAIL"
    out_dir = Path(args.out)
    if result["overall_status"] == "PASS":
        manifest = write_artifacts(result, out_dir)
    else:
        manifest = {"overall_status": "FAIL", "files": {}}
    print(json.dumps({
        "run_id": result["run_id"], "code_version": result["code_version"],
        "overall_status": result["overall_status"], "preflight": pre["v1_run_id"],
        "split_sizes": result["split_sizes"], "cluster_by_split": result["cluster_by_split"],
        "dev_calib_per_class": result["dev_calib_per_class"],
        "calib_sufficient_for_per_class_shift": result["calib_sufficient_for_per_class_shift"],
        "leakage_audit": result["leakage_audit"],
        "quarantined_clusters": result["quarantined_clusters"],
        "manifest": str(out_dir / "split_manifest.json"), "files": manifest["files"],
    }, ensure_ascii=False, indent=2))
    return 0 if result["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
