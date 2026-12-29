"""M2 · 外部草稿受控接入（promote）门禁实现。

接入条件（外部 LLM 草稿）：三道门禁 PASS + 人工抽检一致率 ≥95% + 显式 ACL 授权。
任一不满足即 fail-closed，不复制、不产出数据卡；通过则复制到 data/llm_accepted/v1/
并生成带指纹的 manifest 与入库数据卡。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textbench.data import PROJECT_ROOT, sha256_file
from textbench.llm_pipeline import AccessPolicy, VERSION, GovernanceError, external_output_paths

ACCEPTED_ROOT = PROJECT_ROOT / "data" / "llm_accepted" / VERSION
RECORD_PATH = PROJECT_ROOT / "docs" / "reports" / "external_human_review_record.md"
DATA_CARD_PATH = PROJECT_ROOT / "docs" / "reports" / "llm_accepted_data_card.md"


def parse_review_consistency(path: Path = RECORD_PATH) -> dict[str, Any]:
    """从抽检落账记录解析一致率与复核人；缺证据即 fail-closed。"""
    if not path.is_file():
        raise GovernanceError(f"人工抽检记录缺失 fail-closed: {path}")
    text = path.read_text(encoding="utf-8")
    m = re.search(r"一致率 \*\*([\d.]+)%\*\*", text)
    if not m:
        raise GovernanceError("人工抽检记录缺少一致率字段 fail-closed")
    reviewer = re.search(r"复核人：`([^`]+)`", text)
    return {"consistency_rate": float(m.group(1)) / 100.0,
            "reviewer": reviewer.group(1) if reviewer else None}


def render_data_card(manifest: dict[str, Any], stats: dict[str, Any]) -> str:
    s = stats
    return "\n".join([
        "# M2 · 外部 LLM 已接入草稿数据卡",
        "",
        f"- 数据版本：`llm_accepted/{manifest['version']}` ｜ promote run：`{manifest['promote_run_id']}`",
        f"- 接入时间：{manifest['promoted_at']} ｜ 复核人：`{manifest['reviewer']}`",
        f"- 源文件：`data/llm_external/v1/accepted_draft.jsonl`（SHA256 `{manifest['source_sha256']}`）",
        f"- 接入产物：`data/llm_accepted/{manifest['version']}/accepted.jsonl`（SHA256 `{manifest['artifact_sha256']}`，**{manifest['rows']} 条**）",
        f"- 模型：`{manifest['model']}` ｜ 三道门禁：`{manifest['validation_status']}` ｜ 人工抽检：`{manifest['consistency_rate']:.2%}`",
        "",
        "## 门禁指标（promote 时冻结）",
        "",
        "- 一致性：16 字段齐全、标签合法、规则信号命中 / OOD 域内信号零命中、PII 零命中、指纹自洽。",
        f"- 去重与碰撞：内部精确/SimHash≤3 重复 0；与真实主集及四类基准集碰撞 0（隔离原因分布 `{s.get('quarantine_reasons')}`）。",
        f"- 分布合理性：边界集 10 类占比均衡 `{s.get('class_share_pass')}`（{s.get('class_shares')}）；"
        f"OOD 域覆盖 `{s.get('ood_domains')}`；最大字符 3-gram Jaccard `{s.get('max_3gram_jaccard')}`。",
        "",
        "## 使用边界",
        "",
        "- 本数据为外部 LLM 在规则 schema 与分布约束下生成的受控草稿，经三道门禁与人工抽检后接入；不含真实语料出域，不含 PII。",
        "- 当前 OOD 样本为模型生成，仍非真实世界域外分布；结论须标注「外部 LLM 合成」。",
        "- 后续扩量或模型轮换须重新走同一门禁与抽检流程，禁止放宽阈值凑数量。",
        "",
    ])


def promote_external(*, accepted_root: Path = ACCEPTED_ROOT,
                     data_card_path: Path = DATA_CARD_PATH,
                     record_path: Path = RECORD_PATH) -> dict[str, Any]:
    src_root, _ = external_output_paths(True)
    report_file = src_root / "validation_report.json"
    if not report_file.is_file():
        raise GovernanceError(f"三道门禁报告缺失 fail-closed: {report_file}")
    report = json.loads(report_file.read_text(encoding="utf-8"))
    review = parse_review_consistency(record_path)
    policy = AccessPolicy(src_root)
    ok, reason = policy.check_promote(report, review)
    if not ok:  # check_promote 已记 DENY 审计日志
        raise GovernanceError(f"promote 被拒 fail-closed: {reason}")

    source_file = src_root / "accepted_draft.jsonl"
    accepted_root.mkdir(parents=True, exist_ok=True)
    dst = accepted_root / "accepted.jsonl"
    shutil.copyfile(source_file, dst)
    manifest = {
        "version": accepted_root.name,
        "promote_run_id": "promote-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "promoted_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_sha256": sha256_file(source_file),
        "artifact_sha256": sha256_file(dst),
        "rows": sum(1 for l in dst.read_text(encoding="utf-8").splitlines() if l.strip()),
        "validation_status": report["stats"]["status"],
        "validation_run_id": report["run_id"],
        "consistency_rate": review["consistency_rate"],
        "reviewer": review["reviewer"] or os.environ.get("TEXTBENCH_LLM_REVIEWER", "anonymous"),
        "model": report.get("model"),
        "contains_text": False,
    }
    (accepted_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    data_card_path.write_text(render_data_card(manifest, report["stats"]), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M2 外部草稿受控接入")
    parser.add_argument("--version", default="v1", help="接入版本目录名，默认 v1；升级用 v2 保留历史")
    args = parser.parse_args(argv)
    root = PROJECT_ROOT / "data" / "llm_accepted" / args.version
    card = DATA_CARD_PATH if args.version == "v1" else DATA_CARD_PATH.with_name(
        f"llm_accepted_data_card_{args.version}.md")
    print(json.dumps(promote_external(accepted_root=root, data_card_path=card),
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
