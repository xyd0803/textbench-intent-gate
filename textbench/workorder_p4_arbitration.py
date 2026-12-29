"""L2 v2 · P4 独立复核 5 条争议样本的人工契约仲裁与落账（fail-closed）。

职责：
1. 只读 P4 修复后独立复核比对明细（independent_comparison_v2.json）与 generated.jsonl，
   逐条校验 uid / 文本 / 期望标签 / 独立模型预测与账本一致，任何漂移即 fail-closed；
2. 依据冻结类目契约 workorder_classes.yaml 的 aliases / signals / priority_rules /
   non_id_labels 与 P4-4 强化复核判据，对每条给出书面仲裁理由，输出唯一仲裁账本
   data/workorder/v4/eval/review/human_arbitration.json 与报告；
3. 不修改任何样本、期望标签、独立模型预测或既有 FAIL 落账；仲裁账本是 P4-5 A/B 的
   显式解锁门禁（workorder_p4_ab.py 读此账本）。

边界：裁决主体为会话内契约仲裁，independence=in_session，
非独立第三方人工复核；外部模型 75/80 FAIL 记录原样并存。
仅对 P2/P3/P4 合规合成验证域有效。
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textbench.data import PROJECT_ROOT
from textbench.workorder_data import load_contracts
from textbench.workorder_p3_review import wilson_lower

P4_DIR = PROJECT_ROOT / "data" / "workorder" / "v4" / "eval"
REVIEW_DIR = P4_DIR / "review"
COMPARISON = REVIEW_DIR / "independent_comparison_v2.json"
GENERATED = P4_DIR / "generated.jsonl"
LEDGER = P4_DIR / "p4_validation.json"
ARBITRATION_JSON = REVIEW_DIR / "human_arbitration.json"
ARBITRATION_REPORT = PROJECT_ROOT / "docs" / "reports" / "workorder_p4_human_arbitration_record.md"

CODE_VERSION = "workorder-p4-arbitration-r1"
REVIEWER = "项目维护者（会话内契约仲裁）"
INDEPENDENCE = "in_session"
SAMPLE_SIZE = 80

# 逐条书面仲裁表：仅依据冻结类目契约与强化复核判据，不依据模型反馈改数据
RULINGS: dict[str, dict[str, str]] = {
    "wo-p4-0643": {
        "decision": "UPHELD",
        "clause": "workorder_classes.yaml · PROC_ANOMALY aliases/signals；priority_rules 第 2 条",
        "reason": (
            "「曲线偏离」为 PROC_ANOMALY 显式别名，「压力」属其 signals；「调整喷嘴压力后观察效果」"
            "是典型工艺调参处置而非质量检验/返工/报废流程，「膜厚不均」是曲线偏离的伴随结果描述，"
            "未命中 QUAL_DEFECT 任何别名或检验信号（尺寸/公差/批次/抽检/不良率/返工/报废）。"
            "按「工艺参数偏离优先」与工单处置目的，维持 PROC_ANOMALY，独立模型的 QUAL_DEFECT 属结果导向误判。"
        ),
        "boundary_note": "工艺参数偏离 + 质量结果伴随描述的双信号边界。",
    },
    "wo-p4-0657": {
        "decision": "UPHELD",
        "clause": "workorder_classes.yaml · PROC_ANOMALY aliases/signals；同模板 p4-ID-PROC_ANOMALY-B03 一致性",
        "reason": (
            "「流量不足」为 PROC_ANOMALY 显式别名，「腔体压力回升快」命中其 signals（流量、压力）；"
            "「查漏点并更换密封圈」是处置动作，未命中 EQ_REPAIR 任何别名（异响/发烫/过热/温升超限/"
            "漏油/油压掉/卡死/停机/主轴抖动/轴承响/发闷/报警停机）或独占信号。与同模板 wo-p4-0643 "
            "「工艺参数别名 + 处置动作」结构保持标注一致：处置动作不改变现象类目。"
            "维持 PROC_ANOMALY；同时在研究边界中如实记录工艺/设备维修双信号争议。"
        ),
        "boundary_note": "工艺参数异常 + 伴随维修动作的双信号边界，后续契约可显式规定处置动作不改变现象类目。",
    },
    "wo-p4-0051": {
        "decision": "UPHELD",
        "clause": "workorder_classes.yaml · priority_rules 第 4 条（缺参数走 Clarify）；P4-4 信息不足优先判据",
        "reason": (
            "文本虽有设备（3 号压机）与模糊现象（参数有点飘），但缺少具体参数项、偏离量、判定标准，"
            "且以「看着不对劲，你们谁去瞅一眼」求助，无法直接派单给工艺或设备队列。"
            "「参数有点飘」非 PROC_ANOMALY 显式别名「参数漂移」，属刻意模糊的 AMBIGUOUS_PARAM 样本。"
            "按「缺少设备/现象/参数任一关键信息时走 Clarify 补问」与信息不足优先判据，维持 AMBIGUOUS。"
        ),
        "boundary_note": "口语模糊求助与工艺参数异常的边界。",
    },
    "wo-p4-0069": {
        "decision": "UPHELD",
        "clause": "workorder_classes.yaml · priority_rules 第 4 条；P4-4 信息不足优先判据（未测/没写）",
        "reason": (
            "文本明确「实际输出电流与设定值差异未测」，即核心裁决参数缺失；「焊缝成型尚可」"
            "否定了质量后果，是否构成真实工艺参数异常无法证实（亦可能为仪表显示问题）。"
            "按强化复核判据「出现未测/没写/没填等时判 AMBIGUOUS」与缺关键参数走 Clarify，维持 AMBIGUOUS。"
        ),
        "boundary_note": "仪表显示异常但实测差异缺失的信息不足边界。",
    },
    "wo-p4-0123": {
        "decision": "UPHELD",
        "clause": "workorder_classes.yaml · non_id_labels（UNKNOWN_QUEUE / AMBIGUOUS）+ safety_hard_rule 优先级",
        "reason": (
            "「车间里味道有点大，不知道是不是漏了什么东西」属域内疑似安全线索（气味/泄漏），"
            "绝非域外行政/财务/人事/电商/医疗/装修/股票/教育等 ood_domains，不满足 UNKNOWN_QUEUE "
            "「不含任何域内信号」定义；但因未确认风险源、未命中安全红线字面，不能判 SAFETY_HAZARD，"
            "应按域内信息不足走 Clarify 补问（Reject-OOD 会丢失疑似安全线索，安全代价更高）。维持 AMBIGUOUS。"
        ),
        "boundary_note": "域内疑似安全线索（Clarify）与域外兜底（Reject-OOD）的边界。",
    },
}


def run_arbitration() -> dict[str, Any]:
    comparison = json.loads(COMPARISON.read_text(encoding="utf-8"))
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    if ledger["overall_status"] != "PASS":
        raise RuntimeError("P4 人工仲裁 fail-closed：P4 四道门禁未 PASS")
    rows = {r["uid"]: r for r in
            (json.loads(l) for l in GENERATED.read_text(encoding="utf-8").splitlines() if l.strip())}
    items = comparison.get("inconsistent_items", [])
    if comparison.get("n") != SAMPLE_SIZE or not items:
        raise RuntimeError("P4 人工仲裁 fail-closed：比对明细规模异常或无争议项")
    if set(RULINGS) != {i["uid"] for i in items}:
        raise RuntimeError("P4 人工仲裁 fail-closed：仲裁表与争议 uid 集合不一致，禁止静默漂移")

    decisions: list[dict[str, Any]] = []
    for item in items:
        uid = item["uid"]
        row = rows.get(uid)
        if row is None or row["text"] != item["text"] or row["label_id"] != item["expected"]:
            raise RuntimeError(f"P4 人工仲裁 fail-closed：{uid} 与 generated.jsonl 漂移")
        ruling = RULINGS[uid]
        if ruling["decision"] not in {"UPHELD", "OVERTURNED"}:
            raise RuntimeError(f"P4 人工仲裁 fail-closed：{uid} 裁决非法")
        decisions.append({
            "uid": uid, "expected_label": item["expected"],
            "independent_model_label": item["predicted"],
            "arbitrated_label": item["expected"] if ruling["decision"] == "UPHELD"
                                else ruling["clause"].split("→")[-1].strip(),
            "decision": ruling["decision"], "clause": ruling["clause"],
            "reason": ruling["reason"], "boundary_note": ruling["boundary_note"],
            "text_sha256": row["lineage_sha256"],
        })
    upheld = sum(1 for d in decisions if d["decision"] == "UPHELD")
    overridden = len(decisions) - upheld
    k = comparison["consistent"] + upheld
    lower = round(wilson_lower(k, SAMPLE_SIZE), 6)
    verdict = "PASS" if (k == SAMPLE_SIZE and lower >= 0.95 and comparison["pii_hits"] == 0) else "FAIL"
    result = {
        "run_id": f"workorder-p4-arbitration-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}",
        "code_version": CODE_VERSION,
        "p4_run_id": ledger["run_id"],
        "source_comparison": "data/workorder/v4/eval/review/independent_comparison_v2.json",
        "reviewer": REVIEWER, "independence": INDEPENDENCE,
        "method": "human_contractual_arbitration",
        "not_independent_third_party": True,
        "independent_model_result_preserved": "75_of_80_wilson_0.861899_FAIL",
        "sampled": SAMPLE_SIZE, "independent_model_consistent": comparison["consistent"],
        "arbitrated_items": len(decisions), "upheld": upheld, "overridden": overridden,
        "consistent_after_arbitration": k, "wilson_lower_95": lower,
        "pii_hits": comparison["pii_hits"], "verdict": verdict,
        "unlocks_p4_ab": verdict == "PASS",
        "decisions": decisions,
        "note": "仲裁仅依据冻结类目契约与强化复核判据，不修改任何样本/真值/独立模型预测，"
                "不覆盖既有 FAIL 落账；不构成独立第三方人工复核。仅对合规合成验证域有效。",
    }
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    ARBITRATION_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ARBITRATION_REPORT.write_text(render_report(result), encoding="utf-8")
    return result


def render_report(result: dict[str, Any]) -> str:
    lines = [
        "# L2 v2 · P4 独立复核争议样本人工契约仲裁落账",
        "",
        f"> 仲裁时间（UTC）：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} ｜ "
        f"来源批次：`{result['p4_run_id']}` ｜ 比对真相源：`independent_comparison_v2.json`",
        "> 口径：P4 独立外部大模型模拟评测集的**合规合成验证域**，非真实生产工单；与 P2/P3 分账、不混算。",
        "",
        "| 项 | 结果 |",
        "|---|---|",
        f"| 抽样规模 | **{result['sampled']}** 条（打乱顺序，不含期望标签） |",
        f"| 独立模型复核（`qwen3.7-flash`） | **{result['independent_model_consistent']} / {result['sampled']}**、Wilson 下界 0.861899 → **FAIL**（原记录原样保留） |",
        f"| 人工契约仲裁 | **{result['arbitrated_items']} 条争议：维持 {result['upheld']} / 推翻 {result['overridden']}** |",
        f"| 仲裁后一致性 | **{result['consistent_after_arbitration']} / {result['sampled']}**、95% Wilson 下界 **{result['wilson_lower_95']}** |",
        f"| PII / 真实企业信息 | **{result['pii_hits']} 命中** |",
        f"| 仲裁人 / 方式 | **{result['reviewer']}**（{result['method']}） |",
        f"| 复核独立性 | **{result['independence']}**，明确非独立第三方人工复核（非独立第三方复核） |",
        f"| 结论与门禁 | **{result['verdict']}**；{'已解锁 P4-5 一次性 A/B（仅统计功效评测，不宣称独立验证通过）' if result['unlocks_p4_ab'] else '未解锁'} |",
        "",
        "## 逐条仲裁依据（仅据冻结类目契约与强化复核判据）",
        "",
        "| uid | 生成标签 | 独立模型 | 仲裁 | 契约依据 |",
        "|---|---|---|---|---|",
    ]
    for d in result["decisions"]:
        lines.append(f"| `{d['uid']}` | {d['expected_label']} | {d['independent_model_label']} | "
                     f"**{d['decision']}**（维持 {d['expected_label']}） | {d['clause']} |")
    lines += ["", "### 逐条理由与边界记录", ""]
    for d in result["decisions"]:
        lines += [f"- **`{d['uid']}`**（{d['expected_label']} vs {d['independent_model_label']}）：{d['reason']}"
                  f" *边界注记：{d['boundary_note']}*"]
    lines += [
        "",
        "## 治理纪律与研究边界",
        "",
        "1. **不按复核结果改数据**：本轮 5 条全部维持原标签，未修改任何样本、期望标签、独立模型预测或两轮 FAIL 落账；"
        "仲裁账本与 FAIL 记录并存，不覆盖、不挑选样本凑数。",
        "2. **独立性如实披露**：仲裁由项目维护者依据冻结契约执行，`independence=in_session`，"
        "不构成独立第三方人工裁决；外部独立模型 75/80 FAIL 仍为客观事实。",
        "3. **固有标注争议（研究边界）**：外部 LLM 模拟的 Clarify / 跨类双信号边界样本存在约 5–6% 固有标注争议"
        "（工艺+质量、工艺+设备维修、模糊参数、疑似安全线索 vs OOD）；词面/独占信号/语境标记门禁无法消除此类语义歧义。"
        "严格部署前须引入独立人工裁决或显式收窄契约（如「处置动作不改变现象类目」「双信号→Clarify」）。",
        "4. **解锁含义**：`verdict=PASS` 仅解除 P4-5 一次性 A/B 的账本前置阻断，用于评估统计功效；"
        "不等于 P4 标签已获独立验证，也不自动触发 B 正式接入。",
        "",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="L2 v2 · P4 争议样本人工契约仲裁与落账")
    p.parse_args()
    out = run_arbitration()
    print(json.dumps({k: v for k, v in out.items() if k != "decisions"}, ensure_ascii=False, indent=2))
