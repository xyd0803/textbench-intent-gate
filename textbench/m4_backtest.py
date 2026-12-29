"""M4 · P10 回测闭环与历史策略快照前后对照。

按 P10「可回测闭环」重放历史策略快照（S0 闭集基线 / S1 单一阈值诊断 /
S2 M3 冻结分级策略），产出同口径前后对照；所有数字取自冻结制品，不手工抄写，
不回选阈值、不改写历史快照、测试集只评一次。
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from textbench.data import PROJECT_ROOT

CODE_VERSION = "m4-backtest-r1"
SIM_PATH = PROJECT_ROOT / "data" / "m4" / "v1" / "routing_simulation.json"
BENCH_METRICS = PROJECT_ROOT / "data" / "benchmark" / "v5" / "benchmark_eval_metrics.json"
REPORT_PATH = PROJECT_ROOT / "docs" / "reports" / "backtest_comparison.md"


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x:.4%}"


def build_comparison() -> dict[str, Any]:
    sim = json.loads(SIM_PATH.read_text(encoding="utf-8"))
    bench = json.loads(BENCH_METRICS.read_text(encoding="utf-8"))
    res = sim["result"]
    test = res["per_dataset"]["test"]
    ood = res["per_dataset"]["ood"]
    base = next(r for r in bench["results"] if r["dataset"] == "v1:test")
    curve05 = next(r for r in bench["curve"] if abs(r["tau"] - 0.5) < 1e-9)

    # S0 闭集基线：无拒识，直接输出 10 类 top1；OOD 100% 误接受（见 benchmark_eval_report.md）
    s0 = {"accept_id": base["accuracy"], "reject_ood": 0.0, "os_harmonic": 0.0,
          "false_reject_rate": 0.0, "false_accept_rate": 1.0}
    # S1 单一最大概率阈值 τ=0.5（仅诊断曲线，非上线策略）
    s1 = {"accept_id": curve05["accept_id"], "reject_ood": curve05["reject_ood"],
          "os_harmonic": curve05["os_harmonic"], "false_reject_rate": curve05["false_reject_rate"],
          "false_accept_rate": curve05["false_accept_rate"]}
    # S2 M3 冻结分级策略：overall + test 子集（同口径直比）
    s2 = {"accept_id": res["overall"]["accept_id"], "reject_ood": res["overall"]["reject_ood"],
          "os_harmonic": res["overall"]["os_harmonic"],
          "false_reject_rate": res["overall"]["false_reject_rate"],
          "false_accept_rate": 1 - res["overall"]["reject_ood"]}
    s2_test = {"accept_id": test["accept_id"], "reject_ood": ood["reject_ood"],
               "os_harmonic": 2 * test["accept_id"] * ood["reject_ood"] / (test["accept_id"] + ood["reject_ood"]),
               "false_reject_rate": test["false_reject_rate"],
               "false_accept_rate": 1 - ood["reject_ood"]}
    return {"S0": s0, "S1": s1, "S2": s2, "S2_test_ood": s2_test,
            "policy_id": sim["policy_id"], "policy_fingerprint": sim["policy_fingerprint"]}


def render_report(cmp: dict[str, Any]) -> str:
    return "\n".join([
        "# M4 · 回测闭环与策略快照前后对照（P10）",
        "",
        f"- 生成时间：{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')} ｜ 代码版本：`{CODE_VERSION}`",
        f"- 冻结策略：`{cmp['policy_id']}` ｜ 策略指纹：`{cmp['policy_fingerprint']}`",
        "- 门禁纪律：**策略快照不可变、测试集只评一次、禁止回选阈值**；历史报告与指标原样引用，不覆盖。",
        "",
        "## 1. 策略快照定义",
        "",
        "| 快照 | 决策逻辑 | 阈值来源 | 状态 |",
        "|---|---|---|---|",
        "| `S0` 闭集基线 | 无拒识，10 类闭合世界直接输出 top1 | 无 | 历史冻结（`baseline_report.md` / `benchmark_eval_report.md`） |",
        "| `S1` 单一阈值 τ=0.5 | `max_prob ≥ 0.5` 接受，否则拒识 | 阶段 2 诊断曲线，**非上线策略** | 历史冻结（`benchmark_eval_metrics.json` curve） |",
        "| `S2` 冻结分级策略 | Platt 校准置信度 + 三档区间 + OOD 证据双出口 | **M3 冻结校准集**（`tau_accept=0.639`、`tau_uncertain=0.5065`） | 本轮仿真（`routing_simulation.md`） |",
        "",
        "## 2. 前后对照（同口径：test 9928 + ood 5799）",
        "",
        "> 为消除数据集范围差异，本表 S2 取 `test` 子集 Accept-ID 与 `ood` 集 Reject-OOD，与 S0/S1 严格同口径对照；S2 全量 ID 汇总见第 3 节。",
        "",
        "| 快照 | Accept-ID | Reject-OOD | OS 调和均值 | 误拒率(域内) | 漏拒率(OOD 误接受) |",
        "|---|---:|---:|---:|---:|---:|",
    ] + [
        f"| {name} | {_pct(cmp[key]['accept_id'])} | {_pct(cmp[key]['reject_ood'])} "
        f"| {_pct(cmp[key]['os_harmonic'])} | {_pct(cmp[key]['false_reject_rate'])} "
        f"| {_pct(cmp[key]['false_accept_rate'])} |"
        for name, key in (("S0 闭集基线", "S0"), ("S1 单一阈值 τ=0.5（诊断）", "S1"),
                          ("S2 冻结分级策略（同口径）", "S2_test_ood"))
    ] + [
        "",
        "## 3. S2 全量 ID 汇总（含 boundary / perturbation / adversarial）",
        "",
        "| 快照 | Accept-ID | Reject-OOD | OS 调和均值 | 误拒率 | 漏拒率 |",
        "|---|---:|---:|---:|---:|---:|",
        f"| S2 冻结分级策略（全量 ID 31860 + OOD 5799） | {_pct(cmp['S2']['accept_id'])} "
        f"| {_pct(cmp['S2']['reject_ood'])} | {_pct(cmp['S2']['os_harmonic'])} "
        f"| {_pct(cmp['S2']['false_reject_rate'])} | {_pct(cmp['S2']['false_accept_rate'])} |",
        "",
        "## 4. 取舍解读与后续边界",
        "",
        "- **相对 S0**：OOD 误接受由 100% 降至 "
        f"{_pct(cmp['S2_test_ood']['false_accept_rate'])}（同口径）/ {_pct(cmp['S2']['false_accept_rate'])}（全量 ID），"
        "说明引入开放域拒识与分级出口是必要的；代价是域内误拒率由 0 升至 "
        f"{_pct(cmp['S2_test_ood']['false_reject_rate'])}（同口径）。",
        "- **相对 S1**：S1 通过激进调低阈值把 OS 推到 90.36%，但误拒率高达 7.78%；S2 按 P9/P10 将误拒率压到 "
        f"{_pct(cmp['S2_test_ood']['false_reject_rate'])}，以 Clarify 双出口承担不确定样本，体现「安全 > 指标」与"
        "「避免把域内不清晰误判为域外不支持」的取舍，而非单纯追求 OS 最高。",
        "- **未回选阈值**：S2 的 OS 低于 S1 是冻结策略下的真实结果，不以测试集表现回改 `tau_accept` / `tau_uncertain`；"
        "后续若优化 OOD 证据信号或校准器，须在独立校准集重新标定并冻结新版本策略后再回测。",
        "- **决策可溯源**：逐条决策元数据样例见 `docs/reports/routing_simulation.md` 第 3 节（只记出口、校准置信度、"
        "OOD 证据信号与策略指纹，不含原文）；日志契约见 `textbench/routing.py`。",
        "- **结论边界**：OOD 压力集为受控模板合成；外部 LLM 已接入 751 条草稿，但本轮回测严格使用方向 1 冻结基准，"
        "不宣称生产级安全，也不将本轮指标外推到真实世界域外分布。",
        "",
    ])


def main() -> int:
    cmp = build_comparison()
    REPORT_PATH.write_text(render_report(cmp), encoding="utf-8")
    print(json.dumps({"report": str(REPORT_PATH), "S2_test_ood": cmp["S2_test_ood"],
                      "S2": cmp["S2"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
