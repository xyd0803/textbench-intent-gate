# L2 v2 · P4 独立外部大模型模拟评测集：生成、隔离修复与独立复核

> 契约：`configs/workorder_p4_sim_eval.yaml`（version `1.0`，SHA256 `59f8b9f2...6727f`），独立指纹清单 `configs/workorder_p4_contract_fingerprints.json`（锚定基线 7 份清单 `1522227d...331556`）
> 生成模型：`qwen3.8-flash`（网关 `<LLM_ENDPOINT>`，关闭 thinking）；独立复核模型：`qwen3.7-flash`（强化判据）
> 口径：**P4 = 独立扩展评测集，全落 eval 侧、train_rows=0**；与 P2/P3 分账，不适用「≤30% 混入比」；仍属合规合成验证域，非真实生产工单。

## 1. 执行总览

| 阶段 | 结果 |
|---|---|
| P4-0 凭据 preflight | PASS（外部模型可用；thinking 默认开启导致 20 条批次 reasoning 超 `max_tokens`，改用 `enable_thinking: false` 后 20 条仅 504 completion tokens） |
| P4-1 契约冻结 | 1200 条分层配额（ID 8×100=800 / OOD 200 / Clarify 150 / Adv 50），71 批 × ≤20 条 |
| P4-2 生成 | 1200 条全部产出，主模型 `qwen3.8-flash` 159,475 tokens（预算 900,000，未触发 `qwen3.7-flash` 备用切换） |
| P4-3 四道门禁 | **PASS**（G1 一致性 / G2 碰撞 / G3 分布 / G4 独立性与合规；最大 3-gram Jaccard **0.375** ≤0.55） |
| P4-4 独立抽检（首轮） | **76/80、Wilson 0.878377 → FAIL**（`workorder_p4_independent_review_record.md`） |
| P4-4 定向隔离修复 | 规范化 162 条数字设备编号 + 隔离 128 条（`quarantined_rows.jsonl` 可追溯）+ 补生成 128 条，18,854 tokens；四道门禁再次 **PASS**（`workorder-p4-20261229T091205Z`） |
| P4-4 独立抽检（修复后） | **75/80、Wilson 0.861899 → FAIL**（`workorder_p4_independent_review_v2_record.md`） |
| P4-4 争议样本人工契约仲裁 | **PASS**（5/5 维持、0 条改数据 → 80/80、Wilson 0.954182，`independence=in_session`，两轮 FAIL 并存）：`workorder_p4_human_arbitration_record.md` |
| P4-5 A/B 一次性评测 | **已解锁并执行一次**：`KEEP_A_NO_ADOPTION`（1680 条，误派变差、预注册判据双不达标，`workorder_p4_ab_comparison.md`） |

## 2. 首轮与修复后暴露的真实缺陷

**首轮 76/80 FAIL 的 4 条**（均被定向修复）：
- `wo-p4-1191`：KEYWORD_MISLEAD 文本无明确误导结构，标签漂移为 METROLOGY；
- `wo-p4-0771`：FACILITY_UTILITY 混入「消防栓无水 / 备用电源」安全隐患，按安全优先应判 SAFETY_HAZARD；
- `wo-p4-1091`：NEGATION 否定不彻底，仍命中「光栅遮挡」安全红线；
- `wo-p4-1127`：AMBIGUOUS 含明确「主轴温度高」现象，且设备编号 `CNC-05` 偏离合成占位符规范。

**定向修复措施**（`textbench/workorder_p4_repair.py`）：
1. 合成占位符规范化：177 条数字编号（如 `CNC-05`）确定性还原为 `CNC-XXXX / EQ-XXXX / LINE-XX`，162 条通过复验、不引入重复；
2. 强化生成器校验：非 ID 层禁止 ID 类别名（KEYWORD_MISLEAD 豁免但强制「标题/横幅/复盘/培训」等语境标记）、FACILITY_UTILITY 禁止安全红线词、NEGATION 强制否定标记、全局禁止数字设备编号；
3. 剩余 128 条违规行隔离留痕并按分层配额补生成，不放宽门禁。

## 3. 修复后仍 FAIL 的 5 条（固有语义边界争议）

| uid | 期望 | 独立复核 | 文本要点 |
|---|---|---|---|
| `wo-p4-0643` | PROC_ANOMALY | QUAL_DEFECT | 曲线偏离 + 膜厚不均（工艺/质量双信号） |
| `wo-p4-0657` | PROC_ANOMALY | EQ_REPAIR | 流量不足 + 更换密封圈（工艺/设备/备件双信号） |
| `wo-p4-0051` | AMBIGUOUS | PROC_ANOMALY | 「参数有点飘」缺具体项 |
| `wo-p4-0069` | AMBIGUOUS | PROC_ANOMALY | 电流显示异常但差异未测 |
| `wo-p4-0123` | AMBIGUOUS | UNKNOWN_QUEUE | 「味道有点大，不知道是不是漏了什么」域内证据模糊 |

按纪律**不再依据独立复核结果继续修改数据**（避免过拟合复核模型、避免挑选样本凑 80/80），不放宽门禁；5 条转由版本化人工契约仲裁逐条给出契约依据（5/5 维持、0 条改动、80/80 Wilson 0.954182，`independence=in_session` 非第三方），作为硬前置解锁 P4-5 一次性 A/B（见 `workorder_p4_human_arbitration_record.md`、`workorder_p4_ab_comparison.md`）。

## 4. 工程发现与结论

1. **外部模型模拟 Clarify / 跨类边界样本存在约 5–6% 固有标注争议**：即使词面/独占信号/语境标记全部通过门禁，双信号与刻意模糊文本仍无法在独立模型间稳定一致；这类样本作为严格评测集须引入**独立人工裁决**或进一步收窄契约（如明确「双信号→Clarify」优先级）。
2. **r2 独立复核的对照结论**：P3 r2 在强化复核判据下由 `qwen3.7-flash` 复核 **80/80 PASS**（`workorder_p3_r2_independent_review_v2_record.md`），说明「信息不足优先 / 否定对抗优先」契约显式化后，既有 600 条标签一致性可靠；P4 新生成的边界样本则仍未过这一门槛。
3. **B 接入裁决不变且已获更大样本确认**：`KEEP_FROZEN_A_NO_VERSIONED_B_ADOPTION` 继续有效；P4 把评测集扩至 1680 条后，B 的 ID 准确率虽 +1.9983pp，但接受档内误派率变差（1.8299%→1.9958%）、代价改善 2 < 门槛 5 且 95% 下界 −26.99928，按先定后评裁决 `KEEP_A_NO_ADOPTION`——排除了「只是 480 条样本不足」的解释。

## 5. 边界

- 全部产物位于 `data/workorder/v4/eval/`，按 Q4 白名单不入库；`quarantined_rows.jsonl` 与两轮独立复核预测/比对/落账记录完整留痕。
- 仅对 P2/P3/P4 合规合成验证域有效；真实生产工单须 L3 授权后独立重标定，不报真实上线指标。
