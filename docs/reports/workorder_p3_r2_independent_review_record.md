# L2 v2 · P3 80 条抽检落账记录_R2

> 抽检时间（UTC）：2026-12-29T08:31:31Z ｜ 来源批次：`workorder-p3-20261229T074625Z` ｜ 复核表：`workorder_p3_r2_blind_review_checklist.md`
> 口径：P3 会话内 LLM 自然度增强的**合规合成验证域**，非真实生产工单；与新闻域不混算、不复用阈值。

| 项 | 结果 |
|---|---|
| 抽检规模 | **76 / 80 条一致**（不一致 4 条） |
| 95% Wilson 置信下界 | **0.878377**（门禁 ≥0.95） |
| PII / 真实企业信息 | **0 命中** |
| 复核人 / 方式 | **qwen3.8-flash（外部独立模型盲审）**（independent_model） |
| 复核独立性 | **independent_model**（非独立第三方复核） |
| 结论 | **FAIL（95% Wilson 下界 <0.95，禁止放宽门禁凑数）** |

- P3 三道门禁：`PASS`；混入比 `0.230769`（≤0.30）；最大 3-gram Jaccard `0.387755`（≤0.55）
- 契约指纹：`workorder_p3_natural_styles_v2.yaml` = `ddcd9d74dde1b05bbaab95140d71d33a9ff983ee2613b4005e258e01602b533e`
- 抽检表保持判定前留空形态，本记录为唯一落账真相源；不回填。

## 说明

严格只读 workorder_p3_r2_independent_review_checklist.md 与独立任务文件 data/workorder/v3/p3_r2/review/independent_tasks.json（80 条按固定种子打乱，仅 uid+文本+r2 契约，不含期望标签/抽检表/既有盲审预测），由外部独立模型 qwen3.8-flash 分 4 批逐条判定并写 independent_predictions.jsonl，比对明细见 independent_comparison.json。结果 **76/80 一致、PII 0、95% Wilson 下界 0.878377 < 0.95 → FAIL**，不放宽门禁、不回改真值、不挑选样本凑数；既有 in_session_blind 80/80 记录原样保留，但其确认偏差风险由此得到实证。4 条不一致全部集中在 Clarify/Adversarial 层：wo-p3-0595（否定陷阱仅问申领流程→误判 SPARE_CONSUMABLE）、wo-p3-0529（想安排保养但设备与项目全缺→误判 MAINT_ROUTINE）、wo-p3-0511（批号与检验结果全缺→误判 QUAL_DEFECT）、wo-p3-0589（逐项否定故障/质量/安全仅确认点检记录→误判 MAINT_ROUTINE）。根因：独立模型按关键词字面归类，未执行「信息不足→Clarify」与「否定/对抗诱导→AMBIGUOUS」契约。结论：r2 独立复核准入（重启条件 ②b）未满足，B 不接入裁决进一步加强；后续须在外部复核提示词/契约中显式强化信息充足性与否定语境判据后重审，或由独立人工复核。
