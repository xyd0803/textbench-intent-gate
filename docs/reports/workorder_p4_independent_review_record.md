# L2 v2 · P3 80 条抽检落账记录

> 抽检时间（UTC）：2026-12-29T09:02:56Z ｜ 来源批次：`workorder-p4-20261229T085906Z` ｜ 复核表：`workorder_p3_blind_review_checklist.md`
> 口径：P3 会话内 LLM 自然度增强的**合规合成验证域**，非真实生产工单；与新闻域不混算、不复用阈值。

| 项 | 结果 |
|---|---|
| 抽检规模 | **76 / 80 条一致**（不一致 4 条） |
| 95% Wilson 置信下界 | **0.878377**（门禁 ≥0.95） |
| PII / 真实企业信息 | **0 命中** |
| 复核人 / 方式 | **qwen3.7-flash（外部独立模型·强化判据）**（independent_model） |
| 复核独立性 | **independent_model**（非独立第三方复核） |
| 结论 | **FAIL（95% Wilson 下界 <0.95，禁止放宽门禁凑数）** |

- 门禁：`PASS`；全量 eval 侧独立簇；最大 3-gram Jaccard `0.375`（≤0.55）
- 契约指纹：`workorder_p4_sim_eval.yaml` = `59f8b9f2a2908a946286da2de762387408e5ac25f253ddc53d4d633ac6d6727f`
- 抽检表保持判定前留空形态，本记录为唯一落账真相源；不回填。

## 说明

严格只读 workorder_p4_independent_review_checklist.md 与打乱顺序的独立任务文件（80 条，仅 uid+文本+P4 契约），由与生成模型 qwen3.8-flash 不同的外部独立模型 qwen3.7-flash 逐条判定，写 independent_predictions.jsonl，比对见 independent_comparison.json。结果 **76/80 一致、PII 0、95% Wilson 下界 0.878377 < 0.95 → FAIL**，不放宽门禁；P4-5 A/B 评测不得启动，须定向隔离修复后重跑抽检。4 条不一致：wo-p4-1191（KEYWORD_MISLEAD 文本无明确误导结构→应 METROLOGY）、wo-p4-0771（FACILITY_UTILITY 混入消防栓无水/备用电源安全隐患→按安全优先应 SAFETY_HAZARD）、wo-p4-1091（NEGATION 否定不彻底仍命中光栅遮挡）、wo-p4-1127（AMBIGUOUS 含明确主轴温度高现象且设备编号 CNC-05 偏离合成占位符规范）。根因是 P4 生成校验器对非 ID 层独占信号、安全红线误混入与合成编号格式缺少守卫；按纪律先修生成器与违规行，再复跑门禁与独立复核。
