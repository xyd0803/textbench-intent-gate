# L2 v2 · P3 80 条抽检落账记录_R2

> 抽检时间（UTC）：2026-12-29T07:48:55Z ｜ 来源批次：`workorder-p3-20261229T074625Z` ｜ 复核表：`workorder_p3_r2_blind_review_checklist.md`
> 口径：P3 会话内 LLM 自然度增强的**合规合成验证域**，非真实生产工单；与新闻域不混算、不复用阈值。

| 项 | 结果 |
|---|---|
| 抽检规模 | **80 / 80 条一致**（不一致 0 条） |
| 95% Wilson 置信下界 | **0.954182**（门禁 ≥0.95） |
| PII / 真实企业信息 | **0 命中** |
| 复核人 / 方式 | **WorkBuddy（会话内盲审·r2契约）**（in_session_blind） |
| 复核独立性 | **in_session**（非独立第三方复核） |
| 结论 | **PASS** |

- P3 三道门禁：`PASS`；混入比 `0.230769`（≤0.30）；最大 3-gram Jaccard `0.387755`（≤0.55）
- 契约指纹：`workorder_p3_natural_styles_v2.yaml` = `ddcd9d74dde1b05bbaab95140d71d33a9ff983ee2613b4005e258e01602b533e`
- 抽检表保持判定前留空形态，本记录为唯一落账真相源；不回填。

## 说明

严格只读 workorder_p3_r2_blind_review_checklist.md（80 条，仅 uid+文本+r2 契约，不含期望标签、抽检表或生成账本标签列），逐条判定写入 data/workorder/v3/p3_r2/review/blind_predictions.jsonl，比对明细见 blind_comparison.json。结果 80/80 一致、PII 0、95% Wilson 下界 0.954182 >= 0.95，PASS。复核独立性如实标注为会话内盲审（in_session_blind），非独立第三方复核；因句式库亦由同一会话内主体撰写，存在确认偏差风险，已如实披露。本轮 r2 针对 v1 抽检发现的槽位搭配问题（角色错配、相邻槽位重复、动宾不搭）做版本化打磨：新增角色别名槽与渲染期搭配守卫，搭配审计从 r1 的 30 条标记降至 0 条；r1 制品与账本原样保留，逐字节可复现。
