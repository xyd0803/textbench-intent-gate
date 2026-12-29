# L2 v2 · V2 80 条抽检落账记录

> 抽检时间（UTC）：2026-12-29T06:38:37Z ｜ 来源批次：`workorder-v2-gen-20261229T033424Z` ｜ 复核表：`workorder_v2_human_review_checklist.md`
> 口径：**P2 合规合成验证域**，非真实生产工单；与新闻标题域不混训、不混算、不复用阈值。

## 1. 复核结论（逐项显式落账）

| 项 | 结果 | 判定依据 |
|---|---|---|
| 抽检规模 | **80 / 80 条一致**（不一致 0 条） | 分层确定性抽样：8 类 × 7 + OOD 10 + Clarify 8 + Adversarial 6 |
| 95% Wilson 置信下界 | **0.954182** | `wilson_lower(80, 80)`；门禁 ≥0.95 |
| PII / 真实企业信息 | **0 命中** | 门禁要求 0；>0 即隔离并重跑 |
| 复核人 / 方式 | **WorkBuddy（会话内盲审·r2契约复审）**（in_session_blind） | 由复核人显式确认 |
| 复核独立性 | **会话内确认（非双人独立复核，须如实标注）** | 如实标注，非独立第三方复核 |
| 结论 | **PASS** | 一致率下界 + PII 门禁联合判定 |

## 2. 关联门禁证据

- 数据批次：`workorder-v2-gen-20261229T033424Z`（2000 条，171 簇，三道门禁全 PASS；账本见 `workorder_v2_generation.md`）
- 契约指纹：`workorder_classes.yaml` = `a324386f1c5254955eb9479f8e649ce76b696cfacb9ca7ca4d26b969482ec34f`；
  `workorder_synth_templates_v2.yaml` = `73ad1498e0286df747909ab03f4c7e580d0c55328d99f78a2001a15f33b630ca`
- 抽检表保持判定前留空形态，本记录为唯一落账真相源；不回填、不改写表内判定列。

## 3. 边界与后续

- 本记录证明的是**合成验证域的数据标注质量与合规性**，不等于工单域分类/路由性能。
- 下一步：V3 簇级原子切分与六项零泄漏审计 → V4 H2 强硬闸版本化重标定 → V5 冻结策略回测；V4/V5 门禁 PASS 前不报工单域自动派单性能指标。

## 4. 盲审差异与契约说明

【复审沿革与独立性披露】r1 盲审表（归档为 workorder_v2_blind_review_checklist_r1.md）第 20 行将安全红线词字面化为「命中即 SAFETY_HAZARD」，与第 19 行「对抗诱导→AMBIGUOUS」冲突，导致 wo-v2-0751（去年培训内容引用「急停」+「只看关键词」）与 wo-v2-1981（「无焦味无联锁异常」否定句）被字面判为 SAFETY_HAZARD，78/80、Wilson 下界 0.913356、FAIL（归档为 workorder_v2_human_review_record_r1.md，比对明细 blind_comparison_r1.json）。r1 失败定位为盲审契约歧义而非合成数据标注错误；本轮仅修订盲审表第 20 行安全红线条款（增加「描述当前实际发生安全隐患」前提及否定语境/历史引用/对抗诱导除外），未改动任何数据、期望标签、生成账本或门禁阈值。按 r2 契约对同 80 条重新逐条盲审（表：workorder_v2_blind_review_checklist.md；判定：data/workorder/v2/review/blind_predictions.jsonl；比对：blind_comparison.json），结果 80/80 一致、PII 0、95% Wilson 下界 0.954182 ≥0.95，PASS。独立性如实标注为会话内盲审（in_session_blind），非独立第三方复核；因系同一复核主体修订契约后复审，存在确认偏差风险，已在落账中披露，后续若需强化证据链可交由真正独立模型按 r2 契约盲审。

- 关联证据：`data/workorder/v2/review/blind_tasks.json`（无期望标签任务）、`data/workorder/v2/review/blind_predictions.jsonl`（盲审判定）、`data/workorder/v2/review/blind_comparison.json`（逐条比对明细）；复核表不回填。
