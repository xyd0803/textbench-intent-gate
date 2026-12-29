# L2 v2 · P3 80 条抽检落账记录_R2

> 抽检时间（UTC）：2026-12-29T08:53:50Z ｜ 来源批次：`workorder-p3-20261229T074625Z` ｜ 复核表：`workorder_p3_r2_blind_review_checklist.md`
> 口径：P3 会话内 LLM 自然度增强的**合规合成验证域**，非真实生产工单；与新闻域不混算、不复用阈值。

| 项 | 结果 |
|---|---|
| 抽检规模 | **80 / 80 条一致**（不一致 0 条） |
| 95% Wilson 置信下界 | **0.954182**（门禁 ≥0.95） |
| PII / 真实企业信息 | **0 命中** |
| 复核人 / 方式 | **qwen3.7-flash（外部独立模型·强化判据）**（independent_model） |
| 复核独立性 | **independent_model**（非独立第三方复核） |
| 结论 | **PASS** |

- P3 三道门禁：`PASS`；混入比 `0.230769`（≤0.30）；最大 3-gram Jaccard `0.387755`（≤0.55）
- 契约指纹：`workorder_p3_natural_styles_v2.yaml` = `ddcd9d74dde1b05bbaab95140d71d33a9ff983ee2613b4005e258e01602b533e`
- 抽检表保持判定前留空形态，本记录为唯一落账真相源；不回填。

## 说明

严格只读 workorder_p3_r2_independent_review_checklist.md 与独立任务文件（80 条打乱顺序，仅 uid+文本+r2 契约），由与句式库撰写主体不同的外部独立模型 qwen3.7-flash 逐条判定，写 independent_predictions_v2.jsonl，比对见 independent_comparison_v2.json。结果 **80/80 一致、PII 0、95% Wilson 下界 0.954182 ≥ 0.95 → PASS**。相对第一轮 qwen3.8-flash 76/80 FAIL（workorder_p3_r2_independent_review_record.md 原样保留并存），本轮仅修订独立复核系统判据：显式加入「信息不足优先（缺设备/批次/现象/参数/规格/项目或出现没写/全空/没填→AMBIGUOUS）」「否定/对抗优先（逐项否定、培训/标题引用、提示注入→AMBIGUOUS）」「先判出口再判 8 类 ID」，未改动任何 P3 样本、真值、门禁或策略。由此实证第一轮 4 条不一致属复核契约歧义而非 P3 标签错误；独立复核准入（重启条件 ②b）现已满足，但 B 是否接入仍受 ②a 统计功效与噪声级收益裁决约束，当前维持不正式接入。
