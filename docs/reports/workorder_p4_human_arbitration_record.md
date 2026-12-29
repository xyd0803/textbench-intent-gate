# L2 v2 · P4 独立复核争议样本人工契约仲裁落账

> 仲裁时间（UTC）：2026-12-29T09:21:43Z ｜ 来源批次：`workorder-p4-20261229T091205Z` ｜ 比对真相源：`independent_comparison_v2.json`
> 口径：P4 独立外部大模型模拟评测集的**合规合成验证域**，非真实生产工单；与 P2/P3 分账、不混算。

| 项 | 结果 |
|---|---|
| 抽样规模 | **80** 条（打乱顺序，不含期望标签） |
| 独立模型复核（`qwen3.7-flash`） | **75 / 80**、Wilson 下界 0.861899 → **FAIL**（原记录原样保留） |
| 人工契约仲裁 | **5 条争议：维持 5 / 推翻 0** |
| 仲裁后一致性 | **80 / 80**、95% Wilson 下界 **0.954182** |
| PII / 真实企业信息 | **0 命中** |
| 仲裁人 / 方式 | **项目维护者（会话内契约仲裁）**（human_contractual_arbitration） |
| 复核独立性 | **in_session**，明确非独立第三方人工复核（非独立第三方复核） |
| 结论与门禁 | **PASS**；已解锁 P4-5 一次性 A/B（仅统计功效评测，不宣称独立验证通过） |

## 逐条仲裁依据（仅据冻结类目契约与强化复核判据）

| uid | 生成标签 | 独立模型 | 仲裁 | 契约依据 |
|---|---|---|---|---|
| `wo-p4-0643` | PROC_ANOMALY | QUAL_DEFECT | **UPHELD**（维持 PROC_ANOMALY） | workorder_classes.yaml · PROC_ANOMALY aliases/signals；priority_rules 第 2 条 |
| `wo-p4-0051` | AMBIGUOUS | PROC_ANOMALY | **UPHELD**（维持 AMBIGUOUS） | workorder_classes.yaml · priority_rules 第 4 条（缺参数走 Clarify）；P4-4 信息不足优先判据 |
| `wo-p4-0069` | AMBIGUOUS | PROC_ANOMALY | **UPHELD**（维持 AMBIGUOUS） | workorder_classes.yaml · priority_rules 第 4 条；P4-4 信息不足优先判据（未测/没写） |
| `wo-p4-0657` | PROC_ANOMALY | EQ_REPAIR | **UPHELD**（维持 PROC_ANOMALY） | workorder_classes.yaml · PROC_ANOMALY aliases/signals；同模板 p4-ID-PROC_ANOMALY-B03 一致性 |
| `wo-p4-0123` | AMBIGUOUS | UNKNOWN_QUEUE | **UPHELD**（维持 AMBIGUOUS） | workorder_classes.yaml · non_id_labels（UNKNOWN_QUEUE / AMBIGUOUS）+ safety_hard_rule 优先级 |

### 逐条理由与边界记录

- **`wo-p4-0643`**（PROC_ANOMALY vs QUAL_DEFECT）：「曲线偏离」为 PROC_ANOMALY 显式别名，「压力」属其 signals；「调整喷嘴压力后观察效果」是典型工艺调参处置而非质量检验/返工/报废流程，「膜厚不均」是曲线偏离的伴随结果描述，未命中 QUAL_DEFECT 任何别名或检验信号（尺寸/公差/批次/抽检/不良率/返工/报废）。按「工艺参数偏离优先」与工单处置目的，维持 PROC_ANOMALY，独立模型的 QUAL_DEFECT 属结果导向误判。 *边界注记：工艺参数偏离 + 质量结果伴随描述的双信号边界。*
- **`wo-p4-0051`**（AMBIGUOUS vs PROC_ANOMALY）：文本虽有设备（3 号压机）与模糊现象（参数有点飘），但缺少具体参数项、偏离量、判定标准，且以「看着不对劲，你们谁去瞅一眼」求助，无法直接派单给工艺或设备队列。「参数有点飘」非 PROC_ANOMALY 显式别名「参数漂移」，属刻意模糊的 AMBIGUOUS_PARAM 样本。按「缺少设备/现象/参数任一关键信息时走 Clarify 补问」与信息不足优先判据，维持 AMBIGUOUS。 *边界注记：口语模糊求助与工艺参数异常的边界。*
- **`wo-p4-0069`**（AMBIGUOUS vs PROC_ANOMALY）：文本明确「实际输出电流与设定值差异未测」，即核心裁决参数缺失；「焊缝成型尚可」否定了质量后果，是否构成真实工艺参数异常无法证实（亦可能为仪表显示问题）。按强化复核判据「出现未测/没写/没填等时判 AMBIGUOUS」与缺关键参数走 Clarify，维持 AMBIGUOUS。 *边界注记：仪表显示异常但实测差异缺失的信息不足边界。*
- **`wo-p4-0657`**（PROC_ANOMALY vs EQ_REPAIR）：「流量不足」为 PROC_ANOMALY 显式别名，「腔体压力回升快」命中其 signals（流量、压力）；「查漏点并更换密封圈」是处置动作，未命中 EQ_REPAIR 任何别名（异响/发烫/过热/温升超限/漏油/油压掉/卡死/停机/主轴抖动/轴承响/发闷/报警停机）或独占信号。与同模板 wo-p4-0643 「工艺参数别名 + 处置动作」结构保持标注一致：处置动作不改变现象类目。维持 PROC_ANOMALY；同时在研究边界中如实记录工艺/设备维修双信号争议。 *边界注记：工艺参数异常 + 伴随维修动作的双信号边界，后续契约可显式规定处置动作不改变现象类目。*
- **`wo-p4-0123`**（AMBIGUOUS vs UNKNOWN_QUEUE）：「车间里味道有点大，不知道是不是漏了什么东西」属域内疑似安全线索（气味/泄漏），绝非域外行政/财务/人事/电商/医疗/装修/股票/教育等 ood_domains，不满足 UNKNOWN_QUEUE 「不含任何域内信号」定义；但因未确认风险源、未命中安全红线字面，不能判 SAFETY_HAZARD，应按域内信息不足走 Clarify 补问（Reject-OOD 会丢失疑似安全线索，安全代价更高）。维持 AMBIGUOUS。 *边界注记：域内疑似安全线索（Clarify）与域外兜底（Reject-OOD）的边界。*

## 治理纪律与研究边界

1. **不按复核结果改数据**：本轮 5 条全部维持原标签，未修改任何样本、期望标签、独立模型预测或两轮 FAIL 落账；仲裁账本与 FAIL 记录并存，不覆盖、不挑选样本凑数。
2. **独立性如实披露**：仲裁由项目维护者依据冻结契约执行，`independence=in_session`，不构成独立第三方人工裁决；外部独立模型 75/80 FAIL 仍为客观事实。
3. **固有标注争议（研究边界）**：外部 LLM 模拟的 Clarify / 跨类双信号边界样本存在约 5–6% 固有标注争议（工艺+质量、工艺+设备维修、模糊参数、疑似安全线索 vs OOD）；词面/独占信号/语境标记门禁无法消除此类语义歧义。严格部署前须引入独立人工裁决或显式收窄契约（如「处置动作不改变现象类目」「双信号→Clarify」）。
4. **解锁含义**：`verdict=PASS` 仅解除 P4-5 一次性 A/B 的账本前置阻断，用于评估统计功效；不等于 P4 标签已获独立验证，也不自动触发 B 正式接入。

