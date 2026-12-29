# L2 v2 · P3 r2 槽位搭配打磨、三道门禁与抽检落账

> run_id：`workorder-p3-20261229T074625Z` ｜ 代码版本：`workorder-p3-r2` ｜ 契约：`configs/workorder_p3_natural_styles_v2.yaml`（version `1.1`，SHA256 `ddcd9d74...02b533e`）
> 指纹治理：新增独立清单 `configs/workorder_p3_v2_contract_fingerprints.json`，锚定基线 7 份清单 SHA256 `1522227d...331556`；**v2 冻结的 7 份契约清单与全部历史账本未改动**，r1 默认模式 600 条逐字节复现已验。
> 口径：**P3 合规合成验证域**，非真实生产工单；P2 2000 条、新闻域、工单 v1/v2 冻结策略均未改动。

## 1. r1 槽位搭配问题诊断（只读审计）

新增 `textbench/workorder_p3_collocation.py`（角色词表 + 搭配守卫 + 只读审计），对 r1 396 条 ID 样本量化审计：

| 问题类型 | r1 检出 | 典型样例 |
|---|---:|---|
| 相邻槽位词面重复 | 4 条 | `wo-p3-0294`「备用密封件备用密封件不够」、`wo-p3-0337`「卡尺卡尺编号还没对」、`wo-p3-0344`「量具量具到期排上了」 |
| 别名句法角色错配 | 26 条 | `wo-p3-0301`「该有效期了」、`wo-p3-0319`「这周得有效期一回」、`wo-p3-0204`「顺手周计划了一遍」、`wo-p3-0208`「做周计划」 |
| **合计标记** | **30 条** | 标签一致性与三道门禁原本均 PASS，属表达自然度缺陷（已记为 v3 打磨项） |

根因：`{alias}` 单槽混装 67 组契约别名，其中 45 组为现象/状态（state）、17 组为动作/任务（action）、5 组为实体名词（entity）；同一槽同时被放进「该{alias}了」「先{alias}吧」「有点{alias}」等互斥句法位置，且 `{part}` 与 `{param}` 紧邻拼接无分隔。

## 2. r2 打磨措施

1. **角色词表**：8 类 67 组别名逐组标注为 `state` / `action` / `entity`，启动时与 `workorder_classes.yaml` 做集合一致性校验，不一致即 fail-closed。
2. **句式角色化**：96 条 ID 骨架按句法位置改用 `{alias}`（state）、`{alias_state}`（state 描述）、`{alias_act}`（action）、`{alias_evt}`（entity），并在 `{part}` 与 `{param}` 之间加逗号分隔；同时消除「交接班后交班前」「顺手…顺手」等语义重复。
3. **渲染期搭配守卫**：每条候选渲染后校验相邻重复子串（2–6 字，排除设备占位符与合法叠词）、已填槽位两两 ≥2 字词面重叠、标点异常、角色槽与角色词表一致性；违规一律隔离重抽，不放宽门禁。
4. **版本化与可复现**：`--contract / --out-dir / --code-version` 参数化；r1 保持 RNG 消费顺序不变，逐字节复现已验（`353875` bytes 一致）。

## 3. 打磨验收（同一审计器）

| 指标 | r1 | r2 |
|---|---:|---:|
| ID 样本数 | 396 | 396 |
| 相邻重复标记 | 4 | **0** |
| 角色错配标记 | 26 | **0** |
| 合计标记 | **30** | **0** |
| 渲染期搭配隔离候选 | 0（未启用） | 74（隔离重抽，未放宽门禁） |

## 4. 三道门禁实测

| 门禁 | 标准 | 实测 | 判定 |
|---|---|---|---|
| G1 一致性 | schema 0、PII 0、混入比 ≤0.30 | **600 条**、schema 0、PII 0、混入比 **0.230769**（600 / 2600）、搭配隔离 74 | **PASS** |
| G2 碰撞 | 内部/P2/新闻域精确 0、近邻跨 P2 0、最大 3-gram Jaccard ≤0.55 | 四项精确/近邻 0，最大 Jaccard **0.387755** | **PASS** |
| G3 分布 | 600 条、簇规模 3–12、别名 ≥30 | ID 396 / OOD 96 / Clarify 72 / Adv 36；147 簇规模 **4–5**；别名 **66 组**（METROLOGY 的「量具到期」不作动词槽，故比 r1 少 1 组；「有效期」仍由参数短语命中，仍远超 30 组下限） | **PASS** |

## 5. 80/80 抽检落账（`workorder_p3_r2_human_review_record.md`）

- 分层确定性抽样 80 条（8 类 ×7 + OOD 10 + Clarify 8 + Adv 6），盲审表不含期望标签，沿用 r2 修订后的安全红线契约。
- 盲审结果：**80 / 80 一致**、PII 0、95% Wilson 下界 **0.954182 ≥0.95 → PASS**；复核人 `WorkBuddy（会话内盲审·r2契约）`，`independence=in_session`，**非独立第三方复核**，并披露句式库与盲审同一主体的确认偏差风险。
- 证据：`workorder_p3_r2_human_review_checklist.md`（留空）、`workorder_p3_r2_blind_review_checklist.md`、`workorder_p3_r2_human_review_record.md`（会话内盲审唯一落账真相源）、`data/workorder/v3/p3_r2/review/blind_predictions.jsonl` / `blind_comparison.json`。
- **后续独立复核（2026-12-29，如实记 FAIL）**：外部独立模型 `qwen3.8-flash` 对打乱顺序的 `workorder_p3_r2_independent_review_checklist.md` 盲审 **76/80 一致、PII 0、95% Wilson 下界 0.878377 < 0.95 → FAIL**（落账 `workorder_p3_r2_independent_review_record.md`，与上述会话内记录并存、不覆盖）。4 条不一致均为 Clarify/Adversarial 层被关键词字面带偏（`wo-p3-0511/0529/0589/0595`）。由此实证会话内盲审的确认偏差风险；独立复核准入（重启条件 ②b）未满足。

## 6. 结论与边界

r2 600 条在保持标签一致性与三道门禁的前提下，把搭配审计标记从 30 降至 0；A/B 对照见 `workorder_p3_r2_ab_comparison.md`。r1 制品与 A/B 结论原样保留，不回改。P3 仍属合规合成验证域，真实生产工单未授权，不报真实上线指标。
