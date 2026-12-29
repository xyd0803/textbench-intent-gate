# M2 · 外部 LLM 已接入草稿数据卡

- 数据版本：`llm_accepted/v2` ｜ promote run：`promote-20261227T035633Z`
- 接入时间：2026-12-27T03:56:33Z ｜ 复核人：`复核人A`
- 源文件：`data/llm_external/v1/accepted_draft.jsonl`（SHA256 `e9f0de53f1780111957854ba7f0999fb7b81a706bc75a88840c0a3e2ed21a519`）
- 接入产物：`data/llm_accepted/v2/accepted.jsonl`（SHA256 `e9f0de53f1780111957854ba7f0999fb7b81a706bc75a88840c0a3e2ed21a519`，**1701 条**）
- 模型：`deepseek-v4.1-flash-1017` ｜ 三道门禁：`PASS` ｜ 人工抽检：`100.00%`

## 门禁指标（promote 时冻结）

- 一致性：16 字段齐全、标签合法、规则信号命中 / OOD 域内信号零命中、PII 零命中、指纹自洽。
- 去重与碰撞：内部精确/SimHash≤3 重复 0；与真实主集及四类基准集碰撞 0（隔离原因分布 `{'cross_class_signal_conflict': 146, 'internal_near_duplicate': 1, 'internal_exact_duplicate': 3}`）。
- 分布合理性：边界集 10 类占比均衡 `True`（{'stocks': 0.095923, 'finance': 0.100719, 'politics': 0.100719, 'science': 0.101918, 'game': 0.100719, 'realty': 0.103118, 'education': 0.09952, 'society': 0.101918, 'entertainment': 0.100719, 'sports': 0.094724}）；OOD 域覆盖 `181`；最大字符 3-gram Jaccard `0.212121`。

## 使用边界

- 本数据为外部 LLM 在规则 schema 与分布约束下生成的受控草稿，经三道门禁与人工抽检后接入；不含真实语料出域，不含 PII。
- 当前 OOD 样本为模型生成，仍非真实世界域外分布；结论须标注「外部 LLM 合成」。
- 后续扩量或模型轮换须重新走同一门禁与抽检流程，禁止放宽阈值凑数量。
