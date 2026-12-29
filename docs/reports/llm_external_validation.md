# 大模型辅助数据生成管线 · 隔离验证账本

- run_id: `llm-pipeline-fill-20261227T035201Z-e9f0de53` ｜ 代码版本: `stage3-llm-pipeline-r1` ｜ 适配器: `http_llm` ｜ 模型: `deepseek-v4.1-flash-1017`
- 外部大模型调用: **True** ｜ 生成器读取真实语料: **False** ｜ 隔离目录模式: `0o777`
- 规则源指纹: `443836fa1d86ff2eb044dd1f4d2aff8c3d147a6e483b42b70e853b4e0524bc72` ｜ 标签表指纹: `2d740bae6e5a8e5aa4feac5e4419573cf01334f380f99ef795e2b14638ea5f97` ｜ 产物指纹: `e9f0de53f1780111957854ba7f0999fb7b81a706bc75a88840c0a3e2ed21a519`
- 生成 1851 条 → 待接入草稿 **1701** 条 / 隔离 **150** 条
- 校验状态: **PASS** ｜ 接入状态: **False** ｜ 复核状态: `pending_human_review`

## 1. 三道门禁校验结果

- 一致性：字段 16 项齐全、标签合法、规则信号命中 / OOD 域内信号零命中、指纹自洽、PII 零命中；隔离原因分布 `{'cross_class_signal_conflict': 146, 'internal_near_duplicate': 1, 'internal_exact_duplicate': 3}`。
- 去重与碰撞：生成集内部精确与 SimHash(≤3) 重复 0；与真实主集及四类基准集（校验器只读抽样 15722 条）精确与近似碰撞 0。
- 分布合理性：边界集类别占比均衡 **True**（{'stocks': 0.095923, 'finance': 0.100719, 'politics': 0.100719, 'science': 0.101918, 'game': 0.100719, 'realty': 0.103118, 'education': 0.09952, 'society': 0.101918, 'entertainment': 0.100719, 'sports': 0.094724}）；OOD 域覆盖 **181**（≥12，True）；与真实语料最大字符 3-gram Jaccard **0.212121**（≤0.55，True）。

## 2. 隔离、访问控制与脱敏

- 生成进程仅消费规则配置与短语池；真实语料只在独立校验阶段以只读哈希/n-gram 索引参与检测，不回传文本、不进入 prompt。
- 访问日志 `access_log.jsonl` 只记操作/主体/结果/指纹，`contains_text=false`；`promote` 默认拒绝，须校验 PASS + 人工抽检一致率 ≥95% + 显式 `TEXTBENCH_LLM_ACCESS=grant` 与 `TEXTBENCH_LLM_REVIEWER`。
- 脱敏覆盖手机号/身份证/邮箱/银行卡/URL/IP/IM 号/股票代码，命中即隔离；本轮命中 0（PII 零命中）。
- 外部 LLM 适配器默认关闭；启用须 `TEXTBENCH_LLM_ALLOW=1` + 端点 + 环境变量凭据，请求体仅含规则 schema 与分布约束，不含任何原始语料。

## 3. 接入决定（重要）

**本轮产物未接入数据基座**：已调用外部大模型（OpenAI 兼容 Chat Completions，请求体仅含规则 schema 与分布约束），草稿独立存放于 `data/llm_external/v1/`，标记 `review_status=pending_human_review`。须经人工抽检（一致率 ≥95%）与显式 ACL 授权后，方可由 `promote` 进入 `data/llm_accepted/v1/` 并参与后续评测；在此之前不混入任何基准集或训练数据。

## 4. 复现命令

```text
cd <PROJECT_ROOT>
python -m textbench.llm_pipeline
```
