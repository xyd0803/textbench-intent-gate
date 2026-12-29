# L2 v2 · P3-1/2/3 自然度增强生成、三道门禁与抽检落账

> run_id：`workorder-p3-20261229T070727Z` ｜ 代码版本：`workorder-p3-r1`
> 路线：`in_session`（会话内 LLM 撰写冻结口语化句式库 + 类目专属槽位确定性渲染）
> 契约：`configs/workorder_p3_natural_styles.yaml`（第 7 份冻结契约，SHA256 `d98adde8...c383080`）
> 口径：**P3 合规合成验证域**，非真实生产工单；P2 2000 条、v1/v2 冻结策略与新闻域资产均未改动。

## 1. P3-0 授权与凭据（如实 fail-closed）

`TEXTBENCH_LLM_TOKEN / TEXTBENCH_LLM_ENDPOINT / TEXTBENCH_LLM_MODEL / TEXTBENCH_LLM_ACCESS` 均未设置，故 **external 模式 fail-closed，未调用任何外部模型、未消耗外部 token、未伪造外部生成结果**。已实现 `--mode external` 复用 `llm_pipeline._endpoint_chat_url / _call_external_batch / _parse_external_content / AccessPolicy`（`contains_corpus_text: false`、ASCII token 预检、默认拒绝 ACL），待凭据到位后可一键切换；本轮采用用户此前认可的**会话内 LLM 增强**路径，并如实标注 `source_tier=P3_in_session`。

## 2. 标签锁定与防漂移设计

- **LLM 只撰写表达骨架**（`configs/workorder_p3_natural_styles.yaml`：8 类 ×12 + OOD 24 + Clarify 18 + Adv 9 = 147 簇 / 189 条口语骨架）；类目、风险等级、`template_id=p3-...`、`device_group=DG_p3-...`、`ood_signals` 全部由引擎外部锁定，不来自模型输出。
- **类目专属槽位池** `PART_BY_CLASS_P3 / PARAM_BY_CLASS_P3 / ACTION_BY_P3`（与 P2 措辞不同），杜绝共享槽位引入他类独占信号。
- **独立校验器**：14 字段谱系、8 类 PII 0、长度 15–120、无未渲染占位符、本类别名命中、他类独占信号与安全红线词零命中（仅在词出现于本类契约别名时豁免）、OOD 文本零域内信号命中。

## 3. 三道门禁实测

| 门禁 | 标准 | 实测 | 判定 |
|---|---|---|---|
| G1 一致性 | schema 0、PII 0、混入比 ≤0.30 | **600 条**、schema 0、PII 0、**混入比 0.230769**（600 / 2600） | **PASS** |
| G2 碰撞 | 内部/P2/新闻域精确 0、近邻跨 P2 0、最大 3-gram Jaccard ≤0.55 | 内部精确 0、跨 P2 精确 0、新闻域精确 0（223819 精确键 + 15722 抽样）、近邻跨 P2 0、最大 Jaccard **0.382979** | **PASS** |
| G3 分布 | 600 条、簇规模 3–12、别名 ≥30 | ID 396 / OOD 96 / Clarify 72 / Adv 36；147 簇规模 **4–5**；别名 **67 组** | **PASS** |

> **混入口径说明**：契约约定的「混入 ≤30%」按全量占比校验 = `P3 / (P2 + P3) = 600 / 2600 = 23.08% ≤ 30%`。因「P3 增强只落在 train 侧簇」，P3 在 `P2 train + P3` 中的占比为 41.27%，评测集（calib/holdout/test/stress）完全不变。

## 4. 80/80 抽检落账（`workorder-p3-20261229T070727Z`）

- 分层确定性抽样 80 条（8 类 ×7 + OOD 10 + Clarify 8 + Adv 6），盲审表不含期望标签，沿用 r2 修订后的安全红线契约。
- 盲审结果：**80 / 80 一致**、PII 0、95% Wilson 下界 **0.954182 ≥0.95 → PASS**；复核人 `WorkBuddy（会话内盲审·r2契约）`，`independence=in_session`，**非独立第三方复核**，并披露句式库与盲审同一主体的确认偏差风险。
- 证据：`workorder_p3_human_review_checklist.md`（留空）、`workorder_p3_blind_review_checklist.md`、`workorder_p3_human_review_record.md`（唯一落账真相源）、`data/workorder/v3/p3/review/blind_predictions.jsonl` / `blind_comparison.json`。

## 5. 故障与修复如实记录（未放宽门禁）

1. **共享槽位标签漂移**：首轮发现 EQ_REPAIR 句式含「点检」、共享 `{part}` 含「主轴轴承」、`{action}` 含「请补充设备编号」等他类独占信号 → 独立校验器隔离，改为类目专属槽位池与本类契约别名豁免，ID 全组合复核 **0 违规**。
2. **非 ID 句式数不足**：每主题 3 条固定句式无法产出 4 条唯一文本 → 增 P3 专属中性前后缀，并将非 ID 拆为逐句式建簇（51 簇）。
3. **占位符正则不匹配**：`{p3_prefix}` 含数字不被 `[a-z_]+` 匹配 → 改名为 `{pprefix}` / `{ptail}`。
4. **3 对短句参数撞车**：最大 Jaccard 0.575758 >0.55 → 不改门禁，改用 P3 专属参数/后缀措辞，降至 **0.382979**。

## 6. 质量观察与 v3 打磨项

抽检发现少数槽位拼接产生重复词或动宾不搭配（如「备用密封件备用密封件不够」「卡尺卡尺编号还没对」「这周得有效期一回」），**不影响标签一致性与三道门禁**，但需在下版增加槽位-句式搭配约束，已写入盲审落账记录。

## 7. 结论与边界

P3 600 条自然度增强全部通过三道门禁与 80/80 抽检，混入比 23.08% ≤30%，仅落 train 侧独立簇；A/B 对照见 `workorder_p3_ab_comparison.md`，按「安全 > 指标」**保留 A 主档，不替换冻结策略**。真实生产工单仍未授权，P3 仍属合规合成验证域。
