# L2 · S0 合规确认与 S2 500 条工单烟测账本

> run_id：`workorder-smoke-20261229T004615Z` ｜ 代码版本：`workorder-smoke-r1` ｜ 状态：**三道门禁全 PASS，Go/No-Go = GO**
> 依据：`textbench/workorder_synth.py`、`configs/workorder_classes.yaml`；机器可读账本：`data/workorder/v1/smoke/smoke_validation.json`（不入库）
> **口径声明**：本轮仅完成数据合规确认、契约冻结与 500 条合成烟测；**尚未做人工抽检、簇级原子切分正式版、独立重标定、双出口仿真与 S0/S1/S2 回测**，不产生任何工单域性能指标，不与新闻域混算。

---

## 1. S0 合规确认

| 项 | 结论 | 证据 / 约束 |
|---|---|---|
| 数据路线 | **P2 合规合成（主推）**；P3 LLM 模拟自然度增强接口预留；P1 公开脱敏集须核验许可 | `configs/workorder_classes.yaml` `compliance.data_route` |
| 真实企业工单 | **0**（`real_enterprise_data: false`） | 未使用任何生产/客户/设备/订单数据 |
| 真实语料出域 | **0**（`contains_corpus_text: false`） | 新闻文本仅在独立校验器以哈希 + 3-gram 负向索引参与碰撞检测，不进入生成 prompt |
| PII 策略 | 8 类 PII 命中即隔离计数 | 生成期隔离 9 条候选；入库 500 条 PII 命中 **0** |
| 占位符 | `EQ-XXXX` / `LINE-XX` / `班组甲` / `A/B/C 批次` 等 | 全合成，无真实编号与人员信息 |

**冻结契约指纹**（`configs/workorder_contract_fingerprints.json`，篡改即 fail-closed）：
- `workorder_classes.yaml`：`a324386f...ec34f`
- `workorder_cost_matrix.yaml`：`c43b9a8e...100c22`
- `workorder_synth_templates.yaml`：`a259871e...db6e9`

---

## 2. S2 500 条烟测三道门禁

| 门禁 | 标准 | 实测 | 判定 |
|---|---|---|---|
| **G1 一致性** | 14 字段齐全、谱系 SHA256 匹配、标签/层级合法、长度 15–120、PII 0 | 500 条；schema 错误 **0**；PII **0**；谱系全匹配；长度 15–66（均值 35.08） | **PASS** |
| **G2 碰撞** | 内部精确重复 0；跨簇近似 0；新闻域精确碰撞 0；3-gram Jaccard ≤0.55 | 内部精确 **0**；跨簇 SimHash 近似 **0**；新闻域（223819 精确键 + 15722 抽样）精确碰撞 **0**；最大 3-gram Jaccard **0.184211** ≤0.55 | **PASS** |
| **G3 分布** | 分层配额精确、长尾合理、簇规模 3–12、别名覆盖 ≥30 | ID 350 / OOD 75 / Clarify 50 / Adversarial 25；8 类头尾比 **3.27:1**；64 簇规模 **3–12**；别名观测 **63** 组 | **PASS** |

> 说明：同簇模板重复由 `template_id` / `device_group` 契约显式定义；本轮 SimHash 汉明 ≤3 在簇内与簇外均为 0（槽位差异使字面指纹分散），跨簇 0 泄漏仍满足防泄漏硬门禁。
> 生成期隔离 9 条候选（长度或 PII 探针），如实计数，未放宽门禁凑数。

### 分层配额明细（ID 350 条）
| 类目 | 条数 | 类目 | 条数 |
|---|---:|---|---:|
| EQ_REPAIR 设备故障报修 | 72 | FACILITY_UTILITY 厂务动力 | 34 |
| QUAL_DEFECT 质量缺陷 | 62 | METROLOGY 计量校准 | 26 |
| PROC_ANOMALY 工艺参数异常 | 52 | SAFETY_HAZARD 安全隐患（强制人工闸） | 22 |
| MAINT_ROUTINE 例行点检保养 | 44 | SPARE_CONSUMABLE 备件申领 | 38 |

---

## 3. Go/No-Go 与下一阶段

**判定：GO**。三道门禁全 PASS，允许进入 S3 扩量（1200–2000 条，含 P3 LLM 自然度增强与 ≥80 条人工抽检落账）。

**历史快照：本轮未执行阶段**：
1. **S3**：按既定配额扩至 1200–2000 条，P3 LLM 增强复用 `llm_pipeline.py` 三道门禁与标签契约锁定；抽检 ≥80 条并记 95% Wilson 下界（80/80 全一致才约 95.42%）；
2. **S4**：exact + SimHash64 + `template_id` / `device_group` 强约束簇级原子切分，跨集 exact / near / 模板 / 设备 / 冲突 / 重复全 0；
3. **S5**：工单 train 独立拟合 TF-IDF+LR 与 Platt，calib ≥240 + holdout ≥240，按错误代价矩阵冻结 `workorder-routing-v1` 新策略指纹（**禁止复用新闻 0.639 / 0.5065**）；
4. **S6**：S0/S1/S2 快照只评一次，产出代价加权误派损失、人工负担率与跨场景对照报告（两域不混训、不混算）。

**口径边界**：初版校准门禁未通过时，只发布新闻标题域指标，不报工单域分类或路由指标。
