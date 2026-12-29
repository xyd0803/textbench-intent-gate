# L2 · S3 1200 条 P2 合规合成工单账本

> run_id：`workorder-full-20261229T011528Z` ｜ 代码版本：`workorder-full-r1` ｜ 状态：**三道门禁全 PASS，Go/No-Go = GO**
> 依据：`textbench/workorder_synth.py`、`configs/workorder_classes.yaml`；机器可读账本：`data/workorder/v1/full/full_validation.json`（不入库）
> **口径声明**：本轮为 **P2 确定性合规合成的 1200 条验证域基线**，非真实生产工单；P3 自然度增强尚未执行，本轮未调用任何外部模型；**80 条人工抽检已由「复核人A」复核并落账（80/80 一致、PII 0、会话内确认、Wilson 95% 下界 0.954182，PASS）**；尚未独立重标定与回测，不报任何工单域性能指标。

---

## 1. 数据与合规

| 项 | 实测 |
|---|---|
| 规模 | **1200 条**（ID 840 / OOD 180 / Clarify 120 / Adversarial 60） |
| 来源 | P2 合规合成（追加 41 个模板簇，总计 105 簇），零真实企业工单、零新闻语料出域 |
| 契约指纹 | `workorder_classes.yaml` `a324386f...`；`workorder_cost_matrix.yaml` `c43b9a8e...`；`workorder_synth_templates.yaml` `a259871e...`；`workorder_synth_templates_full.yaml` `e9a4186e...` |
| 生成期隔离 | 28 条候选（长度/PII 探针），如实计数，未放宽门禁凑数 |

> S2 烟测 500 条产物与账本保持冻结不变（`workorder-smoke-20261229T004615Z`）；S3 以附加契约追加，不覆盖历史。

---

## 2. 三道门禁

| 门禁 | 标准 | 实测 | 判定 |
|---|---|---|---|
| **G1 一致性** | 14 字段齐全、谱系 SHA256 匹配、标签/层级合法、长度 15–120、PII 0 | 1200 条；schema 0 错、PII **0**、谱系全匹配；长度 15–66（均值 34.22） | **PASS** |
| **G2 碰撞** | 内部精确重复 0；跨簇近似 0；新闻域精确 0；3-gram Jaccard ≤0.55 | 内部精确 **0**、跨簇 SimHash **0**、新闻域（223819 精确键 + 15722 抽样）精确 **0**、最大 3-gram Jaccard **0.184211** | **PASS** |
| **G3 分布** | 分层与类目配额精确、簇规模 3–12、别名 ≥30 | 105 簇、规模 **10–12**（未放宽 3–12 门禁）；8 类头尾比 **3.08:1**；别名 **63** 组 | **PASS** |

### ID 类目配额（840 条）
| 类目 | 条数 | 类目 | 条数 |
|---|---:|---|---:|
| EQ_REPAIR 设备故障报修 | 185 | MAINT_ROUTINE 例行点检保养 | 100 |
| QUAL_DEFECT 质量缺陷 | 150 | SPARE_CONSUMABLE 备件申领 | 85 |
| PROC_ANOMALY 工艺参数异常 | 120 | FACILITY_UTILITY 厂务动力 | 75 |
| METROLOGY 计量校准 | 65 | SAFETY_HAZARD 安全隐患（强制人工闸） | 60 |

---

## 3. 人工抽检落账（PASS）

- 抽检表 `docs/reports/workorder_human_review_checklist.md`：**80 / 1200 条**分层抽样（8 类 × 7 + OOD 10 + Clarify 8 + Adversarial 6），判定列保持留空，不回填。
- 落账记录 `docs/reports/workorder_human_review_record.md`（唯一真相源）：复核人 **复核人A**，**80/80 全部一致**，PII/真实企业信息 **0 命中**，95% Wilson 下界 **0.954182**（≥0.95 门禁），判定 **PASS**。
- 独立性如实标注为**会话内确认（非双人独立复核）**，非独立第三方复核；机器落账由 `python -m textbench.workorder_review record --k 80 --n 80 --pii 0 --reviewer 复核人A --independence in_session` 生成，缺项或下界不达标即 fail-closed。

---

## 4. 历史快照（本轮未执行阶段）

1. S4 簇级原子切分审计（exact / SimHash / 模板 / 设备 / 标签冲突 / 重复全 0）；
2. **S4**：exact + SimHash64 + `template_id` / `device_group` 强约束簇级原子切分，跨集 6 项泄漏全 0；
3. **S5**：工单 train 独立拟合并独立 Platt，冻结 `workorder-routing-v1` 新指纹（禁复用新闻 0.639 / 0.5065）；
4. **S6**：S0/S1/S2 快照只评一次，产出代价加权误派损失、人工负担率与跨场景对照报告。
5. **P3 自然度增强**：在 S3 增强轮或 S4 前执行，三道门禁 + 标签契约锁定，安全优先决定替换与否。

**口径边界**：初版校准门禁未通过时，只发布新闻标题域指标，不报工单域分类或路由指标。
