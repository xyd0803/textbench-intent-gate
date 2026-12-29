# L2 · S4 簇级原子切分与六项零泄漏审计

> run_id：`workorder-split-20261229T023838Z` ｜ 代码版本：`workorder-split-r1` ｜ 状态：**六项泄漏全 0，PASS**
> 依据：`textbench/workorder_split.py`、`textbench/workorder_data.py`
> 输入：`data/workorder/v1/full/workorders.jsonl`（1200 条，P2 合规合成，80/80 抽检 PASS）；制品：`data/workorder/v1/split/`（不入库）
> **口径声明**：本轮仅完成簇级原子切分与泄漏审计；**尚未独立重标定、双出口仿真与回测，不报任何工单域性能指标**。

---

## 1. 切分契约

- **等价簇定义**（单一事实来源 `similarity.py` + 工单强约束）：
  `exact_key_equal OR simhash64(char 2-gram, hamming ≤ 3) OR same_template_id OR same_device_group`，Union-Find 连通分量。
- **原子分配**：按 `stratum`（8 个 ID 类目 + OOD / CLARIFY / ADVERSARIAL 共 11 层）以簇为单位确定性分配（`seed=20261229`）；每层簇数 ≥5 时先保证 5 个 split 各至少 1 簇，其余按 `60/10/10/10/10` 最大余数法分配。
- **隔离规则**：标签冲突簇与超大簇（>24 行）整簇隔离，不改写原始标注；本轮 105 簇均合规，隔离 **0**。
- **不可变制品**：6 份 JSONL + `split_audit.json` + `split_manifest.json`（含每份 SHA256），已存在则拒绝覆盖。

## 2. 六项零泄漏门禁

| 审计项 | 容忍度 | 实测 | 判定 |
|---|---:|---:|---|
| 跨集精确重复 `exact_cross` | 0 | **0** | **PASS** |
| 跨集 SimHash 近似 `near_cross`（汉明 ≤3） | 0 | **0** | **PASS** |
| 跨集模板重叠 `template_cross` | 0 | **0** | **PASS** |
| 跨集设备组重叠 `device_cross` | 0 | **0** | **PASS** |
| 同集标签冲突 `label_conflict_within` | 0 | **0** | **PASS** |
| 全量精确重复 `duplicate_exact` | 0 | **0** | **PASS** |

> 审计由 `audit_cluster_leakage()` 在切分产物上独立执行，不依赖切分器内部状态；同簇模板重复（本设计的核心压力结构）已被完整锁在同一 split 内。

## 3. 切分规模与分层覆盖

| split | 行数 | 簇数 | 说明 |
|---|---:|---:|---|
| train | 468 | 41 | 仅用于独立拟合向量化器与 LR |
| dev_calib | 218 | 19 | S5 独立 Platt 与阈值冻结 |
| dev_holdout | 193 | 17 | S5 校准器/阈值复核（不动 test） |
| test | 161 | 14 | S6 冻结策略下只评一次 |
| stress | 160 | 14 | OOD / Clarify / Adversarial 与边界压力 |
| quarantine | 0 | 0 | 冲突簇与超大簇（本轮无） |
| **合计** | **1200** | **105** | 与原批次行数/簇数账本自洽 |

所有 11 个 stratum 在 5 个 split 中**均有覆盖**（含 OOD 24 / Clarify 12 / Adversarial 12 进入 stress）；由于按簇原子分配且各层簇数不同，行数占比与 60/10/10/10/10 有轻微偏差，属簇级切分的正常结果，不通过拆簇凑比例。

### 制品 SHA256（`split_manifest.json`）
| 文件 | 行数 | SHA256 |
|---|---:|---|
| `train.jsonl` | 468 | `44f4052c...7094` |
| `dev_calib.jsonl` | 218 | `ba52007c...43ebe` |
| `dev_holdout.jsonl` | 193 | `315bb594...4e1bf0` |
| `test.jsonl` | 161 | `b512acab...61870` |
| `stress.jsonl` | 160 | `0bc97308...4550` |
| `quarantine.jsonl` | 0 | `e3b0c442...b855`（空文件） |

---

## 4. S5 前置风险披露（契约冲突如实记录）

`configs/workorder_cost_matrix.yaml` 规定 `min_calib_per_class: 30`（每类至少 30 条才估计类目级错派代价阈值，否则回退 `tau_base`）。本轮 `dev_calib` 各类目条数为：

| 类目 | calib 条数 | 类目 | calib 条数 |
|---|---:|---|---:|
| EQ_REPAIR | 24 | MAINT_ROUTINE | 23 |
| QUAL_DEFECT | 23 | SPARE_CONSUMABLE | 21 |
| PROC_ANOMALY | 24 | METROLOGY | 11 |
| FACILITY_UTILITY | 22 | SAFETY_HAZARD | 10 |

**8 类均 < 30**（`calib_sufficient_for_per_class_shift = false`）。按既有契约，S5 需执行 `fallback_when_insufficient: tau_base`，即**不启用逐类错派代价偏移**，仅用统一 `tau_base + SAFETY_HAZARD` 安全红线人工闸；若需展示逐类偏移的完整效果，须先把 S3 数据扩到 2000 条上限再重跑 S4（本轮不擅自放宽 30 条下限，也不拆簇凑数）。

---

## 5. 历史快照（本轮未执行）

1. **S5**：在 `train` 上独立拟合 TF-IDF + LR 与 Platt，按 `dev_calib` 冻结阈值、`dev_holdout` 复核，生成 `workorder-routing-v1` 新策略指纹（**禁止复用新闻 0.639 / 0.5065**）；
2. **S6**：S0/S1/S2 快照在 `test + stress` 上只评一次，产出代价加权误派损失、人工负担率与跨场景对照（两域不混训、不混算）。
