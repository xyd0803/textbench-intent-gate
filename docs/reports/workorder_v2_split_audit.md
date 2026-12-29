# L2 v2 · V3 簇级原子切分与六项零泄漏审计

> run_id：`workorder-split-20261229T064002Z` ｜ 代码版本：`workorder-v2-split-r1` ｜ 状态：**PASS**
> 来源：`workorder-v2-gen-20261229T033424Z`（2000 条，171 簇，三道门禁 PASS）｜ 前置：V2 抽检落账 PASS（80/80、Wilson 0.954182、PII 0，会话内盲审 r2 契约）
> 口径：**P2 合规合成验证域**，非真实生产工单；与新闻标题域不混训、不混算；不改动 v1 与新闻域冻结资产。

## 1. 前置 fail-closed 核验

| 项 | 结果 |
|---|---|
| V1 三道门禁账本 | `overall_status=PASS`、`go_no_go=GO` |
| V2 抽检落账 | `80 / 80 条一致`、Wilson 下界 `0.954182`、PII `0`、`PASS`（r1 契约 FAIL 证据已归档） |
| 契约指纹 | V1 生成时登记的 5 份契约与主登记逐项一致；本轮新增第 6 份 `workorder_cost_matrix_v2.yaml` 不影响历史指纹 |

## 2. 等价簇与原子分配

- **等价簇定义**：exact + SimHash64（字符 2-gram、汉明 ≤3）+ `template_id` / `device_group` 强约束 Union-Find。
- **原子性**：171 个等价簇全部分配、0 隔离；簇规模 11–12；不拆簇凑行数比例。
- **分配策略**：按 11 层（8 个 ID 类 + OOD / Clarify / Adversarial）分层确定性分配，比例 `55/20/10/7.5/7.5`（目标 1100/400/200/150/150）；对 8 个 ID 类保证 `dev_calib ≥3 簇`，只从 train 借簇，使每类 calib ≥30 以启用逐类代价偏移。

| split | 行数 | 簇数 | 说明 |
|---|---:|---:|---|
| train | 854 | 73 | 仅 ID 行拟合 8 类 TF-IDF+LR |
| dev_calib | 399 | 34 | 校准器、阈值与逐类代价偏移唯一标定源 |
| dev_holdout | 267 | 23 | ECE 复核与 H2 硬闸静态回放（不回选阈值） |
| test | 256 | 22 | 冻结后只评一次 |
| stress | 224 | 19 | 冻结后只评一次 |
| quarantine | 0 | 0 | 冲突簇 / 超大簇整簇隔离，本轮 0 |

`dev_calib` 各 ID 类条数：EQ_REPAIR 35、QUAL_DEFECT 35、PROC_ANOMALY 36、SAFETY_HAZARD 35、MAINT_ROUTINE 35、SPARE_CONSUMABLE 35、METROLOGY 35、FACILITY_UTILITY 36 —— **全部 ≥30**（契约 `min_calib_per_class=30`），`calib_sufficient_for_per_class_shift=true`。

## 3. 六项零泄漏门禁（在产物上独立执行）

| exact_cross | near_cross | template_cross | device_cross | label_conflict_within | duplicate_exact |
|---:|---:|---:|---:|---:|---:|
| **0** | **0** | **0** | **0** | **0** | **0** |

## 4. 不可变制品与哈希基准修复

产物落 `data/workorder/v2/split/`，带 `split_manifest.json` 与 SHA256 清单（已存在即拒绝覆盖）。

- **本轮如实记录一处清单修复**：Windows 文本模式写入将 `\n` 转为 `\r\n`，导致 `write_artifacts()` 初版按字符串计算的 SHA256 与落盘字节不一致。`workorder_split.write_artifacts()` 已改为 `write_bytes()` 并直接对落盘字节求哈希；v2 已产出的 `split_manifest.json` 哈希已同步为实际文件字节哈希，**未改动任何 split 数据行**。v1 历史产物与账本不动。

## 5. 边界

- 本审计证明的是**簇级防泄漏与数据分层合规性**，不等于工单域分类或路由性能。
- 下一步：V4 H2 硬闸 + 逐类代价偏移独立重标定 → V5 冻结策略回测。
