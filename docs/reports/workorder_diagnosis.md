# L2 · 扩数据前根因诊断（只读，不触碰 test / stress）

> run_id：`workorder-diagnose-20261229T031435Z` ｜ 代码版本：`workorder-diagnose-r1` ｜ 范围：`train / dev_calib / dev_holdout only; test & stress untouched`
> 依据：`textbench/workorder_diagnose.py`、`data/workorder/v1/diagnosis/diagnosis.json`
> **口径声明**：诊断仅用于确定扩量与契约修订方向，不作为工单域性能指标；test/stress 全程只读未加载，严守 P10。

## 0. 结论先行：样本不足是原因之一，但不是主因

关于「准确率较低主要因为样本不足」的假设**部分成立但机制判断有偏差**：

1. **不是学不会，而是模板骨架被记住**：train ID 准确率 **100.00%**，dev_holdout ID 准确率 **86.47%**；旧报告 `workorder_calibration_report.md` 写的「训练准确率 69.23%」是把非 ID 行计入错误分母的口径 bug（324/468），需更正。
2. **OOD 漏拒 100% 与样本量无关，是决策层短路**：dev_holdout 上 OOD 24/24 命中 `domain_signal_zero_hit`、Clarify 24/24 命中 `insufficient_info` 类信号、Adversarial 12/12 命中对抗信号，但 `decide()` 在 `conf >= tau_accept` 时直接返回 Accept-ID，强 OOD 证据被完全忽略；且 S6 传空 `train_hashes` 使 `template_outlier` 永不触发。
3. **高风险漏放的类目语义根因**：`SAFETY_HAZARD` 在 dev_holdout 仅 30%（10 条中 7 条误判为 `EQ_REPAIR`），且学习曲线显示训练量从 160→468 时该类准确率反从 90% 降到 30%；只扩条数、不补安全类模板簇与关键词硬闸，无法消除 15 条高风险漏放。
4. **样本不足真正影响的是校准稳定性**：`dev_calib` 仅 158 条 ID 使 isotonic 压缩为 6 个离散台阶，阈值退化为 `0.300 / 0.295`，且每类 calib 10–24 < 30 导致逐类错派代价偏移无法启用。

## 1. 准确率与分母口径核对

| split | ID 行数 | 总行数 | ID 准确率（正确口径） | 旧口径（分母=总行数） |
|---|---:|---:|---:|---:|
| train | 324 | 468 | **1.0000** | 0.692308 |
| dev_calib | 158 | 218 | **0.8608** | 0.623853 |
| dev_holdout | 133 | 193 | **0.8647** | 0.595855 |

## 2. dev_holdout 混淆矩阵（按 ID 类）

| 真实类目 | 行数 | 正确 | 类准确率 |
|---|---:|---:|---:|
| AMBIGUOUS | 0 | 0 | 0.00 |
| EQ_REPAIR | 22 | 22 | 1.00 |
| FACILITY_UTILITY | 11 | 9 | 0.82 |
| MAINT_ROUTINE | 22 | 17 | 0.77 |
| METROLOGY | 11 | 10 | 0.91 |
| PROC_ANOMALY | 24 | 24 | 1.00 |
| QUAL_DEFECT | 23 | 23 | 1.00 |
| SAFETY_HAZARD | 10 | 3 | 0.30 |
| SPARE_CONSUMABLE | 10 | 7 | 0.70 |
| UNKNOWN_QUEUE | 0 | 0 | 0.00 |

主要错派：

- `SAFETY_HAZARD` → `EQ_REPAIR`：7 条
- `MAINT_ROUTINE` → `EQ_REPAIR`：5 条
- `FACILITY_UTILITY` → `EQ_REPAIR`：2 条
- `SPARE_CONSUMABLE` → `EQ_REPAIR`：2 条
- `METROLOGY` → `SPARE_CONSUMABLE`：1 条
- `SPARE_CONSUMABLE` → `MAINT_ROUTINE`：1 条

## 3. 学习曲线（只下采样 train，dev_holdout 评测）

| train 行数 | dev_holdout ID 准确率 | SAFETY_HAZARD 准确率 |
|---:|---:|---:|
| 80 | 0.4586 | 0.70 |
| 160 | 0.8045 | 0.90 |
| 240 | 0.7744 | 0.60 |
| 324 | 0.7368 | 0.30 |
| 468 | 0.8647 | 0.30 |

曲线非单调，且 `SAFETY_HAZARD` 随训练量增加反而下降 → 增加同模板条数边际收益有限，必须增加**模板簇多样性**与**安全类专属表达**。

## 4. OOD 信号覆盖与 decide 短路证据（dev_holdout）

| tier | 强 OOD 证据命中 | 被 `decide()` 返回 Accept-ID |
|---|---:|---:|
| id | 3 | 3 |
| ood | 24 | 24 |
| clarify | 24 | 24 |
| adversarial | 12 | 12 |

- `template_outlier` 误报：传入真实 train_hashes 时，ID 行 120/133 被标记（90.23%）；S6 当前传空列表使其永不触发。
- 结论：必须新增**强 OOD 证据硬闸**（命中即不得 Accept-ID），并废止或重标定 `template_outlier`。

## 5. 2000 条容量与 calib ≥30 联合约束

- 维持簇规模 ≤12：2000 条至少需要 **167 个模板簇**，即在现有 105 簇上**新增 ≥62 簇**（不能只改配额）。
- 建议切分：`train 1100 / dev_calib 400 / dev_holdout 200 / test 150 / stress 150`；ID 总量 1400。
- 建议 ID 配额（8 类）：`{"EQ_REPAIR": 200, "QUAL_DEFECT": 190, "PROC_ANOMALY": 180, "MAINT_ROUTINE": 175, "SPARE_CONSUMABLE": 175, "FACILITY_UTILITY": 170, "METROLOGY": 160, "SAFETY_HAZARD": 150}`，头尾比 1.33:1（由 3.08:1 收敛，使最小类 calib ≈30 ≥ 30，从而启用逐类错派代价偏移）。
- 若坚持原 3.08:1 长尾比，则最小类 calib 仍 <30，须明确放弃逐类代价偏移而非静默回退。

## 6. 诊断结论清单

- F1: train ID 准确率 100.00%，非欠拟合；旧报告 69.23% 系分母把非 ID 行计入错误的口径 bug
- F2: dev_holdout ID 准确率 86.47%，错误集中于 SAFETY_HAZARD(30%)、SPARE_CONSUMABLE(70%)、MAINT_ROUTINE(77%)
- F3: OOD/Clarify/Adversarial 在 dev_holdout 上强 OOD 证据覆盖 100%，但 decide 的 conf>=tau_accept 短路使其被 Accept-ID
- F4: S6 传空 train_hashes 使 template_outlier 失效；传真实值则域内误报高，须废止或按分位数重标定为弱证据
- F5: 学习曲线非单调且 SAFETY_HAZARD 随 train 增大反降，说明模板簇覆盖与类目定义冲突比纯条数更关键
- F6: ECE 失败含双重原因——calib 158 条 ID 使 isotonic 台阶化 + 阈值退化；扩数据仍须修决策层硬闸

## 7. 复现命令

```bash
python -m textbench.workorder_diagnose
```

> 本诊断不修改任何已冻结的 v1 切分/策略/回测产物；后续扩量与 S4→S5→S6 重跑方案见 `docs/reports/workorder_v2_backtest_comparison.md`。
