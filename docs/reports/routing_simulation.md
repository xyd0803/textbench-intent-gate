# M4 · 分级路由仿真报告（冻结策略，测试集只评一次）

- run_id：`m4-routing-20261227T033524Z` ｜ 代码版本：`m4-routing-r1`
- 策略：`m3-routing-v1` ｜ 策略指纹：`9c768d6f9d8d3ee94654b2650daf24ebad2ce945f28ccb015c07fb8b68d98335`
- 冻结阈值：`tau_accept=0.639`、`tau_uncertain=0.5065`；**阈值来自 M3 冻结校准集，本轮未回选、未调参，test 与四类基准集只评一次**。
- 主档位：`tfidf_lr`（与 M3 校准同口径，fit 105.64s / predict 1.54s）
- 出口定义（Q8 双出口）：`Accept-ID` / `Clarify`（域内不清晰）/ `Reject-OOD`（域外不支持，须强低置信 + OOD 证据）。

## 1. 分层评测结果

| 数据集 | 行数 | Accept-ID | Reject-OOD | OS | 误拒率 | 漏拒率(误接受) | Clarify 占比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| test | 9928 | 89.1922% | - | - | 5.3787% | - | 3.4952% |
| boundary | 8000 | 79.6625% | - | - | 1.9625% | - | 1.8500% |
| perturbation | 9942 | 92.0841% | - | - | 5.4416% | - | 3.7015% |
| ood | 5799 | 0.0000% | 66.2873% | 0.0000% | 0.0000% | 11.3813% | 22.3314% |
| adversarial | 3990 | 59.0476% | - | - | 9.6992% | - | 6.8170% |
| **汇总（ID / OOD）** | 37659 | **83.9266%** | **66.2873%** | **74.0713%** | **3.0100%** | **33.7127%** | — |

## 2. Risk-Coverage（按校准置信度分档）

| 数据集 | 置信度区间 | 样本数 | 覆盖率(Accept 占比) | 接受样本错误率(Risk) |
|---|---|---:|---:|---:|
| test | `conf>=0.9` | 7564 | 76.1886% | 2.1285% |
| test | `0.8<=conf<0.9` | 964 | 9.7099% | 12.5519% |
| test | `0.639<=conf<0.8` | 866 | 8.7228% | 29.6767% |
| test | `0.5065<=conf<0.639` | 346 | 0.0000% | 0.0000% |
| test | `conf<0.5065` | 188 | 0.0000% | 0.0000% |
| boundary | `conf>=0.9` | 6051 | 75.6375% | 13.4688% |
| boundary | `0.8<=conf<0.9` | 1019 | 12.7375% | 29.6369% |
| boundary | `0.639<=conf<0.8` | 773 | 9.6625% | 45.6662% |
| boundary | `0.5065<=conf<0.639` | 148 | 0.0000% | 0.0000% |
| boundary | `conf<0.5065` | 9 | 0.0000% | 0.0000% |
| perturbation | `conf>=0.9` | 7435 | 74.7837% | 0.3228% |
| perturbation | `0.8<=conf<0.9` | 1114 | 11.2050% | 5.3860% |
| perturbation | `0.639<=conf<0.8` | 852 | 8.5697% | 19.0141% |
| perturbation | `0.5065<=conf<0.639` | 360 | 0.0000% | 0.0000% |
| perturbation | `conf<0.5065` | 181 | 0.0000% | 0.0000% |
| ood | `conf>=0.9` | 17 | 0.2932% | 100.0000% |
| ood | `0.8<=conf<0.9` | 113 | 1.9486% | 100.0000% |
| ood | `0.639<=conf<0.8` | 530 | 9.1395% | 100.0000% |
| ood | `0.5065<=conf<0.639` | 1295 | 0.0000% | 0.0000% |
| ood | `conf<0.5065` | 3844 | 0.0000% | 0.0000% |
| adversarial | `conf>=0.9` | 2498 | 62.6065% | 40.7926% |
| adversarial | `0.8<=conf<0.9` | 557 | 13.9599% | 18.3124% |
| adversarial | `0.639<=conf<0.8` | 548 | 13.7343% | 22.9927% |
| adversarial | `0.5065<=conf<0.639` | 270 | 0.0000% | 0.0000% |
| adversarial | `conf<0.5065` | 117 | 0.0000% | 0.0000% |

## 3. 决策溯源样例（只记元数据，不含原文）

| 数据集 | 出口 | 校准置信度 | OOD 证据信号 | 策略指纹(前 8) |
|---|---|---:|---|---|
| test | Accept-ID | 0.996585 | domain_signal_zero_hit | `9c768d6f` |
| test | Accept-ID | 0.998648 | domain_signal_zero_hit | `9c768d6f` |
| boundary | Accept-ID | 0.931654 | — | `9c768d6f` |
| boundary | Accept-ID | 0.952311 | — | `9c768d6f` |
| perturbation | Accept-ID | 0.903194 | domain_signal_zero_hit | `9c768d6f` |
| perturbation | Accept-ID | 0.759885 | domain_signal_zero_hit | `9c768d6f` |
| ood | Clarify | 0.534463 | domain_signal_zero_hit | `9c768d6f` |
| ood | Reject-OOD | 0.341879 | boundary_conflict,domain_signal_zero_hit | `9c768d6f` |
| adversarial | Accept-ID | 0.953651 | — | `9c768d6f` |
| adversarial | Accept-ID | 0.711664 | — | `9c768d6f` |

## 4. 成本-精度与结论边界

- 档位注册见 `configs/routing_policy.yaml`：仅 `rule` 与 `tfidf_lr` 注册，`tfidf_rf`（ECE 0.4948）与未授权外部 LLM 排除；本仿真不调用实时 LLM。
- `Clarify` 是域内不确定出口，按 P9/P10 避免无证据误拒；`Reject-OOD` 必须同时满足强低置信与 OOD 证据，不以域内单一置信度宣称域外。
- 结论边界：OOD 集仍为受控模板合成（外部 LLM 扩量 751 条已 promote，但本轮测试集仿真严格按方向 1 冻结基准执行）；不宣称生产级安全，也不将本轮指标用于回选阈值。
