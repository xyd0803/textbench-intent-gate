# 阶段 1 · 统一口径 CPU 基线报告（TF-IDF + RF / LR 双档位）

- run_id: `baseline-20261226T095020Z-d3e7adec` ｜ 代码版本: `stage1-baseline-r2` ｜ Python: `3.13.14`
- 数据版本: `v1` ｜ 切分制品指纹: `dfd6b83f8512892facf2d5ba49fef17444f17a5854764a35f6270a83cf06910c`
- 配置指纹: `d3e7adec6de6ad69eea0be10e67914d9d103373566a07ee9a28047833132c43d` ｜ 训练行数: 178722
- 耗时: 向量化 13.522s / RF 拟合 8.091s / LR 拟合 263.512s / 总计 300.589s

## 1. 配置（锁定可复现）

- 向量化: `{'analyzer': 'char_wb', 'ngram_range': (2, 3), 'max_features': 200000, 'min_df': 2, 'sublinear_tf': True}`
- 档位 A（树模型）: `{'n_estimators': 100, 'max_depth': 30, 'n_jobs': -1, 'random_state': 20261226}`
- 档位 B（线性模型，数据质量探针）: `{'C': 4.0, 'max_iter': 300, 'solver': 'lbfgs', 'random_state': 20261226}`
- 随机种子: `20261226`；无外部语料、无 GPU 依赖；预测与置信度缓存 `v1/baseline_preds.json`（不入库）

## 2. 统一口径指标（dev / test × 两档位分列，不合并）

| 数据集 | 行数 | ID 行数 | OOD 行数 | Accuracy | Macro-F1 | ECE | Accept-ID | Reject-OOD | OS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1:rf:dev | 9928 | 9928 | 0 | 68.2816% | 69.5534% | 0.495627 | - | - | - |
| v1:rf:test | 9928 | 9928 | 0 | 67.9089% | 69.0731% | 0.494781 | - | - | - |
| v1:lr:dev | 9928 | 9928 | 0 | 91.9823% | 91.9899% | 0.060894 | - | - | - |
| v1:lr:test | 9928 | 9928 | 0 | 92.0830% | 92.0886% | 0.062786 | - | - | - |

口径定义：Accuracy / Macro-F1 / ECE（10 分箱最大概率校准误差）均按 `textbench/evaluate.py` 统一计算；
per-class 与混淆对可拆解；拒识指标（Accept-ID / Reject-OOD / OS）在引入 OOD 基准集后启用，当前纯 ID 集不计算。

## 3. 主要混淆对（test，Top 15，非对角）

| 档位 | 真实类别 | 预测类别 | 条数 |
|---|---|---|---:|
| RF | entertainment | sports | 223 |
| RF | politics | sports | 197 |
| RF | society | sports | 190 |
| RF | stocks | sports | 183 |
| RF | realty | sports | 169 |
| RF | science | sports | 158 |
| RF | game | sports | 143 |
| RF | society | entertainment | 138 |
| RF | finance | sports | 114 |
| RF | entertainment | game | 91 |
| RF | finance | stocks | 86 |
| RF | education | entertainment | 84 |
| RF | realty | entertainment | 71 |
| RF | stocks | finance | 63 |
| RF | science | stocks | 58 |
| LR | finance | stocks | 45 |
| LR | science | stocks | 39 |
| LR | game | science | 36 |
| LR | stocks | finance | 34 |
| LR | science | game | 28 |
| LR | stocks | science | 26 |
| LR | society | education | 26 |
| LR | society | politics | 22 |
| LR | education | society | 20 |
| LR | politics | society | 20 |
| LR | realty | stocks | 19 |
| LR | stocks | politics | 18 |
| LR | science | society | 18 |
| LR | politics | stocks | 18 |
| LR | realty | finance | 16 |

## 4. per-class F1（test）

| 类别 | RF Precision | RF Recall | RF F1 | LR Precision | LR Recall | LR F1 | Support |
|---|---:|---:|---:|---:|---:|---:|---:|
| finance | 83.4107% | 72.2613% | 77.4367% | 92.9448% | 91.3568% | 92.1439% | 995 |
| realty | 95.0820% | 60.3538% | 73.8383% | 95.3159% | 91.0510% | 93.1346% | 961 |
| stocks | 71.1785% | 62.0549% | 66.3043% | 86.5686% | 89.8271% | 88.1677% | 983 |
| education | 77.4472% | 80.9428% | 79.1564% | 94.9950% | 95.1856% | 95.0902% | 997 |
| science | 75.0000% | 63.4269% | 68.7296% | 88.2234% | 87.0741% | 87.6450% | 998 |
| society | 85.7143% | 52.8529% | 65.3870% | 89.3532% | 89.8899% | 89.6208% | 999 |
| politics | 76.3743% | 65.4309% | 70.4803% | 90.0098% | 92.0842% | 91.0352% | 998 |
| sports | 37.8531% | 87.1000% | 52.7719% | 96.1039% | 96.2000% | 96.1519% | 1000 |
| game | 80.8602% | 75.4263% | 78.0488% | 94.8065% | 93.3801% | 94.0879% | 997 |
| entertainment | 58.2591% | 58.9000% | 58.5778% | 92.9342% | 94.7000% | 93.8088% | 1000 |

## 5. 排查结论：RF 类别偏置与过置信（数据质量探针已验证）

- RF 在 test 上 Macro-F1 仅 **69.0731%**、ECE **0.4948**，预测 sports 达 2301/9928（真值 1000，sports F1 52.7719%），存在显著过预测与过置信。
- 同一向量化与同一 `v1` 切分上，线性探针 LR 达 Macro-F1 **92.0886%**、ECE **0.0628**、sports F1 96.1519%。
- **结论**：缺陷来自树模型在高维稀疏 char n-gram 上的类别分裂偏置，非数据切分或标注问题；线性档位可作为可信探针。
- **工程含义（支撑方向 2）**：① ECE 差异（0.495 vs 0.063）实证「原始概率不可直接用于置信度路由」，必须先做校准；② 档位注册与分层评测是必需能力，禁止用单一模型分数代表数据质量。
- **烟测陷阱记录**：v1 输出按 `(label, source_rank, source_line_no)` 排序，因此 `train[:20000]` 与 `dev[:1000]` 均为单一类别，早期 2 万子集烟测得到 99.6% 假高准确率。若需子集烟测，必须分层抽样，不得顺序切片。

## 6. 口径隔离说明

- 原始 train 180000 / dev 10000 / test 10000 存在跨集精确泄漏与标签冲突，其随机森林、FastText、BERT、量化等日志指标均来自不同切分与评测口径。
- 本报告所有数字基于防泄漏重建切分 `v1`（train 178722 / dev 9928 / test 9928），不同切分与口径不可直接相减或拼接成提升幅度。
- 后续所有档位（FastText / BERT / 路由）必须在同一 `v1` 切分与同一评测模块下出表，才可横向对照。

## 7. 质量门禁数值建议（历史快照）

基于本轮实测提出的门禁建议值如下（历史快照；最终生效值以冻结配置与对应账本为准）：

1. **泄漏容忍度 = 0**：已锁定原则，重建后实测 0/0/0，继续生效。
2. **主集标签冲突容忍度 = 0**：57 个冲突簇（117 行）已 100% 隔离，主集实测 0。
3. **规则可验证合成样本自检通过率 = 100%**：未通过样本一律隔离并计数（阶段 2 执行）。
4. **人工抽检一致率下限建议 ≥ 95%**：针对非规则可验证样本；当前尚未抽检，需在阶段 2 合成集上实测后确认。
5. **合成数据占比上限建议 ≤ 30%**：指「评测总样本中合成样本占比」上限，主集保持 0% 合成；专项集内部可 100% 合成但须独立分列，不得混入主集。

> 第 4、5 项为当时的建议值，最终门禁以冻结配置与落账记录为准。

## 8. 复现命令

```text
cd <PROJECT_ROOT>
python -m textbench.baseline
```
