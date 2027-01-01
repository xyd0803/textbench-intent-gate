# B4 · BERT 独立校准、独立阈值与同口径分级路由仿真报告（冻结，含 B5 初筛裁决）

- run_id：`b4-bert-calibration-20270101T080254Z` ｜ 代码版本：`b4-bert-calibration-r1`
- 协议指纹：`c5da29dc80e31499...df59`（与 B2/B3 同源，bert_finetune.py SHA256）｜ ckpt：`lr5.0e-05/best.pt`（epoch 5，dev F1 0.944390）
- 机器制品：`docs/reports/bert_b4_calibration.json` ｜ 协议依据：`docs/16` §5–§6
- **隔离纪律**：校准器拟合与阈值标定仅用 dev 冻结校准集（与 M3 同一批 2000 行，索引 SHA256 零偏差）；test 与四类基准集仅在仿真回合只读一次，全程未参与选型。

## 1. 链路一致性 sanity

dev 9928 逐条重算 macro-F1 = **0.9443899**，与 B2 epoch5 checkpoint 记录 0.9443899229815431 逐位一致（`pass=true`）；LR/BERT/`dev.txt` 三方 y_true 逐条一致。

## 2. BERT 独立校准器（不复用 LR 校准器与阈值）

| 校准器 | 校准集 ECE | holdout ECE | holdout Brier |
|---|---:|---:|---:|
| `raw_pmax` | 0.028099 | 0.034028 | 0.055812 |
| `platt_pmax` | 0.008663 | 0.007111 | 0.038626 |
| **`isotonic_pmax` ← 选用** | 0.004913 | **0.006689** | 0.038606 |

- 选型规则与 M3 同构：holdout ECE 最低，平手按序 → `isotonic_pmax`。
- **g2 达成**：校准后 holdout ECE **0.006689 ≤ 0.01**（B3 原始 ECE 0.0361 → 校准后压缩 81%），域内概率质量与 LR 校准后 0.004315 同量级。
- 口径留账：BERT 推理缓存仅含 `probs_max`（无完整概率分布），`platt_pmax_margin` 双特征校准器不可得；与 LR 的「置信度二分类校准」同口径、单特征。

## 3. BERT 独立阈值（按域内误拒预算标定，不复用 LR 0.639/0.5065）

| 参数 | BERT（候选策略，仅留账） | LR（冻结主策略 `m3-routing-v1`） |
|---|---:|---:|
| `tau_accept`（误拒上限 5%） | **0.5915** | 0.639 |
| `tau_uncertain`（误拒上限 2%） | **0.586** | 0.5065 |
| 校准集实测误拒@accept / @uncertain | 5.00% / 2.00% | 5.00% / 2.00% |
| holdout 实测误拒@accept / @uncertain | 4.37% / 2.22% | 5.68% / 2.14% |

候选策略 `bert-routing-b4-candidate`（指纹见 JSON）**不写入** `configs/routing_policy.yaml`，不替换 `m3-routing-v1`。

## 4. 同口径分级路由仿真（test 9928 + ood 5799，只评一次）

| 指标 | BERT（校准+独立阈值） | LR（冻结策略 S2_test_ood 历史锚点） |
|---|---:|---:|
| Accept-ID（接受且正确 / test） | **92.6068%** | 89.1922% |
| Reject-OOD | **16.6063%** | **66.2873%** |
| OS 调和均值 | 28.1625% | **76.0526%** |
| 域内误拒率 | **3.2635%** | 5.3787% |
| OOD 漏拒率（误接受） | **83.3937%** | 33.7127% |

BERT 域内全面占优（接受率高 3.4pp、误拒低 2.1pp），但 **OOD 拒识崩塌：漏拒 83.39% vs LR 33.71%**。

## 5. B5 初筛裁决（预注册门槛 docs/16 §6，单种子 20261231）

| 门槛 | 内容 | BERT 实测 | 判定 |
|---|---|---|---|
| g1 | McNemar p<0.05 且 Macro-F1 ≥ +0.5pp | p=1.6e-16、+2.0575pp | **PASS** |
| g2 | 校准后 ECE ≤ 0.01 | 0.006689（isotonic，holdout） | **PASS** |
| g3 | 误拒 ≤6% 且 OOD 漏拒 ≤34% | 误拒 3.26% ✓ / 漏拒 **83.39%** ✗ | **FAIL** |
| 结论 | 三项须同时满足 | — | **`KEEP_LR`** |

**裁决：`KEEP_LR`。** BERT 作为对照档位留账；主叙事与冻结策略 `m3-routing-v1` 不变；README 实测摘要增加一行对照说明。g3 结构性失败与种子无关（见 §6 诊断），初筛 FAIL 即终裁，**不再消耗机时补种子 42/7**（3 种子口径是「替换须通过」的确认条件，替换已不可能）。

## 6. Post-hoc 诊断：为什么换校准器也救不了（不影响裁决，仅归因）

原始 p_max 分布：域内 holdout p50=**0.9995**（几乎饱和），OOD p50=**0.9386**、<0.5 仅 8.59%——两分布高分位大量重叠。各校准器下 OOD 进入 Reject 判定区（conf < tau_uncertain）的上限：

| 校准器 | holdout ECE | OOD 可拒上限 | 对比门槛要求 ≥66% |
|---|---:|---:|---|
| `raw_pmax` | 0.034028 | 21.26% | 差 45pp |
| `platt_pmax` | 0.007111 | 21.26% | 差 45pp |
| `isotonic_pmax`（选用） | 0.006689 | 16.61% | 差 50pp |

**结构性根因**：BERT 的表示空间把 OOD 输入也编码到高置信区，单特征（p_max）在域内/域外间不可分，任何仅用域内数据拟合的 P(correct) 校准器在原理上无法同时满足「域内 ECE 达标」与「OOD 拒识 ≥66%」。LR 能做到 66% 拒识，靠的是 TF-IDF 线性模型对词表外输入的天然低概率（域外 p_max 分布与域内可分），而非校准器本身。

**方法论结论**：分类能力（g1）与置信度可用性（g3）是两个独立维度。BERT 分类显著更强，但其 softmax 置信度**不能直接作为分级路由信号**；预训练模型接入带拒识的路由层，需要超出本轮协议的额外手段（完整概率分布的 margin/energy/entropy OOD 证据、域外感知校准、或专用 OOD 检测器），均列为后续工作，不回改本轮裁决。

## 7. 口径差异与边界留账

1. BERT 缓存仅 `probs_max`：margin 不可得 → OOD 证据仅 `domain_signal_zero_hit` / `cross_class_rule_conflict`（纯文本+规则，与模型无关）；LR 侧第三个信号 `boundary_conflict`（margin<0.10）在 BERT 侧不可得。该差异方向上对 BERT 不利（证据更少、Reject 更保守），即使补齐 margin，§6 已证明 OOD 可拒上限 16.6%–21.3% 仍远低于门槛，结论不变。
2. LR 锚点数字引自 `docs/reports/backtest_comparison.md` 历史冻结值（S2_test_ood），未重算。
3. 本轮仿真覆盖 test + ood（与 LR 同口径对照）；boundary/perturbation/adversarial 的 BERT 原始行为已在 B3 报告留账（boundary argmax 62.95%），不进入路由裁决口径。
4. OOD 压力集为受控模板合成，结论边界同 M4：不宣称真实世界域外分布。

## 8. 后续工作（不阻塞本轮裁决）

- 若未来引入 BERT 档位：先补齐完整概率分布缓存 → 评估 margin/energy 信号的 OOD 分离度 → 在冻结校准集+受控合成 OOD 上重新标定 → 全新预注册协议，另立裁决。
- `requirements-bert.txt` 落库；`tests/test_bert_compare.py` 指标函数测试补齐。
