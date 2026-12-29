# L2 v2 · V4 H2 硬闸 + 逐类代价偏移独立重标定与策略冻结

> run_id：`workorder-v2-calib-20261229T064403Z` ｜ 代码版本：`workorder-v2-calibration-r1`
> 策略：`workorder-routing-v2` ｜ 指纹：`092f65e3c4a085845989dccc875bd73501d3b901dd44de4ec8384d35f1e64c66`
> 状态：**holdout ECE 门禁 PASS（0.032839 ≤0.10），允许注册自动档位（仍受 H2 硬闸与 SAFETY_HAZARD 覆盖）**
> 口径：**P2 合规合成验证域**，非真实生产工单；与新闻标题域不混算、不复用阈值；test/stress 全程未接触。

## 1. 独立性与口径修正（相对 v1）

| 项 | v1（历史） | v2（本轮） |
|---|---|---|
| 分类器训练行 | 全行（含非 ID 层标签） | **仅 ID 行**拟合 8 类 TF-IDF(char_wb 2-3gram)+LR |
| 校准器拟合/ECE 分母 | 全行（非 ID 行按错误计入） | **仅 ID 行**（修正 R5 口径 bug） |
| 准确率分母 | 曾误将非 ID 行计入分子分母 | 仅 `tier=id` 行（显式标注） |
| OOD 证据 | 含高误报 `template_outlier` | **废止 `template_outlier`**（R4） |
| 硬闸 | 仅 `SAFETY_HAZARD` 类目覆盖 | **H2 = R1 强 OOD 证据闸 + R2 安全关键词闸** |
| 逐类代价偏移 | 未启用（calib 各类 <30） | **启用**（每类 calib 35–36 ≥30） |
| holdout ECE | 0.148824（FAIL，fail-closed） | **0.032839（PASS）** |

> v1 与 v2 口径不同，**指标不可直接相减**；v1 策略 `6c4af1be...aacb`、新闻域 `m3-routing-v1`（`0.639 / 0.5065`，`9c768d6f...98335`）均未改动。

## 2. 校准与阈值

- train 854（ID 572）/ dev_calib 399（ID 282）/ dev_holdout 267（ID 185）。
- ID 准确率：train **100.00%**、dev_calib **97.87%**、dev_holdout **97.30%**（仅 ID 分母）。
- 校准器候选（holdout ECE）：raw 0.298300、platt **0.032839**、isotonic 0.034376 → 选中 `platt_pmax`。
  - 披露：校准器按 dev_holdout ECE 最小选型（模型选择），**阈值不由 holdout 回选**；`P(correct)` 为置信度二分类校准，不宣称完整温度缩放。
- `tau_base = 0.9305`、`tau_uncertain = 0.5585`（在 dev_calib ID 上按 5%/2% 误拒预算标定）。

## 3. 逐类错派代价偏移（Q1 已确认）

- **契约符号修订（如实披露）**：v1 `workorder_cost_matrix.yaml` 公式写为 `tau_base + λ·(Ē − E_cost(c))/Ē`，与「错派代价越高 → 阈值越高」语义相反。v2 新增第 6 份冻结契约 `configs/workorder_cost_matrix_v2.yaml`（指纹 `0524488e...06ad9c`），修正为 `(E_cost(c) − Ē)/Ē`，并将 `tau_hi` 由 0.90 扩至 0.98 以容纳 `tau_base=0.9305`；**v1 契约与策略不覆盖**。符号修订前的两份中间策略制品已归档为 `*_formula_sign_v1.*` 与 `*_formula_code_v1.*`。
- `E_cost(c) = Σ_j P(j|c)·C(c,j)` 在 dev_calib 上用校准前 LR 概率估计，`Ē = 3.001804`；单调性与上下界校验通过。

| 类目 | E_cost(c) | tau_accept(c) |
|---|---:|---:|
| SAFETY_HAZARD | 12.374026 | **0.980000**（最高，代价最高） |
| METROLOGY | 2.046314 | 0.898669 |
| FACILITY_UTILITY | 2.437474 | 0.911700 |
| MAINT_ROUTINE | 2.394310 | 0.910262 |
| SPARE_CONSUMABLE | 1.737128 | 0.888369 |
| QUAL_DEFECT | 1.057774 | 0.865738 |
| EQ_REPAIR | 0.990911 | 0.863511 |
| PROC_ANOMALY | 0.976497 | 0.863030 |

## 4. H2 硬闸与 dev_holdout 静态回放（非 test 指标）

- **R1 强 OOD 证据闸**：`domain_signal_zero_hit / insufficient_info / prompt_injection / negation_trap`；其中零域内信号判 `Reject-OOD`，其余判 `Clarify`（Q1 评审已确认语义）。
- **R2 安全关键词闸**：命中安全红线词即转 `HumanReview-Safety`；`SAFETY_HAZARD` 类目始终强制人工复核。推理期安全闸较标注期盲审契约更保守，属「安全 > 指标」的有意设计。
- **未启用**：R3 `cross_class_rule_conflict` 硬闸（评审确认误伤 38/133 过高）。

dev_holdout 267 条只读回放：ID 准确率 0.827027、ID 误拒率 0.172973、接受档内误派率 0.019608、**OOD 漏拒率 0.111111（4/36）**、Clarify/Adversarial 接受率 0、**高风险漏放 0**、代价加权损失 49、人工负担 41.20%。

> **已披露缺口**：4 条 OOD 漏拒均为「会员积分兑换规则更新，有效期由九十天调整为六十天」，因「有效期」字面命中 `METROLOGY` 域内信号而未被 R1 拦住；按 P10 纪律不在冻结后回选阈值或临时加规则，留作 v3 数据/规则迭代项。

## 5. 授权与边界

- `auto_dispatch_authorized = true`，`tiers.registered = [tfidf_lr_h2]`；任何自动派单仍受 H2 硬闸与 `SAFETY_HAZARD` 人工闸覆盖，不输出停机/隔离/解除联锁等高风险动作。
- 本策略仅适用于 P2 合规合成验证域；真实生产工单须经 L3 合规授权后重新独立标定。
