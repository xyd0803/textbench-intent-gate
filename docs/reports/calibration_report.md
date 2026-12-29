# M3 · 独立校准集冻结与概率校准报告

- run_id：`m3-calibration-20261226T120128Z` ｜ 代码版本：`m3-calibration-r1` ｜ 生成时间：2026-12-26T12:01:28Z
- 上游基线：`baseline-20261226T095020Z-d3e7adec`（制品指纹 `dfd6b83f8512`）｜ 切分 `v1`
- 策略指纹：`9c768d6f9d8d3ee94654b2650daf24ebad2ce945f28ccb015c07fb8b68d98335` ｜ 校准集索引指纹：`8cbaf0f82fae`
- **隔离声明**：`test`（9928）与四类基准集（27731）**全程未读取、未参与校准与阈值标定**。`test_touched=false`、`benchmark_touched=false`。

## 1. 冻结校准集设计

- 来源：`data/clean/v1/dev.txt`（9928 条，10 类）；按类别确定性分层留出 **200 条/类**，合计 **2000 条**，seed=`20261226`。
- 剩余 **7928 条**作为 `dev_holdout`，仅用于验证校准器泛化，不参与拟合；后续 M4 的测试集评估只评一次。
- 校准目标：将 LR 档位最大概率 `probs_max` 与间隔 `margin` 映射为 **P(correct)** 置信度，供方向 2 分级路由与双出口拒识使用；不修改原始模型与任何基准集。
- 方法边界：缓存仅含 `probs_max` 与 `margin`（无完整 10 类概率向量），故采用「置信度二分类校准」而非完整 Temperature Scaling 重归一化；表述上不宣称标准温度缩放，口径如实记为 Platt / Isotonic 置信度校准。

## 2. 校准前后对比（校准集 / holdout 双列）

| 校准器 | 校准集 ECE | holdout ECE | 校准集 Brier | holdout Brier | holdout AUC |
|---|---:|---:|---:|---:|---:|
| `raw_pmax` | 0.062427 | 0.060507 | 0.062270 | 0.064324 | 0.888228 |
| `raw_margin_as_conf` | 0.123162 | 0.122418 | 0.087245 | 0.089888 | 0.895560 |
| `platt_pmax` **← 选用** | 0.008179 | 0.004315 | 0.054339 | 0.057013 | 0.888228 |
| `platt_pmax_margin` | 0.011677 | 0.009721 | 0.053489 | 0.056680 | 0.893916 |
| `isotonic_pmax` | 0.000000 | 0.006879 | 0.052567 | 0.057445 | 0.884598 |

## 3. 冻结分级阈值（仅校准集标定）

- 主校准器：`platt_pmax`（按 holdout ECE 最低选取，避免校准确认偏倚）。
- `tau_accept = 0.639`：域内误拒上限 5%，校准集实测 5.00% / holdout 实测 5.68%（holdout 抽样波动略超预算属预期，不放宽阈值回选）。
- `tau_uncertain = 0.5065`：强低置信上限 2%，校准集实测 2.00% / holdout 实测 2.14%；满足 `tau_uncertain < tau_accept` 的单调性。
- 分级语义：`conf ≥ tau_accept` → Accept-ID；`tau_uncertain ≤ conf < tau_accept` → Clarify（域内不清晰，双出口之一）；`conf < tau_uncertain` 为强低置信候选，Reject-OOD 出口须在 M4 结合 OOD 证据联合判定，**不凭域内置信度单独宣称域外**。

## 4. 门禁与后续

- 方向 1→方向 2 四项硬门禁已全部通过（Q7 人工抽检 80/80 = 100.00%）；本报告完成 M3 的校准与阈值冻结前半段。
- 策略参数写入 `configs/routing_policy.yaml`（带指纹）；M4 在冻结策略下对 `test` 与四类基准集**只评一次**，禁止回选阈值。
- 上游数据缺口 G2/G3/G4（真实 OOD 与语言多样性）仍存在，M2 外部 LLM 授权未完成时，OOD 泛化结论须标注「仅模板合成」。
