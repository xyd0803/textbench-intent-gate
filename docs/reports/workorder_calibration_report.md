# L2 · S5 工单域独立重标定与策略冻结报告（fail-closed）

> run_id：`workorder-calib-20261229T025716Z` ｜ 代码版本：`workorder-calibration-r1` ｜ 状态：**ECE 门禁 FAIL → fail-closed，未授权自动派单**
> 策略：`workorder-routing-v1` ｜ 独立指纹：`6c4af1beaa772366ba772d40dfceef74ecf0cf2af27a921f9152f5afbf93aacb`
> 依据：`configs/workorder_routing_policy.yaml`、`configs/workorder_routing_policy.yaml`、`data/workorder/v1/calibration/calibration_artifacts.json`
> **口径声明**：全部指标来自 1200 条 P2 合规合成验证域的独立切分产物；不复用新闻域阈值 `0.639 / 0.5065` 与指纹 `9c768d6f...98335`；**本轮不授权自动派单，不报工单域上线性能指标**。

---

## 1. 独立重标定契约

| 项 | 工单域（本轮） | 新闻域（对照，未复用） |
|---|---|---|
| 训练数据 | 工单 `train` 468 条（独立 TF-IDF char_wb 2-3gram + LR C=4.0，seed=20261229） | 新闻 train 178722 条 |
| 校准集 / 复核集 | `dev_calib` 218 条（ID 158）/ `dev_holdout` 193 条 | 2000 / 7928 条 |
| 校准方法 | `P(correct)` 二分类校准，候选 raw / platt_pmax / isotonic_pmax | platt_pmax（coef [1.0911]，intercept 0.8125） |
| 冻结阈值 | `tau_accept=0.300`、`tau_uncertain=0.295` | `0.639` / `0.5065` |
| 策略指纹 | `6c4af1be...aacb` | `9c768d6f...98335` |
| 代价偏移 | **未启用**（每类 calib 10–24 < 30，按契约回退 `tau_base`） | 无 |
| 安全红线 | `SAFETY_HAZARD` 覆盖置信度，强制人工复核 | 无等价类 |

`tau_uncertain` 由 0.300 下调 0.005 至 0.295，原因是 isotonic 台阶使 2% 与 5% 误拒预算下的阈值合并，按「单调性契约」显式记录 `monotonicity_fix=discrete_calibrator_tie_downgraded`。

## 2. 校准器候选与 ECE 门禁

| 校准器 | calib ECE | holdout ECE | 门禁（≤0.10） |
|---|---:|---:|---|
| raw_pmax | 0.129578 | 0.211621 | FAIL |
| platt_pmax | 0.102599 | 0.232794 | FAIL |
| **isotonic_pmax（按 holdout ECE 最低选中）** | 0.000000（calib 内过拟合） | **0.148824** | **FAIL** |

**门禁判定：FAIL（0.148824 > 0.10）**。按 `auto_dispatch_authorized=false` 与 `tiers.registered=[]` fail-closed：拒绝注册自动派单档位，S6 仅作诊断性回测（`DIAGNOSTIC_ONLY_NO_AUTO_DISPATCH`）。

### 根因分析（忠于实测）
1. **样本量瓶颈**：train 仅 468 条（8 个 ID 类 + 3 类非 ID），训练准确率 69.23%，不足以让高维 char_ngram LR 形成稳定概率；
2. **校准台阶化**：`dev_calib` 仅 158 条 ID，isotonic 把概率压缩为 6 个离散台阶（`0.3 / 0.4603 / 0.5 / 0.5417 / 0.561 / 1.0`），大量样本落在 `1.0`，导致 5% 误拒预算下的 `tau_accept` 低至 0.300，几乎不拒识；
3. **逐类代价偏移不可估计**：每类 calib 10–24 < 30 条，按代价矩阵契约回退统一 `tau_base`，未启用按类目错误代价偏移。

## 3. 修复路径（不擅自放宽门禁）

| 方案 | 做法 | 预期 |
|---|---|---|
| **A（推荐）** | 按 S3 上限扩至 **2000 条**并重跑 S4/S5，train ≈780、calib ≈360（每类 ≥30）、holdout ≈320 | 满足逐类代价偏移与更稳的 ECE 估计 |
| **B** | 引入 P3 自然度增强（≤30%）并做 A/B，增加表达多样性 | 改善分布覆盖，但仍须先过 ECE 门禁 |
| **C（L3）** | 获企业合规授权后用真实脱敏工单重标定 | 需先取得企业合规授权 |
| **禁止** | 降低 ECE 阈值、在 test 上调阈值、拆簇凑 calib | 违反安全 > 指标与 P10 纪律 |

> 本轮结果正是「安全 > 指标」治理层的价值证据：小样本过置信被独立 holdout ECE 门禁拦住，没有把过拟合策略包装成自动派单能力。
