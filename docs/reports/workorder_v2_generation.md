# L2 v2 · V1 P2 合规合成 2000 条与三道门禁账本

> run_id：`workorder-v2-gen-20261229T033424Z` ｜ 代码版本：`workorder-v2-p2-r1` ｜ 判定：**PASS / GO**
> 本轮契约：Q1 均衡 1.33:1 + H2=R1+R2 + `domain_signal_zero_hit` 判 Reject-OOD + V1 仅 P2
> **口径声明**：全部为 P2 合规合成验证域，零真实企业工单、零新闻语料出域；v1 冻结产物与新闻域策略均未改动；本轮尚未抽检、切分、重标定与回测，**不报任何工单域性能指标**。

## 1. 冻结契约（5 份 SHA256）

| 契约 | SHA256 |
|---|---|
| `workorder_classes.yaml` | `a324386f1c5254955eb9479f8e649ce76b696cfacb9ca7ca4d26b969482ec34f` |
| `workorder_cost_matrix.yaml` | `c43b9a8e420a5fa1e8bb647e24eb9aaa4e282f119ca40200806f533788100c22` |
| `workorder_synth_templates.yaml` | `a259871e6ed9ffe79ecbbf377ce04e1f25745999b400ac3c6fd98441a97db6e9` |
| `workorder_synth_templates_full.yaml` | `e9a4186ed2bff5a89388a45ff4ba4568afa43c15a9a00de1ff4d44d2142476da` |
| `workorder_synth_templates_v2.yaml` | `73ad1498e0286df747909ab03f4c7e580d0c55328d99f78a2001a15f33b630ca` |

## 2. 三道门禁实测

| 门禁 | 标准 | 实测 | 判定 |
|---|---|---|---|
| G1 一致性 | 14 字段、谱系匹配、PII 0、15–120 字、2000 条 | 2000 条；schema 错 0、PII 0；长度 15–67（均值 37.38）；生成期隔离 38 | **PASS** |
| G2 碰撞 | 内部精确 0、跨簇近邻 0、新闻域精确 0、Jaccard ≤0.55 | 内部精确 0、跨簇近邻 0、新闻域精确 0、最大 3-gram Jaccard **0.16** | **PASS** |
| G3 分布 | Q1 配额精确、簇规模 3–12、别名 ≥30 | ID 1400 / OOD 300 / Clarify 200 / Adv 100；头尾比 1.33:1；171 簇规模 11–12；别名 67 组 | **PASS** |

## 3. Q1 逐类配额核对

| 类目 | 目标 | 实测 |
|---|---:|---:|
| `EQ_REPAIR` | 200 | 200 |
| `QUAL_DEFECT` | 190 | 190 |
| `PROC_ANOMALY` | 180 | 180 |
| `MAINT_ROUTINE` | 175 | 175 |
| `SPARE_CONSUMABLE` | 175 | 175 |
| `FACILITY_UTILITY` | 170 | 170 |
| `METROLOGY` | 160 | 160 |
| `SAFETY_HAZARD` | 150 | 150 |

## 4. 历史快照（本轮对应 V2，后续迭代见 V3–V5 与 P3/P4 报告）

- V2 ≥80 条人工抽检落账 → V3 簇级原子切分 → V4 强硬闸版本化重标定 → V5 回测
- 新闻域冻结策略 `m3-routing-v1`（0.639 / 0.5065）与工单 v1 策略 `6c4af1be...aacb` 不变。
