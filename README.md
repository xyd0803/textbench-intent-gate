# TextBench-CN

中文短文本的数据治理与分级拒识实现。

闭集分类模型通常会把域外输入也强行归入某个已知类别。项目围绕这个问题实现了防泄漏切分、规则基准、受控合成、独立校准、分级拒识与策略回测，并把阈值与评测结果冻结留账。遇到不确定的样本，优先转澄清或人工，而不是放宽自动处理范围换取表面准确率。

仓库提供数据底座、评测基准与决策层实现，CPU 可跑，运行时依赖为 numpy、scikit-learn、PyYAML（pytest 仅用于测试），不需要 GPU 或常驻外部服务。

![核心链路](docs/assets/pipeline.svg)

## 项目定位与应用场景

项目覆盖两个中文短文本场景：中文新闻标题分类使用真实标题数据完成完整评测；制造业设备报修与质量缺陷工单分派在合规合成验证域内验证决策层迁移。两个场景共用同一套方法内核，数据与结论严格分账。

| 场景 | 定位 | 已验证内容 |
|---|---|---|
| 中文新闻标题 10 类分类 + 开放域拒识 | 真实标题数据，完整评测 | 198,578 条防泄漏主集、27,731 条四类分层基准、Platt 校准 holdout ECE 0.004315、冻结策略 `m3-routing-v1`（`0.639 / 0.5065`）与 S0/S1/S2 回测 |
| 制造业设备报修 / 质量缺陷工单分派前段 | 目标应用域，在合规合成验证域内完成决策层迁移验证 | 初版因校准误差超标未放行，修订后依次完成 2000 条合规合成、80/80 抽检、171 簇六项零泄漏、独立重标定 ECE 0.032839、硬闸与逐类代价偏移，并补充自然度增强与独立模拟评测集 |

决策层只输出候选类别与建议；班组技能、备件库存、排班以及停机、隔离等安全联锁仍由人工与既有生产系统负责。

## 场景展开：新闻标题与制造业工单

### 新闻标题分类：常见而可靠的验证起点

新闻标题分类是短文本分类里最常见的落地形态之一，类别边界相对清晰、标注成本可控：

- **常见用途**：栏目归档、内容分发、标签维护。
- **验证环节**：10 类标题经过等价簇防泄漏切分、31 条边界规则与四类压力集、独立校准与冻结阈值、分级出口路由和策略快照回测。
- **双重作用**：既是一套可复现的分类基线，也为工单域的决策层迁移提供方法依据。

### 制造业设备与质量工单分派：业务价值与适用性

设备报修单和质量缺陷单的难点不在「分几类」，而在现场文本形态和错派代价：

- **口语与别名**：同一故障可能被写成「温度高」「过热」「轴承发烫」，需要类目契约与别名映射支撑，而不是只靠词面匹配。
- **模板重复**：同设备、同模板的重复报修若随机切分，离线指标会虚高；按设备与模板做簇级原子切分，才能更接近新数据到来时的分布。
- **错派代价不对称**：把故障单错分到咨询类，可能延误维修、影响产线；因此「不确定就不自动派」比单纯追求准确率更有业务价值。
- **分流贴合现场实践**：高置信自动派单、中置信预填建议并让班组一键确认、低置信兜底转人工；阈值按类目错误代价分别设定，并要求置信度经过校准。

决策层的对应关系是同构的：`Accept-ID` 对应高置信自动派单，`Clarify` 对应信息不足或类目边界模糊时补问与确认，`Reject-OOD` 对应未知故障兜底转人工；安全关键词与 `SAFETY_HAZARD` 走强制人工复核。

边界：真实生产工单尚未获得授权，本项目没有真实工单上的分类或自动派单指标。

## 流程动态示意：标题命中与工单流转

![分级出口与业务流转](docs/assets/routing_exits.svg)

**[打开动态演示：标题命中与工单流转](docs/assets/flow_demo.html)**（单文件，0 外部依赖）

演示按「输入 → 脱敏与簇切分 → 校准置信度 → 硬闸与阈值 → 出口命中」五步逐段点亮，支持播放/暂停、单步切换与 1×/2× 速度：

- **新闻标题命中**：3 条冻结策略 `m3-routing-v1` 的离线预计算样例，覆盖 `Accept-ID` / `Clarify` / `Reject-OOD`，展示校准置信度与 OOD 证据如何共同决定出口。
- **工单命中与流转**：5 条合规合成工单按 `workorder-routing-v2` 计算的判定结果，覆盖设备报修与质量缺陷自动派单、安全红线强制人工、边界澄清、域外兜底；并附 480 条回测出口分布动画（317 / 30 / 56 / 77）。

## 核心价值与设计取舍

| 取舍 | 做法 | 实证结果与原因 |
|---|---|---|
| **拒识与校准一起设计** | Platt 校准 + OOD 证据信号 + 分级出口 | OOD 误接受率 100% → 33.71%，域内误拒 5.38%；单阈值方案调和均值更高但误拒更高，因此没有回选阈值追指标 |
| **等价簇原子切分** | 精确键 + SimHash64 + `template_id` / `device_group` 强约束 Union-Find | 同模板、同设备重复报修不跨 split；新闻域与工单域切分审计均为六项零泄漏 |
| **阈值先冻结，测试集只评一次** | 独立校准集标定，策略写入带 SHA256 指纹的文件，回测只重放快照 | 不用测试结果反推参数；新闻域与工单域各自校准，不混训、不混算、不复用阈值 |
| **门禁不过就停（fail-closed）** | schema、碰撞、近重复、分布、抽检与合规门禁写进代码 | 外部 LLM 草稿、自然度增强样本和评测集逐道过闸；工单初版因 holdout ECE 超标主动停住，只读诊断定位 `decide()` 短路和安全类语义冲突 |
| **失败结果同样留账** | 独立复核、A/B 非正向结论原样保存，不覆盖、不挑选样本凑数 | 自然度增强与独立模拟评测集上的候选策略均未达到预注册采纳门槛，冻结策略保持不变 |

## 主要功能

| 能力 | 说明 | 主要入口 |
|---|---|---|
| 数据底座与防泄漏审计 | 只读数据接入、精确/SimHash 泄漏审计、簇级原子切分、规则真值核验 | `audit` / `split` / `rules` |
| 基线与分层基准生成 | TF-IDF + LR/RF CPU 基线、边界/扰动/OOD/对抗四类压力集、数据卡与近重复门禁 | `baseline` / `synth` / `bench-eval` |
| 校准与分级拒识 | 独立校准集、Platt/Isotonic 置信度校准与 ECE、冻结策略指纹、三出口决策与元数据日志 | `calibration` / `routing` / `simulate` / `backtest` |
| 外部 LLM 合规管线 | 脱敏、ACL、断点续跑、额度轮换、三道门禁与版本化接入；未授权时 fail-closed | `llm-pipeline` / `external-fill` / `promote` / `review` |
| 工单合成验证域 | 合规合成模板、按类目错误代价偏移、硬闸、独立重标定、冻结回测、槽位搭配守卫与 A/B | `wo-*` 系列（共 14 个命令） |
| BERT 同口径对照（云端 GPU） | 协议冻结微调、同口径推理与配对检验、对照统计、独立校准与预注册裁决 | `bert_finetune` / `bert_infer` / `bert_compare` / `bert_calibrate` |

`python -m textbench.cli list` 可查看全部 30 个业务模块；各模块也支持 `python -m textbench.<module>` 单独运行，未知命令直接拒绝。

## 实测结果摘要

所有数字来自仓库内带 `run_id` 的冻结报告，按域分列，不混算。

### 模型基线与效果提升一览

主档位为 TF-IDF + LogisticRegression。同一防泄漏切分 `v1` 上的模型档位基线为 TF-IDF + RandomForest 与 TF-IDF + LogisticRegression；后续效果提升来自独立概率校准、开放域拒识与按类目代价偏移的分级决策层。是否值得引入预训练模型，项目按预注册协议完成了 BERT 同口径对照并给出裁决（见下）。下图把「基线 → 最终」的关键指标放在同一视线内，分域三档对照见后文两张图。

![基线与效果提升一览](docs/assets/baseline_vs_final.svg)

| 模型档位（新闻 test 9,928 条，纯域内） | Accuracy ↑ | Macro-F1 ↑ | ECE ↓ |
|---|---:|---:|---:|
| TF-IDF + RandomForest（树模型探针） | 67.9089% | 69.0731% | 0.494781 |
| TF-IDF + LogisticRegression（主基线） | 92.0830% | 92.0886% | 0.062786 |
| 变化（LR − RF） | +24.1741 pp | +23.0155 pp | ↓ 87.3% |

![BERT 同口径对照与预注册裁决](docs/assets/bert_verdict.svg)

**BERT 同口径对照（预注册协议，2027-01-01 终局）**：按预注册协议（超参仅 dev 选型、test 只评一次、seed 预注册，协议以微调脚本 SHA256 冻结）云端 GPU 微调 `bert-base-chinese`（17.9 万训练样本），test 上 Macro-F1 **94.1542% vs 92.0886%**（McNemar 精确检验 p=1.6e-16，按簇 bootstrap 95% CI [+1.55, +2.57]pp），独立校准后 holdout ECE 0.006689 达标；但其 softmax 对域外样本严重过置信（p_max 中位 0.9386），独立阈值下的分级路由 OOD 漏拒 **83.39%**（冻结 LR 策略为 33.71%），未过预注册裁决门槛 → **`KEEP_LR`**：线性基线保持主档位，BERT 保留为对照档位留账。分类能力与置信度可用性是两个独立维度。证据见 `docs/reports/bert_b4_calibration.md`（含对照关键数字、裁决表与 post-hoc 归因）。

BERT 对照模块（`textbench/bert_finetune` / `bert_infer` / `bert_compare` / `bert_calibrate`）面向云端 GPU 复跑，需要 torch 与 transformers，不在主链路 CPU 运行时依赖内；协议载体脚本自入库起逐字节不变，以保证报告中的协议指纹可复核。

标注：Accuracy / Macro-F1 / ECE 均按 `textbench/evaluate.py` 统一计算，ECE 为 10 分箱最大概率校准误差；图中「校准 ECE 0.060507 → 0.004315」取自独立 holdout，与表中 test 集 ECE 分母不同，不作拼接。两域各自校准、分账评测，阈值在独立校准集冻结，测试集只评一次。证据见 `docs/reports/baseline_report.md`、`docs/reports/calibration_report.md`、`docs/reports/backtest_comparison.md` 与 `docs/reports/workorder_v2_backtest_comparison.md`。

**新闻标题（真实数据）**

![新闻域指标提升](docs/assets/metrics_news.svg)

| 指标 | 结果 | 证据 |
|---|---|---|
| 防泄漏主集 / 四类基准集 | 198,578 / 27,731 条 | `docs/reports/split_rebuild_report.md`、`dataset_cards.md` |
| ID 主测试集准确率 / Macro-F1 | 92.0830% / 92.0886% | `docs/reports/benchmark_eval_report.md` |
| 校准 holdout ECE | 0.060507 → 0.004315 | `docs/reports/calibration_report.md` |
| 冻结策略 S2（test + ood 同口径） | Accept-ID 89.1922%、Reject-OOD 66.2873%、误拒 5.3787%、漏拒 33.7127% | `docs/reports/routing_simulation.md`、`backtest_comparison.md` |
| 抽检与外部草稿 | 基准集抽检 80/80 一致；外部 LLM 1,701 条三道门禁 PASS、抽检 20/20（Wilson 下界 83.89%，按小样本条件放行） | `docs/reports/human_review_record.md`、`llm_external_validation.md` |

**制造业工单（合规合成验证域，非真实生产工单）**

![工单域指标提升](docs/assets/metrics_workorder.svg)

| 指标 | 结果 | 证据 |
|---|---|---|
| v2 P2 合成 / 抽检 / 切分 | 2000 条、171 簇、80/80（Wilson 0.954182）、六项零泄漏 | `docs/reports/workorder_v2_generation.md`、`workorder_v2_split_audit.md` |
| 独立重标定与冻结回测 | `workorder-routing-v2` ECE 0.032839；test+stress 480 条 OOD 漏拒 0%、高风险漏放 0、接受档内误派率 1.97% | `docs/reports/workorder_v2_calibration_report.md`、`workorder_v2_backtest_comparison.md` |
| 自然度增强与独立评测集 | 600 条自然度增强（混入 23.08% ≤30%，槽位搭配问题 30→0）；1200 条独立模拟评测集四道门禁 PASS | `docs/reports/workorder_p3_r2_generation.md`、`workorder_p4_generation.md` |
| 补充评测集 A/B 裁决 | 1680 条上候选策略 ID 准确率 +1.9983pp，但接受档内误派率 1.8299%→1.9958% 变差、代价改善 2 < 门槛 5 → 未采纳（`KEEP_A_NO_ADOPTION`） | `docs/reports/workorder_p4_ab_comparison.md` |

两点边界：独立模型对独立模拟评测集的两轮复核为 76/80、75/80，5 条边界争议由项目维护者按冻结类目契约仲裁（5/5 维持原标签），不构成第三方裁决；Clarify 与双信号边界存在约 5–6% 固有标注争议。真实生产工单尚未获得授权，因此没有也不报告任何真实上线指标。

## 适用场景

- 新闻标题分类、栏目归档、报修归类等中文短文本分类，需要可控的规则基准与开放域拒识。
- 制造业设备报修与质量缺陷工单分派前段，需要「高置信自动 + 中置信确认 + 低置信人工」分流，且错判代价不对称。
- 类别边界模糊、存在域外输入，或上线前需要对规则与阈值变更做可追溯回归的场景。
- 想复用这套数据治理与门禁方法，或参考其报告结构做离线评测的工程实践。

项目提供的是离线评测与决策层方法，没有部署在线服务；展示页里的决策演示是冻结策略的离线预计算。范围上聚焦分类与拒识，不涉及舆情监控。

## 快速开始

```bash
git clone <repo-url>
cd textbench-intent-gate
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest tests -q                # 141 passed / 1 skipped，无需私有数据
python -m textbench.cli list             # 列出全部 30 个业务模块
python -m textbench.cli status           # 只读冻结产物摘要
python -m textbench.rules                # 31 条边界规则 + 14 案例自洽校验
```

直接在浏览器打开 `showcase.html` 可查看离线展示页与 8 条冻结策略决策样例；打开 `docs/assets/flow_demo.html` 可播放标题命中与工单流转的动态示意。两者都是单文件，无需联网或启动服务。

复跑全链路时需要自行提供只读源数据：设置 `TEXTBENCH_DATA_DIR` 指向含 `train.txt / dev.txt / test.txt / class.txt / stopwords.txt` 的目录。规则契约以 `configs/boundary_rules.yaml` 中冻结的 `contract_sha256` 为准，可通过 `TEXTBENCH_RULES_BASELINE` 指向本地基线文件做指纹核验。外部 LLM 相关模块只读取环境变量中的凭据，默认离线 sandbox，不会把密钥写进文件或报告。

> 仓库不入库原始数据集、模型权重和大体量合成产物（见 `.gitignore`）；开发目录中的 `data/` 存放本地实测制品，不随仓库分发；克隆后需按上述方式自行准备源数据。

## 目录结构

```text
textbench-intent-gate/
├── README.md                     # 项目说明与复现方式
├── CONTRIBUTING.md               # 贡献约定与门禁纪律
├── LICENSE                       # MIT（仅覆盖自研代码与文档）
├── requirements.txt              # 3 个运行时依赖 + pytest
├── showcase.html                 # 单文件离线展示页（0 外部 CDN）
├── configs/                      # 21 份配置与契约（含历史版本与指纹清单）
├── textbench/                    # 48 个 Python 文件：数据底座、生成、校准、路由、BERT 对照、CLI
├── tests/                        # 30 个测试文件，141 passed / 1 skipped
├── docs/
│   ├── reports/                  # 47 份冻结报告与账本（含 FAIL 与归档记录）
│   ├── samples/                  # 小体量人工抽检样例
│   └── assets/                   # 核心链路图、指标图表、出口流转图、对照裁决图、动态演示与展示页截图
└── data/                         # 本地实测产物，不入库（由 .gitignore 排除）
```

## 演示与文档

![展示页预览](docs/assets/showcase-preview.png)

`showcase.html` 是单文件离线页面，包含场景定位、数据底座、门禁记录、策略快照对照、Risk-Coverage 图、8 条离线决策演示与离线评测清单。想进一步核对细节，可从下面几份材料入手：

- [docs/assets/flow_demo.html](docs/assets/flow_demo.html)：标题命中与工单流转动态演示（单步 / 自动播放 / 速度切换）
- [docs/reports/bert_b4_calibration.md](docs/reports/bert_b4_calibration.md)：BERT 同口径对照的独立校准、路由仿真与预注册裁决（`KEEP_LR`）
- [docs/reports/cross_scenario_comparison.md](docs/reports/cross_scenario_comparison.md)：新闻域与工单域的分账口径
- [docs/reports/workorder_v2_backtest_comparison.md](docs/reports/workorder_v2_backtest_comparison.md)：工单域冻结策略回测与出口分布
- [docs/reports/workorder_p4_ab_comparison.md](docs/reports/workorder_p4_ab_comparison.md)：独立模拟评测集与先定后评裁决
- [docs/reports/](docs/reports/)：全部冻结报告，含 FAIL 与归档记录

## 贡献说明

欢迎提交问题反馈与改进。由于这个项目把「门禁与可复现」放在功能之前，改动前请先读 [CONTRIBUTING.md](CONTRIBUTING.md)，要点是：新增能力要带测试与门禁校验；不得为通过测试放宽阈值、回改冻结策略或挑选样本；任何 API Key、原始语料与私有路径都不入库；报告中的数字要标注来源与复现状态。

## 许可证

MIT，见 [LICENSE](LICENSE)。许可仅覆盖本仓库自研代码与文档，不覆盖外部原始数据、规则源及任何未入库的数据制品；原始资料仅以只读引用方式使用。
