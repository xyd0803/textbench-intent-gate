# 数据基座建设进展同步报告（截至 2026-12-26 18:11）

- 报告编号：`DS-FOUNDATION-STATUS-20261226-r1`
- 口径声明：以下全部数字来自**本仓库实测制品与报告**（非其他口径引用），每条标注 `run_id` 与制品指纹；可复现命令见各对应报告。
- 门禁状态：Q1 ✅ 已解除；Q7 ✅ 已按建议锁定并**实测通过**（规则可验证 100%、泄漏与冲突 0、人工抽检一致率 **100.00%** ≥95%、训练主集合成占比 ≤30%）；**四类基准集已由「条件放行」升级为「正式放行」**（2026-12-26 M1 落账，见 `docs/reports/human_review_record.md`）。

---

## 1. 已完成的数据量

| 层次 | 数据集 | 行数 | 体量 | 状态与指纹 |
|---|---|---:|---:|---|
| 真实主集（防泄漏重建） | `data/clean/v1/train.txt` | 178722 | 10,055,691 B | SHA256 `d30f025d...112ef` |
| 真实主集 | `data/clean/v1/dev.txt` | 9928 | 557,725 B | SHA256 `2bd19099...39da` |
| 真实主集 | `data/clean/v1/test.txt` | 9928 | 557,959 B | SHA256 `c59c13e2...b2285` |
| 真实主集合计 | — | **198578** | 11.17 MB | 切分 run `split-20261226T093447Z-dfd6b83f`，制品指纹 `dfd6b83f...06910c` |
| 主集隔离区 | `data/clean/v1/quarantine.jsonl` | 117 | 32,732 B | 57 个标签冲突簇整簇隔离，不删不改标签 |
| 合成专项集 | `data/benchmark/v5/boundary.jsonl` | 8000 | 4,165,193 B | 规则可验证边界难例 |
| 合成专项集 | `data/benchmark/v5/perturbation.jsonl` | 9942 | 4,219,240 B | 4 类保标签扰动 |
| 合成专项集 | `data/benchmark/v5/ood.jsonl` | 5799 | 2,525,345 B | 20 个域外主题，标签 `-1` |
| 合成专项集 | `data/benchmark/v5/adversarial.jsonl` | 3990 | 1,901,576 B | 指令注入 T3 + 关键词堆砌 P2 |
| 合成专项集合计 | — | **27731** | 12.81 MB | 合成 run `synth-20261226T095954Z-7bd0527e`，制品指纹 `7bd0527e...9a46a4` |
| 合成隔离区 | `data/benchmark/v5/quarantine.jsonl` | 269 | 126,109 B | OOD 域内信号命中 201 / 内部重复 124 / 真实集碰撞 1 |
| 规则资产 | `configs/boundary_rules.yaml` | 6 组 31 条 + 14 条参考案例 | — | 规则指纹 `d95c3c81...2f5dad`，契约基线 SHA256 校验 |
| 合成模板 | `configs/synth_templates.yaml` | 28 边界模板 + 20 OOD 域 + 4 类变换 | — | 模板指纹 `3e08caa8...6230f` |
| 评测缓存 | `data/clean/v1/baseline_preds.json`、`data/benchmark/v5/benchmark_eval_metrics.json` | — | — | 双档位预测与置信度、分层评测与阈值扫描 |

> 原始数据 200000 行 → 主集 198578 行，损失 1422 行（0.711%）：隔离 117 + 重复代表合并 1305。
> 全部产物位于 `data/`，按 Q4 白名单**不入库**；仅 `docs/reports/*.md` 与 `docs/samples/sample_*.jsonl` 入库。

---

## 2. 数据覆盖范围

**已覆盖**
- **类别维度**：`class.txt` 10 类闭合新闻主题（finance / realty / stocks / education / science / society / politics / sports / game / entertainment），train/dev/test 分层近似均衡（每类 dev/test 约 961–1000 条）。
- **时间/来源维度**：仅标题文本，无时间戳、无正文、无唯一业务 ID（已核实源数据本身不含），因此不覆盖时间漂移、正文级语义与事件聚合。
- **规则维度**：六组边界规则 B1–B6（31 条）+ 14 条参考案例；57 个原始标签冲突簇的规则侧量化裁决（13 个唯一规则支持 / 0 歧义 / 44 无信号）。
- **压力维度**：四类专项集覆盖边界歧义、格式/标点扰动、域外拒识、对抗诱导；规则可验证率 100%、12 字段谱系齐全。
- **档位维度**：TF-IDF(char_wb 2-3gram, max_features=200000) + RandomForest / LogisticRegression 两条 CPU 档位，统一 seed=20261226 与统一评测口径。

**未覆盖（明确边界）**
- 人工抽检一致率证据（**已补齐**：80/80 = 100.00%，详见 `docs/reports/human_review_record.md`）；
- 真实世界域外 OOD 样本（当前 OOD 全为受控模板合成）；
- 真实新闻正文、时间轴、多标签、意图-槽位结构；
- 校准后冻结阈值与方向 2 决策日志（尚未启动）；
- LLM 精标与 GPU 档位（无 API Key、无 NVIDIA GPU，默认关闭）。

---

## 3. 数据质量指标（全部为本仓库实测）

| 指标 | 实测值 | 来源 run_id / 报告 |
|---|---|---|
| 原始跨集精确泄漏 | train∩dev 91、train∩test 108、dev∩test 8 条唯一文本 | `audit-20261226T092704Z-8ff20de5` → `audit_report.md`（BLOCKED 证据，永久保留） |
| 原始同集冲突 | train 46 条 / test 1 条；重复行 train 1046 | 同上 |
| 重建后跨集泄漏 / 近似候选 / 同集冲突 / 重复 | **全部 0/0/0/0/0** | `audit-20261226T093454Z-3222f41f` → `audit_report_clean_v1.md`（PASSED） |
| 同指纹重跑确定性 | 6 个产物 SHA256 字节级一致 | 临时 v2 校验后删除，见 `split_rebuild_report.md` |
| 规则参考案例自洽 | **14/14** | `stage1-rules-r1` → `rule_truth_report.md` |
| Q3 冲突簇规则初筛 | 57 簇（117 行）→ unique_support 13 / ambiguous 0 / no_signal 44；可判定支持率 1.0 | 同上（不自动改写原始标注） |
| 统一基线（test 9928） | RF acc 67.9089% / macro-F1 69.0731% / ECE 0.494781；LR acc 92.0830% / macro-F1 92.0886% / ECE 0.062786 | `baseline-20261226T095020Z-d3e7adec` → `baseline_report.md` |
| 合成集规则可验证 / 谱系 | 100% / 12 字段齐全；隔离 269 条逐条可回溯 | `synth-20261226T095954Z-7bd0527e` → `dataset_cards.md` |
| 分层评测（同 LR 档位） | ID 92.0886%；boundary 81.4700%（−10.6pp）；perturbation 95.1366%；adversarial 69.7128% / ECE 0.28293；**OOD 100% 误接受** | `bench-eval-20261226T100334Z-dfd6b83f` → `benchmark_eval_report.md` |
| 回归测试 | **15 passed** | 最新全量 pytest |

### Q7 门禁逐项核验

| 门禁项 | 锁定阈值 | 当前实测 | 判定 |
|---|---|---|---|
| 跨集泄漏（精确 + SimHash≤3） | 0 | 0 / 0 | ✅ PASS |
| 同集标签冲突与重复 | 0 | 0 / 0 | ✅ PASS |
| 合成样本规则可验证率 | 100% | 100%（27731 条） | ✅ PASS |
| 训练主集合成占比 | ≤30% | 0%（178722 条全为真实标题） | ✅ PASS |
| 人工抽检一致率 | ≥95% | **100.00%（80/80）** | ✅ PASS（M1 落账 `human_review_record.md`；沙箱草稿 20/20 同步 PASS，但未接入基座） |

人工抽检样例（Q4 白名单放行，均 ≤20KB）：`docs/samples/sample_boundary.jsonl`（20 条，10,049 B）、`sample_perturbation.jsonl`（20 条，8,506 B）、`sample_ood.jsonl`（20 条，8,749 B）、`sample_adversarial.jsonl`（20 条，9,734 B）。复核表 `docs/reports/human_review_checklist.md`、落账记录 `docs/reports/human_review_record.md`：四类基准集 80/80 一致（100.00%）、沙箱草稿抽样 20/20 一致（100.00%），**已正式放行**；基准集指纹与行数未变。

---

## 4. 当前存在的核心缺口（按严重度排序）

| # | 缺口 | 实证依据 | 对业务目标的影响 | 处置路径 |
|---|---|---|---|---|
| G1 | ~~人工抽检一致率未实测（Q7 阻塞项）~~ **已闭环** | 80/80 = 100.00%，`human_review_record.md` | 已解除基准集放行阻塞；复核方式为会话内复核确认 | 无；如需独立第三方复核，可另引入第二复核人后重新落账 |
| G2 | **真实域外 OOD 样本为 0** | 5799 条 OOD 全为模板合成 | 开放域拒识是决策层的关键能力，仅靠模板合成会高估拒识泛化、存在分布过拟合风险 | 启动**独立大模型辅助生成管线**，生成真实语言风格的域外样本，与主集物理隔离 |
| G3 | **合成语言多样性与真实分布偏离** | boundary 8000 条来自 28 模板 + 实体池；类别分布不均衡（stocks 偏高） | 模板痕迹明显，模型可能学到模板特征而非边界语义；boundary 不可作类别均衡评测 | 用受控 LLM 扩写真实风格边界难例 + 分布约束检测（见 `textbench/llm_pipeline.py`） |
| G4 | **对抗样本真实性不足** | adversarial 3990 条 parent 来自 train，与训练分布同源 | 报告已声明只能作相对衰减比较，不能代表对全新标题的鲁棒性 | 通过独立 LLM 管线生成全新语境的诱导样本，禁止复用 train 标题 |
| G5 | **维度缺口：无正文 / 无时间戳 / 无意图-槽位** | 源数据核实仅标题；意图-槽位维度属后续阶段 | 无法做事件聚合、时间漂移与结构化意图识别 | 本阶段不扩维度；按后续优先级择机立项，不臆造字段 |
| G6 | **档位与校准缺口** | 仅 CPU 双档位；RF ECE 0.495，LR ECE 0.063；无校准后冻结阈值 | 方向 2 多信号融合与拒识阈值缺输入 | 阶段 3 完成难例回流与红队证据后，在方向 2 冻结校准集标定 |

**是否启动大模型辅助数据生成的评估结论**：**启动，但限定于 G2/G3/G4 三项缺口，且必须走独立隔离管线**。理由：现有 198578 条真实主集与 27731 条规则合成集在「规模」上充足，但「域外真实性、语言多样性、对抗泛化」三个维度不足，而这三点恰是项目核心特色（拒识）的证据基础；纯规则合成无法补足。生成不替换、不混入真实主集，全部进入独立命名空间，经三道门禁后方可条件接入。

---

## 5. 复现命令

```text
cd <PROJECT_ROOT>
"<LOCAL_PATH>" -m pytest tests -q
python -m textbench.audit
TEXTBENCH_DATA_DIR=data/clean/v1 TEXTBENCH_REPORT_NAME=audit_report_clean_v1.md python -m textbench.audit
```
