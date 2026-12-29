# 阶段 1 · 防泄漏切分重建报告

- run_id: `split-20261226T093627Z-dfd6b83f`
- 生成时间(UTC): `2026-12-26T09:36:27Z`
- 产物版本: `v2` ｜ 目录: `<LOCAL_PATH>`（不入库，Q4）
- 配置指纹: `dcf9fdc0173567a43f82a4a93c3008f90e6b95ae2d31978b6231aeb12f022677` ｜ 制品指纹: `dfd6b83f8512892facf2d5ba49fef17444f17a5854764a35f6270a83cf06910c`
- 方案依据: `textbench/split.py` ｜ 门禁依据: Q1（泄漏率 > 0 即阻断）

## 1. 源指纹（只读，不可变溯源）

| 文件 | SHA256 | 行数 |
|---|---|---:|
| train.txt | `0d33ceff63c7ecb66617054b76e928daa4a2255bdbf1d52c8c1b855ed88b121d` | 180000 |
| dev.txt | `6ed73aa2c57ee1560c8f76570d48735c4b1c29ae4983fe3523d56e115813e175` | 10000 |
| test.txt | `ebecc8c896635ad69730083ca7b81d37c42c9a5779bc05c9d2479d894e34f026` | 10000 |
| class.txt | `005e8813ad639c219e5902dc84889202b4a717b4238497d26c3fbd5e43927a86` | 10 |
| stopwords.txt | `3d5ee6bd6dc5f9d5353522258b16a17bc6ae5652acf0fe403be6d402a95e953e` | 749 |

## 2. 切分配置（锁定参数）

- 固定种子: `20261226`；dev/test 比例: `5%` / `5%`
- 超大簇保护阈值: `100`；代表规则: `min(source_rank, source_line_no)`
- 精确键: `norm_text(去全部空白并strip)`
- 近似键: SimHash64 / 字符 2-gram / 4×16 位块索引 / 汉明 ≤ 3
- 审计与切分共享 `textbench/similarity.py`，保证单一口径，避免口径漂移。

## 3. 簇统计与样本账本

- 等价簇总数: **198635**（最大簇规模: 42）
- 有效簇: **198578**；标签冲突隔离簇: **57**；超大簇隔离: **0**
- 隔离原因分布: `{'label_conflict': 117}`；隔离明细行数: **117**
- 源总行数: 200000 → 主集有效行数: **198578**（每簇保留 1 条代表，消除同集重复与权重偏置）

| split | 行数 | 占比 |
|---|---:|---:|
| train | 178722 | 90.0009% |
| dev | 9928 | 4.9995% |
| test | 9928 | 4.9995% |

| 类别 | train | dev | test |
|---|---:|---:|---:|
| finance | 17906 | 995 | 995 |
| realty | 17304 | 961 | 961 |
| stocks | 17702 | 983 | 983 |
| education | 17948 | 997 | 997 |
| science | 17963 | 998 | 998 |
| society | 17988 | 999 | 999 |
| politics | 17972 | 998 | 998 |
| sports | 18000 | 1000 | 1000 |
| game | 17943 | 997 | 997 |
| entertainment | 17996 | 1000 | 1000 |

## 4. 隔离样本抽样（最多 12 条，文本截断至 60 字）

| 簇 | 原因 | 源集 | 标签 | 文本 |
|---|---|---|---:|---|
| C003044 | label_conflict | train | 4 | 盛大游戏制作人体系：分权的游戏 |
| C003044 | label_conflict | train | 8 | 盛大游戏制作人体系：分权的游戏 |
| C003413 | label_conflict | train | 4 | 金山与盛大游戏合资被指让出运营权 |
| C003413 | label_conflict | train | 8 | 金山与盛大游戏合资被指让出运营权 |
| C006616 | label_conflict | train | 2 | 新年一月份基金重仓股近七成跌幅超大盘 |
| C006616 | label_conflict | train | 0 | 新年一月份基金重仓股近七成跌幅超大盘 |
| C009077 | label_conflict | train | 0 | 次新基金节后将携800亿入市 |
| C009077 | label_conflict | train | 2 | 次新基金节后将携800亿入市 |
| C010700 | label_conflict | train | 0 | 通胀忧虑暂得缓解 主投港股QDII基金普涨 |
| C010700 | label_conflict | train | 2 | 通胀忧虑暂得缓解 主投港股QDII基金普涨 |
| C011433 | label_conflict | train | 1 | 中石油证实20亿团购北京楼房事件 |
| C011433 | label_conflict | train | 5 | 中石油证实20亿团购北京楼房事件 |

## 5. 谱系与制品指纹

每条主集记录由 `cluster_id + source_split + source_line_no + label + text_md5` 溯源到源行；
隔离明细见同目录 `quarantine.jsonl`（含 `reason` 与 `norm_text_md5`），完整配置与输出文件指纹见 `split_manifest.json`。

| 产物 | SHA256 | 字节 | 行数 |
|---|---|---:|---:|
| train.txt | `d30f025d462fd411af9e6eb533e9250fa26f99b5a450a61407af95a496f112ef` | 10055691 | 178722 |
| dev.txt | `2bd190998aee2aadef00066d0d44afee7091182d43555fbb6ef623c9d16339da` | 557725 | 9928 |
| test.txt | `c59c13e2ae32965e4e95a27b29702cf0b7bc375527af314e1e50c9bb41bc2285` | 557959 | 9928 |
| quarantine.jsonl | `e96ca711672b63b57469a5908ad970acb6ddb066700ea658a6be393e07c0203c` | 32732 | 117 |
| class.txt | `005e8813ad639c219e5902dc84889202b4a717b4238497d26c3fbd5e43927a86` | 82 | 10 |
| stopwords.txt | `3d5ee6bd6dc5f9d5353522258b16a17bc6ae5652acf0fe403be6d402a95e953e` | 5211 | 749 |

## 6. 门禁验收（已实测通过，Q1 解除）

验收标准：跨集精确泄漏 = 0、跨集 SimHash 近似候选 = 0、同集标签冲突 = 0、同集精确重复行 = 0、同指纹重跑一致。

**实测结论：PASSED · 解除 Q1 门禁**（复跑 run_id `audit-20261226T093454Z-3222f41f`，报告 `docs/reports/audit_report_clean_v1.md`）：

- 跨集精确泄漏 train∩dev / train∩test / dev∩test = **0 / 0 / 0**（唯一文本与涉及行均为 0）
- 跨集 SimHash 近似候选 = **0 / 0 / 0**
- 同集精确重复行 = **0 / 0 / 0**；去空白后重复行 = **0 / 0 / 0**；同集标签冲突 = **0 / 0 / 0**
- 确定性复现：同配置重跑（临时 `v2`）配置指纹与制品指纹均为 `dfd6b83f8512892facf2d5ba49fef17444f17a5854764a35f6270a83cf06910c`，6 个产物文件 SHA256 字节级一致；校验副本已删除，仅保留不可变 `v1`。

**方法边界（不因门禁解除而消失）**：近似判重基于标题字面 SimHash（汉明 ≤3），不覆盖语义等价但字面差异大的改写；后续阶段以人工抽检与难例回流补强，不宣称「零语义泄漏」。原始门禁证据 `docs/reports/audit_report.md` 永久保留，不得改写。

```text
cd <PROJECT_ROOT>
python -m textbench.split
TEXTBENCH_DATA_DIR=data/clean/v1 TEXTBENCH_REPORT_NAME=audit_report_clean_v1.md \
  python -m textbench.audit
```
