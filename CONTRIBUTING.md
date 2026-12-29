# 贡献说明

这个项目优先保证每次改动都能被验证、被回溯、被别人复现。提 Issue 和 PR 都欢迎，但请先读一下下面的约定。

## 本地运行

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q                            # 141 passed / 1 skipped
python -m textbench.cli list
```

测试不依赖私有数据，也不需要 GPU 或联网。若改动涉及全链路复跑，需要自行设置 `TEXTBENCH_DATA_DIR` 指向只读源数据目录。

## 改动纪律

1. **不放宽门禁凑数。** 三道门禁、抽检 Wilson 下界 ≥ 0.95、六项零泄漏、ECE 上限等是硬约束。不通过就修数据、修契约或如实记录 FAIL，不要删样本、调阈值让它通过。
2. **不回改已冻结的策略与账本。** `configs/routing_policy.yaml`、`configs/workorder_routing_policy_v2.yaml` 及 `configs/*_fingerprints.json` 对应的策略指纹已冻结；历史报告、FAIL 记录和归档表原样保留。新实验走新目录、新契约与新指纹，在报告里写清与上一版的关系。
3. **测试集只评一次。** 阈值在独立校准集上标定，仿真和回测只重放快照，不用测试集表现反推参数。
4. **新闻域与工单域分账。** 两个场景不混训、不混算、不复用阈值；报告中要写明数据域（真实新闻标题 / 合规合成工单 / 外部模拟评测集），不要把合成域数字外推成真实生产效果。
5. **新功能带测试。** 新增模块或 CLI 命令时，补上对应的单元测试；修改展示页时检查 `tests/test_showcase.py` 与 `tests/test_positioning.py` 的口径断言。

## 数据与隐私

- 不提交原始数据集、模型权重、大体量合成产物、`.env` 或任何 API Key；凭据只通过环境变量传入。
- 外部 LLM 模块默认离线 sandbox；调用外部模型时，脱敏、ACL 与访问日志不能绕开。
- 不在代码、配置和报告里写个人本机绝对路径或私有资料位置；示例统一用相对路径或占位符。

## 报告与数字

新增报告请标注 `run_id`、代码版本、输入制品指纹、复现命令和结论边界；指标要能对应到具体账本。非正向结果（FAIL、A/B 无收益、独立复核不一致）同样提交，并说明后续处理，不覆盖旧记录。

## 提交前自检

- [ ] `python -m pytest tests -q` 通过
- [ ] 没有回改冻结配置、策略指纹或历史账本
- [ ] 没有新增私有路径、密钥或大文件
- [ ] 新数字已标注来源与复现状态，边界表述与 README 一致
