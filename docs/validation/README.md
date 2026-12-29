# CS182 追加实验与要求核对

2026-12-25 · 供组内查证代码、参数和实验记录。见[新增数值与限制](findings.md)、[事先记录的比较口径](protocol.md)和[原实验记录](../experiment_notes.md)。

## 数据边界

第一轮取 [Google Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset) 的 full/raw 原始 NDJSON，按类别分段抽样，保留未识别样本，丢弃时间戳。Google 数据采用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，本项目做了抽样、图像化和扰动。15 类由项目自行选择。

airplane、apple、banana、bicycle、car、cat、clock、dog、fish、flower、guitar、house、sun、tree、umbrella。

| 用途 | 每类 | 合计 | 可参与的步骤 |
|---|---:|---:|---|
| 原训练 | 1,400 | 21,000 | 分类训练、三折折外预测、等待收益回归 |
| 原验证 | 300 | 4,500 | 选超参数、匹配平均笔数、拟合温度 |
| 原测试 | 300 | 4,500 | 原结果和本次扰动事后分析 |
| 新复核 | 600 | 9,000 | 冻结后回放，含 46,434 个前缀 |

原画先划分再生成前缀。新复核从其他字节段取，检查了原画 ID 与完整笔画坐标散列。各集合可能来自相同画家或有近似草图。原测试已看过，复核数据也不能在反复调参后继续当作未见数据。当前没有 ePan 课程包，无法确认类别、来源范围、官方划分或教师对代用数据的认可。不得把两组结果标为课程集表现。取得课程包后先核对字段、类别与是否提供指定划分，再按[切换说明](../reproduce.md#换成教学集)独立训练、选参和评测。追加脚本内的类别数、样本数与散列检查针对本次数据。

## 对照本机 CS182-pj.pdf 第 1 至 3 页

| 要求或分值 | 可核对的证据 | 尚需注意 |
|---|---|---|
| 逐笔输入，输出类别和停止笔数 | [回放逻辑](../../src/policies/replay.py)和[自动检查](../../src/evaluation/check_confirmation.py) | 终笔由回放器强制回答，特征不含最终长度 |
| 性能 15% | 原测试[固定预算和平均成本曲线](../proxy/clean.png)、[分策略数据](../proxy/matched_mean.csv)，新[策略表](policies.csv) | 优先确认教学集。比较同时给出准确率与实耗笔数 |
| 方法及不同算法与设置的探索 35% | [原复现流程](../reproduce.md)、[经典模型网格](classical_grid.csv)、[等待策略训练](../../src/evaluation/confirm_policy.py)、[笔序与校准](channels.png) | 说明训练、验证、折外、比较口径和负结果 |
| 发现 20% | [混淆与类别](../proxy/confusion.png)、[原始案例](../proxy/cases.png)、[新案例](wait_cases.png)、[纠错与损失分解](allocation.csv) | 讨论何时等值得、何时误判、限制和失败 |
| 清晰度 10% | [配对比较](paired.csv)、[阈值](thresholds.csv)、[各随机种子](seeds.csv) | 图表需解释单位、分母和样本来源。CSV 中准确率为比例 |
| 可选对抗实验，创新可加 10% | [原干净与扰动比较](../proxy/robust_mean.csv)、[搜索次数](search.png)和[按尺度分层](scale_pairs.csv) | Bonus A、C+ 为项目内部名称，PDF 未指定这两项或承诺加分 |
| 现场展示 20% | 第 16 周课上，全员到场，主要实现与测试应完成 | 每缺一人扣 5%。2 至 3 人组队，每人需在 12 月 7 日前登记，未按期登记扣 5%。登记与出席情况未核实 |
| 过程与个人贡献 | [进度台账](../progress_log.md) | 组员按实际情况填写分工、贡献和试错经过 |

课程允许用 AI 编程，禁止用 AI 制作提交报告或展示幻灯片。请组员自行完成。第 17 周末 1 月 10 日前由一人向 Gradescope 提交一份 PDF，正文最多 5 页，参考文献另计，A4 或 Letter，至少 9 pt。摘要不超过 100 词，还需包含方法设置、图表与结果比较、发现和局限、进度与贡献。迟交每 12 小时扣 20%，按时间线性计算，原文另写超过 48 小时为零。实际截止时刻以课程通知为准。

## 如何复查

从项目根目录运行。依赖见 [requirements.txt](../../requirements.txt)。旧权重、三折概率、旧策略模型、攻击缓存与 matched.csv 来自[原复现流程](../reproduce.md)，本机已有 outputs/proxy。只加载本项目自己训练的可信 pickle。以下为 PowerShell，复现本次运行用 Python 3.13.9、PyTorch 2.8.0+cpu、scikit-learn 1.7.2、NumPy 2.2.6、OpenCV 4.12.0。各步骤写入同名文件，保留已有结果时使用单独的工作副本。抽样脚本固定使用这两个目录。新复核 manifest.csv 的 SHA-256 为 `b2a7902a9dbe2d41f57e2535d4a333d1abda262fbbe17a14f19a25b6f7541de4`。

```powershell
$R = "outputs/proxy"
$C = "outputs/confirmation"
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "1"
# 本机使用项目内 CPU torch。已有兼容的 torch 时可跳过下一行
if (Test-Path outputs/confirm_lib/torch) { $env:PYTHONPATH = "outputs/confirm_lib" }
# 存在同一份复核数据时可以跳过下载
python -m scripts.confirmation
python -m src.evaluation.confirm_policy $R $C
python -m src.evaluation.frozen $R $C --threads 4
python -m src.evaluation.classical $R $C
python -m src.evaluation.representation $R $C
python -m src.evaluation.search_budget $R $C
python -m src.evaluation.confirmation $R $C
python -m src.evaluation.mix_budget $R $C
python -m src.evaluation.wait_cases $C
python -m src.evaluation.confirm_plots $C
python -m src.evaluation.check_confirmation $R $C
python -m src.evaluation.budget_audit $R $C
python -m unittest discover -s tests -v
```

逐图记录在 outputs/confirmation 下。decisions.npz 以 seed_k_method 为键，三行依次是答对指示、实际笔数、从 0 开始的预测类别索引。ids 对应 manifest.csv，类别顺序见 data.npz 的 names。classical_pred.npz 存经典模型预测。新增输出与旧测试分目录，未重新拟合旧 CNN。

本轮[自动核查记录](audit.txt)与[单元测试输出](tests.txt)均已保存。原始运行日志保留在 outputs 目录中，以 confirm 开头，另有 frozen.log。
