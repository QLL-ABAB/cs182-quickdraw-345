# 统一评测协议与 Python 接口

[运行命令和参数](../scripts/README.md) · [模型接入](../src/models/README.md) · [停止策略](../src/policies/README.md) · [数据接口](../data/README.md)

组员可自选表征、模型结构和训练方法。正式对比使用同一套评测协议，变更前请与全组确认。

## 一次评测如何计分

- 使用[固定索引](../data/README.md)和 `categories.txt` 的全部 345 类，列号 0–344。`split_seed=42`，原图分层划分 70% / 15% / 15%，完全重复轨迹（含笔画边界）跨类别同组。仅在 train 拟合，在 val 选择模型、超参数和停止阈值。模型、预处理、权重、样本和策略全部冻结后才可用 `--split test --frozen` 做最终评测。缓存回放同样遵守此限制。
- 指定划分内按类排序 ID、用抽样种子与类名打乱，取前若干张，不放回。相同名次按类别顺序交替评测。同种子下 Debug 是 Pilot 的前 690 张，Pilot 是 Full 的前 10,350 张。比较不同策略和预算时保持划分、评测规模和抽样种子一致。
- Runner 每次选一个停止策略。设原图有 `T` 笔，`wait` 看完 `T` 笔，`fixed(k)` 看 `min(k,T)` 笔，短图仍计入分母。所有策略首次停止时采用当前预测，最迟在末笔强制预测。固定 15 笔仍会截断长图。
- Top-1 / Top-5 为真类进入前 1 / 前 `min(5, 类别数)` 的样本比例，同分时小列号优先。混淆矩阵行是真类、列是 Top-1，值为张数。每类准确率为对角计数除以该行总数，无样本时为 `null`。
- `average_strokes = 总观察笔数 / 样本数`，`stroke_saving_rate = 1 - 总观察笔数 / 总完整笔数`。`unfinished_count` 只统计观察笔数小于 `T` 的样本，`unfinished_accuracy` 为该子集 Top-1，空集为 `null`。缓存和出图产生的额外推理不增加观察成本。

## Python 接口

分类器按[模型接口](../src/models/README.md)返回当前概率。停止策略为无状态函数 `StopPolicy = Callable[[PolicyInput], bool]`，返回 `True` 立即预测，`False` 等待。

[`PolicyInput(prefix, probabilities, history)`](../src/evaluation/interfaces.py) 提供只读的当前前缀、本步概率和此前各步概率元组，`strokes_seen` 为当前笔数。禁止访问 ID、真实标签、完整笔数、是否末笔或未来预测。

`evaluate(model, sketches, *, full=True, budgets=(), policies=None, batch_size=128)` 允许在 Python 中一次比较多个策略。`evaluate_split(model, *, split="val", frozen=False, data_dir="data", **options)` 对整个指定划分调用同一接口。

两者返回 `EvaluationReport`。传入 `policies` 的结果统一在 `dynamic[策略名]`，包括命名的 `wait` 和 `fixed(k)`。只评这些策略时设 `full=False`。另传 `full=True` 或 `budgets=[1, 3]` 会额外生成 `full` 或 `fixed[预算]`。只有 `budgets` 的结果进入 `accuracy_by_budget`，所有结果都进入 `tradeoff`。

```python
import numpy as np
from src.data.dataset import Sketch
from src.evaluation import evaluate
from src.models.dummy import RandomClassifier
from src.policies.baselines import confidence, fixed, wait

model = RandomClassifier(("cat", "house"), seed=42)
sample = Sketch("demo", "cat", (np.array([[1, 2], [4, 5]], dtype=np.float32),))
policies = {"wait": wait, "fixed(3)": fixed(3), "confidence": confidence(0.8)}
report = evaluate(model, [sample], full=False, policies=policies)
print(report.dynamic["confidence"].top1_accuracy)
```
