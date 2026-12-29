# 停止策略

在仓库根目录用 `--model` 选择分类器，`--policy` 选择一个停止策略。两者独立注册。

```sh
python scripts/run_benchmark.py --model random --policy wait
python scripts/run_benchmark.py --model random --policy fixed --budget 3
python scripts/run_benchmark.py --model random --policy confidence --threshold 0.8
python scripts/run_benchmark.py --model random --policy stability --patience 2
```

- `wait` 始终等待，画完由评测器强制预测。
- `fixed` 观察指定笔数，提前画完则在末笔预测。需要预算曲线时用 `--policy fixed --budgets 1 2 3 5 8 15`，每个预算单独计分。
- `confidence` 在当前最大类别概率**严格大于**阈值时停止。默认阈值为 0.8，可用 `--threshold` 设置为 0 到 1。相等时继续等待。
- `stability` 按连续相同的 Top-1 预测停止，`--patience` 默认 2。

随机分类器通常达不到 0.8。仅检查提前停止流程时，可试 `--threshold 0.02`。正式阈值在验证集上选择。

`wait` 和 `fixed` 可以直接预测目标前缀。生成缓存或绘制逐笔案例时会额外计算所需的逐笔预测，观察成本仍按策略的停止点统计。

## 接入新策略

参考 [baselines.py](baselines.py)，实现接收 [PolicyInput](../evaluation/interfaces.py) 的无状态函数。返回 `True` 停止，`False` 等待。只用当前前缀、当前概率、历史概率和已见笔数。

在 [run_benchmark.py](../../scripts/run_benchmark.py) 导入策略，在 `POLICIES` 注册接收运行参数、返回 `{结果名: 策略函数}` 的函数。无参数策略参考 `wait`，可调阈值策略参考 `confidence`。
