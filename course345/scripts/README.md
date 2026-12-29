# Benchmark 测试与运行

所有命令都在**仓库根目录**执行。先按[项目说明](../README.md)安装依赖。可用模型及训练示例见[方法清单](../docs/methods.md)。

## 先做功能测试

仅测 Runner 用第一条，检查整个项目用第二条。两者使用合成数据，无需下载课程数据。

```sh
python -m unittest discover -s tests -p "test_benchmark.py" -v
python -m unittest discover -s tests -v
```

## 在验证集上跑评测

按[数据说明](../data/README.md)放好原始 ZIP。先准备划分，再跑一次 Debug。默认只输出 690 张草图的 `confidence` 结果。

```sh
python -m src.data.split
python scripts/run_benchmark.py --model random --scale debug --split val --seed 42 --cache
```

需要扩大规模时任选一条。Pilot 共 10,350 张，Full 共 103,500 张。

```sh
python scripts/run_benchmark.py --model random --scale pilot --split val
python scripts/run_benchmark.py --model random --scale full --split val
```

首行 `Run` 后是实验目录。将 `RUN_DIR` 替换为上面带缓存的 Debug 目录。前两条分别用同一批预测评测完整草图和固定预算，后两条用于复现和续跑。

```sh
python scripts/run_benchmark.py --replay "RUN_DIR" --policy wait
python scripts/run_benchmark.py --replay "RUN_DIR" --policy fixed --budgets 1 3 5 15 --compare "RUN_DIR"
python scripts/run_benchmark.py --config "RUN_DIR/config.json"
python scripts/run_benchmark.py --resume "RUN_DIR"
```

## 参数速查

执行 `python scripts/run_benchmark.py --help` 查看当前模型和可选参数。下表列出新实验的默认值，开关默认关闭。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--model`、`--checkpoint` | `random`、无 | 注册名与本地权重路径。随机分类器不接受权重 |
| `--device`、`--batch-size` | `cpu`、128 | 推理设备和每批草图数。`cuda` 需模型支持，随机分类器和回放仅用 CPU |
| `--split`、`--frozen` | `val`、关闭 | 验证集用于选模型与调参。全部设置冻结后才可用 `--split test --frozen` 做最终评测 |
| `--scale` 或 `--samples-per-class` | `debug` | `debug / pilot / full` 每类 2 / 30 / 300 张，或自定义每类 1–300 张，二者互斥 |
| `--seed`、`--model-seed`、`--policy-seed` | 各 42 | 分别控制抽样、模型、策略。当前策略确定，策略种子仅记录。划分种子始终为 42 |
| `--policy` | `confidence` | [停止策略](../src/policies/README.md)四选一。`wait` 等到末笔，`fixed` 按笔数，`confidence` 看最大概率，`stability` 看连续预测 |
| `--budget` 或 `--budgets` | 无 | `fixed` 需要指定笔数，如 `--budget 3` 或 `--budgets 1 3 5`。短图看到末笔 |
| `--threshold`、`--patience` | 0.8、2 | `confidence` 在最大概率严格大于阈值（0–1）时停止。`stability` 在连续指定笔数的 Top-1 相同时停止 |
| `--output-dir` | `outputs/benchmarks` | 实验父目录，每次新建带时间戳的子目录 |
| `--cache`、`--replay RUN_DIR` | 关闭、无 | 保存逐笔概率，或从已完成的缓存切换策略。回放沿用相同模型和样本 |
| `--config FILE` 或 `--resume RUN_DIR` | 无 | 用保存的 `config.json` 复现实验，或恢复中断的实验，二者互斥 |
| `--compare DIR ...`、`--no-plots` | 无、关闭 | 叠加其他实验曲线，或关闭绘图。比较前核对样本顺序 |
| `--case-id ID` 或 `--case-filter NAME` | 首张样本 | 指定本次选中的 ID，或筛选首个匹配案例。二者互斥，多预算时按最大预算筛选 |

## 查看结果

新实验按策略名记录结果，如 `confidence` 或 `fixed(3)`。旧实验使用 `--resume` 或 `--config` 时保留原评测方式及阈值判断。用 `--replay` 回放旧的多模式实验时，建议显式指定一个 `--policy`。`--modes` 仅用于兼容旧命令。

- `metrics.json` 和 `confusion.npz` 按评测点保存指标和混淆矩阵。终端 `strokes` 是平均观察笔数，`saved` 是总笔画节省率，详见[指标定义](../docs/benchmark.md)。
- `accuracy_budget.png` 仅在当前或对比实验含固定预算时生成。`accuracy_cost.png` 展示准确率与实际平均笔数。多预算时，`per_class.png`、`confusion.png` 和逐笔案例均使用最大的指定预算。
- `cases.json` 中的 `early_correct`、`premature_error`、`corrected` 分别表示提前猜对、提前猜错、提前猜错后曾经猜对。可将名称传给 `--case-filter`。缺少完整轨迹时 `corrected` 为 `null`。`case_*.png` 展示逐笔预测和停止点，无匹配时跳过案例图。
- `config.json`、`samples.json`、`run.log` 分别记录实验配置与校验值、样本 ID 顺序、进度与耗时。`run.sqlite3` 按批保存预测决策。开始评测后按 Ctrl+C 可续跑，未提交的批次会重新计算。
- 开启 `--cache` 后，数据库还保存每张图各笔的概率。组内回放需完整实验目录、相同的数据与划分、对应模型注册信息。缓存含真实标签，严禁将标签或未来预测传入策略。实验目录勿提交到 Git。
