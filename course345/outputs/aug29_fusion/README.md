# 坐标增强能否改善三模型融合

坐标 Transformer、ResNet-18 和图像 ViT 的融合权重固定为 0.4、0.4、0.2。两种图像模型保留第 50 轮权重，输入为 128×128。每一步先对完整的 345 个类别概率进行加权求和，再保存融合后的前五名。所有模型只使用当时已经画出来的内容。

## 核心发现

三组续训及融合已完成。下表为同一批 103,500 张测试画的准确率，单位为百分比。最多三笔实际平均看 2.566 笔，置信度策略实际平均看 2.555–2.566 笔。

|分支|单模型完整图|单模型三笔|单模型置信度|融合完整图|融合三笔|融合置信度|
|---|---:|---:|---:|---:|---:|---:|
|原第 50 轮|79.42|62.48|63.08|82.14|65.10|65.47|
|base|79.55|62.97|63.39|82.22|65.26|65.63|
|geometry|79.72|62.62|62.95|82.24|65.03|65.33|
|ink|79.70|62.42|62.75|82.24|64.99|65.24|

相对 base，geometry 和 ink 将单模型完整图分别提高 0.17、0.15 个百分点。加入图像模型后，完整图仅净多答对 18、14 张，差值区间均覆盖零。融合最多看三笔时，两者分别少答对 237、279 张。按平均观察成本匹配的置信度策略也分别下降 0.30、0.39 个百分点。对这批干净测试图而言，如果首要目标是更早答对，优先选 base。对扰动的抵抗力需要另测。

各分支的 513,035 个验证前缀与 511,602 个测试前缀，与单模型原有缓存逐项比较，第一名和前五概率均无变化。六个融合缓存均通过哈希校验，本机按测试缓存复算所有 63 组决策的答对数和平均成本，结果一致。

## 如何比较

- original 是原第 50 轮坐标模型及其[原始融合](../fuse29_full/README.md)。base、geometry、ink 是从相同权重继续训练 16 轮的模型。具体增强参数见 [aug29.py](../../study/aug29.py)。
- 关注几何增强时比较 geometry 与 base，关注额外笔迹增强时比较 ink 与 geometry。base 与 original 的差异还包含延长训练和学习率变化。single 仅评估坐标模型，fusion 将该分支与固定图像模型组合。
- 在独立验证集上，按固定笔数上限的平均花费选择每个模型自己的置信度门槛。达到门槛即可回答，最后一笔强制回答。固定上限和动态策略只能按实际平均笔数比较。置信度策略允许单幅画超过固定上限。
- 每幅测试图对应一次答题。完整图与三笔分别比较。按同一张画的答对与否之差，计算净收益及近似 95% 区间。区间不含种子波动，未校正多次比较。

## 读取实时数据

[状态](status.json) 中 done 列出已通过检查的分支。准备图像分数时先看 [prepare.log](prepare.log)，后续看 [run.log](run.log) 和本机同步记录 [collector.out](collector.out)。

[汇总表](summary.csv) 中 decision 为 3 时最多观察三笔，full 为完整图，confidence3 使用尽量匹配固定三笔平均成本的自主决策。acc 为正确率的 0–1 表示，mean_strokes 为实际平均笔数，带 pp 后缀的差值和区间为百分点。

[逐图比较统计](compare.json) 按分支、单模型或融合、决策方式组织。paired 下的各分支名称指被减数所对照的模型，例如 ink → fusion → full → paired → geometry 表示 ink 融合减去 geometry 融合。own_single 是同分支中的融合减去坐标模型，own_fixed 是自主决策减去同预算固定上限。delta、lo、hi 用 0–1 单位。gained 和 lost 分别计数由错变对和由对变错的画。

分支子目录含 val.npz、test.npz、frozen.json 和 results.json。原始预测的 ids、n、y 存原画编号、总笔数和标签。top 与 prob 按每幅画先后各笔连续存放，形状均为前缀总数 × 5。vision.json 与 results.json 记录单模型权重校验值、第一名变化数与前五概率的最大误差。

## L40S 运行与接续

[唯一新增脚本](../../study/aug29_fusion.py) 依赖 long50/study 的 fast_train、fast_eval 与 fuse29_full。只在 runs/aug29_fusion 下写结果。与训练任务分离，先准备两种图像分数，随后等待各分支 model.pt、val.npz、test.npz、results.json 齐备。程序只在三个分支全部完成后删除自身产生的四个临时图像分数矩阵。独占锁避免重复运行。

```bash
cd ~/cs182_work
export PATH=/root/miniconda3/envs/sim311/bin:$PATH
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p runs/aug29_fusion
nohup nice -n 12 python -u study/aug29_fusion.py run --seconds 10800 >>runs/aug29_fusion/run.log 2>&1 </dev/null &
```

## 本地同步

在 cs182pj 根目录使用预装 Python。遇到传输中断可以重复此命令。每轮读取远端日志和指标，分支预测先在本机校验 SHA-256 再归档。将秒数改为 0 可以只拉取一次。

```powershell
$env:PYTHONPATH = Join-Path $PWD 'outputs/qd_l40/deps'
$env:AUTO_RESEARCH_MODE = 'explore'
$py = "$HOME/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe"
& $py course345/study/aug29_fusion.py collect --client ../auto/offline-queue/l40s_exec.py --seconds 10800
```
