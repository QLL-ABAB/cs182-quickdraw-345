# 12 月 29 日交接 · 识别每一笔，再决定何时回答

先看[新实验进度与结果](../outputs/stroke29/进度.md)、[旧模型 50 轮成绩](../outputs/l40s_128_long/进度.md)、[历史实验索引](handover_history29.md)。数值以每个目录的 results.json、逐图配对文件和原始日志为准。所有准确率指第一名猜对的比例。当前是课程实验记录，未对外提交。

## 复现的部分

参考 Qu 等的 [SketchXAI，CVPR 2023，第 3 节和表 1](https://openaccess.thecvf.com/content/CVPR2023/papers/Qu_SketchXAI_A_First_Look_at_Explainability_for_Human_Sketches_CVPR_2023_paper.pdf) 和 [作者公开实现](https://github.com/WinKawaks/SketchXAI)。本项目独立编写了 [stroke29.py](../study/stroke29.py) 和 [训练评估程序](../study/stroke29_train.py)。没有下载论文权重、Google 完整数据或外部预训练模型。

每笔先单独读点。第一个点的位移清零，后续点读横纵位移和落笔、抬笔状态。两层双向 LSTM 在这一笔内部从两个方向读完，汇总得到形状。笔的起点经过线性层得到位置，第几笔则查一张随模型学习的向量表。三个向量相加，每笔得到 192 个数。前面加一个代表整张图的向量，送入 12 层、每层 3 个注意力头的 Transformer，最后在 345 类中选一个。笔序由数据提供，训练目标只有类别，未增加笔序标签。

|组别|模型看见什么|回答的问题|
|---|---|---|
|tiny|形状、位置、笔序，完整图训练|复现基准|
|no_shape|只保留归一化起点和笔序|拿掉笔内位移编码会损失多少|
|no_location|只保留形状和笔序|起点在画布上的位置是否有用|
|no_order|只保留形状和位置|拿掉逐笔顺序的独立贡献|
|mixed|结构同 tiny。40% 直接给全图，60% 在 1 到总笔数中均匀抽取，可抽到终笔|训练时看半成品是否更会早猜|

这是课程数据上的结构复现。论文每类训练 70,000 张，而这里每类 1,400 张，用同一份 ePan 数据及原画划分，训练 483,000，验证与测试各 103,500。课程文件均带原游戏识别成功标记。整个网络约 574 万参数，论文 Tiny 表中约 610 万。这里沿用课程简化点，按当前可见外框居中并等比缩放，没有额外简化。去形状组仍保留起点、笔数和由可见外框带来的间接信息。去位置组仍保留同图笔画的相对大小。实验测的是关闭对应输入分支的代价。

五组均用种子 42、相同的 20 轮预算、AdamW 优化器、0.03 权重衰减、0.03 标签平滑和小角度随机旋转。前两轮升至 0.0006，随后余弦下降。每批最多 768 幅，按可见长度分组，累计约 48,000 点时分批。每轮只在固定 10,350 张图上看进度。末轮在完整验证集校准停止门槛，测试时强制在终笔回答。三笔表示最多三笔，图画完了就用终笔。

## 项目新增的部分

**把答什么和何时答分开。** 坐标 Transformer 报类别。ResNet-18 看同一幅画的 128×128 图像。在单一视角对照中，等待网络使用已见笔数、坐标模型的前五个分数、相邻两次预测变化等。在双视角组中再提供图像模型的分数和两个模型的类别是否相符、是否相互支持。无论哪一组，报出的类别都来自坐标模型。额外图像推理会花时间，匹配的是平均笔数，未匹配运行耗时。

等待网络是两层隐藏层为 64、32 的小神经网络。在 69,000 幅验证画的 273,010 个未完成时刻上，按下一笔与当前笔的正确性之差，学习变错、保持、纠正三类概率。训练标签计数依次为 7,313、221,345、44,352。等待价值等于纠正概率减变错概率。价值低就回答，价值高就多看一笔。推理时不使用未来点、总笔数或测试答案。另留每类 100 张、总计 34,500 幅验证画校准阈值。所有时刻按原画分组，测试集独立。单步收益是近似目标，不保证找出全程最优时刻。

- [wait29.py](../study/wait29.py) 产出 `outputs/stroke29/wait/clean.json`、`frozen.json` 和 `stress.json`。使用相同留出验证画重新校准置信度，因此数值可能与早前整份验证集校准值略有不同。
- [wait29_controls.py](../study/wait29_controls.py) 将输入宽度、初始参数和批次顺序对齐。只看自身、再看双方分数、再看类别一致信息，分别用 42、73、91 重训等待网络。结果在 `control_point/controls.json` 与 `control_trv/controls.json`。后者把最终答案换成三模型融合。每个对照内部的分类器固定。三次仅重训停止策略，不能当成三次独立训练分类器。
- [stress29.py](../study/stress29.py) 每类随机取 30 张，共 10,350 张。每幅生成原图和八张变体，只改第一笔相邻的最多八个点，两坐标分别加减 8，允许越出原范围后按当前笔画重算归一化。随机组用第一个候选。定向组从同一组候选中优先挑让坐标模型前三笔答错且错误分数最高的，否则挑正确分数最低的。只在离线选候选时参考标签，所有策略共用同一组画。定向目标对固定三笔不利，不能把它解释成自然噪声。两种模型都重新推理，避免把坐标变化仅作用到一侧。
- [wait29_common.py](../study/wait29_common.py) 使用两种策略在干净画上都答对的交集，额外报告同分母结果。以固定三笔为成本参照，6,472 张共同答对的图中，定向微扰后单模型提前且答错 644 张，双模型 452 张。随机组为 291 张和 269 张，差值的 95% 区间包含零。这里的阈值固定，不能由此断言同等实际笔数下也减少同样多的错误。
- 提前误判率分母是本策略在干净画上原先答对的图数，分子是扰动后更早停而且答错的图数。不同策略的分母不同。首轮冻结干净门槛。发现扰动后成本变化，再用 [matched29.py](../study/matched29.py) 在另取的 10,350 幅校准验证画上按扰动条件重调成本，输出 `wait/matched.json`。这是已知扰动分布的追加诊断。实际笔数差必须一起报告。
- [hybrid29.py](../study/hybrid29.py) 借鉴 [Sketch-R2CNN](https://github.com/craigleili/Sketch-R2CNN) 的可微绘图思路，细节见[独立实现说明](../outputs/hybrid29/README.md)。融合的[截断近似](../outputs/fuse29/README.md)与[全概率版本](../study/fuse29_full.py)应分开，主结果优先用后者。

新实验是课程项目内的扩展，未声称首创。由于已经看过初轮测试结果，这些补充分析属探索性。95% 区间来自逐图正确性差的均值加减 1.96 个标准误，没有计入重复筛选和训练波动。

## 接手与重跑

L40S 工作目录为 `~/cs182_work`，Python 环境为 `/root/miniconda3/envs/sim311`。已有训练不要重复启动。查看 `runs/stroke29/*/train.log` 和 `history.jsonl`。用对应的 `state.pt` 可从最近整轮恢复，`model.pt` 只在训练结束后写。进程锁防止同目录重复训练。所有命令均从工作目录运行。

在新的 Linux 副本中，从解压得到的 course345 开始。先将原始课程压缩包放到 data/raw 下，不用解压。原项目已有缓存可略过数据准备，已有 long50 缓存可略过 replay29。原始数据哈希及划分由 fast_data.verify 校验。课程数据与登录凭据未放入交接包。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m study.fast_data --workers 10
python -m study.raster128
python -m study.stroke29_test
bash study/stroke29_queue.sh tiny no_shape no_location no_order mixed
python -m study.hybrid29
python -m study.replay29
python -m study.stroke29_pairs
python -m study.fuse29
python -m study.fuse29_full --source long50/runs --frozen fuse29/frozen.json --out long50/runs/fuse29_full
python -m study.stress29
python -m study.wait29
python -m study.wait29_common
python -m study.stress29 val
python -m study.matched29
python -m study.wait29_controls point
python -m study.wait29_controls trv
```

Windows 上从项目根目录调用 `python course345/study/stroke29_sync.py --client <本机的l40s_exec.py路径> --weights` 拉取本批笔画模型与等待实验。旧模型与融合、混合网络各有独立同步脚本。核对完最后一批数据后运行 `python course345/tools/handover29.py` 生成带逐文件校验清单的新快照。
