# Antigravity 接手入口

一分钟说明请看[和老师沟通的五点简稿](course345/docs/老师沟通五点.md)。

[自主停止与扰动](course345/outputs/aug29/policy/自主停止与扰动.md) 补充了两种策略的提前误判率。用前三笔分类挑选最难扰动时，局部扰动增强将置信度策略的提前误判率从 15.84% 降到 12.75%，等待价值策略从 9.59% 降到 7.91%。解压后可直接运行 python course345/study/aug29_policy.py 复算。

后续新增了[数据增强对照](course345/outputs/aug29/增强结果.md)和[方法说明](course345/docs/aug29.md)。同一坐标模型从第 50 轮续训到 66 轮，必须比较同轮的原增强、几何与抽点、再加局部扰动。融合实验只替换其中的坐标模型。原始训练画的数量没有变化。

目标是 CS182 Quick, Draw! 逐笔识别。请先读 [测试总表](course345/outputs/stroke29/测试汇总.md)、[20 轮笔画级实验与自研等待策略](course345/docs/stroke29.md)、[实测进度](course345/outputs/stroke29/进度.md) 和[历史实验索引](course345/docs/handover_history29.md)。研究对象是课程 **345 类**，主目录为 `course345/`。根目录的 15 类代理结果仅供回溯。

## 阅读顺序

1. 从 [16 至 50 轮对照](course345/outputs/l40s_128_long/进度.md) 了解原有模型，注意不要把 10,350 张快速验证当作 103,500 张测试。固定三笔表示上限，平均约看 2.57 笔。在相近平均笔数下比较时，动态规则允许部分图超过三笔。
2. 从 `course345/outputs/stroke29/` 查看 tiny、no_shape、no_location、no_order、mixed 各自的训练历史、阈值和测试结果。用 comparisons.json 查同画配对。无 results.json 的组只能报告进度。保留低分和失败记录，不要用论文成绩填充空白。
3. 从 `wait/clean.json` 读“保持类别模型不变，是否值得让另一个模型帮助决定何时停”。`control_point/controls.json` 严格匹配网络大小和种子，`control_trv/controls.json` 将固定的答案来源换成三模型融合。`wait/stress.json` 冻结原门槛，`wait/matched.json` 在另一批验证画校准扰动下的平均笔数。不要把重新校准和事先未知扰动混为一谈。
4. 从 `outputs/hybrid29/` 查混合网络。融合主结果用 `outputs/fuse29_full/trv/results.json`，`outputs/fuse29/` 是前五截断的快速近似。前者还未生成时，只能标为近似。旧 Bonus A 与 C+ 在 `outputs/bonus/`。论文结构和项目新实验分开说明，引用见方法说明。
5. 若下一步要改进，请先核对关键结论是否同时成立于完整画、半成品与相近平均笔数。不要把三次重训等待模型说成三次重训分类器。不要将新增的交叉视角实验称为已经证实的首创。

## 恢复与检查

压缩包以 HANDOVER.json 的本地快照时间和文件列表为准。L40S 的工作目录为 `~/cs182_work`。可先只读检查 `runs/stroke29/*/train.log`、`runs/hybrid29/train.log`、`long50/runs/fuse29_full/forward.log`。不要重复启动或终止别的任务。失败排查见方法文档，分支训练完成后优先从末轮权重推理。

课程原始包保留在原工作区 `course345/data/raw/01-quickdraw-345.zip`。为避免重复分发原画，交接包只附划分索引、数据校验和复现脚本。若在同一台电脑接手，优先打开原工作区，主压缩包作为只读快照。不会自动向任何外部应用传送数据或凭据。
