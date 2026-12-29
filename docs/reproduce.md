# Quick, Draw! 实验操作记录

2026-12-18。技术记录与复现入口。课程 PDF 第 2 页要求学生自行制作报告和展示幻灯片。这里所有实测数字来自独立的 Google 公开代理集，不能替代课程数据结果。

## 数据

本机桌面、课程目录、下载及文档目录未找到匹配的课程集。PDF 前三页提到 ePan 的 project data，但当前文件没有可提取的链接，规划网页也只链接回 PDF。此次没有登录受限服务。原网页保留。

代理集取自 [Google Quick, Draw! 原始数据](https://github.com/googlecreativelab/quickdraw-dataset)，Google 提供，遵循 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。样本经过抽取、分组、去除时间信息、前缀重绘和实验性坐标修改。15 个自选类别包括较易认的轮廓和容易混淆的圆形物体，真实课程类别未知。原始数据保存在 data/external，抽样日志为 outputs/fetch.log，每行依次为类别、最后窗口偏移量、候选 ID 数、文件 SHA-256。

- 按类用 HTTP Range 读原始 NDJSON。从第 1,000,000 字节起，每隔 30,000,000 字节取 2,000,000 字节，去掉两端记录。至少取 3 段，候选 ID 达 2500 或达到 6 段即停止。从候选中按类固定随机种子无放回取 2000 张。未筛选 recognized。属于分段抽样，未保证全库均匀或按画家隔离。
- 按类、按字符串 ID 排序，NumPy seed 42 在每类内置乱。每类前 1400 张训练，中间 300 张验证，最后 300 张测试。训练集内用类内序号模 3 分折。manifest.csv 记录 ID、类、集合、折、长度和坐标校验值。遇到重复 ID 或完全相同轨迹即报错。
- 仅消费当前可见坐标。每个前缀单独居中并等比缩放到 48×48。模型不读取 ID、最终长度、未来包围盒、时间戳或游戏识别状态。终笔由回放器强制回答。画图案例为方便比对采用全画边界，训练与推理不使用该边界。

## 复现命令

从仓库根目录运行，以下使用 Bash 和已装 CUDA 版 PyTorch 的环境。Windows 可在本地做下载、预处理、几何模型和评估，将 src、scripts 和对应输出目录下的 data.npz 传到 Linux GPU 节点，跑完将模型、概率、日志和攻击缓存传回同名目录。训练需支持 BF16 的 CUDA GPU。Python 3.12.3、PyTorch 2.8.0+cu128、NumPy 2.3.2、OpenCV headless 4.11.0.86 用于 GPU 端。CPU 端为 Python 3.13.9、NumPy 2.2.6、scikit-learn 1.7.2 和 OpenCV 4.12.0。GPU 并行计算可能导致微小数值差异。configs/default.yaml 保留为初始模板，本轮参数由命令与 Python 默认值决定。

```bash
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=3
python -m unittest discover -s tests -v
python scripts/fetch.py
R=outputs/reproduction
python -m src.data.prepare data/external "$R" --layout axes
# 可选小试，单独目录
python -m src.data.prepare data/external outputs/pilot --n 100
bash scripts/train.sh outputs/pilot smoke
# CPU 几何基线
python -m src.models.geometry "$R"
# GPU 队列。保留每项的日志，出错时立即停止
bash scripts/train.sh "$R" > "$R/queue.log" 2>&1
bash scripts/attack.sh "$R" > "$R/attack.log" 2>&1
python -m src.evaluation.recheck "$R"
bash scripts/extra_folds.sh "$R" > "$R/folds.log" 2>&1
bash scripts/extra_folds.sh "$R" order > "$R/order_folds.log" 2>&1
# CPU 回放与检查
python -m src.evaluation.clean "$R"
python -m src.evaluation.robust "$R"
python -m src.evaluation.audit "$R"
python -m src.evaluation.summary "$R"
python -m src.evaluation.figures "$R"
```

已有本地缓存时可从最后五条开始，令 R=outputs/proxy。PowerShell 用 `$R='outputs/proxy'` 和 `$env:OMP_NUM_THREADS='3'`。重新预处理使用新目录，防止复用旧图像或结果。单个训练命令例子为 `python -u -m src.models.train outputs/proxy gray --seed 42`，重跑会覆盖同名模型与概率，依赖其输出的评估应一并重做。当前 Windows 环境的 pandas 2.3.3 装在项目内，运行 summary 和 figures 前执行 `$env:PYTHONPATH="outputs/plotdeps"` 即可。

### 换成教学集

只将教学数据放在 data/raw。跳过 fetch，将 R 换成 outputs/course，用下列任一条替代准备步骤，后续保持同一 R。支持每行一条 JSON 的 .jsonl/.ndjson、JSON 数组和 CSV（轨迹为 JSON 文本）。字段为 drawing_id/key_id/id、category/word/label 和 strokes/drawing。明确选择布局以免两点笔画歧义。

```bash
python -m src.data.prepare data/raw outputs/course --layout points  # 每笔 [[x,y],...]
python -m src.data.prepare data/raw outputs/course --layout axes    # 每笔 [xs,ys] 或 [xs,ys,ts]
```

真实文件格式尚未核验，若采用不同封装先适配 src/data/prepare.py 的 records。不要合并两个来源。坐标量纲变化会改变扰动强度，尤其是 [0,1] 型坐标，运行前应按训练集预先定标并记录。当前增强与攻击幅度专用于本次 raw 单位。

## 模型与决策

- 几何基线用前缀相对宽高、首末点、坐标离散程度、笔数、位移和按长度加权的 12 个方向直方图，经标准化后做多分类逻辑回归。标准化器只拟合训练前缀。
- CNN 有四级卷积，每级两次 3×3 卷积、BatchNorm、SiLU，之后 2×2 最大池化。宽度 32/64/128/192，分类头 dropout 0.3。gray 用灰度，order 额外用笔序亮度 j/t。aug 用灰度，每次以 0.5 概率换成该训练前缀的固定扰动版本，随机一笔至多连续 8 点，各轴独立 ±6。所有 CNN 使用轻微旋转、缩放、平移。以全部有效前缀等权交叉熵训练，长画权重较大。AdamW，初始学习率 0.002，权重衰减 0.01，余弦衰减至 0.00005，batch 512，固定 16 轮。日志 val_prefix 是前缀平均，不用于选轮。
- 预测按原画依次展平，data.npz 的 b 是逐画笔画偏移，p 是逐笔点偏移。主 CNN 的 *_probs.npy 只填验证和测试，折外模型只填对应训练折，其余行为零。几何模型保存全部预测，训练部分不参与选阈值。
- 固定预算实际使用 min(k,总笔数)。confidence 取首个最大概率达阈值的时刻。stable 再要求当前与上一笔的首选类别相同，仅检查当前置信度。三档目标为验证集 k=3/4/5 各自的实际平均成本。二分搜索仅匹配验证集笔数。测试时冻结阈值，报告实际差距。
- Bonus A 灰度和笔序模型各自的每个种子做独立三折预测。对非终笔用下一步正确指示减去当前正确指示作为目标。直方图梯度提升回归使用 t、概率向量、置信度、前两名差、熵、预测稳定性和概率变化。预计收益 ≤ λ 时回答。matched.csv 的 value 参数存的是 −λ，匹配较长预算时 λ 可能为负，此时只作操作阈值解释。pooled.csv 先按画平均三种子差值，再按画有放回抽样 2000 次取 95% 分位区间，未估计新训练集的变异。

## 扰动协议

1. 固定 k=3 对应的各自验证阈值。首笔、末笔、关键笔用完全相同原画，关键笔定义为 gray42 完整轨迹中相邻概率向量 L1 距离最大的一笔，初态均匀。用完整轨迹定位只供离线分析，停止器看不到。位置可以重合。
2. 每张画统一取 m=min(8,三个位置各自点数)，随机选连续 m 点，x 和 y 各改 ±ε，ε 为 4 或 8 原始单位。每张画各位置、各模型、各幅度共用随机数。扰动一次后重绘该笔及以后所有前缀。末笔若永远不会被决策看到，跳过计算并保留原结果。
3. 每个设置固定 12 个候选。random 使用首个候选，search 按“更早且错、错误、较低真类概率”依次优先，允许访问真值与干净停点。transfer 将同种子灰度置信度策略选出的候选直接给其他策略。搜索包含随机对照，因此最坏结果不会优于随机。它测的是有限搜索下的脆弱性，不代表自然扰动概率或全局最坏情况。
4. early_rate 分母为本策略原本正确的画。exposed 指改动笔 ≤ 原停点，flip_exposed 只在已暴露且原本正确的画上算。opportunity 要求原本正确且改动笔严格早于停点，early_conditional 在这个子集计算。分母为空时留 NaN。shift 为扰动后减干净停点。defense_delta.csv 在同种子上与灰度置信度策略配对，比较共同正确、共同有机会提前的子集。搜索差与防御差采用三值配对差的多项式重抽样 5000 次。
