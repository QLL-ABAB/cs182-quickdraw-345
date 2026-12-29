# CS182 · Quick, Draw! Recognition from Early Strokes (345 Classes)

> **上海科技大学 CS182 Introduction to Machine Learning (Fall 2026) — Problem #1 组内协作与成果交接仓库**
>
> 本仓库汇集了 **345 类官方数据（690,000 张草图）** 上的全部实验代码、冻结评测结果、图表、交互汇报 HTML、通俗讲稿以及 **100% 原生可编辑矢量 Pre PPT**，供全组共同完善课堂展示（Presentation）与最终 5 页报告（Report）。

---

## 1. 给组员的快速入口（做 Pre / 写 Report 先看这 4 个文件）

| 用途 | 文件路径 | 说明 |
|---|---|---|
| **课堂 Pre 矢量 PPT（可直接编辑）** | [`presentation/CS182-QuickDraw-345-Pre.pptx`](presentation/CS182-QuickDraw-345-Pre.pptx) | 9 页极简学术风格，按评分项组织（总性能 → 方法 → 算法探索 → 消融设置 → 研究发现）；所有图表、框图与表格均为 PowerPoint 原生矢量，可直接改字改数 |
| **交互式总览网页（浏览器打开）** | [`presentation/CS182-QuickDraw-345-进度汇报.html`](presentation/CS182-QuickDraw-345-进度汇报.html) | 6 页离线单文件交互汇报，含逐笔过程示意、13 模型柱状切换图、Bonus 1/2 与消融数据 |
| **零门槛通俗讲稿（推荐先读）** | [`presentation/CS182-QuickDraw-345-自读通俗讲稿.md`](presentation/CS182-QuickDraw-345-自读通俗讲稿.md) | 用大白话讲清全部模型、12 维坐标特征、混合前缀、双视角一致早停与等幅扰动逻辑 |
| **PPT 矢量生成脚本** | [`presentation/build_pre_pptx.py`](presentation/build_pre_pptx.py) | 如需批量改配色/数据后重新导出 PPTX，可直接改此 Python 脚本运行 |

> **说明**：所有正式研究数据与脚本均位于 [`course345/`](course345/)（官方 345 类，测试集 103,500 张，511,602 个前缀）。仓库根目录的 `src/`、`scripts/`、`outputs/proxy/` 等为项目初期 15 类代理探索记录，仅保留作历史回溯。

---

## 2. 核心实验成果总览（103,500 张官方冻结测试集，零外部预训练）

### 2.1 四大模型家族横向对比（13 种具名模型 + 三模型全概率融合）

| 模型家族 | 具体模型 | 关键输入 / 训练设置 | 完整图 Top-1 | 最多三笔 Top-1 | 原始结果文件 |
|---|---|---|---:|---:|---|
| 经典手工特征 | `HOG + Ridge` | 324 维 HOG + 岭回归 | 30.10% | 22.98% | `course345/outputs/results.json` |
| 经典手工特征 | `52D Geometry + LR` | 52 维几何统计 + 逻辑回归 | 42.42% | 28.96% | `course345/outputs/results.json` |
| 2D 卷积基准 | `8-Layer CNN Gray` | 32×32 灰度，16 轮 | 74.63% | 58.56% | `course345/outputs/results.json` |
| 2D 卷积基准 | `8-Layer CNN Order` | 32×32 + 可见笔序通道，16 轮 | 75.77% | 59.57% | `course345/outputs/results.json` |
| 笔画级结构 | `SketchXAI Tiny (仅全图)` | 笔画 BiLSTM + 起点 + 笔序，20 轮 | 74.26% | 50.22% | `course345/outputs/stroke29/tiny/results.json` |
| 笔画级结构 | `SketchXAI Tiny (混合前缀)` | 40% 完整图 + 60% 随机前缀，20 轮 | 75.59% | 60.20% | `course345/outputs/stroke29/mixed/results.json` |
| 混合渲染 | `Sketch-R2CNN` | GRU 动态赋权可微渲染 + CNN，16 轮 | 75.99% | 60.46% | `course345/outputs/hybrid29/results.json` |
| 128px 深视觉 | `ConvNeXt` | 128×128，50 轮 | 76.33% | 59.49% | `course345/outputs/l40s_128_long/convnext/results.json` |
| 坐标点序列 | `2-Layer GRU` | 12 维逐点特征（0.65M），50 轮 | 77.15% | 60.23% | `course345/outputs/l40s_128_long/gru/results.json` |
| 128px 深视觉 | `ViT (6-Layer)` | 128×128 + 位置编码插值，50 轮 | 77.47% | 60.55% | `course345/outputs/l40s_128_long/vit/results.json` |
| 128px 深视觉 | `DenseNet-BC` | 128×128，50 轮 | 78.04% | 60.41% | `course345/outputs/l40s_128_long/densenet/results.json` |
| 128px 深视觉 | `ResNet-18` | 128×128（去初始 maxpool，11.35M），50 轮 | 78.84% | 62.15% | `course345/outputs/l40s_128_long/resnet18/results.json` |
| **坐标点序列** | **`Coord Transformer`** | **4 层 4 头 128 维（0.80M），50 轮** | **79.42%** | **62.48%** | `course345/outputs/l40s_128_long/transformer/results.json` |
| **跨模态融合** | **`Coord Trans. + ResNet-18 + ViT`** | **345 类全概率精确加权（4∶4∶2）** | **82.14%** *(Top-5 96.71%)* | **65.10%** *(Top-5 87.76%)* | `course345/outputs/fuse29_full/trv/results.json` |

### 2.2 Bonus 1：跨视角解耦自适应停止（固定答题模型，均值对齐 ≈ 2.56 笔，3 种子均值）

将**“答什么（分类）”**与**“何时答（停时）”**解耦，用极简 `2-Layer Wait-MLP (64→32→3)` 预测下一笔净纠错收益 $P(\text{纠正}) - P(\text{变错})$，严格控制相同网络宽度：

| 停止策略 | Coord Transformer 报答案 | 3-Model Fusion 报答案 | 核心说明 |
|---|---:|---:|---|
| 固定上限 3 笔 (`Fixed-3`) | 62.48% | 65.10% | 所有图最多看 3 笔（实均 2.57 笔） |
| 置信度阈值 (`Confidence`) | 63.08% | 65.47% | 仅看单步最大概率超过阈值即停 |
| `Wait-MLP`（仅自身历史） | 65.17% | 67.96% | 预测下笔净收益，把预算留给难图 |
| `Wait-MLP`（+ ResNet-18 分数） | 65.27% (+0.10 pp) | 68.09% | 仅堆第二视角概率数值提升极小 |
| **`Wait-MLP`（+ 跨视角类别一致性）** | **66.35% (+1.08 pp)** | **68.22% (+3.12 pp vs Fixed-3)** | **加入 6 项双视角意见一致特征，显著跃升** |

### 2.3 Bonus 2：首笔 ±8 等幅微扰与“提前误判率”检验（n = 10,350，每类 30 张，冻结干净阈值）

仅改第 1 笔连续 ≤ 8 个点（每轴 ±8），每张图生成 8 个候选并在同等幅度下对比干净原图、随机扰动与定向最难扰动：

- **固定三笔准确率（66 轮 `Coord Transformer`）**：干净 62.53% / 62.31%（−0.22 pp）；随机扰动 57.87% → **59.84% (+1.96 pp)**；定向最难 42.08% → **47.53% (+5.45 pp)**。
- **定向扰动下「提前误判率」（原图答对、受扰后反而更早停止且答错）**：
  - `置信度 · 无局部扰动`：**15.84%** (1,038 / 6,552)
  - `置信度 · +局部扰动训练`：**12.75%** (−3.09 pp)
  - `双视角等待 · 无局部扰动`：**9.59%**
  - **`双视角等待 · +局部扰动训练`**：**7.91%**（整体腰斩；实际准确率 44.16% → **54.28%**，+10.12 pp；8 候选至少一次提前误判 31.17% → **15.71%**；随机扰动提前误判 9.14% → **4.66%**）。

### 2.4 关键受控消融结论

1. **笔画级结构消融（SketchXAI Tiny, 20 轮）**：去笔内形状（BiLSTM）跌 **−52.11 pp**（74.26% → 22.14%），去起点位置跌 **−7.51 pp**，去笔序嵌入仅跌 **−0.46 pp**；仅改混合前缀训练，三笔准确率跃升 **+9.98 pp**（50.22% → 60.20%）。
2. **输入分辨率与轮数消融**：同尺度 16→50 轮几乎饱和（`8-Layer CNN 32px`: 74.64% → 74.58%）；第 17→50 轮切 128px 后 `ViT` **+2.87 pp**、`ConvNeXt` **+2.30 pp**、`DenseNet-BC` **+1.20 pp**、`ResNet-18` **+0.90 pp**；但浅层 **`8-Layer CNN` 切 128px 反跌 −6.23 pp**（感受野失配反例）。
3. **同起跑线在线增强消融（50→66 轮，同优化器状态）**：原画始终 48.3 万张不变，在线视图 50× → 66×（+32%）。相对几何+保拐角抽点组（79.72% / 62.62%），加入 40% 局部笔迹扰动仅在干净三笔微降 −0.20 pp（62.42%），却换取 **+5.45 pp** 定向抗扰提升。

---

## 3. 仓库目录导航

```text
.
├── README.md                              # 本文件（组员总览与成果索引）
├── presentation/                          # Pre 展示与汇报成品
│   ├── CS182-QuickDraw-345-Pre.pptx       # 9 页 100% 原生可编辑矢量 PPT
│   ├── CS182-QuickDraw-345-进度汇报.html   # 6 页离线交互总览页
│   ├── CS182-QuickDraw-345-自读通俗讲稿.md # 给组员读的通俗技术讲稿
│   └── build_pre_pptx.py                  # 生成 PPTX 的矢量脚本
├── course345/                             # 【核心】官方 345 类完整实验代码与冻结输出
│   ├── README.md                          # 环境搭建与基准评测指南
│   ├── requirements.txt                   # Python 依赖
│   ├── data/processed/split_ids.json      # 官方 483k / 103.5k / 103.5k 精确划分索引
│   ├── src/                               # 标准数据读取、前缀生成、模型与评测框架
│   ├── study/                             # 345 类全部深度学习、融合、Bonus 1/2 与消融代码
│   ├── scripts/                           # 训练、评测、绘图入口脚本
│   ├── tests/                             # 50+ 单元测试（不依赖原始 ZIP，可直接运行）
│   ├── docs/                              # 详尽方法文档与实验日志（study345 / stroke29 / aug29 / long345）
│   ├── outputs/                           # 全部冻结测试 JSON / CSV / 图表 / 配对检验记录
│   │   ├── results.json & curves.csv      # 主线模型总成绩与逐笔曲线
│   │   ├── classes.csv                    # 345 类逐类 1笔/3笔/完整图准确率与混淆记录
│   │   ├── l40s_128_long/                 # 50 轮 6 大主干 + 分辨率/轮数消融结果
│   │   ├── fuse29_full/                   # 345 类全概率精确融合结果（82.14%）
│   │   ├── stroke29/                      # SketchXAI 结构消融 + Bonus 1 Wait-MLP 控变结果
│   │   ├── aug29/                         # 50→66 轮增强三分叉 + Bonus 2 提前误判率结果（含离线复算 npz）
│   │   └── hybrid29/                      # Sketch-R2CNN 混合渲染结果
│   └── quick-draw-345.html                # 原版全量数据浏览器
├── ANTIGRAVITY_29.md                      # 实验索引与复现注意事项
└── (docs/, src/, scripts/, outputs/proxy) # 早期 15 类代理探索历史归档
```

---

## 4. 环境安装、数据准备与快速复现

### 4.1 安装依赖并运行单元测试（无需 GPU、无需下载原始 ZIP）

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate

pip install -r course345/requirements.txt
# 如需运行深度学习训练/推理及全部研究测试，另安装 PyTorch 与 OpenCV：
# pip install torch opencv-python scikit-learn

# 单元测试（使用合成样本；从 course345 目录运行）
cd course345 && python -m unittest discover -s tests -v
```

### 4.2 免权重秒级复算 Bonus 2 提前误判率（仓库已内置 2.4 MB 紧凑策略缓存）

```bash
python course345/study/aug29_policy.py
```

### 4.3 下载预训练冻结权重（GitHub Releases）

为了保持 Git 仓库轻量，已训练完成的 13 类核心模型与 20 个 `Wait-MLP` 权重打包在 **Releases → `v1.0-weights`**（`cs182-quickdraw-345-core-weights.zip`，约 164 MB）。下载后直接解压至仓库根目录，即可对齐 `course345/outputs/.../*.pt` 路径并校验 `WEIGHTS_SHA256.txt`。

### 4.4 准备课程原始数据（如需重新训练或全量推理）

按课程规范，本仓库**不包含**原始数据集。请从上海科技大学 ePan 课程共享目录 `project data` 下载 `01-quickdraw-345.zip`，原样放入：

```text
course345/data/raw/01-quickdraw-345.zip
```

划分索引已随仓提供于 `course345/data/processed/split_ids.json`（seed=42，train 483,000 / val 103,500 / test 103,500）。详细复现命令见 [`course345/docs/run345.md`](course345/docs/run345.md) 与 [`course345/docs/stroke29.md`](course345/docs/stroke29.md)。

---

## 5. 课程提交提醒（组内共享注意）

- **课堂 Pre（20%）**：全组成员均须到场；建议在 `presentation/CS182-QuickDraw-345-Pre.pptx` 首页补齐组员姓名并按分工微调页面措辞与演讲节奏。
- **最终 Report（80%）**：由一名成员提交单个 PDF（正文不超过 5 页，参考文献除外，字号 ≥ 9pt），所有图表与精确数字均可直接追溯至 `course345/outputs/` 下的冻结 JSON/CSV。
