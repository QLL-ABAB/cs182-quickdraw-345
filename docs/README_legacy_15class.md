# CS182 Fall 2026 Course Project — Problem #1: Quick, Draw! Recognition from Early Strokes

**2026-12-27 更新**　[课程 345 类版本](course345/README.md) · [实验复核](course345/docs/study345.md) · [冻结结果](course345/outputs/results.json)。按 Piazza 勘误及实际 ePan 文件，以 345 类为准。此目录旧版 15 类数据、图表、阈值和模型仅作前期探索。复现课程结果请先进入 `course345`。

上海科技大学 **CS182 Introduction to Machine Learning (Fall 2026)** 课程大作业仓库。  
本组选题为 **Problem #1: Quick, Draw! Recognition from Early Strokes**（基于早期笔画的草图识别与自适应停止决策）。

**2026-12-25 追加实验**　[课程要求核对与复现](docs/validation/README.md) · [新增 9,000 张复核数据与实验分析](docs/validation/findings.md)。包含经典模型、特征空间、笔序、概率校准、等待决策和扰动诊断。两轮均来自 Google 公开数据，尚未取得课程 ePan 教学集。

**2026-12-18 实验更新**　[代理集实验笔记与图表](docs/experiment_notes.md) · [复现命令与切换教学集](docs/reproduce.md) · [进展台账](docs/progress_log.md)。

---

## 1. 任务概述（Problem Formulation）

人类往往在草图尚未画完时就能认出目标物体：某些早期笔画具有很强的辨识度（例如香蕉细长弯曲的轮廓），而另一些早期笔画则是多个类别共享的通用轮廓（例如圆形外框）。本项目研究**在逐笔揭示草图的过程中，何时停止等待并给出最终预测最划算**，以及**哪些类别难以在早期被准确识别**。

- **输入**：按真实绘制顺序逐笔揭示的草图（每次揭示第 $1, 2, \dots, t$ 笔的二维坐标序列）。
- **决策与输出**：每揭示一笔后，系统选择 **`wait`（继续观察下一笔）** 或 **`predict`（终止并输出最终类别）**，最终返回预测类别 $\hat{y}$ 以及实际使用的笔画数 $\tau$。
- **课程教学数据集**：
  - 共 **15 个类别**，每类 **2,000 张草图**（总计 30,000 张样本）；
  - 每条样本包含：`drawing ID`、`category label` 以及按绘制顺序排列的二维笔画坐标序列 `strokes`。

---

## 2. 核心评测指标与报告交付要求

根据课程指南，实验评测与最终展示需覆盖以下核心内容：

1. **固定预算准确率曲线（Accuracy-by-Stroke-Budget Curve）**：汇报在不同固定笔画预算 $k \in \{1, 2, \dots, K\}$ 下的分类准确率变化曲线。
2. **停止策略对比（Stopping Strategies Trade-off）**：对比固定笔画预算（Fixed Stroke Budget）与自适应早停策略（Dynamic / Evidence-based Stopping Policy）在 **分类准确率（Accuracy）** 与 **平均消耗笔画数（Average Strokes Used）** 上的权衡表现。
3. **类别级可识别性与混淆分析**：分析哪些类别可以在早期笔画高置信度识别、哪些类别在早期容易混淆。
4. **典型案例可视化**：展示具有代表性的 **有效早期预测（Useful Early Predictions）** 与 **过早误判案例（Premature Mistakes）**。
5. **可选拓展 — 对抗扰动研究（Optional Adversarial Example Study）**：在相同允许扰动幅度约束下，对比干净草图（Clean Sketches）、随机扰动（Random Perturbations）与导致误分类的对抗扰动（Adversarial Perturbations）。

---

## 3. 技术路线规划

- **表征与分类器（Classifier Backbones）**：
  - *路线 A — 传统特征基线*：早期笔画几何统计特征（笔画长度、曲率、包围盒比例、方向直方图等）+ 经典机器学习分类器（Logistic Regression / SVM / GBDT）。
  - *路线 B — 坐标序列直接建模*：将笔画点序列表示为 $(\Delta x, \Delta y, \text{pen\_state})$，使用 1D-CNN、BiGRU/LSTM 或轻量 Transformer 编码器。
  - *路线 C — 可见笔画光栅化图像分类*：将前 $t$ 笔渲染为二维灰度/多通道笔画图（可编码笔画先后顺序），使用轻量 CNN / ResNet 进行分类。
- **早停策略（Early Stopping / Halting Policies）**：
  - 固定笔画预算基线（Fixed Budget $k$）；
  - 最大预测概率阈值（Confidence Thresholding, $\max_c P(y=c \mid s_{1:t}) \ge \theta_t$）与预测熵阈值（Entropy Thresholding）；
  - 连续多笔预测一致性（Patience / Stability Policy）与温度校准（Temperature Scaling）后的代价感知停止准则（$\text{Accuracy} - \lambda \cdot \mathbb{E}[\tau]$）。

---

## 4. 仓库目录结构

```text
.
├── configs/
│   └── default.yaml          # 数据集划分、随机种子、训练与早停评测默认配置
├── data/
│   └── README.md             # 数据集存放与格式说明（原始与预处理数据默认不入库）
├── docs/
│   └── progress_log.md       # 实验进展台账（记录尝试过的方法、成功/失败分析与成员分工贡献）
├── notebooks/                # 数据探索（EDA）与结果可视化 Notebook
├── scripts/                  # 数据预处理、模型训练、早停评测与出图脚本
├── src/
│   ├── data/                 # 数据读取、分层划分、前缀笔画截断、序列转换与光栅化
│   ├── models/               # 传统特征模型、坐标序列模型与光栅图像分类模型
│   ├── policies/             # 固定预算与自适应早期停止策略
│   └── evaluation/           # Accuracy-by-budget 曲线、平均笔画数统计、案例与对抗样本分析
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. 快速开始

### 环境配置

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 数据准备

从上海科技大学 ePan 课程共享目录 `project data` 下载 Problem #1 教学数据集，放入 `data/raw/` 目录（详见 [`data/README.md`](data/README.md)）。**请勿将大型原始数据或模型权重直接提交到 Git 仓库。**

---

## 6. 关键时间节点与注意事项

- **Week 16 课堂展示（占总评 20%）**：全组所有成员均须到场展示，展示前完成主要实现与测试。
- **Week 17（1 月 10 日）最终报告截止（占总评 80%）**：由 1 名组员在 Gradescope 提交单个 PDF（正文不超过 5 页，不含参考文献，字号不小于 9pt）。
- **课程规范提醒**：课程允许使用生成式 AI 工具辅助编写代码，但**严禁使用 AI 生成课程报告正文或展示幻灯片**；请在 [`docs/progress_log.md`](docs/progress_log.md) 中持续记录每次方法尝试（包括有效与失败的实验）及组员具体分工贡献。

---

## 7. 参考文献

1. David Ha, Douglas Eck. *A Neural Representation of Sketch Drawings*. ICLR 2018 (arXiv:1704.03477, 2017).
2. Ian J. Goodfellow, Jonathon Shlens, Christian Szegedy. *Explaining and Harnessing Adversarial Examples*. ICLR 2015.
