# CS182 · Quick, Draw! Recognition from Early Strokes (345 Classes)

> **上海科技大学 CS182 Introduction to Machine Learning (Fall 2026) — Problem #1 组内协作与成果交接仓库**
>
> 本仓库汇集了 **345 类官方数据（690,000 张草图，全程零外部预训练权重）** 上的全部实验代码、冻结评测结果、科研图表、交互汇报 HTML、通俗讲稿以及 **10 页 100% 原生可编辑矢量 Pre PPT**，供全组共同完善课堂展示（Presentation）与最终 5 页报告（Report）。

---

## 1. 给组员的快速入口（做 Pre / 写 Report 先看这 5 个文件）

| 用途 | 文件路径 | 说明 |
|---|---|---|
| **课堂 Pre 矢量 PPT（可直接编辑）** | [`presentation/CS182-QuickDraw-345-Pre.pptx`](presentation/CS182-QuickDraw-345-Pre.pptx) | **10 页**极简学术风格（总性能 → 方法 → 算法探索与 4 架构通用预处理 → Bonus 1/2 → 消融 → 研究发现与反例边界）；100% PowerPoint 原生矢量图表与形状 |
| **交互式总览网页（浏览器打开）** | [`presentation/CS182-QuickDraw-345-进度汇报.html`](presentation/CS182-QuickDraw-345-进度汇报.html) | 6 页离线单文件交互汇报，含 13 阶梯切换柱状图、双机制轨迹预处理、Bonus 1/2 盲测防线与诚实边界 |
| **零门槛通俗讲稿（推荐先读）** | [`presentation/CS182-QuickDraw-345-自读通俗讲稿.md`](presentation/CS182-QuickDraw-345-自读通俗讲稿.md) | 用大白话讲清全部模型、两类正交扰动、零视觉先验、RiskHead 机制与答辩速答 |
| **深度实验总报告（含冷水四问与反例）** | [`course345/docs/drift32_report.md`](course345/docs/drift32_report.md) | 全量 99 份冻结 JSON 溯源表格、4 类异构架构验证、独立盲测防线与 `Where It Fails` 专节 |
| **PPT 矢量生成脚本** | [`presentation/build_pre_pptx.py`](presentation/build_pre_pptx.py) | 如需批量改配色/数据后重新导出 PPTX，可直接改此脚本运行 |

---

## 2. 核心实验成果总览（103,500 张官方冻结测试集，零外部预训练）

### 2.1 四大模型家族与纯课程升级帕累托前沿

| 梯队 / 家族 | 具体模型 | 关键设置 | 完整图 Top-1 | 最多三笔 Top-1 | 原始冻结文件 |
|---|---|---|---:|---:|---|
| 经典手工特征 | `HOG + Ridge` / `52D Geo + LR` | 324D HOG / 52D 几何 | 30.10% / 42.42% | 22.98% / 28.96% | `course345/outputs/results.json` |
| 32px 卷积基准 | `8-Layer CNN (Gray / Order)` | 32×32，16 轮 | 74.63% / 75.77% | 58.56% / 59.57% | `course345/outputs/results.json` |
| 顶会结构复现 | `SketchXAI Tiny (Mixed)` / `Sketch-R2CNN` | 笔画级混合前缀 / 可微墨迹 | 75.59% / 75.99% | 60.20% / 60.46% | `course345/outputs/{stroke29,hybrid29}/` |
| 128px 视觉 & 序列 | `ConvNeXt` / `DenseNet-BC` | 128×128，50 轮 | 76.33% / 78.04% | 59.49% / 60.41% | `course345/outputs/l40s_128_long/` |
| **通用轨迹预处理 (4/4 收益)** | **`ViT 6-Layer (Combo)`** | 128px 栅格前双机制预处理 | **77.54%** *(+0.24)* | **60.70%** | `course345/outputs/drift32/vit/` |
| **通用轨迹预处理 (4/4 收益)** | **`2-Layer GRU (Combo)`** | 0.65M，24 轮从零 | **77.71%** *(+0.12)* | 60.38% | `course345/outputs/drift32/gru_scratch/` |
| **通用轨迹预处理 (4/4 收益)** | **`ResNet-18 (Combo)`** | 128px 栅格前双机制预处理 | **79.14%** *(+0.15)* | 62.41% | `course345/outputs/drift32/vision/` |
| **单模型冠军 (0.80M)** | **`Coord Transformer (Combo)`** | 50 轮从零完整余弦 | **80.73%** *(+1.31 vs旧50ep)* | **64.26%** | `course345/outputs/drift32/tr50_scratch/` |
| **纯课程升级 3M 融合** | `tr50 + r18 + vit` (4∶4∶2) | `new_smooth_3m` / `new_combo_3m` | **82.69%** / 82.67% *(Top-5 96.81%)* | **65.98%** / 65.78% | `course345/outputs/drift32/flagship_final/` |
| **纯课程升级 4M (性价比拐点)** | 上述 3M + `tr50_static3x` (+0.80M) | 仅多 0.80M 参数 | **83.12%** *(Top-5 96.95%)* | **66.36%** | `course345/outputs/drift32/pareto_finale/` |
| **纯课程 8M 全集成** | 8 纯课程异构模型（零外部预训练） | 序列+视觉+笔画全融合 | **83.36%** *(Top-5 **97.12%**)* | **66.53%** | `course345/outputs/drift32/pareto_finale/` |

### 2.2 通用矢量轨迹预处理：全图平滑手抖 × 局部突发偏滑（`drift32`）

- **两类物理正交机制**：将真实手绘偏差拆分为**全图平滑手抖**（逐笔隔离 3 遍 `[0.25, 0.50, 0.25]` 低通平滑 + 单笔微平移，通用预处理）与**局部突发偏滑**（单笔连续 ≤8 点高频尖刺）。
- **跨模态脆弱性物理不对称（等幅 $L_\infty \le 8$）**：序列模型抗全图平滑（随机仅 `−1.01 pp`）但惧局部高频偏滑（最难 `−20.57 pp`）；像素 CNN 对全图平滑的跌幅超序列 **2×**（随机 `−2.19 pp`，最难 `−16.23 pp`）。
- **4 类异构架构 4/4 全线收益**：双机制 `Combo` 在干净完整图上 4/4 全部正向，在 `±8` 首笔定向偏滑上 `Coord Transformer` **+10.10 pp**（未见 `±12` **+11.90 pp**、未见多笔 **+9.08 pp**）、`2-Layer GRU` **+11.55 pp**、`ResNet-18` **+7.11 pp**、`ViT` **+5.52 pp**。
- **静态扩容 vs 在线生成**：24 轮短预算下离线静态 **`3×`** 登顶（80.11%）；50 轮完整余弦下零存储在线 `Combo` 反超（**80.73%**）且多赚 **+8.89 pp** 抗偏滑红利；拉大平滑幅值（至 `amp=7.5`）仍无法代替局部偏滑训练（跨机制无免费午餐）。

### 2.3 Bonus 1：解耦等待、零算力类别笔数先验与跨视角一致（均值 ≈ 2.56 笔，3 种子）

- **零视觉算力跃升**：仅在 0.80M 单模型上加入训练集 345 类笔数分布先验（`ClassPrior`），`Wait-Self` 即从 65.69% 跳至 **67.18% (+1.49 pp)**，超越需 11.35M ResNet-18 辅助的 `CrossView (66.88%)`。
- **单模超旧 3M**：单 0.80M `tr50_online_combo + ClassPrior` 达 **68.67%**（超越旧版 3 模型融合 Bonus 1 的 68.22%）。
- **集成新高**：升级 `3M` 达 **70.69% ~ 71.05%**，`4M` 达 **71.29%**，`8M` 达 **71.40%**（`k=5` 达 **81.03%**）。

### 2.4 Bonus 2：严格零重叠独立盲测（`n=10,350`, `seed=32901`）与 `MultiShift-RiskHead`

- **诚实发现并修复紧预算盲点**：仅在干净数据训练的 `Wait-MLP` 在紧预算 `k=2`（≈1.9 笔）面对 `±8 / ±12` 强偏滑时易提前抢答（`17.47% / 22.99%` 高于置信度基线）；外挂轻量 **`MultiShift-RiskHead`** 后，`k=2` 提前误判立降 **−6.03 pp**（`±8`）与 **−7.16 pp**（未见 `±12`），且所有阈值仍冻结在干净验证集。
- **旗舰 3M 盲测 `k=3` 五级防线**：首笔 `±8` 提前误判从 `12.03% →` **6.22%**（准度 `48.78% → 58.55%`，拦截样本中 **83.2% = 430/517 真正反败为胜答对**）；未见 `±12` `13.93% →` **8.16%**；未见多笔 `9.83% →` **5.89%**；全图平滑 `7.57% →` **5.52%**（86.3% 真救回）。

---

## 3. 核心科研图表预览

- `course345/outputs/drift32/figures/fig1_4arch_universal_preprocessing.png`：4 类异构架构普适预处理收益与跨模态不对称；
- `course345/outputs/drift32/figures/fig2_static_vs_online_and_pareto.png`：静态扩容倍数、幅值无免费午餐与纯课程帕累托前沿；
- `course345/outputs/drift32/figures/fig3_blind_bonus2_defense_ladder.png`：零重叠独立盲测集 `k=2/3` 防线与 `MultiShift-RiskHead` 真救回拆分；
- `presentation/figures/`：真实测试草图的全图平滑手抖 & 首笔 ±8 局部扰动肉眼可辨校验图。

---

## 4. 环境安装、预训练权重下载与快速复现

```bash
python -m venv .venv
pip install -r course345/requirements.txt
python -m unittest discover -s course345/tests -v
```

- **下载预训练权重（GitHub Releases）**：
  - `v1.0-weights`（~153 MB）：原 13 类核心模型与 20 个 `Wait-MLP` 权重；
  - `v1.1-drift32-weights`（~63 MB）：5 份 `drift32` 旗舰升级权重（`tr50_online_combo.pt`、`tr50_static3x.pt`、`r18_combo_128px.pt`、`vit_combo_128px.pt`、`gru_combo_24ep.pt` + SHA-256 校验表）。
- **课程原始数据**：本仓库不包含原始数据集，请从课程 ePan 下载 `01-quickdraw-345.zip` 放入 `course345/data/raw/01-quickdraw-345.zip`。
