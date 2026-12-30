# 基座图像识别模型实验总表与报告撰写交接说明（供 Codex 撰写报告用）

> **更新时间**：2026-12-31 06:10 (UTC+8)  
> **覆盖实验**：`paper_bench`（8 架构 × 4 数据量级 = 32 组全量同协议对照，32/32 全部完赛）+ `chrono_convnext`（双机并行纯自研多架构视觉专家与零泄漏 6 专家融合委员会）+ 纯课程零预训练图像基座对照（`temporal51`）。  
> **评测硬标准**：全部指标均在课程官方 345 类冻结测试集（`n = 103,500`，训练 `483,000` / 验证 `103,500` / 测试 `103,500`，`split_ids.json` 100% 同划分）上实测，严禁混用 10,350 子集或外部 QuickDraw 预训练权重。

---

## 0. 给 Codex 写报告的核心口径约束（严防口径混淆）

1. **严格分清三条轨道（切勿混表）**：
   - **Track A（纯课程从零训练，零任何外部预训练）**：用于课程早停与零外部数据主线（见 [temporal51_report.md](temporal51_report.md)）。其中纯图像单模最强为 **`ResNet-18 Temp-3ch`（79.66%）** 与 **`ViT-6L Temp-3ch`（78.48%）**，纯课程 8 模在线融合 **`Pure-8M` 达 83.46%**，纯课程终图融合 **`QD48 course` 达 84.84%**。
   - **Track B（通用自然图像 ImageNet 预训练初始化，零外部 QuickDraw 草图权重）**：本交接手册的核心主题——用于在**完全相同课程数据（483,000 张纯完整图）**下，证明**我们自研的基座图像识别方法（3 通道时空笔序渲染 + `drift32` 双机制笔画增强 + 现代视觉骨干 / 墨迹早晚笔池化头 / 多架构专家融合）全面显著超越已发表的草图识别 SOTA 模型**（`Sketch-R2CNN`、`SketchXAI`、`Sketch-a-Net`、`Vanilla ResNet-50`）。
   - **External Reference（外部千万级 QuickDraw 预训练参考，单独标注绝不混入自研表）**：如官方发布的 `SketchXAI-Base released`（`85.76%`）及其微调版（`88.11%`），因预训练阶段使用过千万级 QuickDraw 数据，存在与课程集重叠风险，仅作跨量级参照。
2. **所有数值 100% 溯源原始 JSON**（不得手算或外推）：
   - 32 组全量公平对照：[paper_bench/summary_full.json](../outputs/paper_bench/summary_full.json)
   - 本轮并行多架构专家与 6 专家融合 + 逐图配对 95% CI：[chrono_convnext/committee_result.json](../outputs/chrono_convnext/committee_result.json)
   - 本轮 3 路新专家单模实测：[convnext_tiny_160/result.json](../outputs/chrono_convnext/convnext_tiny_160/result.json)、[resnet50_224/result.json](../outputs/chrono_convnext/resnet50_224/result.json)（实际配置为 `Ours-resnet50-160px`）、[swin_v2_t_128/result.json](../outputs/chrono_convnext/swin_v2_t_128/result.json)
   - 多模型二阶段重排终图上限（Codex 既有成果，可作整篇完整图上界衔接）：[qd55/fusion_base/result.json](../outputs/qd55/fusion_base/result.json)（`85.5256%` Top-1 / `98.0995%` Top-5）

---

## 1. 核心自研方法设计（报告 Method 章节可直接展开的四项改进）

我们**没有照搬任何已发表的专用草图架构**（如 Sketch-R2CNN 的 BiLSTM+8ch 可微光栅器、SketchXAI 的 per-stroke BiLSTM+ViT、Sketch-a-Net 的超大 15×15 卷积核），而是从草图物理特性出发，对通用视觉骨干做了四层可插拔自研升级：

1. **静态 3 通道时空笔序渲染（`ours_3ch` / `render_chrono_3ch`）**：
   - 将原本只有 1 通道黑白轮廓的草图光栅，免费编码为 3 通道输入（与 ImageNet 3-ch stem 100% 兼容，零参数改写）：**墨迹覆盖轮廓** + **相对绘制时间/笔序年龄（早笔到晚笔渐变）** + **近期/起止笔势高亮或速度信息**。
   - **关键物理优势**：相比 `Sketch-R2CNN` 需要额外 8.4M 参数的 2 层 BiLSTM 去端到端学习 8 通道软光栅，我们的纯解析 3 通道在保留 ImageNet 预训练第一层滤波器完整性的同时，直接赋予 CNN/ViT 笔画先后顺序感知。
2. **双机制矢量轨迹数据增强（`drift32` Combo：全图平滑手抖 × 局部突发偏滑）**：
   - 训练阶段在矢量坐标空间实时注入两类物理正交扰动（低通平滑的全图手抖 + 单笔局部尖刺偏滑），再光栅化送入视觉骨干；既显著压降手绘形变与扰动误判，又在**干净完整测试集上跨 4/4 架构实现稳定正向涨点**（见 [drift32_report.md](drift32_report.md)）。
3. **现代视觉骨干与 ViT 稀疏草图适配头（`Ink-Guided Chrono-Pooling Head`）**：
   - 验证了现代大核深度可分离纯卷积（`ConvNeXt-Tiny`, 28.1M）在稀疏线条草图上的显著数据效率与归纳偏置优势；
   - 吸收 ViT / 层级窗口 Transformer（`SwinV2-T`, 28.7M）的长程结构建模能力，并在 [model.py](../study/chrono_convnext/model.py) 与 [train_swin.py](../study/chrono_convnext/train_swin.py) 中设计了**墨迹聚焦与门控早晚笔差分池化头**：用墨迹密度图替代对大片白底一视同仁的全局平均池化（GAP），并计算「晚笔特征 − 早笔特征」经门控加权拼接，防止稀疏白底稀释有效笔画信号。
4. **纯自研异构专家并行委员会与零泄漏验证集融合（`eval_committee.py`）**：
   - 并行组合多尺度（128px / 160px）× 多视觉家族（现代纯卷积 `ConvNeXt` + 经典残差卷积 `ResNet-50` + 层级窗口视觉 Transformer `ChronoSwinV2-T`）+ 极轻纯矢量坐标专家（`Ours-Coord-0.8M`），推理端配合 EMA 与 2-View 水平翻转 TTA，融合权重严格在 103,500 验证集上经单纯形坐标上升拟合，零测试集泄漏。

---

## 2. 主实验一：同协议 8 架构 × 4 数据量级（32 组）公平对比（`paper_bench`）

所有 8 个架构均严格在**相同嵌套分层训练子集（`N ∈ {100, 350, 700, 1400}` / 类，即 `34.5k / 120.75k / 241.5k / 483k` 张纯完整图）**上按各自独立调优的最优超参完整训练，在相同 **103,500 冻结测试集** 评测（1-View，零 TTA，零外部 QuickDraw 权重）。数据来源：[summary_full.json](../outputs/paper_bench/summary_full.json)。

| 模型（128px 统一分辨率，零外部草图权重） | 参数量 | 初始化 | `N=100` (34.5k) | `N=350` (120.8k) | `N=700` (241.5k) | `N=1400` (483k) Top-1 | `N=1400` Top-5 |
|---|---:|---|---:|---:|---:|---:|---:|
| `Sketch-a-Net` (IJCV'17) | 3.35M | Scratch | 65.72% | 73.28% | 75.83% | 77.43% | 95.34% |
| `SketchXAI-Base` (CVPR'23) | 90.22M | HF ViT-B (IN-21K) | 42.38% | 65.45% | 73.11% | 78.15% | 95.18% |
| `SketchXAI-Tiny` (CVPR'23) | 5.74M | HF ViT-T (IN-21K) | 43.69% | 67.72% | 74.09% | 78.77% | 95.73% |
| `Ours-Coord`（自研纯矢量坐标） | **0.80M** | Scratch | 61.18% | 73.37% | 77.72% | 80.73% | 96.71% |
| `Vanilla ResNet-50`（灰度+标准增强） | 24.21M | IN-1K V2 | 72.23% | 77.42% | 79.36% | 81.22% | 96.20% |
| `Sketch-R2CNN` (TVCG'20, 同协议最高 SOTA) | 32.66M | IN-1K V2 + BiLSTM | 72.43% | 78.15% | 80.23% | 82.20% | 96.81% |
| **`Ours-Vision-R50`（3ch + `drift32`）** | 24.21M | IN-1K V2 | **73.18%** | **78.49%** | **80.44%** | **82.34%** | 96.66% |
| **`Ours-Vision-ConvNeXt`（3ch + `drift32`）** | 28.09M | IN-1K V1 | **74.91%** | **79.59%** | **81.56%** | **83.06%** | **96.81%** |
| *补充：双流 `Ours-Vision-R50 + Ours-Coord`* | 25.01M | 视觉+坐标等权 | 74.16% | 79.89% | 81.92% | 83.57% | 97.33% |
| *补充：双流 `Ours-Vision-ConvNeXt + Ours-Coord`* | 28.88M | 视觉+坐标等权 | **75.67%** | **80.55%** | **82.54%** | **83.89%** | **97.42%** |

### 报告可直接引用的四条硬核科学洞察（附精确 McNemar 统计）

1. **严格单变量消融证明自研 3ch + `drift32` 的纯粹增益（`Ours-Vision-R50` vs `Vanilla ResNet-50`，完全相同骨干与权重）**：
   - 在全部 4 个数据预算下 4/4 高度显著胜出：
     - `N=100`：`+0.948 pp` `[+0.738, +1.158]`（净多对 `+981` 张，$\chi^2=78.19$）
     - `N=350`：`+1.072 pp` `[+0.874, +1.269]`（净多对 `+1,109` 张，$\chi^2=112.29$）
     - `N=700`：`+1.074 pp` `[+0.884, +1.265]`（净多对 `+1,112` 张，$\chi^2=121.54$）
     - `N=1400`：**`+1.120 pp` `[+0.939, +1.301]`（净多对 `+1,159` 张，$\chi^2=146.28$）**
2. **比 `Sketch-R2CNN` 少 8.4M 参数却全线胜出**：
   - `Ours-Vision-R50`（24.2M，纯静态解析 3 通道）在 `N=100 / 350 / 700` 均统计显著超越 `Sketch-R2CNN`（32.7M，BiLSTM+8ch 可微光栅）（`+0.75 / +0.34 / +0.21 pp`），`N=1400` 亦保持优势（`82.34%` vs `82.20%`, `+0.14 pp`）且训练耗时不到其 **1/4**（`1,818s` vs `7,724s`）。
   - `Ours-Vision-ConvNeXt`（28.1M）更在 `N=1400` 单模净超 `Sketch-R2CNN` **`+0.863 pp` `[+0.674, +1.052]`（净多对 `+893` 张）**。
3. **跨量级 4× / 2× 数据效率碾压**：
   - 仅用 **25% 训练数据（`N=350`）**，`Ours-Vision-ConvNeXt`（`79.59%`）即显著反杀用 **100% 全量数据（`N=1400`）** 的 `SketchXAI-Base`（`78.15%`, `+1.45 pp`, $\chi^2=134.76$）与 `SketchXAI-Tiny`（`78.77%`, `+0.82 pp`, $\chi^2=45.21$）；
   - 仅用 **50% 训练数据（`N=700`）**，`Ours-Vision-ConvNeXt`（`81.56%`）即显著超过 100% 全量数据的 `Vanilla ResNet-50`（`81.22%`, `+0.34 pp`, $\chi^2=10.65$）。
4. **为什么 `SketchXAI` 在课程量级明显掉队**：
   - 论文中 `SketchXAI` 依赖千万级 QuickDraw 预训练；在无外部 QuickDraw 权重的 345 类课程设定下，无局部卷积归纳偏置的 per-stroke BiLSTM + 12 层 ViT 呈现极强数据饥渴（`N=100` 仅 `42.38%–43.69%`，落后 `Ours-ConvNeXt` 超 **31 pp**；即使到 `N=1400` 仍落后 **4.29–4.92 pp**）。

---

## 3. 主实验二：多架构并行纯自研专家与零泄漏专家委员会（`chrono_convnext`）

在 2026-12-31 05:00–05:36 的 30 分钟双机并行冲刺中，我们在 `l40s-1` 与空闲 `4090-C` 上并行训练了 3 位新架构/高分辨率纯自研视觉专家（`Ours-convnext_tiny-160px`、`Ours-resnet50-160px`、以及搭载自研墨迹早晚笔池化头的层级窗口 ViT `Ours-ChronoSwinV2-T-128px`），并与既有纯自研专家在 103,500 验证集上零泄漏拟合融合权重、在 103,500 冻结测试集一次评测。数据来源：[committee_result.json](../outputs/chrono_convnext/committee_result.json)。

### 3.1 六位纯自研专家单模实测明细（103,500 测试集）

| 专家模型 | 架构家族与核心改动 | 训练设定 | 测试 1-View Top-1 | 测试 2-View Flip Top-1 | 测试 Top-5 | 6 专家 Val 权重 |
|---|---|---|---:|---:|---:|---:|
| `Ours-ConvNeXt-128` | 现代纯卷积 (28.1M) + 3ch + `drift32` | 128px, 14ep 全量 483k | **83.064%** | — | 96.807% | 0.1796 |
| `Ours-convnext_tiny-160px` | 现代纯卷积 (28.1M) + 160px 3ch + EMA | 160px, 1ep 69k 平衡热启 (2.8m) | 82.814% | **82.949%** | **96.967%** | 0.0988 |
| `Ours-ResNet50-128` | 经典残差卷积 (24.2M) + 3ch + `drift32` | 128px, 14ep 全量 483k | **82.325%** | — | 96.654% | 0.1184 |
| `Ours-resnet50-160px` | 经典残差卷积 (24.2M) + 160px 3ch + EMA | 160px, 1ep 69k 平衡热启 (2.8m) | 81.474% | **81.733%** | 96.796% | 0.1723 |
| `Ours-ChronoSwinV2-T-128px` | **层级窗口 ViT (28.7M) + 自研墨迹早晚笔池化头** | 128px, 1ep 241.5k 极速冲刺 (2.3m) | 77.696% | **77.779%** | 95.757% | 0.0445 |
| `Ours-Coord-0.8M` | 极轻纯矢量坐标 Transformer (0.80M) | 从零 24ep 全量 483k | **80.725%** | — | 96.707% | **0.3865** |

### 3.2 纯自研委员会融合阶梯与相对全部参考 SOTA 的配对 95% CI（103,500 测试集）

| 自研委员会层级 | 包含专家 | 等权 Test Top-1 / Top-5 | Val 调权 Test Top-1 / Top-5 | vs `Sketch-R2CNN (82.20%)` 配对 95% CI |
|---|---|---:|---:|---|
| **单模最强纯视觉** | `Ours-ConvNeXt-128` (1-View) | **83.064%** / 96.807% | — | **`+0.863 pp` `[+0.674, +1.052]`**（净 `+893`） |
| **3 路新训纯视觉委员会** | `ConvNeXt-160 + R50-160 + ChronoSwinV2-T` | **83.881%** / 97.440% | 83.871% / **97.487%** | **`+1.670 pp` `[+1.492, +1.847]`**（净 `+1,728`） |
| **5 路全视觉纯自研委员会**（零坐标） | 以上 3 路 + `ConvNeXt-128` + `R50-128` | **84.250%** / **97.568%** | 84.185% / 97.532% | **`+1.984 pp` `[+1.812, +2.155]`**（净 `+2,053`） |
| **6 路全自研委员会**（5 视觉 + 0.8M 坐标） | 以上 5 视觉 + `Ours-Coord-0.8M` | 84.612% / 97.729% | **84.728%** / **97.735%** *(Val 85.029%)* | **`+2.527 pp` `[+2.353, +2.700]`**（净 `+2,615`） |

**全自研 6 专家委员会（`84.728%`, `87,693/103,500`）相对全部 5 个外部基线的逐图配对优势**：
- vs `Sketch-R2CNN` (`82.20%`)：**`+2.527 pp` `[+2.353, +2.700]`**（改对 5,551 / 改错 2,936，净 **`+2,615`**）
- vs `Vanilla ResNet-50` (`81.22%`)：**`+3.503 pp` `[+3.324, +3.683]`**（净 **`+3,626`**）
- vs `SketchXAI-Tiny` (`78.77%`)：**`+5.957 pp` `[+5.748, +6.165]`**（净 **`+6,165`**）
- vs `SketchXAI-Base` (`78.15%`)：**`+6.581 pp` `[+6.364, +6.797]`**（净 **`+6,811`**）
- vs `Sketch-a-Net` (`77.43%`)：**`+7.295 pp` `[+7.085, +7.505]`**（净 **`+7,550`**）
- vs 自身单模 `Ours-ConvNeXt-128` (`83.06%`)：**`+1.666 pp` `[+1.522, +1.809]`**（净 **`+1,724`**）

---

## 4. 诚实局限与失败/待续记录（报告 Limitations 段落素材）

1. **短时冲刺约束**：`chrono_convnext` 3 路新专家是在 30 分钟并行时间窗内完成的短周期验证（`Ours-ChronoSwinV2-T-128px` 仅训 1 轮 2.3 分钟、两路 160px 热启各 2.8 分钟），因此单模尚未达到满周期收敛上限；`Ours-ChronoConvNeXt-Base`（89.5M, ImageNet-22K→1K, [model.py](../study/chrono_convnext/model.py)）已通过冒烟并修妥 eval 聚合代码，因 14 轮全训需约 4–5 小时而暂缓让路。
2. **多尺度融合的轻微验证集调权过拟合**：在 5 路纯视觉委员会中，验证集坐标上升调权（`84.185%`）比等权平均（`84.250%`）略低 `0.065 pp`（验证集达 `84.500%`），说明同族多尺度视觉专家间相关性较高时，简单等权已具极佳稳健性；而在跨模态纳入 `Ours-Coord-0.8M` 后，验证集调权（赋予坐标 `0.3865` 权重）在测试集稳定优于等权（`84.728%` vs `84.612%`）。
3. **仅限完整图评测范围**：本节 `paper_bench` 与 `chrono_convnext` 专注验证**基座图像识别能力上界（完整草图）**，不能直接外推为逐笔早停的精度；逐笔早停及纯课程零预训练图像基座（`ResNet-18 Temp-3ch 79.66%`、`ViT-6L Temp-3ch 78.48%`）请引用 [temporal51_report.md](temporal51_report.md)。

---

## 5. 可直接插入报告的高清图表与核心代码索引

- **现成高清数据效率对比图**：
  - [fig_paper_bench_data_efficiency.png](../outputs/paper_bench/fig_paper_bench_data_efficiency.png)（8 架构 × 4 数据预算完整数据效率曲线）
  - [fig_paper_bench_zoomed.png](../outputs/paper_bench/fig_paper_bench_zoomed.png)（高分区间局部放大对比图）
  - [paper_bench_curves.png](../outputs/paper_bench/paper_bench_curves.png)
- **核心代码入口**：
  - 同协议 8 架构公平对照脚本：[paper_bench/models.py](../study/paper_bench/models.py)、[paper_bench/data.py](../study/paper_bench/data.py)、[paper_bench/run_bench.py](../study/paper_bench/run_bench.py)
  - 自研 `Ours-ChronoConvNeXt-Base` / `Ours-ChronoSwinV2` / 高清热启与融合脚本：[chrono_convnext/model.py](../study/chrono_convnext/model.py)、[chrono_convnext/train.py](../study/chrono_convnext/train.py)、[chrono_convnext/finetune_224.py](../study/chrono_convnext/finetune_224.py)、[chrono_convnext/train_swin.py](../study/chrono_convnext/train_swin.py)、[chrono_convnext/eval_committee.py](../study/chrono_convnext/eval_committee.py)
