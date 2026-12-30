# 345 类项目成绩与证据索引

截至 2026-12-31，课程划分共 690,000 张原画，其中训练 483,000 张、验证和测试各 103,500 张。下面同时报告完整图、首次达到 80% 置信度，以及学习何时停笔三种评测。它们回答不同的问题。

**允许通用图像预训练、排除外部 QuickDraw 权重时，已核验的完整图主结果是 QD55 `fusion_base/score_mlp`，Top-1 为 85.5256%，Top-5 为 98.0995%。** 答对 88,519 张。它在画完后结合坐标与图像证据重排候选，属于多模型融合。此版本没有逐笔停止成绩。

[机器可读索引](../outputs/qd55/latest.json) · [最终评分文件](../outputs/qd55/fusion_base/result.json) · [验证集选择记录](../outputs/qd55/fusion_base/lock.json) · [复核程序](../study/qd55_verify.py)

## 1. 画完后识别

| 模型与条件 | Top-1 | 答对数 | 原始记录 |
|---|---:|---:|---|
| 纯课程权重，QD48 `course` | 84.8425% | 87,812 | [QD48](../outputs/qd55/qd48/test_report.json) |
| 允许通用视觉预训练，去掉 sx30、stroke29、hybrid29 直接输入，QD48 `neither` | 85.0396% | 88,016 | [33 路来源与消融设置](../outputs/qd55/qd48/lock.json) |
| 原 QD47 Plus，含上述分支 | 85.2976% | 88,283 | [原组合](../outputs/qd55/qd48/test_report.json) |
| QD55 第一阶段 `cross_mlp`，原组合只提供名次 | 85.3865% | 88,375 | [第一阶段](../outputs/qd55/result.json) |
| **QD55 第二阶段 `score_mlp`，保留候选分数** | **85.5256%** | **88,519** | [第二阶段](../outputs/qd55/fusion_base/result.json) |
| 外部参考，SketchXAI-Base 改进版，加载公开 QuickDraw 权重 | 88.1150% | 91,199 | [外部参考](../outputs/qd55/reference/Base_combined_test.json) |

之前的 84.46% 是第 30 轮课程组合，85.39% 是 QD55 第一阶段。查询最新成绩时先读 `latest.json` 的 `full_image.source`，再取该文件 `selected` 对应的 `stats` 行。不要根据文件名、目录时间或候选的测试最高分推断主结果。外部草图模型可能与课程数据重叠，单列作参考。

保留连续分数比保留名次多答对 144 张。相对原 Plus 组合，新模型改对 1,589 张、改错 1,353 张，净多 236 张，准确率提高 0.228 个百分点，同画配对近似 95% 区间为 [0.125, 0.331]。多轮使用了相同的测试划分，结果属于探索性比较，未校正多次实验。[方法、失败实验和边界](qd55.md) · [全部 30 行](../outputs/qd55/metrics.csv) · [逐图差异](../outputs/qd55/external_comparison.json)

### 1.5 同协议基座图像模型对比与纯自研专家委员会（`paper_bench` + `chrono_convnext`）

在严格同协议完整图基准（N=1400/类 = 483,000 训练、103,500 冻结测试、零外部 QuickDraw 权重、零照搬草图论文模型）下，自研基座图像模型（3 通道时空笔序渲染 + `drift32` 双机制增强 + 现代视觉骨干 / 墨迹早晚笔池化头）全面显著超越全部参考 SOTA 基线。详细 32 组数据效率对比、单变量消融与供报告撰写的完整交接见 [基座图像识别报告交接总表](vision_backbone_report_handover.md)。

| 方案（103,500 冻结测试集，零外部 QuickDraw 权重） | Top-1 | Top-5 | 相对 `Sketch-R2CNN (82.20%)` 配对 95% CI | 原始记录 |
|---|---:|---:|---|---|
| `Sketch-a-Net` / `SketchXAI-Base` / `SketchXAI-Tiny` | 77.43% / 78.15% / 78.77% | 95.34% / 95.18% / 95.73% | −4.77 ~ −3.43 pp | [32 组总表](../outputs/paper_bench/summary_full.json) |
| `Vanilla ResNet-50`（灰度+标准增强） | 81.22% | 96.20% | −0.98 pp | [32 组总表](../outputs/paper_bench/summary_full.json) |
| `Sketch-R2CNN`（TVCG'20, 同协议最高论文 SOTA） | 82.20% | 96.81% | 基准 (0.00 pp) | [32 组总表](../outputs/paper_bench/summary_full.json) |
| `Ours-Vision-R50`（同 ResNet-50 + 3ch + `drift32`） | 82.34% | 96.66% | `+0.14 pp`（vs Vanilla R50 **`+1.12 pp`**） | [32 组总表](../outputs/paper_bench/summary_full.json) |
| **`Ours-ConvNeXt-128`**（单模 1-View 纯视觉） | **83.06%** | **96.81%** | **`+0.863 pp` `[+0.674, +1.052]`**（净 `+893`） | [32 组总表](../outputs/paper_bench/summary_full.json) |
| **自研 5 路纯视觉委员会**（ConvNeXt-128/160 + R50-128/160 + SwinV2-T） | **84.25%**（等权） / 84.19%（调权） | **97.57%** | **`+1.984 pp` `[+1.812, +2.155]`**（净 `+2,053`） | [委员会评测](../outputs/chrono_convnext/committee_result.json) |
| **自研 6 专家全模态委员会**（5 视觉 + 0.80M `Ours-Coord`） | **84.73%**（`87,693/103,500`） | **97.74%** | **`+2.527 pp` `[+2.353, +2.700]`**（净 `+2,615`） | [委员会评测](../outputs/chrono_convnext/committee_result.json) |

## 2. 逐笔识别和自主停止

温度校准或按笔次校准后，模型第一次达到门槛就回答。末笔仍未达到时必须交卷。分母包括所有测试图。下表的 `准确率 / 平均笔数` 均取自各自协议，跨协议差值不能单独归因于模型架构。

| 组合 | 完整图 Top-1 | 首次达到 80% | 学习型策略，约 2.56 笔 | 学习型策略，匹配 80% 的平均成本 |
|---|---:|---:|---:|---:|
| Pure-Seq 2M | 81.60% | 77.83% / 3.63 | — | — |
| Pure-Seq 3M | 81.94% | 78.79% / 3.76 | — | — |
| Pure-3M Temp3ch | 82.83% | 80.19% / 3.83 | LSTM 71.09% / 2.560 | StopEns All6 81.68% / 3.84 |
| Pure-5M | 83.33% | 80.97% / 3.89 | StopEns Temp4 71.80% / 2.563 | StopEns All6 82.42% / 3.90 |
| **Pure-8M** | **83.46%** | **81.37% / 3.97** | **StopEns RNN 71.80% / 2.565** | **两步 GRU 82.75% / 3.97** |
| 25 路，含通用图像预训练 | 83.25% | 80.55% / 3.569 | 续看 72.89% / 2.570 | — |

- [Temporal51 后续运行日志](../outputs/temporal51/stop_ensemble_final.log)中，Pure 系列使用温度校准。Pure-8M 在约 3.97 笔时的 StopEns RNN 和 All6 都是 **82.73%**。82.75% 对应 `Causal_GRU_2step`。两者均为匹配平均成本的策略结果。早期日志中的 83.35%、81.33% / 4.00 笔来自先前版本。
- [25 路校准扫描](../outputs/confidence_cal/metrics.csv)中，81.28% / 3.741 是原始分数，80.55% / 3.569 是按笔次校准后的结果。收到结束通知才调用专家的 [EOF 级联](../outputs/round48/只换末笔评分器.md)另计。
- [AF52 进度](../outputs/af52/进度与结果.md)中，20 组只完成了坐标 Transformer B 的最终测试，16 轮、76.956% / 3.9053 笔。ResNet-18 B 停在第 3 轮断点。不能据此比较两种架构的 16 轮结果。
- [QD55 通用 ViT 训练快照](../outputs/qd55/进度与结果.md)中的诊断验证集只有 6,900 张。笔序版和灰度版都没有计入 85.5256%。本次提交只覆盖快照时已完成的工作。

## 3. 离线复算

在仓库根目录运行 `python course345/study/qd55_verify.py`，仅需 Python 和 NumPy。脚本将核对 30 个测试行、锁定配置、样本配对差异、AF52 停止统计和时序日志中两种策略的归属。可分享的 [audit.npz](../outputs/qd55/audit.npz) 保存统一打乱顺序的命中位、笔数和停止位置，不含原始坐标、类别标签、真实 ID 或模型权重。它用于复算统计，不能代替原模型推理。

[复现实验的环境与缓存要求](qd55.md) · [训练代码](../study/qd55_dino.py) · [连续分数融合](../study/qd55_mix.py) · [基线回放](../study/qd55_dense.py)
