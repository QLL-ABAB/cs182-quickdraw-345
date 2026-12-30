# Quick, Draw! 345 类完整图识别实验

2026-12-30 · 课程数据 · 不使用外部预训练 · 仅评测画完后的分类

**完整图 Top-1 为 84.7652%（87,732 / 103,500），Top-5 为 97.7478%（101,169 / 103,500）。**
验证集选中的模型为 `all_avg`。与七路等权融合相比，净多答对 1,922 张。与服务器上已有的、不含外部预训练的 `expert31/purejoint30` 相比，净多答对 311 张。

## 对照与证据

下表按相同原画 ID 配对。区间为逐图正确性之差的均值 ± 1.96 个标准误，单位是百分点。修正指旧错新对，退步指旧对新错。

| 对照 | 正确张数 | Top-1 | 修正 | 退步 | 净增 | 差值与近似 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|
| 展示稿的三模型融合 trv | 85,019 | 82.144% | 4,642 | 1,929 | 2,713 | +2.621 [2.469, 2.774] |
| 七路等权 mean30 | 85,810 | 82.908% | 3,749 | 1,827 | 1,922 | +1.857 [1.716, 1.998] |
| 服务器已有的 purejoint30 完整图排序器 | 87,421 | 84.465% | 1,594 | 1,283 | 311 | +0.300 [0.199, 0.402] |

**范围限制。** 上述区间不包含模型重训波动与多轮选择的影响。团队此前已看过这个测试集的汇总成绩，新增结果属于同一划分上的补充研究。服务器还有使用外部通用图像权重的实验，例如 `expert31/mprior32` 的 85.10%，本次没有接入这些分支。本结果不代表全服务器所有限制下的最高分，也不能推断线上早停性能或与 Kaggle 的 MAP@3 直接比较。

## 具体做法

1. **复用课程模型。** 从指定服务器读取 35 路预测，包括坐标 Transformer、GRU、ResNet-18、ViT、DenseNet、ConvNeXt、笔画级模型、可微渲染、检索、镜像以及几何和笔迹增强等变体。多路输出有共享主干或训练来源。每路只提供每个前缀的前五类及概率。完整目录见 [模型清单](frozen.json)，文件哈希见 [验证缓存](val_sources.json) 和 [测试缓存](test_sources.json)。基础模型没有在本轮重新训练。
2. **固定候选。** 对当前完整图的 35 路稀疏概率取均值，保留前 10 个类别。将没有任何模型支持的补齐项屏蔽。各个排序器面对同一组候选。真实标签不参与候选生成。每幅画独立推理，无需获知同批其他图片的类别频数。
3. **用笔画历史判断候选是否可信。** 共享的两层 MLP 读取每路概率、对数变换、第一名支持、置信度及前两名分差。对比末笔结果与上一时刻的结果，进一步加入倒数第三个时刻，以及首笔、早期均值和峰值。短画的历史索引限制在本图内。单笔图没有上一笔时复用本图末笔，缺失的早期聚合用零填充。
4. **让候选相互比较。** 另一组网络对每个候选编码，用所有有效候选的逐维最大值作为共同参照，同时读取自身表示及其与参照的差。共享网络还学习每类的偏置。这个设计借鉴 Deep Sets 对输入排列的处理方式。
5. **利用课程训练集的类别分布。** 从 483,000 张训练图提取 20 项几何统计，包括笔画数、点数、长宽比、首末笔长度、直线及闭合笔数量等。按训练集分位数划为 16 档，每格加 3 平滑。几何分支读取候选类别与总体在各档的对数频率比，截断到 [−3, 3]。测试图只查已拟合的表。
6. **组合。** 每种网络训练三个种子。末两笔、较长历史、候选比较、候选比较加几何四个分支分别对种子取概率均值，再给四个分支各 25% 权重。最终使用 12 个轻量排序器。只读末笔的三个对照网络不参与最终预测。共享的上游预测及完整图结束信号会带来额外成本。

## 怎样选模型

基础数据按原画 ID 固定划分，每类 1,400 / 300 / 300 张，合计 483,000 / 103,500 / 103,500。核对三个集合之间的 ID 无重叠，所有缓存按 ID、笔画数和标签对齐。

二层学习使用原验证集标签。沿用服务器 `purejoint30` 的每类随机排列（NumPy，种子 3042），前 200 张用于拟合排序器，后 100 张留作选择，共 69,000 / 34,500 张。拟合集内有 962 张的真实类没有进入有效候选，训练排序损失时跳过，实际拟合 68,038 张。**选择和测试均保留所有样本**。已有主干的开发也曾使用课程验证集，留出集只对本轮排序器拟合隔离。若课程要求验证标签完全禁止参与拟合，需要改为训练集折外预测后重训二层模型。

时序网络用 AdamW、初始学习率 0.004、14 轮、种子 42/73/91。候选比较网络用 AdamW、初始学习率 0.0035、13 轮、种子 120/231/342。两者批量均为 768。第一轮按验证正确数选择时序组合，第二轮对比候选比较网络与时序组合。两轮选择在本轮首次测试前完成。第一次评测因 PyTorch 稳定排序要求显式指定 `dim` 而中断。仅修复两处评测调用并更新对应源码校验值，原始选择和权重保留在打包记录内。

## 哪些改动有用

| 方法 | 留出验证正确 / 34,500 | 测试正确 / 103,500 | 测试 Top-1 |
|---|---:|---:|---:|
| 35 路稀疏概率等权 | 28,796 | 86,407 | 83.485% |
| 只读完整图的 MLP | 29,226 | 87,604 | 84.641% |
| 末两笔 MLP | 29,251 | 87,711 | 84.745% |
| 较长历史 MLP | 29,273 | 87,660 | 84.696% |
| 两个时序分支均值 | 29,287 | 87,725 | 84.759% |
| 候选比较网络 | 29,297 | 87,659 | 84.695% |
| 候选比较加几何 | 29,306 | 87,678 | 84.713% |
| 两个候选比较分支均值 | 29,315 | 87,728 | 84.761% |
| **四分支均值** | **29,317** | **87,732** | **84.765%** |

从七路到 35 路等权，多答对 597 张。固定 35 路，学习末笔排序再多答对 1,197 张。与简单平均相比，排序网络能区别多路一致支持和单个高分，并根据各路置信度学习何时采信。末两笔分支比只读末笔多答对 107 张，符合“最后补上的线条有助于区分相似图形”的解释。更长历史单独使用没有稳定超过末两笔。最终组合只比时序组合多答对 7 张，这个差距不足以证明几何特征有稳定的独立收益。

| 总笔数 | 测试张数 | 七路等权 | 本轮组合 |
|---|---:|---:|---:|
| 1 | 14,861 | 79.85% | 81.66% |
| 2–3 | 29,921 | 82.45% | 84.67% |
| 4–6 | 32,095 | 83.96% | 85.76% |
| ≥7 | 26,623 | 83.86% | 85.41% |

相对七路等权，345 类中有 235 类正确数增加。新组合仍然难以识别 bear（142/300）、marker（145/300）和 garden hose（147/300）。另有 9,275 张图的真实类别排在第二位。

**追加的负结果。** 完成上述评测后，又用训练集 896 维坐标和图像特征训练共享协方差、带正则的线性判别模型，并在二层拟合集上按每类 200 张估计类别偏置。共比较 30 组权重，验证集最佳 29,332 张，比原组合多 15 张，未达到预设的 20 张门槛。最终两个权重均为 0。没有对测试批次做类别配额调整。见 [验证网格](cal_frozen.json)。

## 复算与复现

本地从仓库根目录运行以下命令，只需 NumPy。它核对压缩包、模型参数与脚本哈希，检查测试 ID、类别计数、笔画总数，然后用逐图预测重算 Top-1、Top-5、分组和配对结果。

```powershell
python -B course345/study/verify_top1_qd42.py
```

本地 `qd42.zip` 含本次训练的轻量权重、统计表、锁定配置、日志、脚本和 `replay.npz`。压缩包遵循仓库已有忽略规则，未加入 Git。服务器副本在 `runs/top1_qd42/qd42.zip`。它不包含原始草图及 35 路上游模型，逐图复算不等于重新推理。

服务器完整复跑需原有 `fastdata/`、`data/processed/split_ids.json`、`runs/` 及 `long50/runs/` 的预测和特征缓存。在指定项目根目录使用新的输出路径，避免覆盖本轮结果。使用 CPU 4 线程，代码无需另装梯度提升库。

```bash
cd /root/gpufree-data/cs182_fast345_dec28
P=/root/miniconda3/envs/sim311/bin/python
S=runs/top1_qd42
export QD42_OUT="$(mktemp -d "$PWD/runs/qd42_replay.XXXXXX")"
export TMPDIR="$QD42_OUT" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
"$P" "$S/top1_qd42.py" fit
"$P" "$S/top1_set42.py" fit
"$P" "$S/top1_qd42.py" test
"$P" "$S/top1_set42.py" test
# 仅当本次仍选中 all_avg 时复现后续校正对照
"$P" "$S/top1_cal42.py" fit
"$P" "$S/top1_cal42.py" test
```

主要结果见 [时序对照](results.json)、[组合与逐图配对](set_results.json)、[最终选择](set_frozen.json)。对应训练代码为 [时序排序器](../../study/top1_qd42.py)、[候选比较与几何](../../study/top1_set42.py) 和 [校正实验](../../study/top1_cal42.py)。

## 参考文献与方法来源

1. Google Research, 2018. [Introducing the Kaggle “Quick, Draw!” Doodle Recognition Challenge](https://research.google/blog/introducing-the-kaggle-quick-draw-doodle-recognition-challenge/). 游戏可能在识别成功时提前结束，解释了为什么需要考察最后几笔。
2. Pleskov & Ostyakov, 2018. [Quick, Draw! Doodle Recognition Challenge, 1st place solution](https://www.kaggle.com/competitions/quickdraw-doodle-recognition/writeups/ods-ai-pablos-1st-place-solution). 借鉴候选重排序。本次采用神经网络，没有使用冠军的 LightGBM、逐点时间或测试批次均衡策略。
3. Wolpert, 1992. [Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1). 用留出的预测训练二层模型。
4. Zaheer et al., NeurIPS 2017. [Deep Sets](https://papers.nips.cc/paper_files/paper/2017/file/f22e4747da1aa27e363d86d40ff442fe-Paper.pdf). 用对候选排列不敏感的池化结果辅助逐候选评分。
5. Lakshminarayanan, Pritzel & Blundell, NeurIPS 2017. [Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles](https://proceedings.neurips.cc/paper/2017/hash/9ef2ed4b7fd2c810847ffa5fa85bce38-Abstract.html). 多随机种子概率集成。
6. Qu et al., CVPR 2023. [SketchXAI](https://openaccess.thecvf.com/content/CVPR2023/papers/Qu_SketchXAI_A_First_Look_at_Explainability_for_Human_Sketches_CVPR_2023_paper.pdf). 既有笔画表征分支的研究背景。
7. Hayes & Kanan, CVPR Workshops 2020. [Lifelong Machine Learning With Deep Streaming Linear Discriminant Analysis](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w15/Hayes_Lifelong_Machine_Learning_With_Deep_Streaming_Linear_Discriminant_Analysis_CVPRW_2020_paper.pdf). 追加校正对照参考其深度特征和共享协方差思路，本轮以批量方式估计。
