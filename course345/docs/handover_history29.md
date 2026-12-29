# CS182 Quick, Draw! 实验交接

**先进入 `course345/`。** 压缩包根目录是早期 15 类代理实验，目录名相似，不能混用两套结果。包根 `HANDOVER.json` 记录本地打包时间、模型文件数和各文件的 SHA-256。远端训练可能仍在继续，未同步的轮次以服务器日志为准。

## 课程数据和入口

使用 ePan 提供的全部 345 类，每类 2,000 张。每类固定 1,400 张训练、300 张验证、300 张测试。原画先划分，再构造可见笔画。不要用测试结果选停止门槛。原包由有权限的组员放入 `course345/data/raw/01-quickdraw-345.zip`，保留压缩格式。划分记录在 `course345/data/processed/split_ids.json`。从头复现请新建副本，保护已冻结的输出。

以下路径相对于 `course345/`。旧网页反映当时的实验，新增模型看对应的输出目录。完成一轮的快速验证只用 10,350 张图，全量验证和测试各用不同的 103,500 张图。固定前三笔表示最多看三笔，画完的短图立即回答。先比较同一批图、同一训练轮数，最后看自主停止策略的实际平均笔数。

|阶段|从哪里开始|主要证据|
|---|---|---|
|基础任务、几何/HOG、小型灰度、笔序、扰动增强 CNN 和集成|[复现说明](run345.md)、[研究笔记](study345.md)、[审计记录](audit345.md)、[历史网页](../quick-draw-345.html)|`outputs/curves.csv`、`policies.csv`、`classes.csv`、`frozen.json`、`figures/`|
|等待价值、限制每张图最多三笔、随机和定向微扰、相同输入下策略比较|[补充实验](bonus_review.md)、`study/bonus_*.py`|`outputs/bonus/` 下的 `ablation.csv`、`cap3.csv`、`robust_c.csv`、`pair_effects.csv` 和 `audit.json`|
|首批六个模型，16 轮|[实现与运行](fast345.md)、`study/fast_train.py`、`seq_fast.py`、`vision_fast.py`|`outputs/l40s_dec28/<模型>/` 中的 `history.jsonl`、`results.json`、`model.pt` 和 `frozen.json`|
|50 轮与分辨率对照|[运行说明](long345.md)、[最新本地快照](../outputs/l40s_128_long/进度.md)|`outputs/l40s_128_long/` 下的模型目录、`同图配对.csv`（验证）、`小模型测试.csv`（历史基准）、`results_paired50.json`（同设备复测）|
|12 月 29 日的新实验|先查 `docs/` 和 `study/` 中带 29 的文件，再查 `outputs/stroke29/`、`outputs/fuse29/`、`outputs/hybrid29/`|以快照实际存在的配置、日志和测试记录为准。无测试记录时不能把最新训练日志当最终成绩。|

## 接手注意事项

- 首批六模型的远端项目在 `~/cs182_work`，续训阶段在其 `long50/` 内。先检查远端已有进程和历史日志，不要重复启动。与服务器通信的客户端由用户本地维护，压缩包不携带连接凭据。
- 早期 Google 公开代理集的代码在压缩包根目录的 `src/`、`scripts/`。使用根目录的 [代理集复现文档](../../docs/reproduce.md)、`outputs/proxy/` 和 `outputs/confirmation/` 追溯 15 类阶段。该阶段不参与 345 类排名。
- 这是实验快照，包含本机已同步的脚本、配置、测试、说明、指标、图、日志、模型和部分紧凑诊断文件。省略原画、运行依赖、逐样本大缓存、优化器状态、临时目录、重复发布包、演示稿工程和本地远程管理工具。部分日志中的用户路径已简化。复跑依赖缓存的步骤请先按对应阶段说明生成缓存。模型参数用于推理，精确断点续训应使用远端训练状态。
- 在原工作区运行 `python course345/tools/handover29.py` 重新生成压缩包，支持 `--dest` 指定工作区外目录。Python 3.11 及以上，无需深度学习依赖。生成器会回读归档、校验文件哈希并核对已冻结权重。只在可信副本中加载模型，尤其是 pickle 和 joblib 文件。
