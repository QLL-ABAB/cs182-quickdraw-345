# 数据集目录说明（Data Directory）

请将课程提供的 **Problem #1: Quick, Draw! Recognition from Early Strokes** 教学数据集放置在 `data/raw/` 目录下。

## 数据规格

- **类别总数**：15 类
- **每类样本数**：2,000 张草图（共 30,000 张）
- **核心字段**：
  - `drawing_id`（或 `key_id`）：草图唯一标识
  - `category`（或 `word` / `label`）：所属物体类别标签
  - `strokes`（或 `drawing`）：按真实作画先后顺序排列的笔画序列，每一笔为有序二维坐标点序列 `[(x_1, y_1), (x_2, y_2), ...]`（或 `[x_list, y_list]` 格式）

## 目录约定

- `data/raw/`：存放原始未修改的数据集文件（已被 `.gitignore` 忽略，不提交到 Git）。
- `data/processed/`：存放固定划分索引（`train/val/test` split IDs）、归一化序列特征或光栅化缓存（已被 `.gitignore` 忽略）。

> **重要约定**：全组统一使用同一份分层随机划分（建议固定 `seed=42`，按 `70% / 15% / 15%` 划分 `train / val / test`），确保不同模型路线与早停策略在同一测试集上严格可比。
