# 课程数据与前缀接口

在仓库根目录执行[环境安装](../README.md)。从课程 ePan 的 `project data` 取得 Problem #1 的原始 `01-quickdraw-345.zip`，放入 `data/raw/`，保留压缩包。各成员执行同一命令。

```sh
python -m src.data.split
```

[划分模块](../src/data/split.py)先检查 ZIP。索引缺失时解码全部草图并生成 `data/processed/split_ids.json`，存在时直接校验索引。文件不随 Git 分发。校验失败时检查下载是否完整、文件有没有被重打包或格式化。先另存可疑索引，确认原包无误再重建，不要更改校验常量。

| 文件 | SHA-256 |
| --- | --- |
| `data/raw/01-quickdraw-345.zip` | `8a4292644355b8b925274c5bba2486d9f808d30af3dfd635ce0786fd7f5d1f5d` |
| `data/processed/split_ids.json` | `83a427df719da19293d8aecc36e5098ac53e8bc44d6fee2e3996670dfb992b41` |

## 样本和标签

每个类别有一个 `.ndjson.gz`。`key_id`、`word`、`drawing` 分别映射到 `Sketch(drawing_id, category, strokes)`。ID 为字符串，类别为名称。每笔的 `[x_list, y_list]` 转为 `float32` 数组，形状为 `(点数, 2)`。`strokes` 是按作画先后排列的数组元组，`sketch.num_strokes` 为原图总笔数。

[读取模块](../src/data/dataset.py)的 `archive_path` 接受字符串和 `Path`。

| 签名 | 返回值和用途 |
| --- | --- |
| `read_categories(archive_path)` | 按 `categories.txt` 原始顺序返回类别名元组，同时核对压缩包成员 |
| `build_label_map(categories)` | 根据传入顺序生成 `dict[str, int]`。正式实验必须传入完整类别元组，编号 0–344，不重新排序 |
| `iter_sketches(archive_path, categories=None, samples_per_category=None, seed=42)` | 逐张返回 `Sketch` 的迭代器。默认全部读取并保留已见 ID 查重。指定数量时每类缓冲原始行后无放回抽样 |
| `load_sketches(archive_path, categories, samples_per_category=None, seed=42)` | 返回 `list[Sketch]`，必须传类别序列，仅用于小规模调试 |

下面的类别筛选只演示原始读取。它跨越原始文件中的所有划分，训练和调参必须先按正式 ID 过滤。

```python
from src.data.dataset import build_label_map, iter_sketches, load_sketches, read_categories

archive = "data/raw/01-quickdraw-345.zip"
categories = read_categories(archive)
labels = build_label_map(categories)
debug = load_sketches(archive, ["cat", "house"], samples_per_category=2, seed=42)
assert len(categories) == 345 and len(debug) == 4
```

## 正式划分

345 类，每类 2,000 张。按类别分层、按原图 ID 划分，`seed=42`。先确定整张图的归属，再按需生成前缀。同一 ID 的所有前缀只能进入同一集合。

| 划分 | 比例 | 每类 | 合计 | 用途 |
| --- | ---: | ---: | ---: | --- |
| train | 70% | 1,400 | 483,000 | 训练、拟合预处理参数 |
| val | 15% | 300 | 103,500 | 模型、超参数和停止策略选择 |
| test | 15% | 300 | 103,500 | 冻结后的最终评测 |

- `prepare_split(data_dir="data")` 是上述命令使用的入口。`read_split_ids()` 默认校验并读取 `data/processed/split_ids.json`，也可传入索引路径。两者均返回 `dict[str, list[str]]`，键为 `train`、`val`、`test`。Runner 和 `evaluate_split` 还会核对原始 ZIP 的校验值。
- `split_sketches(sketches, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42, *, group_duplicates=False)` 接收完整草图迭代对象，返回相同结构的 ID 划分。此通用接口用于开发。正式入口固定开启 `group_duplicates=True`，即使标签不同，也将坐标、笔画顺序与边界完全一致的轨迹分在一起。已核对 27 组、97 张完全重复轨迹，未处理近似重复。

接上例，读取训练集第一张草图。评测抽样请使用[统一 Runner](../scripts/README.md)。

```python
from src.data.split import read_split_ids

train_ids = set(read_split_ids()["train"])
training = (item for item in iter_sketches(archive) if item.drawing_id in train_ids)
sketch = next(training)
```

## 前缀与转换

[转换模块](../src/data/transforms.py)接受按笔排列的二维坐标。提取和转换均不修改原数组。图像和序列接口内部会归一化，直接传原始可见前缀。

| 签名 | 返回值 |
| --- | --- |
| `extract_prefix(strokes, budget)` | 复制前 `min(budget, 总笔数)` 笔，预算为正整数 |
| `iter_prefixes(strokes, max_budget=None)` | 从第 1 笔开始逐笔产出前缀元组，历史笔画共享只读副本。达到上限或画完时结束 |
| `normalize_prefix(prefix, padding=0.05, *, mode="prefix")` | 返回映射到单位正方形的坐标元组，边距满足 `0 ≤ padding < 0.5` |
| `rasterize_prefix(prefix, size=128, line_width=2, padding=0.05, *, mode="prefix")` | `(size, size)` 的 `float32` 灰度图，黑底 0、白线 1，各笔之间不连线 |
| `prefix_to_sequence(prefix, padding=0.05, *, mode="prefix")` | `(可见总点数, 3)` 的 `float32` 数组。列为 `dx, dy, stroke_end`，首点位移为零，保留跨笔位移，每笔末点标记为 1 |

```python
from src.data.transforms import extract_prefix, iter_prefixes, prefix_to_sequence, rasterize_prefix

visible = extract_prefix(sketch.strokes, budget=3)
image = rasterize_prefix(visible, mode="prefix")
sequence = prefix_to_sequence(visible, mode="fixed")
assert image.shape == (128, 128) and sequence[:, 2].sum() == len(visible)
for partial in iter_prefixes(sketch.strokes, max_budget=5):
    frame = rasterize_prefix(partial, mode="fixed")
```

- `prefix` 只用已见点的边界框等比缩放并居中，新笔可能改变旧点的位置。`fixed` 按固定的 0–255 画布映射，旧点位置保持不变。训练和评测使用相同模式并记录参数。逐张消费前缀，避免预生成全部图像。
- 课程包仅含原游戏已识别的草图，简化坐标在上游已按完整草图缩放。替换后续笔画可检查本地转换是否读取未来，但无法消除上游缩放带来的信息。禁止用完整草图的边界框、总长度、未来点或真实标签构造前缀输入或停止特征。
