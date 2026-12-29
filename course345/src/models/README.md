# 分类模型

本目录放分类器及其加载函数。已实现的模型、各自的训练方法和实验记录见[方法清单](../../docs/methods.md)。

## 新模型接入

只需改两处。先在 `src/models/` 写分类器和加载函数，再在 [scripts/run_benchmark.py](../../scripts/run_benchmark.py) 注册。`--model` 自动读取 `MODELS` 的键，无需改命令行解析、`__init__.py` 或评测引擎。

### 1. 实现模型

参考 [RandomClassifier](dummy.py) 继承 [PrefixClassifier](../evaluation/interfaces.py)，调用 `super().__init__(categories)`。加载函数 `load_team(categories, checkpoint, device, seed)` 负责加载权重、设置推理模式并返回分类器实例。

- `predict_proba(self, prefix)` 必须实现。输入是已见笔画组成的元组，每笔为 `(点数, 2)` 的 `float32` 数组。只用可见前缀，按训练时的配置[转换输入](../../data/README.md)。
- `predict_proba_batch(self, prefixes)` 可选。默认逐条预测并堆叠。自行实现时，换批大小或调整样本顺序不应影响单张预测。
- 单条返回 `(C,)`，批量返回 `(B, C)`。正式实验 `C=345`，列顺序与 `categories.txt` 一致。返回可转为 NumPy 的概率，每项有限且在 [0, 1] 内，每行和与 1 的误差不超过 `1e-5`。

<details>
<summary>展开最小示例 · src/models/team.py</summary>

示例假设已有 16 × 16 灰度图分类器权重，NPZ 中包含字符串数组 `categories`、浮点矩阵 `weight`（345 × 256）和向量 `bias`（345）。按自己的模型替换加载和推理逻辑。

```python
import numpy as np
from src.data.transforms import rasterize_prefix
from src.evaluation import PrefixClassifier

class TeamClassifier(PrefixClassifier):
    def __init__(self, categories, checkpoint):
        super().__init__(categories)
        with np.load(checkpoint, allow_pickle=False) as saved:
            if tuple(saved["categories"]) != self.categories:
                raise ValueError("Unexpected category order")
            self.weight = saved["weight"]
            self.bias = saved["bias"]
        count = len(self.categories)
        if self.weight.shape != (count, 256) or self.bias.shape != (count,):
            raise ValueError("Unexpected weight shape")

    def predict_proba(self, prefix):
        image = rasterize_prefix(prefix, size=16, mode="prefix")
        scores = self.weight @ image.ravel() + self.bias
        scores = np.exp(scores - scores.max())
        return scores / scores.sum()

def load_team(categories, checkpoint, device, seed):
    if not checkpoint or device != "cpu":
        raise ValueError("Provide an NPZ checkpoint and use CPU")
    return TeamClassifier(categories, checkpoint)
```

</details>

### 2. 注册与验证

在 `scripts/run_benchmark.py` 中导入加载函数，并在 `MODELS` 定义后添加注册项。第二项可以是预处理字典，或接收权重路径并返回字典的函数。Runner 将字典写入 `config.json`，实际预处理由分类器执行。

```python
from src.models.team import load_team

MODELS["team"] = (load_team, {"input": "raster", "mode": "prefix", "size": 16, "line_width": 2, "padding": 0.05})
```

`team` 仅作示例。完成注册、准备好本地权重与[课程数据](../../data/README.md)后，在仓库根目录确认 `--help` 列出 `team`，再跑 Debug。

```sh
python scripts/run_benchmark.py --help
python scripts/run_benchmark.py --model team --checkpoint checkpoints/team.npz --device cpu --scale debug --split val
```

检查实验目录的 `config.json` 中类别顺序、预处理参数及 `checkpoint_sha256`。其他命令见 [Benchmark 使用说明](../../scripts/README.md)。模型专用依赖建议在加载函数内导入，权重留在本地。
