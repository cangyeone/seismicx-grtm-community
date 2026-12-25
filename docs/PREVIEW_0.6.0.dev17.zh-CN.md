# 0.6.0.dev17 观测频散提取

[English](PREVIEW_0.6.0.dev17.md) · [PyPI](https://pypi.org/project/seismicx-grtm/0.6.0.dev17/) · [GitHub 二进制包](https://github.com/cangyeone/seismicx-grtm-community/releases/tag/v0.6.0.dev17) · [校验和](../downloads/SHA256SUMS-0.6.0.dev17)

在 CPython 3.13 环境中指定预览版版本号。仅安装稳定版会得到 0.5.1。

```sh
python -m pip install --only-binary=:all: "seismicx-grtm==0.6.0.dev17"
python -m grtm --info
```

| 发行平台 | 原生计算库 | 噪声处理和频散提取 |
|---|---|---|
| Linux / WSL x86_64，glibc ≥ 2.31 | CPU，CUDA 12.8 SM120 | NumPy CPU，PyTorch CPU/CUDA FP32、FP64 |
| Apple Silicon，macOS 11+ | CPU，Metal | NumPy CPU，PyTorch CPU FP32、FP64 和 MPS FP32 |

NumPy 数组可直接使用 CPU。使用张量时，请另外安装适配设备的 PyTorch，并确认 CUDA 或 MPS 可用。macOS 11 是 wheel 的最低系统标记，MPS 还需要系统和 PyTorch 的支持。原生 CUDA 求解器面向计算能力 12.0，实测 RTX 5090。基于 PyTorch 的观测频散处理使用张量所在设备。原生格林函数、接收函数和速度模型频散正演各自有独立的设备限制。

## 从台站对记录提取

`pair.dat` 为 [EGFAnalysisTimeFreq](https://github.com/ShaoboYang-USTC/EGFAnalysisTimeFreq) 的双站互相关文本文件。通过 `grtm.noise_cross_correlation` 生成的双侧互相关可直接传入提取接口。输入经验格林函数时指定 `kind="egf"`。速度单位为 km/s，距离为 km，时间为 s。

```python
import numpy as np
import torch
import grtm
from grtm.dispersion_io import read_egf, save_dispersion, load_dispersion

pair = read_egf("pair.dat")
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
x = torch.as_tensor(pair["waveforms"], device=device, dtype=torch.float32)
out = grtm.extract_dispersion(x, pair["dt"], pair["distance_km"],
                              np.linspace(.2, 5., 49), np.linspace(.5, 4., 701))
save_dispersion("pair.npz", out, images="both")
data = load_dispersion("pair.npz")
```

`images` 可选 `both`、`phase`、`group` 或 `none`。群速度和相速度分别用 `group_valid` 和 `phase_valid` 筛选，拒绝点保留为 NaN。无参考时检查 `phase_cycle_risk`，建议使用区域相速度曲线约束整周选择。默认要求信号窗后有至少两个周期的噪声，最少连续 4 个有效周期。

[完整接口与性能](EGF_DISPERSION.zh-CN.md) · [互相关](NOISE_CORRELATION.zh-CN.md) · [白化](DATA_PROCESSING.zh-CN.md) · [安装包实测](../verification/preview-0.6.0.dev17/verification.json)

本版还包含低速层 Rayleigh 寻根改进。每个 wheel 含 37 个编译扩展和 3 个入口字节码文件，不含 Python、C/C++、CUDA 或 Metal 实现源码。仅发布 wheel，不发布 sdist。科研非商业许可不变。
