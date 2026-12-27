# SeismicX GRTM 0.7.0 安装与后端选择

[English](INSTALLATION.md) · [PyPI](https://pypi.org/project/seismicx-grtm/0.7.0/) · [GitHub 二进制包](https://github.com/cangyeone/seismicx-grtm-community/releases/tag/v0.7.0) · [校验和](../downloads/SHA256SUMS-0.7.0)

支持标准 CPython 3.10–3.14。下方命令固定为 0.7.0。如需自动升级到最新正式版，可将包名改为 `seismicx-grtm` 并加上 `--upgrade`。

```sh
python -m pip install --only-binary=:all: "seismicx-grtm==0.7.0"
python -m grtm --info
```

| 发行平台 | 原生计算库 | 噪声处理和频散提取 |
|---|---|---|
| Linux / WSL x86_64，glibc ≥ 2.31 | CPU，CUDA 12.8 | NumPy CPU，PyTorch CPU/CUDA FP32、FP64 |
| Apple Silicon，macOS 11+ | CPU，Metal | NumPy CPU，PyTorch CPU FP32、FP64 和 MPS FP32 |

NumPy 数组可直接使用 CPU。使用张量时，请另外安装适配设备的 PyTorch，并确认 CUDA 或 MPS 可用。macOS 11 是 wheel 的最低系统标记，MPS 还需要系统和 PyTorch 的支持。基于 PyTorch 的观测频散处理使用张量所在设备。原生格林函数、接收函数和速度模型频散正演各自有独立的设备限制。

## 可选依赖与离线安装

NumPy 即可运行 CPU 正演。`rf` 增加 SciPy，`bayes` 用于联合反演。张量处理需安装与系统和设备匹配的 PyTorch。检查 `torch.cuda.is_available()` 或 `torch.backends.mps.is_available()`。Apple Silicon 的原生 `metal` 求解器由 CPU 和 GPU 协同计算。MPS 张量使用 FP32。

在与目标机器操作系统、架构和 Python 版本一致的联网机器上下载依赖。复制 `wheelhouse` 到目标机器后，执行第二条命令。

```sh
python -m pip download --only-binary=:all: -d wheelhouse seismicx-grtm==0.7.0
python -m pip install --no-index --find-links=wheelhouse seismicx-grtm==0.7.0
```

## Linux / WSL 的 CUDA 设备

五种架构共用一个 wheel。使用兼容 CUDA 12.8 的 NVIDIA 驱动，无需本地安装 nvcc。WSL 需在 Windows 宿主机安装支持 WSL 的驱动。计算能力对应关系见 [NVIDIA 设备表](https://developer.nvidia.com/cuda/gpus)。

| 显卡示例 | 机器码 | 检查范围 |
|---|---|---|
| A100 | SM80 | 内核入口 |
| RTX 3090 | SM86 | 内核入口 |
| RTX 4090 | SM89 | 内核入口 |
| H100 | SM90 | 内核入口 |
| RTX 5090 | SM120 | 内核入口和实机测试 |

运行 `python -m grtm --info`，`cuda_architectures` 应为 `80-real;86-real;89-real;90-real;120`。五个目标均有原生机器码，SM120 还包含 PTX。此字段表示安装包内容。调用 `grtm.Solver(backend="cuda")` 后执行计算时，由驱动选择对应机器码。

格林函数、接收函数、频散及其微分和两种稳健寻根程序均已[逐个检查](../verification/0.7.0/cuda-architectures.json)。RTX 5090 实机测试关闭了 PTX 即时编译。独立的 CUDA TauP 包按自己的版本发布。

### 在本机确认 CUDA 执行

在 Linux/WSL 运行下面的最小算例。它用同一个模型比较两种后端的格林函数频谱，输出版本号、实际后端和相对 L2 误差。仅需 NumPy 和本包。多卡主机可先设置 `CUDA_VISIBLE_DEVICES`，程序使用首张可见显卡。

```python
import grtm
import numpy as np

model = grtm.example_model()
model.update(log2_samples=5, dt=0.2, distances=[10., 30.], t0=[0., 0.])
cpu = grtm.Solver(backend="cpu").compute(model, threads=2)
gpu = grtm.Solver(backend="cuda").compute(model, device=0, threads=2)
err = np.linalg.norm(gpu["spectrum"] - cpu["spectrum"]) / np.linalg.norm(cpu["spectrum"])
assert gpu["backend"] == "cuda" and err < 1e-9
print(grtm.__version__, gpu["backend"], err)
```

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

[完整接口与性能](EGF_DISPERSION.zh-CN.md) · [互相关](NOISE_CORRELATION.zh-CN.md) · [白化](DATA_PROCESSING.zh-CN.md) · [安装包实测](../verification/0.7.0/verification.json)

本版还包含低速层 Rayleigh 寻根改进。每个 wheel 含 37 个编译扩展和 3 个入口字节码文件，不含 Python、C/C++、CUDA 或 Metal 实现源码。仅发布 wheel，不发布 sdist。科研非商业许可不变。
