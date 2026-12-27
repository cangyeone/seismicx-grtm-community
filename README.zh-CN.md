# SeismicX GRTM 0.7.0 正式版

[English](README.md) · [PyPI](https://pypi.org/project/seismicx-grtm/) · [下载与 SHA-256](downloads/README.md) · [验证结果](verification/README.md)

用同一套 Python 接口计算层状介质格林函数、接收函数、Rayleigh 和 Love 波频散及参数导数。观测处理支持从连续噪声计算互相关，提取相速度和群速度，自动质控，并按需保存频散能量图。

## 安装

```sh
python -m pip install --upgrade --only-binary=:all: seismicx-grtm
python -m grtm --info
```

支持标准 CPython 3.10–3.14。需要复现本版结果时，指定 `seismicx-grtm==0.7.0`。

| 平台 | 原生正演 | 白化、互相关和观测频散提取 |
|---|---|---|
| Linux / WSL x86_64，glibc 2.31+ | CPU、CUDA 12.8 | NumPy CPU、PyTorch CPU / CUDA |
| Apple Silicon，macOS 11+ | CPU、Metal | NumPy CPU、PyTorch CPU / MPS（FP32） |

每个 Linux 包均包含 A100、RTX 3090、RTX 4090、H100 和 RTX 5090 对应的 GPU 机器码。5 种架构均已检查内核入口，实机测试使用 RTX 5090 和 Apple M4 Max。CPU 正演无需 NVIDIA 显卡。张量接口需要另行安装合适的 PyTorch。

## 快速开始

```python
import grtm

model = grtm.example_model(units="si")
model.update(log2_samples=6, dt=0.2, distances=[10000., 30000.], t0=[0., 0.])
solver = grtm.Solver(backend="cpu")  # 也可选 cuda、metal、mps
result = solver.forward(
    model, sdr=(20, 40, 60), scalar_moment=1e15, azimuth=45,
    fields=("displacement", "strain", "stress"), threads=4,
)
print(result["displacement"].shape)  # (2, 64, 3)
```

高层接口默认 **NED（北、东、下）坐标和 SI 单位**。
未指定震源时间历史时，输出是脉冲格林函数核，单位分别为 m/s、1/s、Pa/s；
加入无量纲震源历史并卷积后才是 m、应变和 Pa。
上例的短时间窗用于演示调用，科学计算需另行检查时间窗和积分收敛。

## 使用文档

- [安装、后端选择与离线下载](docs/INSTALLATION.zh-CN.md)
- [完整入门教程：模型、输出、命令行](docs/QUICKSTART.md)（英文）
- [矩张量/SDR、应力应变、批处理、结构导数、PyTorch/JAX](docs/PYTHON_FORWARD.zh-CN.md)
- [Apple Metal / MPS](docs/APPLE_METAL.zh-CN.md)
- [H–κ → 接收函数全波形拟合 → 结构反演](docs/RECEIVER_FUNCTIONS.zh-CN.md)
- [精度、物理约定与适用范围](docs/NUMERICAL_NOTES.zh-CN.md)
- [常见问题](docs/TROUBLESHOOTING.md)（英文）
- [平滑与严格白化](docs/DATA_PROCESSING.zh-CN.md) · [多台站噪声互相关](docs/NOISE_CORRELATION.zh-CN.md)
- [观测频散、自动质控与 NPZ 读写](docs/EGF_DISPERSION.zh-CN.md)
- [面波频散与敏感核](docs/SURFACE_WAVES.zh-CN.md) · [受迫响应和有限阵列能量图](docs/DISPERSION_IMAGE.zh-CN.md)
- [微分与积分](docs/RESEARCH_PREVIEW.zh-CN.md) · [格林函数波场积分核](docs/GREEN_WAVEFIELD_KERNELS.zh-CN.md)
- [独立 CUDA TauP 软件包](docs/CUDA_TAUP.zh-CN.md)

## 测试与历史版本

[本版安装与数值检查](verification/0.7.0/verification.json) · [与 FK 的历史性能对比](benchmarks/fk/README.md) · [早期版本说明](https://github.com/cangyeone/seismicx-grtm-community/blob/bfcccd1c7eab33bf344aa383b9f772493066d605/README.zh-CN.md)

每个安装包包含 37 个编译扩展和 3 个字节码入口。公开仓库提供文档、用例和验证数据，求解器实现以二进制形式发布。

## 开发人员

- **Weiping Wang**
- **Xin Liu:** [xinliu_geo@outlook.com](mailto:xinliu_geo@outlook.com)
- **Yuqi Cai:** [caiyuqiming@foxmail.com](mailto:caiyuqiming@foxmail.com)
- **Ziye Yu:** [yuziye@hotmail.com](mailto:yuziye@hotmail.com)

使用问题与错误反馈请提交 [Issue](https://github.com/cangyeone/seismicx-grtm-community/issues)，
附版本、系统、Python、后端和最小模型。

## 许可

采用[闭源、仅非商业科研许可](LICENSE)，商业使用需要另行书面授权。
第三方条款见 [NOTICE.md](NOTICE.md)。公开文档不代表求解器开源。
FK 和外部 Fortran GRTM 分别来自 [Lupei Zhu 的 FK](https://github.com/rwalkerlewis/fk)
与 [Yunyi Qian 的 GRTM](https://github.com/YunyiQian/grtm)，不作为本项目作者的作品发布。
