# SeismicX GRTM 0.7.0

[简体中文](README.zh-CN.md) · [PyPI](https://pypi.org/project/seismicx-grtm/) · [Downloads and checksums](downloads/README.md) · [Verification](verification/README.md)

Compute Green functions, receiver functions, Rayleigh and Love dispersion curves and their parameter derivatives for layered media. For observed data, cross-correlate continuous noise, extract phase and group velocities, apply automatic quality controls and save selected energy images.

## Installation

```sh
python -m pip install --upgrade --only-binary=:all: seismicx-grtm
python -m grtm --info
```

Use standard CPython 3.10–3.14. Pin `seismicx-grtm==0.7.0` to reproduce this release.

| Platform | Native forward solvers | Whitening, correlations and observed dispersion |
|---|---|---|
| Linux / WSL x86_64, glibc 2.31+ | CPU, CUDA 12.8 | NumPy CPU, PyTorch CPU / CUDA |
| Apple Silicon, macOS 11+ | CPU, Metal | NumPy CPU, PyTorch CPU / MPS (FP32) |

Each Linux wheel carries native code for A100, RTX 3090, RTX 4090, H100 and RTX 5090. We verified kernel entries for all five targets and ran hardware tests on RTX 5090 and Apple M4 Max. CPU operation needs no NVIDIA driver. Install a compatible PyTorch for tensor processing.

## First calculation

```python
import grtm

model = grtm.example_model(units="si")
model.update(log2_samples=6, dt=0.2, distances=[10000., 30000.], t0=[0., 0.])
solver = grtm.Solver(backend="cpu")  # also: "cuda", "metal", "mps"
result = solver.forward(
    model, sdr=(20, 40, 60), scalar_moment=1e15, azimuth=45,
    fields=("displacement", "strain", "stress"), threads=4,
)
print(result["displacement"].shape)  # (2, 64, 3)
print(result["field_units"])
```

High-level calculations default to **NED coordinates and SI units**. Without a
source-time history, the results are impulse kernels: displacement m/s, strain
1/s, stress Pa/s. Supply a dimensionless source history to obtain displacement
in m and stress in Pa. The short example demonstrates the interface; select a
sufficient record length and check integration convergence for scientific use.

## User guide

| Task | Guide |
|---|---|
| Install with pip, download wheels, choose CPU/GPU | [Installation](docs/INSTALLATION.md) · [中文](docs/INSTALLATION.zh-CN.md) |
| Build a model, run the CLI, save and read results | [Quick start](docs/QUICKSTART.md) |
| Moment tensor / strike–dip–rake, units, displacement, strain and stress | [Forward API](docs/PYTHON_FORWARD.md) · [中文](docs/PYTHON_FORWARD.zh-CN.md) |
| Large Earth-model batches, Jacobians and VJPs, PyTorch and JAX | [Forward API](docs/PYTHON_FORWARD.md#large-earth-model-batches) |
| Apple GPU and PyTorch MPS selection | [Apple Metal](docs/APPLE_METAL.md) · [中文](docs/APPLE_METAL.zh-CN.md) |
| H–κ initialization → RF waveform fitting → structural inversion | [Receiver functions](docs/RECEIVER_FUNCTIONS.md) · [中文](docs/RECEIVER_FUNCTIONS.zh-CN.md) |
| Input/output and solver options at a glance | [API reference](docs/API_REFERENCE.md) |
| Directional JVP, adjoint VJP, JAX reverse and new quadrature | [Differentiation guide](docs/RESEARCH_PREVIEW.md) · [中文](docs/RESEARCH_PREVIEW.zh-CN.md) |
| Precision, attenuation conventions, gradient limits | [Numerical notes](docs/NUMERICAL_NOTES.md) · [中文](docs/NUMERICAL_NOTES.zh-CN.md) |
| Installation errors, unexpected amplitudes, memory and speed | [Troubleshooting](docs/TROUBLESHOOTING.md) |
| Smooth and strict whitening, multi-station correlation | [Whitening](docs/DATA_PROCESSING.md) · [Noise correlation](docs/NOISE_CORRELATION.md) |
| Observed phase and group velocity, QC and NPZ I/O | [Observed dispersion](docs/EGF_DISPERSION.md) |
| Dispersion, kernels and finite arrays | [Surface waves](docs/SURFACE_WAVES.md) · [Energy images](docs/DISPERSION_IMAGE.md) |
| Green function wavefield integrals | [Wavefield kernels](docs/GREEN_WAVEFIELD_KERNELS.md) |
| Separate CUDA TauP package | [Travel times](docs/CUDA_TAUP.md) |

## Tests and previous releases

[Installed wheel results](verification/0.7.0/verification.json) · [Historical FK comparison](benchmarks/fk/README.md) · [Previous release notes](https://github.com/cangyeone/seismicx-grtm-community/blob/bfcccd1c7eab33bf344aa383b9f772493066d605/README.md)

Each wheel includes 37 compiled extensions and three bytecode entry points. This repository contains documentation, examples and validation data. Solver implementations ship in binary form.

## Developers

- **Weiping Wang**
- **Xin Liu:** [xinliu_geo@outlook.com](mailto:xinliu_geo@outlook.com)
- **Yuqi Cai:** [caiyuqiming@foxmail.com](mailto:caiyuqiming@foxmail.com)
- **Ziye Yu:** [yuziye@hotmail.com](mailto:yuziye@hotmail.com)

For usage questions and reproducible bug reports, use
[GitHub Issues](https://github.com/cangyeone/seismicx-grtm-community/issues).
Please include package version, OS, Python, backend and a minimal model.

## License and attribution

The binaries and accompanying documentation are distributed under the
[SeismicX GRTM Research and Noncommercial License](LICENSE): noncommercial
scientific research only; commercial use requires separate written permission.
Public access to this repository does not make the solver open source.
Third-party rights are preserved in [NOTICE.md](NOTICE.md) and [licenses](licenses/).

Benchmark references include [Lupei Zhu's FK](https://github.com/rwalkerlewis/fk)
and historical comparisons with [Yunyi Qian's Fortran GRTM](https://github.com/YunyiQian/grtm).
Neither reference implementation is included here or claimed as our work.

When reporting results, identify **SeismicX GRTM**, the package version, backend,
model/sampling settings and relevant integration checks. No article DOI is
claimed by this repository.
