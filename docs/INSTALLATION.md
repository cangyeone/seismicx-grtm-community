# Installing SeismicX GRTM 0.7.0

[中文](INSTALLATION.zh-CN.md) · [PyPI](https://pypi.org/project/seismicx-grtm/0.7.0/) · [GitHub wheels](https://github.com/cangyeone/seismicx-grtm-community/releases/tag/v0.7.0) · [Checksums](../downloads/SHA256SUMS-0.7.0)

Use standard CPython 3.10–3.14. The following command pins 0.7.0. To follow stable releases, use `--upgrade seismicx-grtm` without a version pin.

```sh
python -m pip install --only-binary=:all: "seismicx-grtm==0.7.0"
python -m grtm --info
```

| Platform | Native libraries | Noise processing and dispersion extraction |
|---|---|---|
| Linux / WSL x86_64, glibc ≥ 2.31 | CPU, CUDA 12.8 | NumPy CPU, PyTorch CPU/CUDA FP32 or FP64 |
| Apple Silicon, macOS 11+ | CPU, Metal | NumPy CPU, PyTorch CPU FP32 or FP64, MPS FP32 |

NumPy arrays run on CPU. Install a compatible PyTorch separately for tensors and check CUDA or MPS availability. The macOS 11 wheel target is independent of the OS requirements of PyTorch MPS. Observed dispersion follows the PyTorch tensor device. Native Green functions, receiver functions and forward dispersion have separate device limits.

## Optional dependencies and offline installation

NumPy is sufficient for native CPU forward modelling. The `rf` extra adds SciPy and `bayes` adds the joint inversion dependencies. Use a PyTorch build for your platform. Check `torch.cuda.is_available()` or `torch.backends.mps.is_available()`. The native Apple `metal` solver combines CPU and GPU stages. MPS tensors use FP32.

Download the package and dependencies on a machine with the same OS, architecture and Python version. Copy `wheelhouse` to the offline machine and run the second command there.

```sh
python -m pip download --only-binary=:all: -d wheelhouse seismicx-grtm==0.7.0
python -m pip install --no-index --find-links=wheelhouse seismicx-grtm==0.7.0
```

## NVIDIA GPU targets on Linux and WSL

Use the same wheel for all five targets. Install a CUDA 12.8 compatible driver on the host. You can run without nvcc. On WSL, use a Windows driver with WSL GPU support. See the [NVIDIA compute capability table](https://developer.nvidia.com/cuda/gpus).

| Example GPU | Native code | Coverage |
|---|---|---|
| A100 | SM80 | Kernel entries |
| RTX 3090 | SM86 | Kernel entries |
| RTX 4090 | SM89 | Kernel entries |
| H100 | SM90 | Kernel entries |
| RTX 5090 | SM120 | Kernel entries and hardware tests |

Run `python -m grtm --info` and look for `80-real;86-real;89-real;90-real;120` in `cuda_architectures`. This field describes wheel contents. All targets include native machine code, and SM120 also includes PTX. The driver selects the matching image when you run a computation with `grtm.Solver(backend="cuda")`.

[Coverage checks](../verification/0.7.0/cuda-architectures.json) include Green functions, receiver functions, dispersion, derivatives and both robust scanners. RTX 5090 tests ran with PTX JIT disabled. The standalone CUDA TauP package has its own release cycle.

### Verify CUDA execution on your GPU

Run this small Green function calculation on Linux or WSL with NumPy and the wheel. It prints the package version, execution backend and relative L2 error against the CPU spectrum. Use `CUDA_VISIBLE_DEVICES` to select a GPU on a multi-GPU system. The example uses the first visible device.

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

## Station-pair input

Use a two-station [EGFAnalysisTimeFreq](https://github.com/ShaoboYang-USTC/EGFAnalysisTimeFreq) cross-correlation file as `pair.dat`. The centered correlation array from `grtm.noise_cross_correlation` can also be passed directly to the extractor. For empirical Green functions set `kind="egf"`. Units are km, km/s and seconds.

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

Choose `both`, `phase`, `group` or `none` for `images`. Filter with `group_valid` and `phase_valid`. Rejected picks are NaN. Inspect `phase_cycle_risk` for unreferenced phase picks and use a regional reference for cycle selection. The defaults require two periods of post-signal noise and four consecutive accepted points.

[API and performance](EGF_DISPERSION.md) · [Noise correlation](NOISE_CORRELATION.md) · [Whitening](DATA_PROCESSING.md) · [Installed wheel tests](../verification/0.7.0/verification.json)

This release also includes improved Rayleigh root finding in low-velocity layers. Each wheel contains 37 compiled extension modules and three bytecode entry points. No Python, C/C++, CUDA or Metal implementation sources or sdist are distributed. The research and noncommercial licence is unchanged.
