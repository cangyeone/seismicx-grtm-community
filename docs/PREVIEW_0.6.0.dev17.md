# Observed dispersion in 0.6.0.dev17

[中文](PREVIEW_0.6.0.dev17.zh-CN.md) · [PyPI](https://pypi.org/project/seismicx-grtm/0.6.0.dev17/) · [GitHub wheels](https://github.com/cangyeone/seismicx-grtm-community/releases/tag/v0.6.0.dev17) · [Checksums](../downloads/SHA256SUMS-0.6.0.dev17)

Use CPython 3.13 and pin the preview version. The stable release remains 0.5.1.

```sh
python -m pip install --only-binary=:all: "seismicx-grtm==0.6.0.dev17"
python -m grtm --info
```

| Platform | Native libraries | Noise processing and dispersion extraction |
|---|---|---|
| Linux / WSL x86_64, glibc ≥ 2.31 | CPU, CUDA 12.8 SM120 | NumPy CPU, PyTorch CPU/CUDA FP32 or FP64 |
| Apple Silicon, macOS 11+ | CPU, Metal | NumPy CPU, PyTorch CPU FP32 or FP64, MPS FP32 |

NumPy arrays run on CPU. Install a compatible PyTorch separately for tensors and check CUDA or MPS availability. The macOS 11 wheel target is independent of the OS requirements of PyTorch MPS. The native CUDA solver targets compute capability 12.0, tested on RTX 5090. Observed dispersion follows the PyTorch tensor device. Native Green functions, receiver functions and forward dispersion have separate device limits.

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

[API and performance](EGF_DISPERSION.md) · [Noise correlation](NOISE_CORRELATION.md) · [Whitening](DATA_PROCESSING.md) · [Installed wheel tests](../verification/preview-0.6.0.dev17/verification.json)

This release also includes improved Rayleigh root finding in low-velocity layers. Each wheel contains 37 compiled extension modules and three bytecode entry points. No Python, C/C++, CUDA or Metal implementation sources or sdist are distributed. The research and noncommercial licence is unchanged.
