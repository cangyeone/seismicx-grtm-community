# SeismicX GRTM 0.7.0 verification

[Wheel manifest](0.7.0/wheel-manifest.json) · [Test results](0.7.0/verification.json) · [CUDA kernel coverage](0.7.0/cuda-architectures.json) · [SHA-256](../downloads/SHA256SUMS-0.7.0)

## Public downloads

The [PyPI and GitHub checks](0.7.0/public-install.json) compare all ten PyPI wheel hashes and all thirteen GitHub release assets with the local distribution. The public pip index selected 0.7.0 for each supported Python and platform combination.

On CPython 3.13 we downloaded the package without a version pin from PyPI on macOS and Linux, checked the SHA-256 values, installed the downloaded wheels and repeated native forward modelling, correlation, dispersion picking and NPZ tests. For each of the other four Python versions we also ran the local wheel tests covering package loading, whitening, correlations and observed dispersion. On each version 33 cases passed on macOS and 34 on Linux, with 16 and 15 skips respectively.

## Installed wheel tests

We installed all ten wheels on their matching CPython interpreters. Each installation reported 0.7.0 and ran a Green function example on CPU and its native GPU backend. Each wheel contains 37 compiled extensions and three bytecode entry points. Package contents and RECORD hashes were checked separately for each wheel.

| Platform | Python versions tested for CPU/GPU forward modelling | Full suite on CPython 3.13 | Passed | Skipped | Failed |
|---|---|---|---:|---:|---:|
| Apple M4 Max | 3.10–3.14 | Metal and PyTorch MPS | 205 | 44 | 0 |
| Linux x86_64, RTX 5090 | 3.10–3.14 | CUDA with PTX JIT disabled | 237 | 12 | 0 |

The suites each discovered 249 cases. Skips depend on available backends and optional dependencies. All five Linux wheels meet the `manylinux_2_31_x86_64` tag. Each contains the same 68 CUDA kernel entries for SM80, SM86, SM89, SM90 and SM120. Hardware execution was tested on the RTX 5090. The other four NVIDIA targets were checked with `cuobjdump`.

For a three-model FP64 batch, the largest relative L2 difference between CPU and CUDA was 1.61 × 10⁻¹⁰ or less across Green functions, receiver functions, second-overtone phase and group velocities, and their gradients. CUDA outputs matched the previous multi-architecture build for all eight comparisons.

For 32 Feidong station pairs and 49 periods, MPS FP32 and CUDA FP64 gave identical quality flags and accepted 491 phase and 379 group picks. Maximum absolute differences were 5.84 × 10⁻⁶ km/s for phase velocity and 7.04 × 10⁻⁵ km/s for group velocity. The synthetic correlation and picking test passed on NumPy CPU, PyTorch CPU, MPS and CUDA, including selective NPZ output.

[Earlier verification reports](https://github.com/cangyeone/seismicx-grtm-community/blob/bfcccd1c7eab33bf344aa383b9f772493066d605/verification/README.md) · [Installation](../docs/INSTALLATION.md) · [中文安装](../docs/INSTALLATION.zh-CN.md)
