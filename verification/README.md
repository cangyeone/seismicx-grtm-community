# Release verification

Latest preview · [dev18 installed-wheel checks](preview-0.6.0.dev18/verification.json) · [Wheel manifest](preview-0.6.0.dev18/wheel-manifest.json) · [CUDA kernel entries](preview-0.6.0.dev18/cuda-architectures.json)

Previous preview · [dev17 installed-wheel checks](preview-0.6.0.dev17/verification.json) · [Wheel manifest](preview-0.6.0.dev17/wheel-manifest.json) · [Dispersion timings](preview-0.6.0.dev17/performance.json)

Previous preview · [dev16 installed-wheel checks](preview-0.6.0.dev16/verification.json), [CCF timings and errors](preview-0.6.0.dev16/performance.json), [report](../docs/PERFORMANCE_0.6.0.dev16.md).

Previous binary preview: [0.6.0.dev15 installed-wheel validation](preview-0.6.0.dev15/verification.json), [artifact manifest](preview-0.6.0.dev15/wheel-manifest.json), [processing guide](../docs/DATA_PROCESSING.md). Both builds use CPython 3.13. The stable and earlier-preview results below remain historical.

Physical CUDA TauP 0.1.0: [binary and numerical verification](cuda-taup-0.1.0/) · [report](../docs/CUDA_TAUP.md). This is separate from the GRTM Green/RF/dispersion releases.

Historical measurements (2026-10-21): [batch latency/throughput report](../docs/BATCH_SCALING_20261021.md),
[raw results and representative batch-versus-single checks](batch-scaling-20261021/),
and [executed English/Chinese batch-guide examples](batch-scaling-20261021/documentation-examples-20261021.json).
These use the unchanged dev4 binary.

Historical preview: [0.6.0.dev4 binary/device checks](preview-0.6.0.dev4.json),
[forward and derivative measurements](performance-0.6.0.dev4/), and the
[CPU/CUDA report](../docs/PERFORMANCE_0.6.0.dev4.md).
All 13 published dev4 assets match the audited file sizes and SHA-256 digests;
see [publication verification](performance-0.6.0.dev4/publication.json).

## Stable release 0.5.1

All ten CPython 3.10–3.14 wheels passed package-content, license, checksum and
metadata checks, plus CPU interface/numerical regression tests. Every wheel had
25 passing tests and 9 explicit GPU/optional-framework skips in its build environment.

| Installed binary | Device tests | Scope |
|---|---|---|
| macOS arm64, Python 3.14 | 32 passed, 2 skipped | Apple M4 Max, CPU/Metal, PyTorch MPS and JAX callbacks; CUDA skipped |
| Linux x86_64, Python 3.13 | 29 passed, 5 skipped | RTX 5090 native CUDA, CPU, CPU PyTorch/JAX adapters; Metal skipped |

After publication, the package was reinstalled from PyPI on both machines.
CPU/Metal and CPU/CUDA calculations passed smoke comparisons. Those small-model
errors are diagnostic examples, not accuracy guarantees for arbitrary models.
All ten PyPI wheel hashes were checked against the validated files; no source
archive was uploaded. The GitHub Release assets use these same files.

- [Executed documentation examples](documentation-examples.json): forward, batch, Jacobian/VJP, CLI, RF inversion, PyTorch/JAX, and Metal/MPS on the installed 0.5.1 package.
- [Release summary](release-0.5.1.json)
- [Mac public-install smoke result](macos-public-smoke.json)
- [Linux public-install smoke result](linux-public-smoke.json)
- [Binary checksums](../downloads/SHA256SUMS)
- [Scientific limits](../docs/NUMERICAL_NOTES.md)

Only two plain Python files remain inside a wheel: public imports and the CLI
entry point. The eleven implementation modules are compiled extensions. Native
implementation sources and headers are omitted; Metal shaders are precompiled.
This prevents direct delivery of implementation source, but does not make
machine code impossible to reverse engineer.

## Research preview verification

[0.6.0.dev1](preview-0.6.0.dev1.md) has its own binary-content audits and
installed-package tests. The counts above remain the historical 0.5.1 results.

## Complete-method preview 0.6.0.dev3

Ten compiled wheels passed package audits and installed CPU CI tests. Actual-device checks cover Apple M4 Max and both RTX 5090 GPUs; exact counts and the resolved legacy-fixture rerun are recorded in the [release verification](preview-0.6.0.dev3.json). The [timing report](../docs/SURFACE_WAVE_BENCHMARKS.md) reports pure CPU and dispersion-only results separately from complete kernels.
