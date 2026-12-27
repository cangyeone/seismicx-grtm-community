# SeismicX GRTM 0.7.0 binary downloads

[English installation guide](../docs/INSTALLATION.md) · [中文安装指南](../docs/INSTALLATION.zh-CN.md) · [PyPI](https://pypi.org/project/seismicx-grtm/0.7.0/) · [GitHub Release](https://github.com/cangyeone/seismicx-grtm-community/releases/tag/v0.7.0)

```sh
python -m pip install --only-binary=:all: seismicx-grtm==0.7.0
python -m grtm --info
```

Choose standard CPython and your platform. The same Linux wheel supports CPU and CUDA. The Apple Silicon wheel includes CPU and Metal. For MPS tensor workloads install a compatible PyTorch build.

| CPython | Linux / WSL x86_64, glibc 2.31+ | Apple Silicon, macOS 11+ |
|---|---|---|
| 3.10 | [seismicx_grtm-0.7.0-cp310-cp310-manylinux_2_31_x86_64.whl](https://github.com/cangyeone/seismicx-grtm-community/releases/download/v0.7.0/seismicx_grtm-0.7.0-cp310-cp310-manylinux_2_31_x86_64.whl) | [seismicx_grtm-0.7.0-cp310-cp310-macosx_11_0_arm64.whl](https://github.com/cangyeone/seismicx-grtm-community/releases/download/v0.7.0/seismicx_grtm-0.7.0-cp310-cp310-macosx_11_0_arm64.whl) |
| 3.11 | [seismicx_grtm-0.7.0-cp311-cp311-manylinux_2_31_x86_64.whl](https://github.com/cangyeone/seismicx-grtm-community/releases/download/v0.7.0/seismicx_grtm-0.7.0-cp311-cp311-manylinux_2_31_x86_64.whl) | [seismicx_grtm-0.7.0-cp311-cp311-macosx_11_0_arm64.whl](https://github.com/cangyeone/seismicx-grtm-community/releases/download/v0.7.0/seismicx_grtm-0.7.0-cp311-cp311-macosx_11_0_arm64.whl) |
| 3.12 | [seismicx_grtm-0.7.0-cp312-cp312-manylinux_2_31_x86_64.whl](https://github.com/cangyeone/seismicx-grtm-community/releases/download/v0.7.0/seismicx_grtm-0.7.0-cp312-cp312-manylinux_2_31_x86_64.whl) | [seismicx_grtm-0.7.0-cp312-cp312-macosx_11_0_arm64.whl](https://github.com/cangyeone/seismicx-grtm-community/releases/download/v0.7.0/seismicx_grtm-0.7.0-cp312-cp312-macosx_11_0_arm64.whl) |
| 3.13 | [seismicx_grtm-0.7.0-cp313-cp313-manylinux_2_31_x86_64.whl](https://github.com/cangyeone/seismicx-grtm-community/releases/download/v0.7.0/seismicx_grtm-0.7.0-cp313-cp313-manylinux_2_31_x86_64.whl) | [seismicx_grtm-0.7.0-cp313-cp313-macosx_11_0_arm64.whl](https://github.com/cangyeone/seismicx-grtm-community/releases/download/v0.7.0/seismicx_grtm-0.7.0-cp313-cp313-macosx_11_0_arm64.whl) |
| 3.14 | [seismicx_grtm-0.7.0-cp314-cp314-manylinux_2_31_x86_64.whl](https://github.com/cangyeone/seismicx-grtm-community/releases/download/v0.7.0/seismicx_grtm-0.7.0-cp314-cp314-manylinux_2_31_x86_64.whl) | [seismicx_grtm-0.7.0-cp314-cp314-macosx_11_0_arm64.whl](https://github.com/cangyeone/seismicx-grtm-community/releases/download/v0.7.0/seismicx_grtm-0.7.0-cp314-cp314-macosx_11_0_arm64.whl) |

Verify with [SHA256SUMS-0.7.0](SHA256SUMS-0.7.0) using `sha256sum <wheel>` on Linux or `shasum -a 256 <wheel>` on macOS. See the [wheel manifest](../verification/0.7.0/wheel-manifest.json) and [test results](../verification/README.md).

## Archives

[Earlier downloads](https://github.com/cangyeone/seismicx-grtm-community/blob/bfcccd1c7eab33bf344aa383b9f772493066d605/downloads/README.md) · [0.5.1 checksums](SHA256SUMS-0.5.1) · [CUDA TauP](../docs/CUDA_TAUP.md) · [All releases](https://github.com/cangyeone/seismicx-grtm-community/releases)
