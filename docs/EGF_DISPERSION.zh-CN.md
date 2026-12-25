# 从互相关与经验格林函数提取频散

[English](EGF_DISPERSION.md) · [噪声互相关](NOISE_CORRELATION.zh-CN.md) · [速度模型正演图](DISPERSION_IMAGE.zh-CN.md)

`grtm.extract_dispersion` 从观测波形估计一条群速度曲线和一条相速度曲线。接口同时返回两张周期–速度图、信噪比和逐点质控。计算不读写文件，保存时才将所选结果从设备拷回内存。

## 接口和单位

```python
import numpy as np
import torch
import grtm
from grtm.dispersion_io import save_dispersion, load_dispersion

# records 的形状为 [台站, 采样点]，每段应足够长，预留信号后的噪声窗。
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
x = torch.as_tensor(records, dtype=torch.float32, device=device)
cc = grtm.noise_cross_correlation(x, .02, pairs=[[0, 1], [0, 2]],
                                   max_lag=160., whitening="smooth",
                                   freqmin=.15, freqmax=8., stack="mean")
out = grtm.extract_dispersion(cc["correlation"], .02, [20., 35.],
                              np.linspace(.2, 5., 49), np.linspace(.5, 4., 701),
                              kind="cf", branch="symmetric", phase_method="time")
c, u = out["phase_velocity"], out["group_velocity"]
keep = out["phase_valid"] & ~out["phase_cycle_risk"]
save_dispersion("pairs.npz", out, images="both", pairs=cc["pairs"])
a = load_dispersion("pairs.npz")  # NumPy 字典
```

- 输入最后一维为时延，前导维度可为日期、分窗、台站对等。双侧时延要求长度为奇数、零时延居中，与 `noise_cross_correlation` 的输出一致。正时延表示第二站晚到。`branch` 可选 `symmetric`（默认，正负支折叠平均）、`positive`、`negative` 或 `onesided`（从零时延开始）。
- `dt`、`periods` 为秒，`velocities` 为 km/s，`distance_km` 是台站间距，可广播到波形的前导维度。周期、速度均为正数递增一维网格。参考速度 `group_reference`、`phase_reference` 可为标量、同周期采样的曲线或可广播到 `[..., P]` 的数组，默认搜索半宽 `reference_width=0.5` km/s。最短周期减半带宽应大于两倍采样间隔。
- NumPy 使用 CPU。PyTorch 保持输入设备，CPU、CUDA 支持 FP32/FP64，MPS 支持 FP32，实测 PyTorch 2.11。默认检查网格和几何会同步一个布尔值。已校验的张量可用 `check=False`，同设备传入所有张量即可避免计算中的主机传输。按 `trace_batch_size=32` 和 `period_batch_size=8` 分块，显存紧张时可调小。离散拾取不提供自动微分。
- `period[P]`、`velocity[V]` 是坐标。`group_image` 和 `phase_image` 均为 `[..., P, V]`，与 GRTM 频散正演图保持速度在最后一维。上游文本矩阵为 `[V, P]`。群速度图是归一化包络 [0,1]，相速度图是带符号的相位匹配值 [−1,1]。两张图沿用原算法的幅值和极性约定，不代表绝对能量。绘图可用 `ax.pcolormesh(a["period"], a["velocity"], a["group_image"][0].T, shading="auto")`。
- `phase_velocity`、`group_velocity` 为 `[..., P]`，未通过质控的点为 NaN，分别用 `phase_valid` 和 `group_valid` 过滤。`snr` 为线性比值，`amplitude` 为归一化波形的峰值包络。`phase_margin` 和 `group_margin` 是两条候选路径的分数差，缺少竞争峰时分数差很大，不能作为概率。
- `save_dispersion` 的 `images` 可选 `"both"`、`"group"`、`"phase"` 或 `"none"`，始终保留两条曲线、坐标和质控。只需曲线可在计算时设置 `return_images=False`，保存时用 `images="none"`。可附加 `pairs`、`names` 和 `compressed=True`。普通 NumPy 也可用 `np.load("pairs.npz", allow_pickle=False)` 读取。

## 方法与质控

参考 [姚华建等的 EGFAnalysisTimeFreq](https://github.com/ShaoboYang-USTC/EGFAnalysisTimeFreq/tree/a7586aee9af8335a8796379d0fe13dc80420a124) 独立实现时域和频域流程。这里使用多候选动态规划，未移植 MATLAB 界面、SPAC、近场 Bessel 修正或 DisperPicker 神经网络。

1. `kind="cf"` 对折叠互相关做 Hilbert 变换，已有经验格林函数用 `kind="egf"`。给定距离 D，在 D/vmax 至 D/vmin 之间选取信号，两侧默认渐变 20 s。按距离调整高斯滤波器 exp[−α(fT−1)²] 的宽度，可用 `alpha` 指定。对解析信号取包络，在 D/v 处做三次插值。
2. 默认 `phase_method="time"` 在观测群到时附近加 Tukey 窗，默认窗长 max(5T, 1 s)。`window_cycles=0` 可关闭变窗。用 Kaiser FIR 双向零相位滤波，周期带宽 `bandwidth=0.1` s，在 D/v + T/8 采样。`"frequency"` 直接在 1/T 处求傅里叶相位并计算余弦相似度。两者远场相移默认 `phase_shift=π/4` 弧度，需与分量、波形符号约定匹配。
3. 每周期最多保留 12 个局部峰并做亚网格插值。综合峰高、参考曲线、速度连续性以及 d(f/c)/df = 1/U 的群延迟约束选择路径。先构建群到时窗，再做最终筛选，调整 SNR 门槛不会改变图像。无相速度参考时用群速度作为弱约束。多条相位脊线可能相差整周且同样连续，`phase_cycle_risk` 标记未给参考且有多个候选的周期。用于反演前建议提供地区相速度参考，并检查分支。
4. 信号窗和渐变之后取最多 50 s 噪声。每周期以峰值信号包络除以噪声窗平均包络，至少需两个周期的噪声，默认 `min_snr=5`。缺少噪声窗会被拒绝。显式 `min_snr=0` 可关闭此检查，缺测 SNR 仍为 NaN。默认要求台站间距至少 1.5 个波长、峰高至少 0.3、路径分差至少 0.03、相邻速度跳变不超过 0.3 km/s，且至少连续 4 个周期。可调 `min_wavelengths`、`min_peak`、`min_margin`、`max_jump`、`min_points`。

`group_qc`、`phase_qc` 为位掩码，0 表示通过。可用 `(a["phase_qc"] & grtm.DISPERSION_QC["low_snr"]) != 0` 查询。

| 位值 | 含义 | 位值 | 含义 |
|---:|---|---:|---|
| 1 | 非有限值或常量记录 | 2 | 无有效信号 |
| 4 | 噪声窗过短 | 8 | 低信噪比 |
| 16 | 无合格内部峰 | 32 | 路径不足 |
| 64 | 候选分数接近 | 128 | 速度突跳 |
| 256 | 连续段过短 | | |

## 肥东实例和实测

`grtm.dispersion_io.read_egf(path)` 读取上游双站文本，两行台站经纬度和可选高程（m），之后三列为时延、正支、负支。返回 `waveforms`、`dt`、`distance_km` 和 `stations`。安装和数据格式见[编译包指南](PREVIEW_0.6.0.dev17.zh-CN.md)。

32 对台站、49 个周期、701 个速度点，使用上游的两条地区均值曲线。每种设备预热 3 次，报告同步计时 7 次的中位数。输入已驻留，计时从互相关到两张图和两条质控后曲线，排除文件读写、绘图和数据传输。各行均与同机 4 线程、同精度 PyTorch CPU 对照。

| 平台 | 1 对 CPU / GPU (ms) | 加速 | 32 对 CPU / GPU (ms) | 加速 |
|---|---:|---:|---:|---:|
| Threadripper PRO 3955WX / RTX 5090 FP64 | 135.00 / 41.82 | 3.23× | 789.12 / 43.72 | 18.05× |
| Threadripper PRO 3955WX / RTX 5090 FP32 | 70.69 / 42.80 | 1.65× | 378.52 / 43.43 | 8.72× |
| M4 Max / MPS FP32 | 44.47 / 18.70 | 2.38× | 288.46 / 35.81 | 8.06× |

三个对照的质控码均逐点一致。32 对的 CUDA FP64 最大速度差为 1.11×10⁻¹³ km/s，MPS FP32 为 8.68×10⁻⁵ km/s。上游提供 25 对成图，群速度图和相速度图逐对 Pearson 相关系数中位数为 0.99999999 和 0.9720，最低为 0.99999974 和 0.6405。短周期选取不同群到时窗会影响相速度图。上游实例门槛为 SNR 0，本实现默认 5。GRTM 共保留 379 个群速度点和 491 个相速度点。上游给出的 495 和 513 个有效点中，双方共同接受 269 和 278 个，绝对差中位数分别为 0.00146 和 0.00151 km/s。该对照衡量与上游结果的一致程度。[测试记录](../verification/preview-0.6.0.dev17/verification.json) · [原始计时与误差](../verification/preview-0.6.0.dev17/performance.json)
