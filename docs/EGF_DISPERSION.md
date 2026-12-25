# Dispersion from correlations and empirical Green functions

[中文](EGF_DISPERSION.zh-CN.md) · [Noise correlation](NOISE_CORRELATION.md) · [Model-based forward images](DISPERSION_IMAGE.md)

`grtm.extract_dispersion` returns group and phase images, a single picked branch of each type, signal-to-noise ratios and pointwise quality flags. The computation has no file or plot side effects.

```python
import numpy as np
import torch
import grtm
from grtm.dispersion_io import save_dispersion, load_dispersion

# records[station, sample] must include enough lag for a post-signal noise window.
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
a = load_dispersion("pairs.npz")  # NumPy dictionary
```

## Arrays, units and file boundaries

- Input is real `[..., lag]`, including stacked output of `noise_cross_correlation`. Positive lag means the second station follows the first. Center zero lag in an odd-length trace. Choose `branch="symmetric"` for the folded average, `"positive"` or `"negative"` for a single branch, or `"onesided"` for data starting at zero lag.
- Use seconds for `dt` and periods and km/s for speeds. Period and velocity grids are strictly positive, increasing 1-D arrays. Keep the shortest period minus half the time-method bandwidth above 2 dt. Station separations `distance_km` broadcast to the batch dimensions. Reference velocities `phase_reference` and `group_reference` broadcast to `[..., P]` and must use the same periods. The default search half-width is `reference_width=0.5` km/s.
- NumPy runs on CPU. PyTorch follows the waveform device, with float32 and float64 on CPU/CUDA and float32 on MPS (tested with PyTorch 2.11). Scalar grid and geometry validation entails one synchronization. Supply prevalidated tensors on the same device and pass `check=False` to skip it. The discrete picker detaches input tensors. Lower `trace_batch_size=32` or `period_batch_size=8` for smaller workspaces.
- `period[P]` and `velocity[V]` are coordinates. Both `group_image` and `phase_image` have shape `[..., P, V]`, with velocity last as in GRTM forward images. The upstream text matrices use [V, P]. Plot using `ax.pcolormesh(a["period"], a["velocity"], a["group_image"][0].T, shading="auto")`. The normalized group envelope ranges from 0 to 1. The phase image preserves polarity from −1 to 1. These are relative dispersion images without absolute power calibration.
- `phase_velocity` and `group_velocity` have shape `[..., P]` and use NaN at rejected points. Filter with `phase_valid` and `group_valid`. `snr` is linear and `amplitude` is the peak envelope after trace normalization. `phase_margin` and `group_margin` measure the score gap to a competing path. They can be very large for an isolated candidate and have no probabilistic interpretation.
- `save_dispersion` always writes both curves, axes, diagnostics and masks. Choose `images="both"`, `"group"`, `"phase"` or `"none"`. For curves alone also set `return_images=False` during extraction. Pass optional `pairs`, `names` or `compressed=True`. Only selected fields are copied to host. Use `load_dispersion` or `np.load("pairs.npz", allow_pickle=False)`.

## Method and quality control

Independent implementation of the time- and frequency-domain methods in [EGFAnalysisTimeFreq by H. Yao and contributors](https://github.com/ShaoboYang-USTC/EGFAnalysisTimeFreq/tree/a7586aee9af8335a8796379d0fe13dc80420a124). GRTM uses a multi-candidate dynamic program. The MATLAB GUI, Aki SPAC, near-field Bessel correction and DisperPicker neural network are outside this implementation.

1. `kind="cf"` takes the Hilbert transform after folding the cross-correlation. Use `kind="egf"` for empirical Green functions. The signal window spans D/vmax to D/vmin with 20 s tapers. Distance sets the Gaussian bandwidth in exp[−α(fT−1)²], overridable with `alpha`. Interpolate the analytic envelope at D/v with a cubic interpolant.
2. `phase_method="time"` centers a Tukey window of length max(5T, 1 s) on the group arrival. Set `window_cycles=0` to use the entire signal window. Apply a two-pass zero-phase Kaiser FIR with period bandwidth `bandwidth=0.1` s and sample at D/v + T/8. The `"frequency"` method evaluates the Fourier phase at 1/T and computes cosine alignment. Both use the far-field convention `phase_shift=π/4` radians by default. Check component polarity and wave convention.
3. Track up to 12 sub-grid local maxima per period with penalties for velocity jumps, reference deviation and departures from the measured group delay d(f/c)/df = 1/U. The group window precedes final QC, so changing the SNR threshold leaves both images unchanged. Without a phase reference the tracker uses a weak group prior. Multiple phase branches can remain smooth across an entire cycle offset. `phase_cycle_risk` identifies multiple candidates without a phase reference. Use a regional reference and check the selected branch before inversion.
4. Divide the peak signal envelope by the mean envelope in up to 50 s of noise after the taper. Require two cycles of noise and `min_snr=5`. An insufficient noise window fails QC unless `min_snr=0` explicitly disables this check. Missing SNR stays NaN. Defaults are `min_wavelengths=1.5`, `min_peak=0.3`, `min_margin=0.03`, `max_jump=0.3` km/s per adjacent step and `min_points=4` consecutive samples.

`group_qc` and `phase_qc` are bit masks. Zero passes. For example, use `(a["phase_qc"] & grtm.DISPERSION_QC["low_snr"]) != 0`.

| Bit | Meaning | Bit | Meaning |
|---:|---|---:|---|
| 1 | Nonfinite or constant trace | 2 | No signal |
| 4 | Insufficient noise | 8 | Low SNR |
| 16 | No interior peak | 32 | Short path |
| 64 | Competing paths | 128 | Velocity jump |
| 256 | Short segment | | |

## Feidong example

`grtm.dispersion_io.read_egf(path)` reads two lon/lat/[elevation in m] headers followed by lag, causal and acausal columns. It returns `waveforms`, `dt`, `distance_km` and `stations`. See the [wheel guide](PREVIEW_0.6.0.dev17.md) for installation and file input.

The benchmark uses the two regional mean curves, 32 pairs, 49 periods and 701 speeds. Each row compares the GPU with four PyTorch CPU threads on the same host and at the same precision. Median of seven synchronized calls after three warmups, from resident correlations to both images and both QC-filtered curves, excluding I/O and transfers.

| Platform | 1 pair CPU / GPU (ms) | Speedup | 32 pairs CPU / GPU (ms) | Speedup |
|---|---:|---:|---:|---:|
| Threadripper PRO 3955WX / RTX 5090 FP64 | 135.00 / 41.82 | 3.23× | 789.12 / 43.72 | 18.05× |
| Threadripper PRO 3955WX / RTX 5090 FP32 | 70.69 / 42.80 | 1.65× | 378.52 / 43.43 | 8.72× |
| M4 Max / MPS FP32 | 44.47 / 18.70 | 2.38× | 288.46 / 35.81 | 8.06× |

All three comparisons gave identical QC codes. The largest CPU/GPU velocity differences for 32 pairs were 1.11×10⁻¹³ km/s on CUDA FP64 and 8.68×10⁻⁵ km/s on MPS FP32. Across 25 upstream image pairs the median Pearson correlations were 0.99999999 for group and 0.9720 for phase, with minima of 0.99999974 and 0.6405. Short-period phase images vary with the selected group window. The upstream example used SNR 0 and GRTM used 5. GRTM kept 379 group and 491 phase points. Of 495 group and 513 phase reference picks, 269 and 278 were accepted by both, with median absolute differences of 0.00146 and 0.00151 km/s. This measures agreement with the upstream picks. [Installed wheel tests](../verification/preview-0.6.0.dev17/verification.json) · [Benchmark results](../verification/preview-0.6.0.dev17/performance.json)
