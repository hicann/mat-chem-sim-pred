# QuantScaleCalib Operator

Authored by team **一切奇迹的起点** for Ascend C / CANN (`Ascend910B` / `Ascend910_93`).

## Overview

`QuantScaleCalib` performs per-channel quantization calibration and fused `int8` quantization over an arbitrary-rank `float32` tensor `x` of shape `[..., C]`. All leading dimensions are flattened into `M = prod(shape[:-1])` rows across `C = shape[-1]` independent channels, producing:

- `scale`: `float32`, shape `[C]`
- `zp`: `int32`, shape `[C]`
- `q`: `int8`, shape identical to `x`

NaN entries are ignored during calibration statistics and mapped to `0` in `q`. All-NaN or all-zero channels fall back to `scale = 1.0`, `zp = 0` (or `zp = qmin` for asymmetric all-zero channels).

## Calibration Modes

| Mode | Name | Scale & Zero-Point Formulation |
| :--- | :--- | :--- |
| `0` | Symmetric AbsMax | `r = max(\|lo\|, \|hi\|)`, `scale = r / qmax` (`1.0` if `r == 0`), `zp = 0` |
| `1` | Asymmetric MinMax | `lo' = min(lo, 0)`, `hi' = max(hi, 0)`, `scale = (hi' - lo') / (qmax - qmin)` (`1.0` if `0`), `zp = clip(round_even(qmin - lo' / scale), qmin, qmax)` |
| `2` | Percentile Symmetric | `p_lo = pct(100 - percentile)`, `p_hi = pct(percentile)`, `r = max(\|p_lo\|, \|p_hi\|)`, `scale = r / qmax`, `zp = 0` |
| `3` | Power-of-Two Symmetric | `s_raw = max(\|lo\|, \|hi\|) / qmax`, `scale = 2^ceil(log2(s_raw))`, `zp = 0` |

Quantization applies round-half-to-even and clamps to `[qmin, qmax]`:

```text
q[..., c] = clamp(round_even(x[..., c] / scale[c]) + zp[c], qmin, qmax)
```

## Device Dispatch Routes

All routes execute under a unified `KERNEL_TYPE_AIV_ONLY` entry point (`qiji_qs_dev::DispatchQuantScaleCalib`):

| Route ID | Kernel Unit | Target Shapes & Modes |
| :--- | :--- | :--- |
| `0` | `kunit_qs_tiny1ch.h` | Single-channel symmetric (`mode == 0`, `C == 1`, `N <= 32`) |
| `1` | `kunit_qs_tinysym.h` | Small power-of-two symmetric/pow2 (`mode in {0, 3}`, `C in {2, 4, 8, 16}`, `64 <= N <= 8192`) |
| `2` | `kunit_qs_tinyasym.h` | Small power-of-two asymmetric (`mode == 1`, `C in {4, 8}`, `64 <= N <= 8192`) |
| `3` | `kunit_qs_pct_top2.h` | Vectorized top-2 / bottom-2 percentile (`mode == 2`, `C == 8`, tight tail `<= 2`) |
| `4` | `kunit_qs_pct_topk4.h` | Two-core bitonic top-k percentile (`mode == 2`, `C == 4`, `512 <= M <= 4096`) |
| `5` | `kunit_qs_wide128.h` | Multi-core 128-channel tiled symmetric/pow2 with double-float boundary tie repair |
| `6` | `kunit_qs_largem_p1.h` / `p2.h` | Multi-core row-split with `SyncAll` reduction (`C == 2048`, large `M`) |
| `7` | `kunit_qs_fallback.h` / `universal.h` | Universal chunked fallback with 4-pass radix percentile selection and double-float division |

## Directory Structure

- `msopgen/quant_scale_calib_msopgen.json`: `msopgen` operator prototype specification
- `op_host/`: Direct-launch tiling (`QsDispatchTiling`), host validation, launcher, and `OpDef` registration
- `op_kernel/`: Modular Ascend C device units (`kunit_qs_*.h`) and direct-launch entry (`quant_scale_calib_kernel.cpp`)
- `opp/`: Self-contained OPP host/kernel integration and ACLNN smoke test (`test_aclnn_quant_scale_calib.cpp`)
- `examples/`: Standalone direct-launch ACL example
- `tests/`: NumPy reference pytest suite and C++ kernel unit test

## Build and Test

```bash
python3 -m pytest tests/test_quant_scale_calib.py -q
```

```bash
cmake -S . -B build -DSOC_VERSION=Ascend910B1
cmake --build build -j
```
