# RevinNorm CANN Ascend C Operator

Developed by team **一切奇迹的起点**.

## Overview

`RevinNorm` implements Reversible Instance Normalization (RevIN) for multivariate time-series tensors of shape `[B, L, C]` in `float32`, with full NaN-aware statistics along the temporal axis `L` and optional per-channel affine transformation (`gamma`, `beta`).

For each batch index `b in [0, B)` and channel `c in [0, C)`, over the set of finite temporal positions `V(b, c) = {t in [0, L) | !isnan(x[b, t, c])}`:

- If `|V(b, c)| == 0`: `mean[b, c] = NaN`, `std_out[b, c] = NaN`, and `y[b, :, c] = NaN`.
- Otherwise:
  - `mean[b, c] = (1 / |V|) * sum_{t in V} x[b, t, c]`
  - `std_out[b, c] = sqrt((1 / |V|) * sum_{t in V} (x[b, t, c] - mean[b, c])^2)`
  - For finite `x[b, t, c]`:
    - If `std_out[b, c] == 0`: `z = 0`
    - Else: `z = (x[b, t, c] - mean[b, c]) / (std_out[b, c] + eps)`
    - If `affine`: `y[b, t, c] = z * gamma[c] + beta[c]`, else `y[b, t, c] = z`
  - For NaN `x[b, t, c]`: `y[b, t, c] = NaN`.

## Tensor & Attribute Interface

| Role | Name | Shape | Format | Dtype |
| --- | --- | --- | --- | --- |
| Input | `x` | `[B, L, C]` | `ND` | `float32` |
| Input | `gamma` | `[C]` | `ND` | `float32` |
| Input | `beta` | `[C]` | `ND` | `float32` |
| Output | `y` | `[B, L, C]` | `ND` | `float32` |
| Output | `mean` | `[B, C]` | `ND` | `float32` |
| Output | `std_out` | `[B, C]` | `ND` | `float32` |
| Attr | `eps` | scalar | - | `float` |
| Attr | `affine` | scalar | - | `bool` |

## Device Dispatch Routes

All kernels execute under `KERNEL_TYPE_AIV_ONLY` and are selected deterministically on the host (matching both direct-launch and CANN OPP tiling):

1. `RN_ROUTE_LEN1` (`L == 1`, `B * L * C <= 8192`, `C <= 256`): single-pass zero-std vector path with NaN masking and optional beta broadcast.
2. `RN_ROUTE_TINY_S23` (`eps > 0`, `!affine`, `L in {2, 3}`, `B * C <= 8`, `total <= 64`): register-packed `vgather` fast path and 2-point scalar path.
3. `RN_ROUTE_SMALL_C2` (`eps > 0`, `!affine`, `C == 2`, `L in {8, 16, 32, 64}`, `B <= 8`, `total <= 512`): `vreducev2` channel split with hierarchical `vcgadd`/`vcpadd` reductions and numerical-stability fallback.
4. `RN_ROUTE_SMALL_PACK` (`eps > 0`, `total <= 512`, `B * C <= 128`, `C <= 64`): `vgather`-packed per-channel vector reduction with `vbrcb` normalization and stability fallback.
5. `RN_ROUTE_SHORT_L3C2` (`eps > 0`, `!affine`, `L == 3`, `C == 2`, `B >= 256`, `16 | B`): multi-core `scatter_vnchwconv_b32` 3-point pairwise-difference variance kernel.
6. `RN_ROUTE_BATCH_C4_FUSED` (`eps > 0`, `C == 4`, `B >= 4`, `4 | B`, `128 <= 4 * L <= 4096`, `64 | 4 * L`): 2-batches-per-AIV-core tree-fold kernel.
7. `RN_ROUTE_C1_ROWS512` (`eps > 0`, `C == 1`, `L == 512`, `B >= 16`, `16 | B`): double-buffered 16-row-per-chunk multi-core `vcgadd` reduction pipeline.
8. `RN_ROUTE_LONGL_C64` (`eps > 0`, `C == 64`, `1 <= B <= 8`, `L >= 512`): cross-core strip-parallel two-stage Chan-style variance aggregation via `CrossCoreSetFlag`/`CrossCoreWaitFlag`.
9. `RN_ROUTE_GENERAL`: general multi-core tiled fallback supporting arbitrary `[B, L, C]`, `eps >= 0`, `affine`, and arbitrary NaN patterns.

## Directory Layout

- `CMakeLists.txt`: top-level Ascend C direct-launch build configuration.
- `msopgen/revin_norm_msopgen.json`: `msopgen` operator prototype specification.
- `op_host/`: POD tiling (`revin_norm_tiling.h`), direct-launch host API (`revin_norm_host.h/.cpp`), and `OpDef` registration (`revin_norm_def.cpp`).
- `op_kernel/`: modular Ascend C device headers (`kunit_rn_*.h`) and kernel entry (`revin_norm_kernel.cpp`).
- `opp/`: self-contained CANN OPP host tiling (`opp/op_host/revin_norm.cpp`), OPP kernel wrapper (`opp/op_kernel/revin_norm.cpp`), and `aclnn` smoke test (`opp/test_aclnn_revin_norm.cpp`).
- `examples/`: standalone ACL direct-launch example.
- `tests/`: Python `pytest` reference & edge-case suite (`tests/test_revin_norm.py`) and C++ kernel UT (`tests/ut/op_kernel/test_revin_norm.cpp`).

## Build and Test

Run Python unit tests locally:

```bash
python3 -m pytest tests/test_revin_norm.py -q
```

Build direct-launch library and examples on an Ascend 910B / 910_93 environment:

```bash
cmake -S . -B build -DSOC_VERSION=Ascend910B1 -DBUILD_EXAMPLES=ON -DBUILD_TESTS=ON
cmake --build build -j
```
