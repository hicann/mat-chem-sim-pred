# SlidingWindowGather CANN Operator

**Team:** 一切奇迹的起点

## Overview

`SlidingWindowGather` extracts strided and dilated fixed-length temporal windows from a 2D sequence tensor `x` and emits both the gathered 3D window tensor `out` and the corresponding 2D source row index matrix `index`. It is designed for time-series preprocessing, spectral framing, and multi-channel sensor windowing on Ascend 910B / 910_93 NPUs.

## Mathematical Specification

Given input tensor `x` of shape `[N, C]` and positive integer attributes `win`, `stride`, and `dilation`:

- Effective window span:
  `span = (win - 1) * dilation + 1`
- Number of output windows:
  `P = (N - span) // stride + 1` if `N >= span`, otherwise `P = 0`
- Index matrix `index` of shape `[P, win]` (`int32`):
  `index[p, w] = p * stride + w * dilation`
- Gathered output tensor `out` of shape `[P, win, C]` (same dtype as `x`):
  `out[p, w, c] = x[index[p, w], c]`

When `P == 0`, the operator produces empty outputs `(0, win, C)` and `(0, win)` without launching compute work. Bit patterns (including `NaN` payloads) are preserved exactly across all optimized routes.

## Inputs, Outputs, and Attributes

| Kind | Name | Shape | Data Type | Format | Required |
| --- | --- | --- | --- | --- | --- |
| Input | `x` | `[N, C]` | `float32`, `float16` | `ND` | Yes |
| Output | `out` | `[P, win, C]` | same as `x` | `ND` | Yes |
| Output | `index` | `[P, win]` | `int32` | `ND` | Yes |
| Attr | `win` | scalar | `int64` | - | Yes (`> 0`) |
| Attr | `stride` | scalar | `int64` | - | Yes (`> 0`) |
| Attr | `dilation` | scalar | `int64` | - | Yes (`> 0`) |

## Multi-Route Ascend C Architecture

All routes share a unified `KERNEL_TYPE_MIX_AIC_1_2` device entry point where each AIV worker computes its linear core identifier `linearAiv = get_block_idx() * 2 + get_subblockid()` and guards `linearAiv < activeAiv`, launched with `blockDim = (activeAiv + 1) >> 1`.

1. **`mix_cpy`** (`routeId = 1`): Single-block dual-AIV copy for compact contiguous non-overlapping fp32 windows (`dilation == 1`, `stride == win`, `yBytes <= 2048`, `iBytes <= 2048`). Subblock 0 streams `x -> out` while subblock 1 builds `index`.
2. **`mix_g2d_w4`** (`routeId = 2`): Single-block dual-AIV `vgather` fast path for `C == 2`, `win == 4`, `2 <= P <= 16`.
3. **`mix_g1d`** (`routeId = 3`): Single-block dual-AIV `vgather` fast path for `C == 1`, `P * win <= 64`, supporting arbitrary stride and dilation when input fits in 32 KB UB.
4. **`mix_sp8`** (`routeId = 4`): Single-block dual-AIV `vor` strided vector copy for sparse `C == 1`, `win == 8`, `stride > 8` (`stride % 8 == 0`), paired with logarithmic `vadds` index doubling.
5. **`contig_2stg`** (`routeId = 5`): Multi-AIV two-stage pipelined contiguous copy for large non-overlapping `C == 1` sequences (`P * win >= 8192`, multiple of 128).
6. **`hov32k_3s`** (`routeId = 6`): Multi-core 3-stage ring-buffered pipeline for 50%-overlap (`win == 2 * stride`) 32 KB segment workloads (`yBytes >= 1 MiB`), overlapping MTE2/V/MTE3 and distributing index emission across light lanes.
7. **`med64_4c`** (`routeId = 7`): Multi-AIV UB-resident half-overlap path for `win == 64`, `stride == 32`, `yBytes <= 512 KiB`, emitting strided even/odd windows directly from a single GM load.
8. **`ov4x_dbuf8`** (`routeId = 8`): Multi-core double-buffered 8-window tile pipeline for 4x-overlap workloads (`C == 1`, `win == 1024`, `stride == 256`, `yBytes >= 256 KiB`).
9. **`fb_f32` / `fb_f16`** (`routeId = 9, 10`): Generic multi-AIV fallback supporting arbitrary shapes, alignments, dilations, channels, and both `float32` and `float16`.

## Directory Layout

- `msopgen/sliding_window_gather_msopgen.json`: `msopgen` operator prototype specification
- `op_host/`: Direct-launch tiling struct, host validation/dispatch API, and `OpDef` registration
- `op_kernel/`: Modular Ascend C kernel units (`kunit_sw_*.h`) and entry dispatcher
- `opp/`: Self-contained CANN OPP host tiling/infer-shape, OPP kernel wrapper, and `aclnn` smoke test
- `examples/`: Standalone ACL sample executable
- `tests/`: Python reference `pytest` suite and C++ kernel unit test

## Build and Test

Run the Python unit test suite locally:

```bash
python3 -m pytest tests/test_sliding_window_gather.py -q
```

Build the standalone Ascend C library, example, and C++ unit test on an Ascend 910B/910_93 host:

```bash
cmake -B build -DSOC_VERSION=Ascend910B1
cmake --build build -j
```
