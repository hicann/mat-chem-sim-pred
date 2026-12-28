# sgemm_fp16_cube

## Overview

`sgemm_fp16_cube` implements batched single-precision matrix multiplication (`C = op(A) @ op(B)`) on Ascend NPU using FP16-split Cube-emulated accumulation together with shape-specialized Cube and AIV execution paths.

For compute-intensive large matrices, the operator runs a fused MIX (`KERNEL_TYPE_MIX_AIC_1_2`) Dekker-style FP16 split pipeline:

1. Vector cores dynamically probe operand exponent ranges, apply power-of-two pre-scaling (`2^s_a`, `2^s_b`) when needed to stay within FP16 normal range, and decompose each FP32 tile into `(hi, lo)` FP16 pairs (`hi = fp16(x)`, `lo = fp16(x - fp32(hi))`).
2. Cube cores stream double-buffered L1/L0 tiles and accumulate the three leading products `a_hi @ b_hi + a_hi @ b_lo + a_lo @ b_hi` in FP32 accumulators.
3. Vector cores apply the inverse scaling factor `2^-(s_a + s_b)` when pre-scaling is active.

Additional specialized routes cover tiny scalar cases, micro one-shot Cube tiles, 4-stage K-swizzled L1-resident Cube tiles, wave-flipped dual-N reuse tiles, atomic split-K reduction, slim right-hand-side (`N < 16`) vector-padded Cube tiles, K=1 outer products, and a universal AIV fallback supporting arbitrary dimensions and transpose combinations.

## Tensor Contract

| Role | Name | Dtype | Format | Shape |
| --- | --- | --- | --- | --- |
| Input | `a` | `float32` | `ND` | `(..., M, K)` if `transpose_a == false`, `(..., K, M)` if `transpose_a == true` |
| Input | `b` | `float32` | `ND` | `(..., K, N)` if `transpose_b == false`, `(..., N, K)` if `transpose_b == true` |
| Output | `c` | `float32` | `ND` | `(..., M, N)` |

### Attributes

| Name | Type | Description |
| --- | --- | --- |
| `s_a` | `int` | Binary exponent pre-scale shift applied to `a` before FP16 split (typically `11`, or `0` to disable). |
| `s_b` | `int` | Binary exponent pre-scale shift applied to `b` before FP16 split (typically `11`, or `0` to disable). |
| `transpose_a` | `bool` | Whether the last two axes of `a` are transposed before multiplication. |
| `transpose_b` | `bool` | Whether the last two axes of `b` are transposed before multiplication. |

## Build & Verification

### Standalone CMake Build

```bash
cmake -S pde/sgemm_fp16_cube -B build_sgemm -DSOC_VERSION=Ascend910B1 -DBUILD_TESTS=ON
cmake --build build_sgemm -j
```

### CANN Custom OPP Packaging

```bash
bash scripts/package_opp.sh --soc=Ascend910B1 pde/sgemm_fp16_cube
```

### Reference Verification

```bash
python3 -m pytest pde/sgemm_fp16_cube/tests/test_sgemm_fp16_cube.py -q
```
