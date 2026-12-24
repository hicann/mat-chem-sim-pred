# Benchmark Report — `moirai2_partial_rotary_qk_fused`

## Hardware & Verification Context

- **Measured Lab Device**: Huawei Ascend 910B3 (`node202`), FP32, warm synchronized timing
- **Original benchmark target**: `Ascend910_9362` (not the repository default)
- **Upstream Model**: Moirai 2.0-R-small (`SalesforceAIResearch/uni2ts`, commit `cfd46d4510ed8896f263116f32928eede05b0a75`, 11,387,208 parameters, 6 attention layers)

## Operator-Level Latency vs. Strongest TorchAir Graph (Ascend 910B3)

| Workload | Shape `(B, H, L, D, R)` | TorchAir Median (`ms`) | Fused Ascend C (`ms`) | Speedup vs. TorchAir | Max Abs Diff |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `Moirai2Small_B4_H6_L10_D64_R32` | `(4, 6, 10, 64, 32)` | `0.3742` | `0.0967` | **3.87x** | `0.0` |
| `Moirai2Batch_B32_H6_L10_D64_R32` | `(32, 6, 10, 64, 32)` | `0.4030` | `0.1097` | **3.67x** | `0.0` |
| `Moirai2Ctx512_B32_H6_L36_D64_R32` | `(32, 6, 36, 64, 32)` | `0.3823` | `0.1228` | **3.11x** | `0.0` |
| `Moirai2Ctx960_B32_H6_L64_D64_R32` | `(32, 6, 64, 64, 32)` | `0.4633` | `0.1425` | **3.25x** | `0.0` |

## End-to-End Moirai 2.0-R-small Full-Model Impact (6 Layers, ETTh1 L96/H64)

- **B4 Full Model**: `2.012 ms` (Standard TorchAir) -> `1.519 ms` (Custom TorchAir), **1.325x** end-to-end speedup, `0.0` max forecast diff.
- **B32 Full Model**: `2.480–2.511 ms` -> `1.911–1.930 ms`, **1.30x** end-to-end speedup (eliminating 126 decomposed `Index` / `StridedSliceD` / `GatherV2` / `ConcatV2D` kernels across 6 layers; device kernel sum reduced from `2607.6 us` to `1735.3 us`).

## Reproduction Command

```bash
# From the operator directory after the unified build described in README.md
python tests/validate_benchmark.py \
    --build-dir ../../build/time_series/moirai2_partial_rotary_qk_fused --enable-torchair \
    --output /tmp/moirai2_partial_rotary_qk_fused_benchmark.json
```
