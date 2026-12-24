# Benchmark Report — `kairos_patch_metadata_expand_fused`

## Hardware & Verification Context

- **Measured Lab Device**: Huawei Ascend 910B3 (`node202`), CANN 8.1.RC1, PyTorch 2.5 + `torch_npu`
- **Original benchmark target**: `Ascend910_9362` (not the repository default)
- **Upstream Model**: Official `mldi-lab/Kairos_50m` (`50,128,384` parameters, source commit `0322393840ccf6e2bfe9c663f9dcd088a5a7ee07`)

## Two-Level Operator Total & Full-Model Results (Ascend 910B3)

| Scale | Two-Level Metadata Total (`ms`) | Operator Speedup | Complete Kairos-50M (`ms`) | Full-Model Reduction | Bitwise Equal |
| :--- | ---: | ---: | ---: | ---: | :---: |
| `B4 / L512` | `8.333 -> 0.304` | **27.42x** | `111.765 -> 100.763` | **-9.84%** | Yes (`0.0`) |
| `B16 / L1024` | `9.490 -> 0.315` | **30.10x** | `116.218 -> 105.125` | **-9.54%** | Yes (`0.0`) |
| `B32 / L2048` | `10.148 -> 0.324` | **31.37x** | `138.776 -> 124.751` | **-10.11%** | Yes (`0.0`) |

Note: Official PyTorch boolean-indexed metadata expansion triggers `aten.nonzero.default` dynamic-shape graph breaks under static TorchAir, making static eager the strongest standard framework baseline on NPU.

## Reproduction Command

```bash
# From the operator directory after the unified build described in README.md
python tests/validate_benchmark.py \
    --build-dir ../../build/time_series/kairos_patch_metadata_expand_fused --enable-torchair \
    --output /tmp/kairos_patch_metadata_expand_fused_benchmark.json
```
