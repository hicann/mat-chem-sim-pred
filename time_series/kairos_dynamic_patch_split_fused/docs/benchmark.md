# Benchmark Report — `kairos_dynamic_patch_split_fused`

## Hardware & Verification Context

- **Measured Lab Device**: Huawei Ascend 910B3 (`node202`), CANN 8.1.RC1, PyTorch 2.5 + `torch_npu`
- **Original benchmark target**: `Ascend910_9362` (not the repository default)
- **Upstream Model**: Official `mldi-lab/Kairos_50m` (`50,128,384` parameters, source commit `0322393840ccf6e2bfe9c663f9dcd088a5a7ee07`)

## Operator-Level & Complete-Model Results (Ascend 910B3)

### Standalone Operator Latency (`S = 128, E = 3`)

| Workload | Shape `(B, P_in -> P_out, S)` | Official Eager (`ms`) | Fused Ascend C (`ms`) | Speedup | Bitwise Exact |
| :--- | :--- | ---: | ---: | ---: | :---: |
| `Kairos50M_B4_P4` | `(4, 4 -> 6, 128)` | `11.2248` | `0.0947` | **118.54x** | Yes (`0.0`) |
| `Kairos50M_B16_P8` | `(16, 8 -> 12, 128)` | `11.45+` | `~0.10` | **>100x** | Yes (`0.0`) |

### Official 50.13M Checkpoint End-to-End Impact

| Scale | Patch Subpath (`ms`) | Complete Model (`ms`) | End-to-End Reduction | Bitwise Identical |
| :--- | ---: | ---: | ---: | :---: |
| `B4 / L512` | `47.170 -> 19.591` (**2.408x**) | `103.389 -> 77.626` | **-24.92%** | Yes |
| `B16 / L1024` | `51.451 -> 23.594` (**2.181x**) | `108.452 -> 80.542` | **-25.73%** | Yes |
| `B32 / L2048` | `70.038 -> 40.826` (**1.716x**) | `132.231 -> 102.037` | **-22.83%** | Yes |

## Reproduction Command

```bash
# From the operator directory after the unified build described in README.md
python tests/validate_benchmark.py \
    --build-dir ../../build/time_series/kairos_dynamic_patch_split_fused --enable-torchair \
    --output /tmp/kairos_dynamic_patch_split_fused_benchmark.json
```
