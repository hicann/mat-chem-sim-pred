# Test Report — `gated_deltanet_chunk_scan_fused`

## 1. Local Verification Summary

- **Reference & Mathematical Invariants (`tests/test_gated_deltanet_reference.py`)**:
  - Exact 1-step associative recall ($\alpha=1, \beta=1, \|k\|_2=1 \implies o_t = v_t$) and exact Householder sign reflection ($\alpha=1, \beta=2, v_t=0 \implies o_t = -S_{t-1} k_t$): `max_abs_err <= 1e-6`, `nan_count = 0`, `mismatch_count = 0`.
  - Key-transposed vector layout (`S_by_k[j, i]`) equivalence vs canonical reference across `D in {8, 16, 24, 40, 64}` and non-multiples of `tileL=32` (`L in {1, 31, 32, 33, 65}`): `max_abs_err < 1e-6`.
  - Tile continuation (`[0:32]` + `[32:70]` vs `[0:70]`) and `(B, H)` head independence: `PASSED`.
  - Invalid parameter rejection (`D` unaligned, `D > 64`, `alpha <= 0`, `beta > 2`, `NaN`): `PASSED`.
- **TorchAir Custom-Op Contract (`tests/test_gated_deltanet_torchair.py`)**:
  - Verifies `matchem::gated_deltanet_scan`, `@register_fake`, and `register_fx_node_ge_converter`: `PASSED`.
- **Ascend NPU Device Execution (`tests/test_gated_deltanet_device_boundaries.py`)**:
  - Pending execution on Ascend NPU hardware (`SOC_VERSION=Ascend910_9362` / `Ascend910B1` / `Ascend950PR`).
