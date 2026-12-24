# `gated_deltanet_chunk_scan_fused`

Fused Ascend C operator and TorchAir custom-op / GE converter for **Gated DeltaNet** (Yang et al., ICLR 2025, *Gated Delta Networks: Improving Mamba2 with Delta Rule*), targeting regime-switching multivariate industrial time-series forecasting.

## Algorithmic Distinction vs `mamba2_ssd_chunk_scan`

Unlike Mamba-2 SSD (`S_t = alpha_t S_{t-1} + v_t k_t^T`), which applies only state-independent scalar decay and cannot selectively erase stale key-value associations during sudden regime transitions, **Gated DeltaNet** couples scalar forget gating `alpha_t` with **state-dependent Householder / Delta-rule erasure**:

1. Associative recall from matrix memory `S_{t-1}` (`[D, D]`): `pred_v = S_{t-1} k_t`
2. Delta prediction error & gated write vector: `u_t = beta_t * (v_t - pred_v)`
3. Gated rank-1 / Householder state update: `S_t = alpha_t * S_{t-1} + u_t k_t^T`
4. Query readout: `out_t = S_t q_t`

## NPU Key-Transposed UB Vectorization

Per `(b, h)` head, `S` (`[D, D]`, up to `64 x 64 = 16 KB`) is transposed once into key-major UB layout `S_by_k[j * D + i] = S[i, j]` (`D % 8 == 0`, so every column slice is 32-byte aligned). Recall, decay (`Muls` over all `D * D` elements in a single instruction), rank-1 update, and query readout execute as 100% SIMD Vector instructions while streaming `L` in tiles of `tileL = 32` (`66.25 KB` total UB).

## Build & Test

```bash
# From the repository root
bash build.sh --soc=Ascend910C time_series/gated_deltanet_chunk_scan_fused
export GATED_DELTANET_BUILD_DIR="$PWD/build/time_series/gated_deltanet_chunk_scan_fused"
cd time_series/gated_deltanet_chunk_scan_fused

# Run reference & TorchAir adapter unit tests
python3 -m pytest tests -q

# Load the direct Host API and kernel from the unified build's lib/ directory.
python3 tests/validate_benchmark.py --build-dir "$GATED_DELTANET_BUILD_DIR" --output /tmp/gated_deltanet_bench.json
```

Note: C++ GTest `tests/ut/` is omitted in favor of `examples/test_aclnn_gated_deltanet_chunk_scan.cpp` and `pytest` suites under `tests/`.
