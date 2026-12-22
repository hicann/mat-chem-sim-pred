# `quantile_huber_monotonic_rearrange_grad_fused`

Fused 64-wide Batch-SIMD Ascend C operator for **Chernozhukov Monotonic Non-Crossing Quantile Rearrangement**, asymmetric **Quantile-Huber (smoothed pinball) loss**, and **inverse-permutation analytical gradient routing** on Ascend 910C (`Ascend910_9362`).

## Build & Verify

```bash
# From the repository root
bash build.sh --soc=Ascend910C time_series/quantile_huber_monotonic_rearrange_grad_fused
cd time_series/quantile_huber_monotonic_rearrange_grad_fused
pytest tests/test_quantile_huber_monotonic_rearrange_grad_reference.py
# Legacy benchmark: point BENCH_LIB_DIR to compatible *_kernel.so and *_host.so libraries.
python3 tests/validate_benchmark.py --build-dir "${BENCH_LIB_DIR:?set BENCH_LIB_DIR}"
```
