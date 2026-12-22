# `quantile_huber_monotonic_rearrange_grad_fused`

Fused 64-wide Batch-SIMD Ascend C operator for **Chernozhukov Monotonic Non-Crossing Quantile Rearrangement**, asymmetric **Quantile-Huber (smoothed pinball) loss**, and **inverse-permutation analytical gradient routing** on Ascend 910C (`Ascend910_9362`).

## Build & Verify

```bash
bash build.sh
pytest tests/test_quantile_huber_monotonic_rearrange_grad_reference.py
python3 tests/validate_benchmark.py --build-dir build
```
