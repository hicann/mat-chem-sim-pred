# `quantile_huber_monotonic_rearrange_grad_fused`

Fused 64-wide Batch-SIMD Ascend C operator for **Chernozhukov Monotonic Non-Crossing Quantile Rearrangement**, asymmetric **Quantile-Huber (smoothed pinball) loss**, and **inverse-permutation analytical gradient routing** on Ascend 910C (`Ascend910_9362`).

## Build & Verify

```bash
# From the repository root
op=time_series/quantile_huber_monotonic_rearrange_grad_fused
bash build.sh --build-only --soc=Ascend910C "$op"
python3 -m pytest -q "$op/tests/test_quantile_huber_monotonic_rearrange_grad_reference.py"
# On an NPU with torch_npu; loads the kernel and host from build/$op/lib.
python3 "$op/tests/validate_benchmark.py" --build-dir "build/$op"
```
