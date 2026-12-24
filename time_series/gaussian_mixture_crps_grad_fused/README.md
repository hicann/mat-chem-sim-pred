# `gaussian_mixture_crps_grad_fused`

64-wide batch-SIMD closed-form Gaussian Mixture Continuous Ranked Probability Score (CRPS) with exact gradients over weights, means, and standard deviations.

## Build

```bash
bash build.sh --build-only --soc=Ascend910B1 time_series/gaussian_mixture_crps_grad_fused
```

## Test

```bash
python3 -m pytest -q time_series/gaussian_mixture_crps_grad_fused/tests/test_gaussian_mixture_crps_grad_reference.py
# From the repository root on an NPU with torch_npu; loads both libraries from build/$op/lib.
op=time_series/gaussian_mixture_crps_grad_fused
python3 "$op/tests/validate_benchmark.py" --build-dir "build/$op"
```
