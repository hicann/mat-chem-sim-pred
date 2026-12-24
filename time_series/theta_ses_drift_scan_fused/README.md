# `theta_ses_drift_scan_fused`

64-wide channel-SIMD damped Theta / SES-drift sequential scan kernel with Kahan-compensated in-sample MSE and multi-horizon forecast.

## Build

```bash
bash build.sh --build-only --soc=Ascend910B1 time_series/theta_ses_drift_scan_fused
```

## Test

```bash
python3 -m pytest -q time_series/theta_ses_drift_scan_fused/tests/test_theta_ses_drift_scan_reference.py
# From the repository root on an NPU with torch_npu; loads both libraries from build/$op/lib.
op=time_series/theta_ses_drift_scan_fused
python3 "$op/tests/validate_benchmark.py" --build-dir "build/$op"
```
