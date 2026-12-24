# `hierarchical_forecast_mint_reconcile_fused`

16-wide batch-SIMD WLS/MinT hierarchical forecast reconciliation with UB-resident Cholesky warm-start and non-negative FISTA projection.

## Build

```bash
bash build.sh --build-only --soc=Ascend910B1 time_series/hierarchical_forecast_mint_reconcile_fused
```

## Test

```bash
python3 -m pytest -q time_series/hierarchical_forecast_mint_reconcile_fused/tests/test_hierarchical_forecast_mint_reconcile_reference.py
# From the repository root on an NPU with torch_npu; loads both libraries from build/$op/lib.
op=time_series/hierarchical_forecast_mint_reconcile_fused
python3 "$op/tests/validate_benchmark.py" --build-dir "build/$op"
```
