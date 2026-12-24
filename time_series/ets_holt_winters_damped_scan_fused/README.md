# `ets_holt_winters_damped_scan_fused`

64-wide Series-Major `[T, C]` UB ring-buffer Ascend C operator for **Damped Additive Holt-Winters `ETS(A, Ad, A)`** state-space seasonal filtering, multi-horizon damped forecast rollout, and innovation SSE on Ascend 910C (`Ascend910_9362`).

## Build & Verify

```bash
# From the repository root
op=time_series/ets_holt_winters_damped_scan_fused
bash build.sh --build-only --soc=Ascend910C "$op"
python3 -m pytest -q "$op/tests/test_ets_holt_winters_damped_scan_reference.py"
# On an NPU with torch_npu; loads the kernel and host from build/$op/lib.
python3 "$op/tests/validate_benchmark.py" --build-dir "build/$op"
```
