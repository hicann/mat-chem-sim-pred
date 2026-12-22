# `ets_holt_winters_damped_scan_fused`

64-wide Series-Major `[T, C]` UB ring-buffer Ascend C operator for **Damped Additive Holt-Winters `ETS(A, Ad, A)`** state-space seasonal filtering, multi-horizon damped forecast rollout, and innovation SSE on Ascend 910C (`Ascend910_9362`).

## Build & Verify

```bash
bash build.sh
pytest tests/test_ets_holt_winters_damped_scan_reference.py
python3 tests/validate_benchmark.py --build-dir build
```
