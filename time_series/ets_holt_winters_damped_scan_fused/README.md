# `ets_holt_winters_damped_scan_fused`

64-wide Series-Major `[T, C]` UB ring-buffer Ascend C operator for **Damped Additive Holt-Winters `ETS(A, Ad, A)`** state-space seasonal filtering, multi-horizon damped forecast rollout, and innovation SSE on Ascend 910C (`Ascend910_9362`).

## Build & Verify

```bash
# From the repository root
bash build.sh --soc=Ascend910C time_series/ets_holt_winters_damped_scan_fused
cd time_series/ets_holt_winters_damped_scan_fused
pytest tests/test_ets_holt_winters_damped_scan_reference.py
# Legacy benchmark: point BENCH_LIB_DIR to compatible *_kernel.so and *_host.so libraries.
python3 tests/validate_benchmark.py --build-dir "${BENCH_LIB_DIR:?set BENCH_LIB_DIR}"
```
