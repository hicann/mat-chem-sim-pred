# Benchmark Guide — `gated_deltanet_chunk_scan_fused`

## 1. Benchmark Command

```bash
# From the repository root, with compatible legacy *_kernel.so and *_host.so in BENCH_LIB_DIR
cd time_series/gated_deltanet_chunk_scan_fused
python3 tests/validate_benchmark.py \
    --build-dir "${BENCH_LIB_DIR:?set BENCH_LIB_DIR}" \
    --output /tmp/gated_deltanet_chunk_scan_benchmark.json
```

## 2. Timing Methodology & Workloads

- **Warmup / Repeat**: 5 warmup iterations + 15 timed iterations under `torch.inference_mode()` with `torch.npu.synchronize()` before and after each timed launch.
- **Baselines Compared**:
  1. `run_pytorch_reference`: Eager PyTorch step-by-step `matmul` + rank-1 state recurrence (`4 * L` kernel launches).
  2. `run_pytorch_strong`: Flattened `(B * H)` batched `torch.bmm` recurrence.
  3. `DirectGatedDeltanetChunkScan`: Single-launch Ascend C fused UB-resident matrix-memory scan.
- **Standard Configurations**:
  - `RegimeForecast_B8_H8_L128_D32` (`B=8, H=8, L=128, D=32`)
  - `SensorBackbone_B8_H8_L256_D64` (`B=8, H=8, L=256, D=64`)
  - `LongHorizon_B16_H8_L512_D64` (`B=16, H=8, L=512, D=64`)
  - `UltraContext_B8_H8_L1024_D64` (`B=8, H=8, L=1024, D=64`)
