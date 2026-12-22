# `mamba2_ssd_chunk_scan_grad` (`aclnnMamba2SsdChunkScanGrad`)

## 1. Operation

The Mamba-2 SSD backward pass scans chunks in reverse order and recomputes intermediate states on chip.

This operator is excluded from the [default build](../../docs/zh/op_list.md). See the [reference implementation](reference/reference.py) and [benchmark](tests/benchmark_mamba2_ssd_chunk_scan_grad_aclnn.cpp) for the comparison with the Ascend C kernel (`max_abs_err < 1e-3`).

## 2. Recorded latency on Ascend 910B3 (40 AI Cores, `ai_core-ascend910b`)

Speedup is relative to the faster of Eager and TorchAir for each workload.

| Workload / Shape | PyTorch NPU Eager (ms) | TorchAir NPU Dynamo (ms) | Custom ACLNN (ms) | Speedup vs Min | Numerical Match |
|---|---:|---:|---:|---:|---:|
| `Mamba2-Grad Short (32, 512, 4, 32, 16)` | 0.1483 | 0.2909 | 0.0297 | **4.99x** | exact |
| `Mamba2-Grad Long (16, 1024, 8, 64, 16)` | 0.3650 | 0.4889 | 0.0353 | **10.34x** | exact |
| `Mamba2-Grad Ultra (8, 2048, 8, 64, 16)` | 0.3638 | 0.4831 | 0.0350 | **10.39x** | exact |
| `Mamba2-Grad HighHead (16, 512, 16, 64, 32)` | 0.3589 | 0.4827 | 0.0343 | **10.46x** | exact |
## 3. Reproducible Verification & Quality Gate
- **End-to-End Hardware Gate**: `bash tests/run_packaged_gate.sh /tmp/work_mamba2_ssd_chunk_scan_grad 0` (`=== ALL GATE CHECKS PASSED SUCCESSFULLY ===`)
- **C++ Host Numerical Verification**: Built into `tests/benchmark_mamba2_ssd_chunk_scan_grad_aclnn.cpp` and `examples/test_aclnn_mamba2_ssd_chunk_scan_grad.cpp`
- **Python Reference Unit Tests**: `python3 -m unittest discover -s tests -p "test_*.py" -v`
