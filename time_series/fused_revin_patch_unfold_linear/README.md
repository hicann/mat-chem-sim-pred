# `fused_revin_patch_unfold_linear` (`aclnnFusedRevinPatchUnfoldLinear`)

## 1. Operation

This operator normalizes the input with RevIN, extracts strided patches and projects them into the embedding space.

This operator is excluded from the [default build](../../docs/zh/op_list.md). See the [reference implementation](reference/reference.py) and [benchmark](tests/benchmark_fused_revin_patch_unfold_linear_aclnn.cpp) for the comparison with the Ascend C kernel (`max_abs_err < 1e-3`).

## 2. Recorded latency on Ascend 910B3 (40 AI Cores, `ai_core-ascend910b`)

Speedup is relative to the faster of Eager and TorchAir for each workload.

| Workload / Shape | PyTorch NPU Eager (ms) | TorchAir NPU Dynamo (ms) | Custom ACLNN (ms) | Speedup vs Min | Numerical Match |
|---|---:|---:|---:|---:|---:|
| `PatchTST-64 Standard (32, 32, 512)` | 0.1281 | 0.2783 | 0.0301 | **4.26x** | exact |
| `PatchTST-64 Long (32, 32, 1024)` | 0.1289 | 0.2741 | 0.0359 | **3.59x** | exact |
| `TimesFM-64 Ultra (16, 64, 2048)` | 0.1296 | 0.2832 | 0.0482 | **2.69x** | exact |
| `Moirai High-Variate (16, 128, 1024)` | 0.1357 | 0.2750 | 0.0485 | **2.80x** | exact |
## 3. Reproducible Verification & Quality Gate
- **End-to-End Hardware Gate**: `bash tests/run_packaged_gate.sh /tmp/work_fused_revin_patch_unfold_linear 0` (`=== ALL GATE CHECKS PASSED SUCCESSFULLY ===`)
- **C++ Host Numerical Verification**: Built into `tests/benchmark_fused_revin_patch_unfold_linear_aclnn.cpp` and `examples/test_aclnn_fused_revin_patch_unfold_linear.cpp`
- **Python Reference Unit Tests**: `python3 -m unittest discover -s tests -p "test_*.py" -v`
