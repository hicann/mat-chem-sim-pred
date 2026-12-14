# Batched small-dimensional Kalman rollout

FP32, Dx<=4, Dz<=2, Du<=2; regularized innovation S+1e-6 I and Joseph covariance update. Inputs are finite and covariance matrices symmetric positive semidefinite.

This is a review candidate using an experimental direct-launch C ABI, despite the aclnn-prefixed symbol name. It is not the standard two-stage aclTensor/workspace/executor ACLNN interface. The caller is responsible for valid device allocations, dtype, layout, non-overlap and stream lifetime. OpDef/msopgen files are scaffolding and are not linked by this prototype CMake.

See [algorithm](docs/algorithm.md), [API](docs/api_reference.md), and [benchmark](docs/benchmark.md).

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=ascend950pr_9579
cmake --build build -j 2
python -m pytest tests -q
python tests/validate_benchmark.py --build-dir build --output /tmp/batched_kalman_filter_rollout_fused.json
```

When AscendC is absent CMake explicitly skips the device build. The NPU benchmark requires PyTorch and torch_npu.

## Prior measurement

Historical 950PR results (2026-10-28): four configurations had maximum absolute error <=2.75e-6 and fused medians 0.068-0.983 ms. Relative to PyTorch eager the speedup was 17.87-97.36x; linalg_inv fell back to CPU. Nine independent FP64 device checks passed. See [benchmark details](docs/benchmark.md). The migrated repository snapshot has not been rebuilt or measured on NPU.
