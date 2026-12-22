# Box-projected MPC rollout

Fixed-iteration projected-gradient rollout, FP32; horizon <=32, state dimension <=8, control dimension <=4, and num_iters in 1..256. This is an approximate bounded optimizer, without convergence or hard-real-time guarantees.

This is a review candidate using an experimental direct-launch C ABI, despite the aclnn-prefixed symbol name. It is not the standard two-stage aclTensor/workspace/executor ACLNN interface. The caller is responsible for valid device allocations, dtype, layout, non-overlap and stream lifetime. MPC does not yet provide an OpDef or msopgen registration.

See [algorithm](docs/algorithm.md), [API](docs/api_reference.md), and [benchmark](docs/benchmark.md).

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=ascend950pr_9579
cmake --build build -j 2
python -m pytest tests -q
python tests/validate_benchmark.py --build-dir build --output /tmp/mpc_box_projected_rollout_fused.json
```

When AscendC is absent CMake explicitly skips the device build. The NPU benchmark requires PyTorch and torch_npu.

## Prior measurement

Historical 950PR results: B4/H10/Nx2/Nu1/10 iterations, eager 5.554 ms versus fused 0.055 ms, max absolute error 5.96e-8. This is a host-synchronized operator benchmark, not a control-loop latency guarantee. See [benchmark details](docs/benchmark.md). The migrated repository snapshot has not been rebuilt or measured on NPU.
