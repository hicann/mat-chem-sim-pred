# Fixed nine-quantile sorting

Sort finite FP32 values on axis 0 of contiguous [9, groups]; groups>0. NaN, Inf and signed-zero ordering are outside the contract.

This is a review candidate using an experimental direct-launch C ABI, despite the aclnn-prefixed symbol name. It is not the standard two-stage aclTensor/workspace/executor ACLNN interface. The caller is responsible for valid device allocations, dtype, layout, non-overlap and stream lifetime. The separate `opp/` path uses `scripts/package_opp.sh` and msopgen for Ascend910B. Its two-stage ACLNN smoke test is `opp/test_aclnn_toto2_quantile_sort9_fused.cpp`.

See [algorithm](docs/algorithm.md), [API](docs/api_reference.md), and [benchmark](docs/benchmark.md).

## Build and test

```bash
# From the repository root
op=time_series/toto2_quantile_sort9_fused
bash build.sh --soc=Ascend950PR_9579 "$op"
cd "$op"
python -m pytest tests -q
python tests/validate_benchmark.py --build-dir "../../build/$op/$op" --output /tmp/toto2_quantile_sort9_fused.json
```

When AscendC is absent CMake explicitly skips the device build. The NPU benchmark requires PyTorch and torch_npu.

## Prior measurement

Historical 950PR results (2026-10-28): groups 2688/393216/3833856, fused medians 0.022/0.410/4.124 ms, eager 0.062/1.112/10.806 ms; results were bitwise equal. The fused benchmark reused its output buffer. Ten device boundary cases passed. See [benchmark details](docs/benchmark.md). The migrated repository snapshot has not been rebuilt or measured on NPU.
