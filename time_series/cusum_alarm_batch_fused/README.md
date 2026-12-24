# Batched two-sided CUSUM alarm

FP32 input [B,T], per-batch mean, drift and threshold; output positive and negative accumulators and alarm flags. Reset after alarm is optional. Each call starts at zero.

This is a review candidate using an experimental direct-launch C ABI, despite the aclnn-prefixed symbol name. It is not the standard two-stage aclTensor/workspace/executor ACLNN interface. The caller is responsible for valid device allocations, dtype, layout, non-overlap and stream lifetime. The separate `opp/` path uses `scripts/package_opp.sh` and msopgen for Ascend910B. Its two-stage ACLNN smoke test is `opp/test_aclnn_cusum_alarm_batch_fused.cpp`.

See [algorithm](docs/algorithm.md), [API](docs/api_reference.md), and [benchmark](docs/benchmark.md).

## Build and test

```bash
# From the repository root
op=time_series/cusum_alarm_batch_fused
bash build.sh --soc=Ascend950PR_9579 "$op"
cd "$op"
python -m pytest tests -q
python tests/validate_benchmark.py --build-dir "../../build/$op/$op" --output /tmp/cusum_alarm_batch_fused.json
```

When AscendC is absent CMake explicitly skips the device build. The NPU benchmark requires PyTorch and torch_npu.

## Prior measurement

Historical 950PR results (2026-10-28): B/T=16/128, 64/256, 256/512, 1024/1024; fused median 0.025/0.037/0.121/0.728 ms, eager median 9.146/17.505/36.361/73.561 ms. All four maximum absolute differences were zero. 16 device boundary cases passed. See [benchmark details](docs/benchmark.md). The migrated repository snapshot has not been rebuilt or measured on NPU.
