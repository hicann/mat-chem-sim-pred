# Box-projected MPC rollout

Fixed-iteration projected-gradient rollout, FP32; horizon <=32, state dimension <=8, control dimension <=4, and num_iters in 1..256. This is an approximate bounded optimizer, without convergence or hard-real-time guarantees.

The direct-launch C ABI `aclnnMpcBoxProjectedRollout` is separate from the packaged two-stage ACLNN interface `aclnnMpcBoxProjectedRolloutFused`. Both run the same Ascend C implementation. The direct caller is responsible for valid device allocations, dtype, layout, non-overlap and stream lifetime.

See [algorithm](docs/algorithm.md), [API](docs/api_reference.md), and [benchmark](docs/benchmark.md).

## Build and test

```bash
# From the repository root
op=time_series/mpc_box_projected_rollout_fused
bash build.sh --soc=Ascend910B1 "$op"
bash build.sh --package --package-require-all --soc=Ascend910B1 "$op"
cd "$op"
python -m pytest tests -q
python tests/validate_benchmark.py --build-dir "../../build/$op" --output /tmp/mpc_box_projected_rollout_fused.json
```

Device builds require CANN. The direct-launch benchmark additionally requires PyTorch and torch_npu. For the two-stage smoke test, install the custom package, source its environment, and point `OP_API` to the installed vendor's `op_api` directory. From this operator directory:

```bash
g++ -std=c++17 examples/test_aclnn_mpc_box_projected_rollout_fused.cpp \
  -I"$ASCEND_HOME_PATH/include" -I"$OP_API/include" -L"$OP_API/lib" \
  -L"$ASCEND_HOME_PATH/lib64" -lcust_opapi -lnnopbase -lascendcl -ldl -o /tmp/mpc_smoke
LD_LIBRARY_PATH="$OP_API/lib:$LD_LIBRARY_PATH" /tmp/mpc_smoke
```

## Prior measurement

Historical 950PR results: B4/H10/Nx2/Nu1/10 iterations, eager 5.554 ms versus fused 0.055 ms, max absolute error 5.96e-8. This is a host-synchronized operator benchmark, not a control-loop latency guarantee. See [benchmark details](docs/benchmark.md). These measurements do not describe the A2 build.
