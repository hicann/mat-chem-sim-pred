# API reference

## Packaged ACLNN (Ascend 910B)

`MpcBoxProjectedRolloutFused` takes nine required ND FP32 tensors in the order below (`x0`, `u_init`, `a`, `b_mat`, `x_ref`, `q_diag`, `r_diag`, `u_min`, `u_max`), then required attributes `num_iters` (int) and `step_size` (float), and two ND FP32 outputs `u_opt`, `u0_cmd`. Shapes and attribute limits are shown below. `B` must be in `1..INT32_MAX`. Dimensions come from the input shapes, not additional attributes. Tiling validates the concrete dimensions and shared batch, horizon, state and control sizes. The caller must supply ordered box bounds.

Use `aclnnMpcBoxProjectedRolloutFusedGetWorkspaceSize` and then `aclnnMpcBoxProjectedRolloutFused` with the returned executor and workspace size. The kernel requests zero user workspace. See the [two-stage smoke test](../examples/test_aclnn_mpc_box_projected_rollout_fused.cpp).

## Experimental direct C ABI

```cpp
int32_t aclnnMpcBoxProjectedRollout(
    void* x0,        // [B, Nx] FP32
    void* uInit,     // [B, H, Nu] FP32
    void* A,         // [B, Nx, Nx] FP32
    void* BMat,      // [B, Nx, Nu] FP32
    void* xRef,      // [B, H, Nx] FP32
    void* qDiag,     // [Nx] FP32
    void* rDiag,     // [Nu] FP32
    void* uMin,      // [Nu] FP32
    void* uMax,      // [Nu] FP32
    void* uOpt,      // [B, H, Nu] FP32 out
    void* u0Cmd,     // [B, Nu] FP32 out
    int64_t batch,
    int64_t horizon, // 1..32
    int64_t nx,      // 1..8
    int64_t nu,      // 1..4
    int32_t num_iters,  // 1..256
    float step_size, // finite, >0
    void* stream);
```

Returns `ACL_SUCCESS` or `ACL_ERROR_INVALID_PARAM` before launch when gates fail.
Does not verify device allocation size, dtype, or layout.
