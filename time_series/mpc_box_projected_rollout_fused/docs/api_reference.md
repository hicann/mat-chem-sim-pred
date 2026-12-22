# API reference (experimental C ABI)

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
