# API reference — BatchedKalmanFilterRolloutFused

## 公开符号（当前试点）

| 符号 | 说明 |
|------|------|
| OpDef 类名（msopgen） | `BatchedKalmanFilterRolloutFused` |
| 实验 Host 入口 | `aclnnBatchedKalmanFilterRollout` |
| Kernel 入口 | `batched_kalman_filter_rollout_kernel` |
| Tiling POD | `BatchedKalmanFilterRolloutTiling { batch_size, seq_len, d_x, d_z, d_u }` |

## C API

```cpp
#include "batched_kalman_filter_rollout_host.h"

int32_t aclnnBatchedKalmanFilterRollout(
    void* z, void* u, void* x0, void* P0,
    void* FMat, void* BMat, void* HMat, void* QMat, void* RMat,
    void* xOut, void* POut,
    int64_t batch_size, int64_t seq_len,
    int64_t d_x, int64_t d_z, int64_t d_u,
    void* stream);
```

| 参数 | 约束 |
|------|------|
| `z,x0,P0,FMat,HMat,QMat,RMat,xOut,POut,stream` | 非空 |
| `u,BMat` | `d_u==0` 时可空；`d_u>0` 时必须非空 |
| `batch_size`,`seq_len` | `>0` 且 `<= INT32_MAX` |
| `d_x` | `1..4` |
| `d_z` | `1..2` |
| `d_u` | `0..2` |

返回值：`ACL_SUCCESS` 或 `ACL_ERROR_INVALID_PARAM`（及 launch 非零码透传）。

**Host 已做检查**：空指针组合、维上界、非正或逾限 `B/T`、`d_u>0` 时控制指针。
**Host 未做检查**：真实分配字节数、dtype、连续 layout、指针别名、stream 生命周期。

## Workspace

原 direct 入口以 POD 传递 tiling，无独立 workspace。`scripts/package_opp.sh` 使用 `opp/` 中的 Ascend910B 包装器；安装后先调用 `aclnnBatchedKalmanFilterRolloutFusedGetWorkspaceSize` 获取 executor 和所需字节数，再调用 `aclnnBatchedKalmanFilterRolloutFused`。示例见 [安装后对拍](../opp/test_aclnn_batched_kalman_filter_rollout_fused.cpp)。

## Shape / dtype / format

- dtype：`float32`
- format：逻辑 ND。输入为 `z[B,T,Dz]`、`u[B,T,Du]`、`x0[B,Dx]`、`P0[B,Dx,Dx]`、`FMat[Dx,Dx]`、`BMat[Dx,Du]`、`HMat[Dz,Dx]`、`QMat[Dx,Dx]`、`RMat[Dz,Dz]`；输出为 `xOut[B,T,Dx]`、`POut[B,T,Dx,Dx]`。
- SoC（原型默认）：`ascend950pr_9579`

## 错误条件摘要

| 条件 | 预期 |
|------|------|
| 必需指针为空 | `ACL_ERROR_INVALID_PARAM` |
| `Dx>4` / `Dz>2` / `Du>2` / `Du<0` | `ACL_ERROR_INVALID_PARAM` |
| `Du>0` 但 `u` 或 `BMat` 空 | `ACL_ERROR_INVALID_PARAM` |
| `B/T` 非法 | `ACL_ERROR_INVALID_PARAM` |
