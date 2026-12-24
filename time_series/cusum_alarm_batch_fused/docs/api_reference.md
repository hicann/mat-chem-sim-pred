# API reference — CusumAlarmBatchFused

## 公开符号（当前试点）

| 符号 | 说明 |
|------|------|
| OpDef 类名（msopgen） | `CusumAlarmBatchFused` |
| 实验 Host 入口 | `aclnnCusumAlarm` |
| Kernel 入口 | `cusum_alarm_kernel` |
| Tiling POD | `CusumAlarmTiling { batch_size, seq_len, reset_on_alarm }` |

## C API

```cpp
#include "cusum_alarm_host.h"

int32_t aclnnCusumAlarm(
    void* x, void* mu, void* driftK, void* thresholdH,
    void* sPos, void* sNeg, void* alarms,
    int64_t batch_size, int64_t seq_len, int32_t reset_on_alarm,
    void* stream);
```

| 参数 | 约束 |
|------|------|
| 全部 device 指针 | 非空；调用方保证 FP32、可读/可写长度足够、生命周期覆盖异步执行 |
| `batch_size`, `seq_len` | `> 0` 且 `<= INT32_MAX` |
| `reset_on_alarm` | 仅 `0` 或 `1` |
| `stream` | 非空 `aclrtStream` |

返回值：`ACL_SUCCESS` 或 `ACL_ERROR_INVALID_PARAM`（及底层 launch 非零码透传为 `int32_t`）。

**Host 已做检查**：空指针、非正或逾限 `B/T`、非法 reset。
**Host 未做检查**：真实分配字节数、dtype、连续 layout、指针别名、stream 生命周期。

## Workspace

原 direct 入口以 POD 传递 tiling，无独立 workspace。`scripts/package_opp.sh` 使用 `opp/` 中的 Ascend910B 包装器；安装后先调用 `aclnnCusumAlarmBatchFusedGetWorkspaceSize` 获取 executor 和所需字节数，再调用 `aclnnCusumAlarmBatchFused`。示例见 [安装后对拍](../opp/test_aclnn_cusum_alarm_batch_fused.cpp)。

## Shape / dtype / format

- dtype：`float32`
- format：逻辑 ND，`x/sPos/sNeg/alarms` 为 `[B,T]`，`mu/driftK/thresholdH` 为 `[B]`
- SoC（原型 CMake 默认）：`ascend950pr_9579`；OpDef 中亦登记该配置名，迁仓时按白名单调整

## 错误条件摘要

| 条件 | 预期 |
|------|------|
| 任一指针为空 | `ACL_ERROR_INVALID_PARAM` |
| `B<=0` 或 `T<=0` 或超出 int32 | `ACL_ERROR_INVALID_PARAM` |
| `reset_on_alarm` 非 0/1 | `ACL_ERROR_INVALID_PARAM` |
