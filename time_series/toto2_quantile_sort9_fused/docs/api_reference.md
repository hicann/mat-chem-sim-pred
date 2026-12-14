# API reference — Toto2QuantileSort9Fused

## 公开符号

| 符号 | 说明 |
|------|------|
| OpDef（msopgen） | `Toto2QuantileSort9Fused` |
| 实验 Host | `aclnnToto2QuantileSort9` |
| Kernel | `toto2_quantile_sort9_kernel` |
| Tiling | `Toto2QuantileSort9Tiling { groups }` |

## C API

```cpp
#include "toto2_quantile_sort9_host.h"

int32_t aclnnToto2QuantileSort9(
    void* input, void* output, int64_t groups, void* stream);
```

| 参数 | 约束 |
|------|------|
| `input`,`output`,`stream` | 非空 |
| `groups` | `>0` 且 `≤ 2^31` |
| 布局 | 逻辑 `[9, groups]` FP32 ND；调用方保证长度 |

**Host 已检**：空指针、非正或过大 `groups`。
**Host 未检**：真实分配字节、dtype、连续性。

## Workspace

无独立 workspace / `GetWorkspaceSize`。迁仓后按 msopgen 补齐。

## SoC

原型 CMake / OpDef 默认：`ascend950pr_9579`。
