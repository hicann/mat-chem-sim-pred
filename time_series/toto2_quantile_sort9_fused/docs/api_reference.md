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

原 direct 入口以 POD 传递 tiling，无独立 workspace。`scripts/package_opp.sh` 使用 `opp/` 中的 Ascend910B 包装器；安装后先调用 `aclnnToto2QuantileSort9FusedGetWorkspaceSize` 获取 executor 和所需字节数，再调用 `aclnnToto2QuantileSort9Fused`。示例见 [安装后对拍](../opp/test_aclnn_toto2_quantile_sort9_fused.cpp)。

## SoC

原型 CMake / OpDef 默认：`ascend950pr_9579`。
