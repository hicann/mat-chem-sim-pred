<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# RevInNorm — 时序可逆实例归一化算子

## 概述

`RevInNorm` 实现时序基座模型（Chronos-2、Moirai、MOMENT 等）输入层的可逆实例归一化（Reversible Instance Normalization）。算子沿时间轴 `L` 对每个样本与通道独立计算 NaN 感知均值与总体标准差，完成归一化与可选仿射变换，并同步导出前向统计量 `mean` 与 `std` 供上游精确反归一化还原。

## 数学定义

对输入 `x`（形状 `[B, L, C]`，float32）：

```text
mean[b, c] = (1 / L_eff) * sum_{t valid} x[b, t, c]
std[b, c]  = sqrt((1 / L_eff) * sum_{t valid} (x[b, t, c] - mean[b, c])^2)
y[b, t, c] = (x[b, t, c] - mean[b, c]) / (std[b, c] + eps)    (std == 0 且非 NaN 位置输出 0)
```

当 `affine = true` 时额外施加 `y = y * gamma + beta`；输入 `NaN` 不参与统计且在输出中保持 `NaN`。

## 核心实现特性

- **多形态专用内核分派**：覆盖 `L = 1`、极小尺寸寄存器级归约、`L = 3, C = 2` `vnchwconv` 向量化、`C = 1, L = 512` 零溢出单趟、2 的幂通道 UB 常驻、大 `L` 通道 `C = 64` 硬件 FFTS `MIX_AIC_1_2` 分片归约与通用双缓冲两趟流式兜底。
- **双编译单元隔离**：`op_kernel/revin_norm_kernel.cpp`（纯 `AIV_ONLY`）与 `op_kernel/revin_norm_mix_kernel.cpp`（`MIX_AIC_1_2`）分离编译，由 `ascendc_library` 自动打包并生成双句柄注册。
- **动态 L2 Cache 调控**：Host 侧查询设备 L2 容量，在大吞吐写入路径按需启用非缓存写策略避免 L2 抖动。

## 构建与测试

```bash
bash build.sh --soc=Ascend910B1 --test time_series/mesugaki_Grok/revin_norm
python3 -m pytest -q time_series/mesugaki_Grok/revin_norm/tests/test_revin_norm.py
```

## 验证边界说明

- 本次提交通过了本地 CANN 9.0.0（`--soc=Ascend910B1`）编译、`examples/test_aclnn_revin_norm.cpp` 链接、Host 参数校验 CTest 以及纯 NumPy 参考单测。
- 核心设备内核来自第二届石油和化工行业人工智能创新大赛算子赛道在 Ascend 910B4（CANN 9.0.0）上通过全部官方精度与性能评测用例的获奖实现；当前仓库标准 OPP `.run` 安装与物理 NPU 冒烟待在 NPU 机器上补充执行。
