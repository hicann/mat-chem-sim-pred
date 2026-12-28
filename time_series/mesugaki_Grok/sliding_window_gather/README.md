<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# SlidingWindowGather — 空洞滑动窗口批量切窗算子

## 概述

`SlidingWindowGather` 面向振动故障诊断与时序 PatchTST 批量切窗，按给定窗口长度 `win`、步长 `stride` 与空洞率 `dilation` 从输入长序列 `x`（`[N, C]`，float32）中物化窗口张量 `out`（`[P, win, C]`，float32）以及源序列下标 `index`（`[P, win]`，int32），其中有效跨度 `span = (win - 1) * dilation + 1`，窗口数 `P = floor((N - span) / stride) + 1`（`N < span` 时 `P = 0`）。

## 核心实现特性

- **多态分层调度**：覆盖空输出零成本返回、连续恒等直拷、微窗 `vgather`、32B 对齐 `vcopy` 复用与合并写入、`dilation = 1` 环形槽滚动缓存、`dilation = 2` 向量抽取复用以及通用分块回退路径。
- **动态 L2 写穿与约数对齐分核**：Host 侧按可用核心约数分配任务并在超 L2 负载时启用写旁路，减少小核抖动与 L2 逐出。
- **位精确搬运**：全程纯索引重排，无数值舍入，完整保留输入 `NaN`。

## 构建与测试

```bash
bash build.sh --soc=Ascend910B1 --test time_series/mesugaki_Grok/sliding_window_gather
python3 -m pytest -q time_series/mesugaki_Grok/sliding_window_gather/tests/test_sliding_window_gather.py
```

## 验证边界说明

- 本次提交通过了本地 CANN 9.0.0（`--soc=Ascend910B1`）编译、`examples/test_aclnn_sliding_window_gather.cpp` 链接、Host 参数校验 CTest 以及纯 NumPy 参考单测。
- 核心设备内核来自第二届石油和化工行业人工智能创新大赛算子赛道在 Ascend 910B4（CANN 9.0.0）上通过全部官方精度与性能评测用例的获奖实现；当前仓库标准 OPP `.run` 安装与物理 NPU 冒烟待在 NPU 机器上补充执行。
