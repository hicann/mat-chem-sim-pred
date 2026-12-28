<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# BucketPackMask — 变长序列分桶打包与掩码生成算子

## 概述

`BucketPackMask` 将拼接态变长序列 `seqs`（`[sumLen, C]`）与前缀和偏移 `offsets`（`[B + 1]`）按严格升序边界 `boundaries` 划分至紧凑非空桶，并一次输出打包张量 `packed`（`[G, cap, C]`）、有效行掩码 `mask`（`[G, cap]`）、反查首行索引 `inverse`（`[B]`）以及各桶实际容量 `caps`（`[G]`）。适用于 Chronos、TimesFM、Moirai 等时序基座模型与图网络动态组批入口。

## 核心实现特性

- **分层零浪费单核发射**：覆盖空批快路径、单桶恒等直拷、小规模 `vgather` 与直接 MTE2/MTE3 流水路径，以及 `K <= 4` 与 `K <= 16` 大规模多核并行路径。
- **FP32 / FP16 位精确搬运**：纯搬运不引入算术舍入，完整保留输入 `NaN`，并以 `pad_value` 严格填充未占用区域。
- **确定性顺序保证**：同桶内严格按原始序列索引升序首尾相接，超长或零长序列记 `inverse = -1` 且不污染任何桶容量。

## 构建与测试

```bash
bash build.sh --soc=Ascend910B1 --test time_series/mesugaki_Grok/bucket_pack_mask
python3 -m pytest -q time_series/mesugaki_Grok/bucket_pack_mask/tests/test_bucket_pack_mask.py
```

## 验证边界说明

- 本次提交通过了本地 CANN 9.0.0（`--soc=Ascend910B1`）编译、`examples/test_aclnn_bucket_pack_mask.cpp` 链接、Host 参数校验 CTest 以及纯 NumPy 参考单测。
- 核心设备内核来自第二届石油和化工行业人工智能创新大赛算子赛道在 Ascend 910B4（CANN 9.0.0）上通过全部官方精度与性能评测用例的获奖实现；当前仓库标准 OPP `.run` 安装与物理 NPU 冒烟待在 NPU 机器上补充执行。
