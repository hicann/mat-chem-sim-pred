<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# QuantScaleCalib — 通道级整型量化标定与编码算子

## 概述

`QuantScaleCalib` 面向时序基座模型与工业软测量模型的端侧 INT8 部署，在设备端一次融合完成每通道缩放因子 `scale`（`[C]`，float32）、零点 `zp`（`[C]`，int32）标定以及输入张量 `x`（`[..., C]`，float32）的逐元素 INT8 量化编码 `q`（`[..., C]`，int8）。支持极值对称（`mode = 0`）、区间扩零非对称（`mode = 1`）、双侧线性插值分位数对称（`mode = 2`）以及幂次对称（`mode = 3`）四种标定模式，并内置 `NaN` 过滤、全 `NaN`/全零通道兜底与四舍六入五成双编码语义。

## 核心实现特性

- **片上软件 FP64 标定内核**：在设备端按 IEEE 754 `float64` 精度计算 `scale`、`zp` 与分位数插值，并按 `float32` 执行编码除法，消除主机回读与跨核零点偏移。
- **多形态分派**：覆盖小张量全驻留、小通道流式、宽通道单/双缓冲、跨行切分与零工作区多核归约路径，以及分位数模式的多趟精确选择。
- **动态 L2 写穿策略**：大张量编码写入自动启用 L2 写旁路，提升高带宽通道场景吞吐。

## 构建与测试

```bash
bash build.sh --soc=Ascend910B1 --test time_series/mesugaki_Grok/quant_scale_calib
python3 -m pytest -q time_series/mesugaki_Grok/quant_scale_calib/tests/test_quant_scale_calib.py
```

## 验证边界说明

- 本次提交通过了本地 CANN 9.0.0（`--soc=Ascend910B1`）编译、`examples/test_aclnn_quant_scale_calib.cpp` 链接、Host 参数校验 CTest 以及纯 NumPy 参考单测。
- 核心设备内核来自第二届石油和化工行业人工智能创新大赛算子赛道在 Ascend 910B4（CANN 9.0.0）上通过全部官方精度与性能评测用例的获奖实现；当前仓库标准 OPP `.run` 安装与物理 NPU 冒烟待在 NPU 机器上补充执行。
