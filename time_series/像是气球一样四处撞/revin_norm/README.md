<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# revin_norm（RevinNorm）

面向 Chronos、Moirai、MOMENT 等时序基座模型的可逆实例归一化（Reversible Instance Normalization）算子。对每个样本的每条通道沿时间轴 `L` 计算总体均值与标准差（忽略 `NaN`），完成归一化与可选仿射变换，并同步导出统计量供输出侧反归一化还原。

## 算子接口

| 类型 | 名称 | 必需 | 形状 | dtype | 格式 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| 输入 | `x` | 是 | `[B, L, C]` | `float32` | `ND` | 输入时间序列，允许含 `NaN`，`B <= 8192`、`L in [1, 4096]`、`C <= 64` |
| 输入 | `gamma` | 否 | `[C]` | `float32` | `ND` | 仿射缩放，`affine = true` 时必需 |
| 输入 | `beta` | 否 | `[C]` | `float32` | `ND` | 仿射平移，`affine = true` 时必需 |
| 输出 | `y` | 是 | `[B, L, C]` | `float32` | `ND` | 归一化结果，`NaN` 位置保持 `NaN` |
| 输出 | `mean` | 是 | `[B, C]` | `float32` | `ND` | 时间轴均值 |
| 输出 | `std` | 是 | `[B, C]` | `float32` | `ND` | 时间轴总体标准差 |
| 属性 | `eps` | 否 | 标量 | `float` | — | 数值稳定项，默认 `1e-5` |
| 属性 | `affine` | 否 | 标量 | `bool` | — | 是否启用仿射变换，默认 `false` |

语义约定：

- 统计量仅对非 `NaN` 元素求总体均值与标准差；整通道全为 `NaN` 时输出 `mean = NaN`、`std = NaN`、`y = NaN`。
- 当标准差为 `0`（含常数序列、单点 `L = 1` 或有效长度为 `1`）时，非 `NaN` 位置归一化结果严格为 `0`（启用仿射时再乘 `gamma` 加 `beta` 即输出 `beta`），避免 `x / eps` 数值爆炸。

## 核内实现

纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`），Host 侧按形状分档：

- **`Len1` 路径**：针对 `L = 1` 单点序列按 `B * C` 多核并行处理 `NaN`、零方差保护及仿射平移。
- **`ContigC1` 路径**：针对 `C = 1` 连续序列采用 Kahan 补偿双遍归约、硬件 `vsqrt` 牛顿精化与向量化 `vadds`/`vmuls` 归一化。
- **`WideC64` 路径**：针对 `C = 64` 宽通道直接沿 64 通道 SIMD 向量寄存器完成 `vcmp_eq`/`vsel`/`vadd`/`vmla`/`vsqrt` 三遍流水，无需转置。
- **`General` 路径**：覆盖任意通道数与序列长度，小批次驻留 UB 一次加载，超长序列分块流式计算。

## 构建与验证

```bash
# 1. 仓库契约与 Python 参考测试（无需 CANN / NPU）
python3 -m pytest tests/ut time_series/像是气球一样四处撞/revin_norm/tests -q

# 2. 常规构建与 CTest（需 CANN）
MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/像是气球一样四处撞/revin_norm --soc=Ascend910B1 --test --ut=auto

# 3. OPP 打包、安装与实机冒烟验证
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/revin_opp time_series/像是气球一样四处撞/revin_norm
bash scripts/verify_opp_package.sh /tmp/revin_opp /tmp/revin_install 0
```

## 验证记录

验证环境：Ascend 910B3（`aarch64`，CANN `9.2.1`，`--soc=Ascend910B1`）。

- Python 仓库契约与独立参考测试：`python3 -m pytest tests/ut time_series/像是气球一样四处撞/revin_norm/tests -q` → `73 passed, 1 skipped`。
- 常规构建与直接示例：`MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/像是气球一样四处撞/revin_norm --soc=Ascend910B1 --test --ut=auto` 通过，`test_aclnn_revin_norm 0` 实机运行通过。
- OPP 产包与隔离实机冒烟：`revin_norm_custom_opp_ubuntu_aarch64.run`（`sha256: 5c3c0063db655673491daa3ad3efe1b24883fd5fa86ac4780b2197e254292836`），`install=passed`，`smoke=passed`（`PASS: all ACLNN output elements match`）。
