<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# revin_norm

## 1. 功能与工业应用场景

`RevINNorm`（Reversible Instance Normalization）面向工业多变量时序预测中应对非平稳漂移（distribution shift）的归一化层，沿时间维 `L` 对每个样本通道独立计算忽略 `NaN` 的均值 `mean[B, C]` 与标准差 `std_out[B, C]`，输出归一化序列 `y[B, L, C]`，并支持可选的逐通道仿射变换 `y * gamma + beta`。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `x` | `[B, L, C]` | `float32` | `ND` | 输入多通道时间序列（支持 `NaN` 缺失值） |
| Input | `gamma` | `[C]` | `float32` | `ND` | 仿射缩放参数（`affine=true` 时生效） |
| Input | `beta` | `[C]` | `float32` | `ND` | 仿射偏置参数（`affine=true` 时生效） |
| Attr | `eps` | scalar | `float` | — | 数值稳定项（`>= 0`） |
| Attr | `affine` | scalar | `bool` | — | 是否启用仿射变换 |
| Output | `y` | `[B, L, C]` | `float32` | `ND` | 归一化结果 |
| Output | `mean` | `[B, C]` | `float32` | `ND` | 逐样本通道时间均值 |
| Output | `std_out` | `[B, C]` | `float32` | `ND` | 逐样本通道时间标准差 |

精度阈值：`max_abs_err < 1e-4`、`max_rel_err < 1e-4`（`std == 0` 的有限点输出 `0`，`NaN` 原位透传）。支持芯片：`Ascend910B1` / `Ascend910B` 系列。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_revin_norm.py`。在仓根执行：

```bash
op=time_series/revin_norm
soc=Ascend910B1
export MATCHEM_REQUIRE_CANN=1
bash build.sh "$op" --soc="$soc" --test --ut=required -j4
(cd "$op" && python3 -m pytest tests -q)
work=$(mktemp -d)
bash build.sh --package --package-require-all --framework=tf --soc="$soc" --package-out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" 0
```

## 4. 验证记录

- 目标环境：Ascend 910B4（逻辑设备 `0`），CANN `9.2.2`，编译目标 `Ascend910B1`，Python `3.12.16` / `pytest 9.2.0` / `numpy 2.5.5`。
- 仓库契约与静态检查：`ruff check --isolated --select E9,F`、`python3 -m compileall -q`、`python3 -m pytest tests/ut -q` 全部通过。
- 常规构建与 CTest：`MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/revin_norm --soc=Ascend910B1 --test --ut=required -j4` 通过（`revin_norm_ut` C++ GTest + `revin_norm_reference` Python pytest 全部通过）。
- 严格 OPP 打包与实机 ACLNN 验证：`bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1` 生成 `revin_norm_custom_opp_ubuntu_aarch64.run`（SHA-256 `f38e4467037686a0d450f82e9cccad7c037fc7c892783d7d3969ba9aa869041a`）；`bash scripts/verify_opp_package.sh ... 0` 在隔离安装目录链接 `libcust_opapi.so` 并执行 ACLNN 实机校验（覆盖非仿射、仿射、非对齐与大通道路径），`install=passed`、`smoke=passed`（`PASS: all ACLNN output elements match`）。
- 未测范围：`Ascend910C`、`Ascend950PR_9579` 及端到端性能加速比未在本次提交中声明。
