<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# sliding_window_gather

## 1. 功能与工业应用场景

`SlidingWindowGather` 面向工业时序预测、异常监测与在线滑动特征构造，沿时间维从输入序列 `x[N, C]` 按窗口长度 `win`、步长 `stride` 和空洞因子 `dilation` 批量提取滑动窗口张量 `out[P, win, C]`，并同步生成对应的源时间步索引 `index[P, win]`。

## 2. 数学定义与接口

给定输入 `x`（shape `[N, C]`，`float32` / `float16`）与正整数属性 `win`、`stride`、`dilation`：

$$\text{span} = (\text{win} - 1) \cdot \text{dilation} + 1, \quad P = \begin{cases} \lfloor (N - \text{span}) / \text{stride} \rfloor + 1, & N \ge \text{span} \\ 0, & N < \text{span} \end{cases}$$

$$\text{index}[p, j] = p \cdot \text{stride} + j \cdot \text{dilation}, \quad \text{out}[p, j, c] = x[\text{index}[p, j], c]$$

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `x` | `[N, C]` | `float32`, `float16` | `ND` | 输入多通道时间序列 |
| Attr | `win` | scalar | `int64` | — | 窗口长度（`> 0`） |
| Attr | `stride` | scalar | `int64` | — | 滑动步长（`> 0`） |
| Attr | `dilation` | scalar | `int64` | — | 空洞间隔（`> 0`） |
| Output | `out` | `[P, win, C]` | 同 `x` | `ND` | 提取后的窗口数据 |
| Output | `index` | `[P, win]` | `int32` | `ND` | 源时间步索引 |

**精度阈值与限制**：

- 数据搬运与索引生成均为精确逐元素操作，`out` 期望 `max_abs_err = 0`（`NaN` 透传），`index` 期望 `idx_diff_count = 0`。
- 维度受 32 位索引上限约束（`N, C, P, win, stride, dilation <= UINT32_MAX`），Host 侧采用 64 位安全算术防溢出。
- 支持芯片：`Ascend910B1` / `Ascend910B` 系列（910C / 950 尚未实机验证）。

## 3. NPU 实现策略

Host 侧通过 `swg_tiling::BuildLaunchPlan` 根据规模、重叠比例与对齐条件选择单 Die 核群方案，并与 OPP Tiling 共用同一套调度逻辑：

- 小规模场景采用 `KERNEL_TYPE_MIX_AIC_1_2` 单集群双子核并行（sub-block 0 搬运/向量 `vgather` 构造 `out`，sub-block 1 同步生成 `index`），覆盖连续小块、1D/2D `vgather` 与稀疏步长路径；
- 大规模场景采用纯 `KERNEL_TYPE_AIV_ONLY` 单 Die 核群，针对连续 1-Shot、2x 半重叠 32KiB 3-slot 循环流水、中等 `win=64` 双 DMA 写回以及 4x 重叠 8-Window 双缓冲分别提供专用向量引擎，并提供任意 shape 与 `float16` 通用兜底。

## 4. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_sliding_window_gather.py`（独立 NumPy 数学定义）。在仓根执行：

```bash
op=time_series/sliding_window_gather
soc=Ascend910B1
export MATCHEM_REQUIRE_CANN=1
bash build.sh --list
python3 -m pytest tests/ut -q
bash build.sh "$op" --soc="$soc" --test --ut=required -j4
(cd "$op" && python3 -m pytest tests -q)
work=$(mktemp -d)
bash build.sh --package --package-require-all --framework=tf --soc="$soc" --package-out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" 0
```

## 5. 验证记录

- 目标环境：Ascend 910B4（逻辑设备 `0`），CANN `9.2.2`，编译目标 `Ascend910B1`，Python `3.12.16` / `pytest 9.2.0` / `numpy 2.5.5`。
- 仓库契约与静态检查：`ruff check --isolated --select E9,F`、`python3 -m compileall -q`、`python3 -m pytest tests/ut -q`（`68 passed, 1 skipped`）全部通过。
- 常规构建与 CTest：`MATCHEM_REQUIRE_CANN=1 bash build.sh time_series/sliding_window_gather --soc=Ascend910B1 --test --ut=required -j4` 通过（`sliding_window_gather_ut` C++ GTest + `sliding_window_gather_reference` Python pytest，2/2 passed；单目录 pytest `15 passed`）。
- 严格 OPP 打包与实机 ACLNN 验证：`bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1` 生成 `sliding_window_gather_custom_opp_ubuntu_aarch64.run`（SHA-256 `cb5c4325b2e640fc6fbd3ae2ce735c6a23aa1fd8ad4b84a43f76e196d266b523`）；`bash scripts/verify_opp_package.sh ... 0` 在隔离安装目录链接 `libcust_opapi.so` 并执行 8 组 ACLNN 实机用例（覆盖 MIX 复制/1D/2D/稀疏路径与 AIV 非对齐/连续/4x 重叠路径），`install=passed`、`smoke=passed`，`max_abs_err = 0.0`、`idx_diff_count = 0`。
- 未测范围：`Ascend910C`、`Ascend950PR_9579` 及端到端性能加速比未在本次提交中声明。
