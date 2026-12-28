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

`SlidingWindowGather` 面向高频振动监测、电力负荷/电价预测与产线工艺参数趋势分析中的滑动切窗预处理，从长序列 `x[N, C]` 中按窗口长度 `win`、步长 `stride` 与空洞率 `dilation` 提取全部窗口张量 `out[P, win, C]` 及原序列下标 `index[P, win]`（尾部不足一窗的数据丢弃）。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `x` | `[N, C]` | `float32` | `ND` | 长序列输入 |
| Attr | `win` | scalar | `int64` | — | 窗口长度，范围 `[1, 8192]`，默认 `1024` |
| Attr | `stride` | scalar | `int64` | — | 滑动步长，`>= 1`，默认 `256` |
| Attr | `dilation` | scalar | `int64` | — | 空洞率，范围 `[1, min(win, 64)]`，默认 `1` |
| Output | `out` | `[P, win, C]` | `float32` | `ND` | 窗口张量，`P = (N - ((win-1)*dilation + 1)) // stride + 1`（`N < span` 时 `P = 0`） |
| Output | `index` | `[P, win]` | `int32` | `ND` | 对应原序列行下标 |

精度要求：`out` 按位搬运（含 `NaN` 原样保留），`index` 逐位精确匹配。支持芯片：`Ascend910B`（已在 `Ascend910B4` 上用 `--soc=Ascend910B1` 验证）。

## 3. 目录说明

- `op_kernel/sliding_window_gather_kernel.cpp`：保留完整赛题多 Regime Ascend C 内核（含微核 `MIX_AIC_1_1` 连续/重叠/gather 专核、多核连续流、Slab 复用、RingBuf 与通用兜底 `NsSlidingWindowGather::RunGatherFallback`）。
- `op_host/`：`OpDef` 注册、64 位安全参数校验与 tiling/direct-launch 封装。
- `opp/`：自定义 OPP 打包适配层（复用 `NsSlidingWindowGather::RunGatherFallback` 真实设备端实现，零占位内核；注意 `competition` 分支嵌套队伍目录，需通过 `scripts/package_opp.sh` 指定完整路径打包）。
- `reference/reference.py`：独立 NumPy 参考实现；`tests/test_sliding_window_gather.py` 覆盖手算样例、空洞、空输出 `P=0`、NaN 透传与 15 组规格样例；`tests/ut/op_kernel/test_sliding_window_gather.cpp` 为 GTest tiling 单测。

## 4. 构建与验证命令

因 `competition` 分支目录为 `time_series/judgeuser_team/sliding_window_gather`（嵌套队伍名目录，`build.sh --list` 只扫描一层），请按完整路径直接构建与打包：

```bash
op=time_series/judgeuser_team/sliding_window_gather
soc=Ascend910B1
python3 -m pytest "$op/tests/test_sliding_window_gather.py" -q
cmake -S "$op" -B "build/$op" -DSOC_VERSION="$soc" -DBUILD_TESTS=OFF && cmake --build "build/$op" -j4
work=$(mktemp -d)
bash scripts/package_opp.sh --soc="$soc" --require-all --framework=tf --out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" 0
```

## 5. 验证结果与未测范围

- **验证环境**：Linux `aarch64` / Ascend 910B3（逻辑设备 `0`，编译目标 `--soc=Ascend910B1` / `dav-2201`）/ CANN `9.0.0` / GCC `9.4.0` / Python `3.11.4` / `pytest 8.3.2` / GTest `1.10.0`（另曾于 Ascend 910B4 完成首次验证）。
- **Python 参考测试**：`pytest time_series/judgeuser_team/sliding_window_gather/tests/test_sliding_window_gather.py -q` → **`17 passed`**。
- **ASC 直调编译与 CTest**：`cmake -S time_series/judgeuser_team/sliding_window_gather -B build_direct -DSOC_VERSION=Ascend910B1 -DBUILD_TESTS=ON && cmake --build build_direct -j4 && ctest --output-on-failure` → `libsliding_window_gather_kernel.so`（完整多 Regime 内核）与 `libsliding_window_gather_host.so` 编译链接通过，CTest **`2/2 passed`**（`sliding_window_gather_reference` + `sliding_window_gather_ut`）。
- **OPP 严格打包与实机烟测**：`sliding_window_gather_custom_opp_ubuntu_aarch64.run`（SHA-256: `3964ff33219d080a86afed4bbedd4918b799de1a88b861a6a17a2c7d7a4dd43a`），`scripts/verify_opp_package.sh` 结果 **`install=passed`、`smoke=passed`**（6 组 ACLNN 用例全过：基础、空洞、非对齐 `C=13`、NaN 透传、空输出 `P=0`、大窗口，均 `mismatch=0, idx_diff=0`）。
- **未测范围**：`Ascend910C`、`Ascend950PR_9579` 未测；本 README 未报告性能加速比（完整赛题内核原样保留于 `op_kernel/sliding_window_gather_kernel.cpp`，OPP 入口复用 `NsSlidingWindowGather::RunGatherFallback` 真实设备端实现）。
