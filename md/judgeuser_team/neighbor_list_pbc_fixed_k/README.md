<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# neighbor_list_pbc_fixed_k

## 1. 功能与工业应用场景

`NeighborListPbcFixedK` 面向 MACE / MatterSim / SevenNet / CHGNet 等分子动力学周期性晶胞势函数推理，对批量坐标 `pos[B, N, 3]` 与晶胞基矢 `box[B, 3, 3]` 执行最小镜像距离计算（严格 `< r_cut`、剔除自环），按 `(dist, j)` 升序输出定长 `K` 个最近邻索引 `idx[B, N, K]`、距离 `dist[B, N, K]`（空槽为 `-1`、`+inf`）及有效邻居数 `num[B, N]`。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `pos`, `box` | `[B, N, 3]`, `[B, 3, 3]` | `float32` | `ND` | 笛卡尔坐标与行主序晶胞基矢 |
| Attr | `r_cut`, `K` | scalar | `float`, `int64` | — | 默认 `5.0`, `64`（`1 <= K <= 128`） |
| Output | `idx`, `dist`, `num` | `[B, N, K]`, `[B, N, K]`, `[B, N]` | `int32`, `float32`, `int32` | `ND` | 近邻索引、距离与有效数 |

精度要求：`idx`、`num` 逐位精确，`dist` 相对误差 `<= 1e-5`。支持芯片：`Ascend910B`。`op_kernel/` 完整保留赛题多 Regime（Tiny/Micro/Direct/CellLarge）内核，`opp/` 复用双浮点精确 `RunCellLargeFallback` 设备端实现（零额外 workspace）。

## 3. 验证命令

```bash
op=md/judgeuser_team/neighbor_list_pbc_fixed_k
soc=Ascend910B1
python3 -m pytest "$op/tests/test_neighbor_list_pbc_fixed_k.py" -q
cmake -S "$op" -B "build/$op" -DBUILD_TESTS=OFF && cmake --build "build/$op" -j4
work=$(mktemp -d)
bash scripts/package_opp.sh --soc="$soc" --require-all --framework=tf --out="$work/pkg" "$op"
bash scripts/verify_opp_package.sh "$work/pkg" "$work/install" 0
```

## 4. 验证结果与未测范围

- **验证环境**：Linux `aarch64` / Ascend 910B3（逻辑设备 `0`，编译目标 `--soc=Ascend910B1` / `dav-2201`）/ CANN `9.0.0` / GCC `9.4.0` / Python `3.11.4` / `pytest 8.3.2` / GTest `1.10.0`。
- **Python 参考测试**：`pytest md/judgeuser_team/neighbor_list_pbc_fixed_k/tests/test_neighbor_list_pbc_fixed_k.py -q` → **`15 passed`**。
- **ASC 直调编译与 CTest**：`libneighbor_list_pbc_fixed_k_kernel.so`（完整多 Regime 内核）与 `libneighbor_list_pbc_fixed_k_host.so` 编译链接通过，CTest **`2/2 passed`**（`neighbor_list_pbc_fixed_k_reference` + `neighbor_list_pbc_fixed_k_ut`）。
- **OPP 严格打包与实机烟测**：`neighbor_list_pbc_fixed_k_custom_opp_ubuntu_aarch64.run`（SHA-256: `5590d4f7d72eec8a48ecb41a2639ce32b16bb849209784ce68fdcf164b2439a1`），`scripts/verify_opp_package.sh` 结果 **`install=passed`、`smoke=passed`**（5 组 ACLNN 用例全过：`ortho_B2_N10_K8`、`exact_cutoff_and_tie`、`triclinic_B2_N16_K8`、`single_atom_empty`、`unaligned_N7_K1`，均 `idx_diff=0, num_diff=0, max_d=0`）。
- **未测范围**：`Ascend910C`、`Ascend950PR_9579` 未测；本 README 未报告性能加速比（OPP 入口复用 `NsNeighborListPbc::NsFallback::RunCellLargeFallback` 真实设备端实现）。
