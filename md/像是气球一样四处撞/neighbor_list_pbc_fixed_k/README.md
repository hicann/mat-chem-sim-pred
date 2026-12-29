<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# neighbor_list_pbc_fixed_k（NeighborListPbcFixedK）

面向 MACE-MP-0、MatterSim、SevenNet、CHGNet 等机器学习势函数的设备侧周期性边界条件（PBC）定长 `K` 最近邻建表算子。

## 算子接口

| 类型 | 名称 | 必需 | 形状 | dtype | 格式 | 说明 |
| --- | --- | --- | --- | --- | --- | --- |
| 输入 | `pos` | 是 | `[B, N, 3]` | `float32` | `ND` | 笛卡尔原子坐标（Å） |
| 输入 | `box` | 是 | `[B, 3, 3]` | `float32` | `ND` | 晶胞基矢矩阵（行主序） |
| 输出 | `idx` | 是 | `[B, N, K]` | `int32` | `ND` | 按 `(dist, j)` 升序排列的邻居索引，空槽为 `-1` |
| 输出 | `dist` | 是 | `[B, N, K]` | `float32` | `ND` | 最小镜像距离，空槽为 `+inf` |
| 输出 | `num` | 是 | `[B, N]` | `int32` | `ND` | 每个原子的有效邻居数（`<= K`） |
| 属性 | `r_cut` | 否 | 标量 | `float` | — | 截断半径 `[3.0, 8.0]`，默认 `5.0` |
| 属性 | `k` | 否 | 标量 | `int` | — | 定长槽位容量 `[1, 128]`，默认 `64` |

## 核内实现

- 纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`），双路径路由：
  - `kPathSmallResident`（`N <= 512`）：分数坐标整批驻留 UB，零 workspace，跨批多核并行。
  - `kPathCellList`（`N > 512`）：基于晶胞面间距自动划分空间网格（cell list）构建 `O(N)` 邻居索引并在周期邻胞内做无重复枚举搜索，支持正交与三斜晶胞及 `N = 10^5` 规模。
- 严格实现单次四舍六入五成双最小镜像折回、剔除自环、严格 `< r_cut` 过滤、按 `(dist, j)` 升序 Top-K 维护与 `(-1, +inf)` 空槽填充。

## 构建与验证

```bash
python3 -m pytest tests/ut md/像是气球一样四处撞/neighbor_list_pbc_fixed_k/tests -q
MATCHEM_REQUIRE_CANN=1 bash build.sh md/像是气球一样四处撞/neighbor_list_pbc_fixed_k --soc=Ascend910B1 --test --ut=auto
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/nl_opp md/像是气球一样四处撞/neighbor_list_pbc_fixed_k
bash scripts/verify_opp_package.sh /tmp/nl_opp /tmp/nl_install 0
```

## 验证记录

实机验证环境：Ascend 910B3（`npu-pool`，CANN `9.2.1`）。

- 参考实现与契约单测：`python3 -m pytest tests/ut md/像是气球一样四处撞/neighbor_list_pbc_fixed_k/tests -q` -> **71 passed, 1 skipped**
- 常规构建与直调示例：`MATCHEM_REQUIRE_CANN=1 bash build.sh md/像是气球一样四处撞/neighbor_list_pbc_fixed_k --soc=Ascend910B1 --test --ut=auto` & `test_aclnn_neighbor_list_pbc_fixed_k` -> **passed**
- OPP 打包：`neighbor_list_pbc_fixed_k_custom_opp_ubuntu_aarch64.run`（`sha256=1dd1b428e1998ecc218ff7eb76d6558d786acd55a9f4c288ce3622c988a113ae`）
- 隔离安装与 ACLNN 冒烟：`verify_opp_package.sh` -> **install=passed, smoke=passed**（覆盖 `pbc_tie_boundary`、`single_atom`、`cell_list_triclinic_600` 及非法参数拒绝）
