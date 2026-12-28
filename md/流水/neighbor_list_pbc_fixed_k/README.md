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

`NeighborListPbcFixedK` 面向分子动力学与机器学习势（DeepMD / MACE / NequIP / SchNet）的周期边界条件（PBC）定长近邻表构造，支持任意正交与三斜晶胞 `box[B, 3, 3]`，对每个原子按最小镜像约定（MIC）检索截断半径 `r_cut` 内的前 `K` 个最近邻，输出按距离升序排列的邻居索引 `idx[B, N, K]`、距离 `dist[B, N, K]`（空槽填 `-1` 与 `+inf`）及有效邻居数 `num[B, N]`。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `pos` | `[B, N, 3]` | `float32` | `ND` | 批量原子笛卡尔坐标 |
| Input | `box` | `[B, 3, 3]` | `float32` | `ND` | 批量晶胞矩阵（行向量为晶格基矢） |
| Attr | `r_cut` | scalar | `float` | — | 截断半径（`> 0`） |
| Attr | `k` | scalar | `int64` | — | 每原子固定近邻槽数（`1 <= k <= 128`） |
| Output | `idx` | `[B, N, k]` | `int32` | `ND` | 升序近邻原子索引（空槽 `-1`） |
| Output | `dist` | `[B, N, k]` | `float32` | `ND` | 升序近邻距离（空槽 `+inf`） |
| Output | `num` | `[B, N]` | `int32` | `ND` | 每原子截断后有效邻居数（`<= k`） |

精度阈值：`dist` 满足 `max_abs_err < 1e-3`，`idx` / `num` 严格一致（平局按原子编号升序打破）。支持芯片：`Ascend910B1` / `Ascend910B` 系列。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_neighbor_list_pbc_fixed_k.py`。在仓根执行：

```bash
op=md/neighbor_list_pbc_fixed_k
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
- 仓库契约与静态检查：`ruff check --isolated --select E9,F`、`python3 -m compileall -q`、`python3 -m pytest tests/ut -q`（`68 passed, 1 skipped`）全部通过。
- 常规构建与 CTest：`MATCHEM_REQUIRE_CANN=1 bash build.sh md/neighbor_list_pbc_fixed_k --soc=Ascend910B1 --test --ut=required -j4` 通过（2/2 CTest passed，单目录 pytest `5 passed`）。
- 严格 OPP 打包与实机 ACLNN 验证：`neighbor_list_pbc_fixed_k_custom_opp_ubuntu_aarch64.run`（SHA-256 `c802dec60c80d708e8c487014f24151b7cf408c0bfc65b5d574e1e5848b630ba`），`verify_opp_package.sh ... 0` 执行 5 组实机用例（覆盖单原子 Atom1、正交微批 MicroBatch、三斜晶胞 DirectTile、中等规模 MediumScan 及 `N=2100` SpatialGridEngine + `GetUserWorkspace` 路径），`install=passed`、`smoke=passed`（`PASS: all ACLNN output elements match`）。
- 未测范围：`Ascend910C`、`Ascend950PR_9579` 及端到端性能加速比未在本次提交中声明。
