<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# mesh_edge_message_passing

## 1. 功能与工业应用场景

`MeshEdgeMessagePassing` 面向 MeshGraphNets、流体/结构网格代理仿真及工业图神经网络，融合完成一轮完整的边更新、目标节点聚合与节点更新（含可选残差连接与 `ReLU`/`Tanh` 激活）：

$$e'_k = \sigma([h_{u_k}, h_{v_k}, e_k] W_e + b_e), \quad a_v = \sum_{k: v_k = v} e'_k, \quad h'_v = h_v \cdot \mathbb{I}_{\text{res}} + \sigma([h_v, a_v] W_n + b_n)$$

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `node` | `[N, dn]` | `float32` | `ND` | 节点特征 |
| Input | `edge_index` | `[2, E]` | `int32` | `ND` | `[src, dst]` 有向边索引 |
| Input | `edge_attr` | `[E, de]` | `float32` | `ND` | 边特征 |
| Input | `we`, `be` | `[2*dn+de, de]`, `[de]` | `float32` | `ND` | 边 MLP 权重与偏置 |
| Input | `wn`, `bn` | `[dn+de, dn]`, `[dn]` | `float32` | `ND` | 节点 MLP 权重与偏置 |
| Attr | `act`, `residual` | scalar | `int64`, `bool` | — | `act=0`: ReLU、`1`: Tanh；是否加残差 |
| Output | `node_out`, `edge_out` | `[N, dn]`, `[E, de]` | `float32` | `ND` | 更新后的节点与边特征 |

支持芯片：`Ascend910B1` / `Ascend910B` 系列。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_mesh_edge_message_passing.py`。在仓根执行：

```bash
op=graph/mesh_edge_message_passing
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
- 常规构建与 CTest：`MATCHEM_REQUIRE_CANN=1 bash build.sh graph/mesh_edge_message_passing --soc=Ascend910B1 --test --ut=required -j4` 通过（2/2 CTest passed）。
- 严格 OPP 打包与实机 ACLNN 验证：`mesh_edge_message_passing_custom_opp_ubuntu_aarch64.run`（SHA-256 `19623a20dcddb5798a60eb90a15f13a3c2e9022b846cfc79486b535fb10f4df3`），`verify_opp_package.sh ... 0` 执行 8 组实机用例（覆盖 `d=16` 微核/VCG/Cube、`d=32` Local、`d=64` DstLocal/Stream + `GetUserWorkspace`、`dn!=de` 通用核以及 ReLU/Tanh 与残差组合），`install=passed`、`smoke=passed`（`PASS: all ACLNN output elements match`）。
- 未测范围：`Ascend910C`、`Ascend950PR_9579` 及端到端性能加速比未在本次提交中声明。
