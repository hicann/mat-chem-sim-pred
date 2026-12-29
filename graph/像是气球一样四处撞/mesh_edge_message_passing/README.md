<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# MeshEdgeMessagePassing (`graph/像是气球一样四处撞/mesh_edge_message_passing`)

## 功能说明

`MeshEdgeMessagePassing` 融合实现 MeshGraphNet / Graph Network Simulator 处理器中的一次「边特征更新 → 目标节点升序散射求和 → 节点特征更新（可选残差）」，用于非结构网格上的流场、气动、热管理与结构变形代理模型推理。

- **输入**：
  - `node[N, d_n]`：`float32`（`ND`），节点特征。
  - `edge_index[2, E]`：`int32`（`ND`），第 0 行为源节点 `src`，第 1 行为目标节点 `dst`。
  - `edge_attr[E, d_e]`：`float32`（`ND`），边特征。
  - `we[2*d_n + d_e, d_e]`、`be[d_e]`：`float32`（`ND`），边更新线性层权重与偏置。
  - `wn[d_n + d_e, d_n]`、`bn[d_n]`：`float32`（`ND`），节点更新线性层权重与偏置。
- **输出**：
  - `node_out[N, d_n]`：`float32`（`ND`），更新后的节点特征（孤立节点聚合量为全零）。
  - `edge_out[E, d_e]`：`float32`（`ND`），更新后的边特征。
- **属性**：
  - `act`（`int`，默认 `0`）：`0` 为 ReLU，`1` 为 tanh。
  - `residual`（`bool`，默认 `true`）：是否将节点增量与输入 `node` 做残差相加。

## 实现与优化要点

- **目标节点分片 + 严格边索引升序归约**：纯 AIV 核（`KERNEL_TYPE_AIV_ONLY`）按目标节点区间 `[n0, n1)`（16 节点 / 64 字节对齐）切分多核并行工作集，每个核严格按边索引 `e = 0 .. E - 1` 升序扫描归属入边，边拼接 `[h_src, h_dst, e_attr]` 保持在片上 UB 完成投影、激活与散射累加，无需跨核同步屏障，天然支持孤立节点、自环、重复边及非 8 倍数特征维度（如 `d_n=36, d_e=20`）。
- **片上权重常驻与大维分块回退**：当权重矩阵规模不超过 96 KiB 时一次性常驻 UB 消除重复 GM 读取；更大特征维度自动沿 `K` 维分块，保证任意 `d_n, d_e in [1, 256]` 均不溢出 UB。
- **稳定双曲正切实现**：对 `|x| > 1/32` 采用无溢出 `(1 - exp(-2|x|)) / (1 + exp(-2|x|))`，小幅值采用 5 阶泰勒展开，全浮点域满足 `<= 1e-5` 相对范数精度要求。

## 构建与验证

```bash
# 1. 仓库契约与独立 Python 参考测试（无需 CANN / NPU）
python3 -m pytest tests/ut graph/test_msopgen_contract.py graph/像是气球一样四处撞/mesh_edge_message_passing/tests -q

# 2. 常规构建与 CTest
MATCHEM_REQUIRE_CANN=1 bash build.sh graph/像是气球一样四处撞/mesh_edge_message_passing --soc=Ascend910B1 --test --ut=auto

# 3. OPP 打包与隔离实机冒烟验证
bash build.sh --package --package-require-all --framework=tf --soc=Ascend910B1 --package-out=/tmp/memp_opp graph/像是气球一样四处撞/mesh_edge_message_passing
bash scripts/verify_opp_package.sh /tmp/memp_opp /tmp/memp_install 0
```

## 实机验证回执（Ascend 910B3 / CANN 9.2.1）

| 检查项 | 结果 | 详情 |
| --- | --- | --- |
| 契约与参考单测 | `110 passed, 1 skipped` | `python3 -m pytest tests/ut graph/test_msopgen_contract.py graph/像是气球一样四处撞/mesh_edge_message_passing/tests -q` |
| 常规构建与直接示例 | `passed` | `MATCHEM_REQUIRE_CANN=1 bash build.sh graph/像是气球一样四处撞/mesh_edge_message_passing --soc=Ascend910B1 --test --ut=auto`；`test_aclnn_mesh_edge_message_passing` 通过 |
| OPP 产包 | `passed` | `mesh_edge_message_passing_custom_opp_ubuntu_aarch64.run`，`sha256=04ac4d9a912d1646abc588b69bcce492d36a7414d6296a7e018810b4743b57c9` |
| 隔离安装与 ACLNN 冒烟 | `install=passed, smoke=passed` | `verify_opp_package.sh` 在实机 NPU 上验证单边最小例、非对齐维度、多核 tanh/ReLU 与残差开关全部通过 |
