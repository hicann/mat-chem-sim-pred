<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# edge_index_coalesce

## 1. 功能与工业应用场景

`EdgeIndexCoalesce` 面向 PyTorch Geometric / 分子图 / 网格图构建阶段的多重边去重合并：对输入有向边 `(src[E], dst[E])` 按 `(src * num_nodes + dst)` 字典序排序去重为 `(out_src[Kp], out_dst[Kp])`，对重复边的特征 `attr[E, D]` 求和归约到 `out_attr[Kp, D]`，并输出每条原边到去重边表的逆映射索引 `inverse[E]`。

## 2. 接口与精度要求

| 方向 | 名称 | Shape | Dtype | Format | 说明 |
|---|---|---|---|---|---|
| Input | `src`, `dst` | `[E]` | `int32` | `ND` | 源/目标节点索引 |
| Input | `attr` | `[E, D]` | `float32` | `ND` | 边特征矩阵 |
| Attr | `num_nodes`, `out_edges` | scalar | `int64` | — | 节点总数与去重后边数 `Kp` |
| Output | `out_src`, `out_dst` | `[Kp]` | `int32` | `ND` | 字典序升序去重后的边索引 |
| Output | `out_attr` | `[Kp, D]` | `float32` | `ND` | 重复边求和归约后的特征 |
| Output | `inverse` | `[E]` | `int32` | `ND` | 原边到去重边的映射下标 |

支持芯片：`Ascend910B1` / `Ascend910B` 系列。

## 3. 构建、测试与 OPP 验证

参考基准实现位于 `tests/test_edge_index_coalesce.py`。在仓根执行：

```bash
op=graph/edge_index_coalesce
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
- 常规构建与 CTest：`MATCHEM_REQUIRE_CANN=1 bash build.sh graph/edge_index_coalesce --soc=Ascend910B1 --test --ut=required -j4` 通过（2/2 CTest passed）。
- 严格 OPP 打包与实机 ACLNN 验证：`edge_index_coalesce_custom_opp_ubuntu_aarch64.run`（SHA-256 `99b9d6384971487021dbe5edfdef025b86d35f656aa2153a9e6b3d7d331d1ad7`），`verify_opp_package.sh ... 0` 执行 5 组实机用例（覆盖微规模 K=3、无重边 `d=8`、少量重边 `d=8`、成对重边 `d=16` 与通用回退路径），`install=passed`、`smoke=passed`（`PASS: all ACLNN output elements match`）。
- 未测范围：`Ascend910C`、`Ascend950PR_9579` 及端到端性能加速比未在本次提交中声明。
