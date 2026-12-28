<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->
# MattergenReorderSymmetricEdges

该算子面向 MatterGen 使用的 GemNet 分子图构造，用于对称边重排及边属性展开，为后续三元组构造和消息传递提供确定性的图输入。

## 公开契约

`OpType = MattergenReorderSymmetricEdges`。输入保持原五输入：

| 输入 | dtype | shape |
| --- | --- | --- |
| `edge_index` | int64 | `[2,E]` |
| `cell_offsets` | float32 | `[E,3]` |
| `neighbors` | int64 | `[B]`，非负且总和为 `E` |
| `edge_dist` | float32 | `[E]` |
| `edge_vector` | float32 | `[E,3]` |

唯一属性 `edge_capacity: int`，记为 `C`。输出依次为 `edge_index_out[2,C]`、`cell_offsets_out[C,3]`、`neighbors_new[B]`、`edge_dist_out[C]`、`edge_vector_out[C,3]` 和 `num_edges_out[1]`（int64）。`num_edges_out` 是实际有向边数，不是代表边数。

每个 image 保留 `src<dst`，以及 `src==dst` 且 cell offset 字典序为负的边；输出按 image 排列为 `[forward representatives..., counter edges...]`。有效前缀及符号取反（含 signed zero）与独立 golden bit-exact。`edge_index_out` 第二行的列步长始终是 `C`。

`C < num_edges_out` 时容量不足：设备 write 阶段不写四个容量输出，整个输出必须视为无效；计数仍用于区分所需大小。中间 `pos/image/kept_per_image`、两个阶段自己的 workspace 全部位于公开 workspace，区域按 64B 对齐。prep/write 在同一 stream 顺序执行。查询和执行重新计算同一布局；null workspace、短 workspace、空 executor/stream、错误 shape/dtype 均失败，失败路径释放临时 tensor/executor。

当前只支持 eager ACLNN 两阶段路径。公开图模式没有实现，公开 OpDef 的 tiling 明确返回 `GRAPH_FAILED`，不会用部分结果冒充成功。维度、image 数和容量上限为 `INT32_MAX`。

## ACLNN API

仅导出以下两个符号，prep/write 的生成接口均为内部实现：

```cpp
aclnnMattergenReorderSymmetricEdgesGetWorkspaceSize(
    edge_index, cell_offsets, neighbors, edge_dist, edge_vector, edge_capacity,
    edge_index_out, cell_offsets_out, neighbors_new, edge_dist_out,
    edge_vector_out, num_edges_out, &workspace_size, &executor);
aclnnMattergenReorderSymmetricEdges(workspace, workspace_size, executor, stream);
```

公开 ACLNN 要求非空输入和容量输出的 raw address 非空，零元素张量允许空地址。`examples/test_aclnn_mattergen_reorder_symmetric_edges.cpp` 覆盖全部有效输出（含 cell/vector 位比较）、非空张量空地址拒绝、容量不足不越界写、短/null workspace 和重复执行。

## Torch 兼容接口

可选扩展精确保留：

```python
torch.ops.npu.reorder_symmetric_edges_fused(
    edge_index, cell_offsets, neighbors, edge_dist, edge_vector
)
```

返回原五个 exact-shape 张量，不要求调用方提供容量。它使用独立 direct kernels 和原有一次设备计数 host readback；非连续输入先 contiguous 物化。

## 构建与测试

无 CANN 时顶层仍构建真实独立 CPU reference CTest：

```bash
cmake -S . -B /tmp/mattergen-reorder-build
cmake --build /tmp/mattergen-reorder-build
ctest --test-dir /tmp/mattergen-reorder-build --output-on-failure
```

`tests/` 的 C++ 和纯 Python golden 不依赖 Torch/CANN，覆盖确定性 bit-exact 小例、随机图、空输入、容量不足、非法 neighbors 和重复调用。NPU 上运行：

```bash
python3 scripts/test_torch.py --lib build/libmattergen_reorder_symmetric_edges_ops.so
```

脚本另覆盖随机生成、错误 dtype/shape/device、非连续输入及重复调用。`MATTERGEN_BUILD_TORCH=ON` 使用 `../../cmake/MattergenTorchExtension.cmake` 和公共变量 `MATTERGEN_ASC_SOURCES` / `MATTERGEN_CXX_SOURCES`。正式目标仓普通构建使用 `MATCHEM_CANN_AVAILABLE` / `add_matchem_operator`；OPP 打包只由自包含的 `op_host/`、`op_kernel/` CMake 处理。

## 独立正确性基准

来源与改造记录见 [PROVENANCE.md](../../PROVENANCE.md)。

- `tests/golden.py` 是不依赖 Torch/CANN 的纯 Python 串行 golden；`tests/test_golden.py` 对确定性小例的全部输出作精确或位级断言，并覆盖空输入、容量不足、非法参数和 signed zero。
- `tests/test_reorder_golden.cpp` 提供相应的 C++ 串行 reference 和契约测试，使用独立固定预期、位比较及边界断言。上述 CTest 分别运行该 C++ 测试和 Python golden，不代表 NPU 算子已经执行。
- `scripts/test_torch.py` 加载本目录 Torch 扩展，将 NPU 实际输出与 `tests/golden.py` 对拍；整数输出逐项相等，浮点输出按位相等。

验证命令如下，CMake 配置和构建见上文：

```bash
ctest --test-dir /tmp/mattergen-reorder-build --output-on-failure
python3 -I tests/test_golden.py
python3 scripts/test_torch.py \
  --lib build/libmattergen_reorder_symmetric_edges_ops.so  # 需要 NPU 和已构建扩展
```

本轮已使用 CANN 8.5.2、`Ascend910_9392` 完成普通构建、完整 OPP 打包、隔离安装和安装后公开 ACLNN smoke；独立 CTest 为 **2/2 passed**、Python golden 为 **4 passed**，原 Torch NPU 回归通过。其他 SOC 和公开图模式未验证，详见 `../../docs/test_report.md`。

当前 Torch direct 基本性能测量的规模、计时口径和结果见 [mattergen_benchmark.md](../mattergen_benchmark.md)；不据此声明 ACLNN/OPP 性能或加速比。
