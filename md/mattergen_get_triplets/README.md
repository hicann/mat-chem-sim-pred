<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->
# MattergenGetTriplets

该算子面向 MatterGen 使用的 GemNet 分子图构造，从有向边生成三元组和 ragged 索引，服务后续三体相互作用计算。

## 公开契约

`OpType = MattergenGetTriplets`。输入为 int64 `edge_index[2,E]`；属性为 `num_atoms: int`（`N>0`）和 `triplet_capacity: int`（`C>=0`）。输出依次为：

- int64 `id3_ba[C]`、`id3_ca[C]`、`id3_ragged_idx[C]`；
- int64 `num_triplets[1]`，表示实际三元组数。

对每条 `c->a` 边，按原 edge id 顺序枚举同 target 的其他 `b->a` 边。prep 使用稳定 counting-sort CSR，因此每个组内 `id3_ba` 保留**原始边序**，`id3_ca` 和 ragged 序号完全确定。该顺序可能不同于 `torch_sparse` 不稳定 argsort 的 tie-break；本算子不承诺与不同组内顺序的下游浮点归约 bit-exact。本实现自身是确定性的，随机 golden 对整数输出逐项精确比较。

容量不足时 write 不修改三个容量数组，所有输出无效；`num_triplets` 仍报告实际数量。非法设备索引使计数为负并禁止容量输出写入。公开 workspace 容纳 `degree/start/target/csr/fill/output_offset` 和两阶段 scratch，全部 64B 对齐；prep/write 在同一 stream 执行。查询与执行共用布局计算，并检查 null、短 workspace、shape/dtype、属性范围和失败清理。

公开图模式尚未实现，public tiling 明确失败。正式支持路径为 eager ACLNN prep/write。`E/N/C` 上限为 `INT32_MAX`。

## 导出与示例

仅公开：

```cpp
aclnnMattergenGetTripletsGetWorkspaceSize(
    edge_index, num_atoms, triplet_capacity,
    id3_ba, id3_ca, id3_ragged_idx, num_triplets,
    &workspace_size, &executor);
aclnnMattergenGetTriplets(workspace, workspace_size, executor, stream);
```

公开 ACLNN 要求非空输入和容量输出的 raw address 非空，零元素张量允许空地址。`examples/test_aclnn_mattergen_get_triplets.cpp` 验证稳定边序、非空张量空地址拒绝、容量不足不写、短/null workspace、错误输出 shape 和重复执行。

## Torch 兼容接口

```python
torch.ops.npu.get_triplets_fused(edge_index, num_atoms)
```

精确返回三个 `[num_triplets]` int64 张量，无容量参数。direct kernels 保留原 host readback 方式，非连续输入会物化。

## 构建和验证

```bash
cmake -S . -B /tmp/mattergen-get-build
cmake --build /tmp/mattergen-get-build
ctest --test-dir /tmp/mattergen-get-build --output-on-failure
python3 scripts/test_torch.py --lib build/libmattergen_get_triplets_ops.so  # 需要 NPU
```

无 CANN 时 CTest 仍编译独立 C++ reference，并运行不依赖 Torch 的 Python golden。测试覆盖确定性组内原边序、随机 CSR、空/最小输入、容量不足、错误索引和重复调用；Torch 脚本另测错误 dtype/shape/device 和非连续输入。

顶层 `MATTERGEN_BUILD_TORCH` 使用 `MattergenTorchExtension.cmake`、`MATTERGEN_ASC_SOURCES`、`MATTERGEN_CXX_SOURCES` 和 `mattergen_add_torch_extension`。普通目标仓构建仅登记 def/tiling/formal kernels；自包含 OPP host CMake 才编译公开 ACLNN wrapper，并仅导出两个公开符号。

## 独立正确性基准

来源与改造记录见 [PROVENANCE.md](../../PROVENANCE.md)。

- `tests/golden.py` 是不依赖 Torch/CANN 的纯 Python 稳定 CSR golden；`tests/test_golden.py` 对固定小例的三个整数输出及原始边序作逐项精确断言，并覆盖空输入、容量和非法索引。
- `tests/test_get_triplets_golden.cpp` 提供相应的 C++ 串行 reference 和契约测试，使用独立固定预期及边界断言。上述 CTest 分别运行该 C++ 测试和 Python golden，不代表 NPU 算子已经执行。
- `scripts/test_torch.py` 加载本目录 Torch 扩展，将 NPU 实际返回的三个整数张量与 `tests/golden.py` 逐项精确比较；`examples/test_aclnn_mattergen_get_triplets.cpp` 对公开 ACLNN 使用独立固定 CPU 预期。

验证命令如下，CMake 配置和构建见上文：

```bash
ctest --test-dir /tmp/mattergen-get-build --output-on-failure
python3 -I tests/test_golden.py
python3 scripts/test_torch.py \
  --lib build/libmattergen_get_triplets_ops.so  # 需要 NPU 和已构建扩展
```

本轮已使用 CANN 8.5.2、`Ascend910_9392` 完成普通构建、完整 OPP 打包、隔离安装和安装后公开 ACLNN smoke；独立 CTest 为 **2/2 passed**、Python golden 为 **4 passed**，原 Torch NPU 回归通过。其他 SOC 和公开图模式未验证，详见 `../../docs/test_report.md`。

当前 Torch direct 基本性能测量的规模、计时口径和结果见 [mattergen_benchmark.md](../mattergen_benchmark.md)；不据此声明 ACLNN/OPP 性能或加速比。
