<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->
# MattergenSortedCsrTripletEnumerate

该算子面向 MatterGen 使用的 GemNet 分子图构造，在已排序 CSR 邻接上展开三元组，并保留后续归约所依赖的存储顺序。

## 公开契约

`OpType = MattergenSortedCsrTripletEnumerate`。输入均为一维 int64：`sorted_value[V]`、`rowptr[R+1]`、`query[Q]`；唯一属性为 `triplet_capacity=C`。输出为 int64 `id3_ba[C]`、`id3_ca[C]`、`id3_ragged_idx[C]` 和 `num_triplets[1]`。

`rowptr` 必须非空、单调且位于 `sorted_value` 范围；`query[q]` 选择目标行，并且原边 `q` 必须出现在该行。对每条 query，按 `sorted_value[rowptr[row]:rowptr[row+1]]` 的**存储顺序**跳过自身并发射其余边。不会排序、规范化或重排行，因此顺序精确保留，后续归约顺序也得到保留。

容量不足时 write 不写三个容量数组，结果整体无效，`num_triplets` 仍给出实际数量。非法 rowptr/query/缺失自身边使计数为负并禁止容量输出写入。公开 workspace 保存 `output_offset[Q+1]` 和内部阶段 scratch，64B 对齐；prep/write 在同一 stream 上执行。查询与执行使用同一布局函数，检查空指针、短 workspace、输入/输出 dtype/shape、容量溢出并清理失败资源。

公开图模式未实现，public tiling 明确失败；正式支持路径为 eager ACLNN 两阶段执行。`Q/V/R/C` 上限为 `INT32_MAX`。

## ACLNN 与 smoke

仅导出：

```cpp
aclnnMattergenSortedCsrTripletEnumerateGetWorkspaceSize(
    sorted_value, rowptr, query, triplet_capacity,
    id3_ba, id3_ca, id3_ragged_idx, num_triplets,
    &workspace_size, &executor);
aclnnMattergenSortedCsrTripletEnumerate(workspace, workspace_size, executor, stream);
```

公开 ACLNN 要求非空输入和容量输出的 raw address 非空，零元素张量允许空地址。`examples/test_aclnn_mattergen_sorted_csr_triplet_enumerate.cpp` 使用非规范行 `[2,0,1]` 验证原序保留，并覆盖非空张量空地址拒绝、容量不足、短/null workspace 和重复执行。

## Torch 兼容接口

```python
torch.ops.npu.sorted_triplets_fused(sorted_value, rowptr, query)
```

返回三个 exact-shape int64 张量，无容量参数；direct kernels 使用设备计数和一次 host readback，非连续输入会物化。

## 构建与测试

```bash
cmake -S . -B /tmp/mattergen-sorted-csr-triplet-enumerate-build
cmake --build /tmp/mattergen-sorted-csr-triplet-enumerate-build
ctest --test-dir /tmp/mattergen-sorted-csr-triplet-enumerate-build --output-on-failure
python3 scripts/test_torch.py --lib build/libmattergen_sorted_csr_triplet_enumerate_ops.so  # 需要 NPU
```

独立 C++/Python golden 不依赖 CANN/Torch，覆盖确定性非规范顺序、随机 CSR 排列、空/最小输入、容量不足、非法 CSR 和重复调用。Torch 脚本覆盖错误 dtype/shape/device、三个非连续输入及重复调用。

可选 Torch 顶层构建使用 `MATTERGEN_BUILD_TORCH`、`MATTERGEN_ASC_SOURCES`、`MATTERGEN_CXX_SOURCES` 和 `mattergen_add_torch_extension`。普通目标仓通过 `MATCHEM_CANN_AVAILABLE` / `add_matchem_operator` 构建 def/tiling/formal kernels；OPP 自包含 host/kernel CMake 处理公开 wrapper、导出和打包。

## 独立正确性基准

来源与改造记录见 [PROVENANCE.md](../../PROVENANCE.md)。

- `tests/golden.py` 是不依赖 Torch/CANN 的纯 Python 保序 CSR golden；`tests/test_golden.py` 对非规范行的三个整数输出及存储顺序作逐项精确断言，并覆盖空输入、容量和非法 CSR。
- `tests/test_sorted_csr_triplet_enumerate_golden.cpp` 提供相应的 C++ 串行 reference 和契约测试，使用独立固定预期及边界断言。上述 CTest 分别运行该 C++ 测试和 Python golden，不代表 NPU 算子已经执行。
- `scripts/test_torch.py` 加载本目录 Torch 扩展，将 NPU 实际返回的三个整数张量与 `tests/golden.py` 逐项精确比较；`examples/test_aclnn_mattergen_sorted_csr_triplet_enumerate.cpp` 对公开 ACLNN 使用独立固定 CPU 预期。

验证命令如下，CMake 配置和构建见上文：

```bash
ctest --test-dir /tmp/mattergen-sorted-csr-triplet-enumerate-build --output-on-failure
python3 -I tests/test_golden.py
python3 scripts/test_torch.py \
  --lib build/libmattergen_sorted_csr_triplet_enumerate_ops.so  # 需要 NPU 和已构建扩展
```

本轮已使用 CANN 8.5.2、`Ascend910_9392` 完成普通构建、完整 OPP 打包、隔离安装和安装后公开 ACLNN smoke；独立 CTest 为 **2/2 passed**、Python golden 为 **4 passed**，原 Torch NPU 回归通过。其他 SOC 和公开图模式未验证，详见 `../../docs/test_report.md`。

当前 Torch direct 基本性能测量的规模、计时口径和结果见 [mattergen_benchmark.md](../mattergen_benchmark.md)；不据此声明 ACLNN/OPP 性能或加速比。
