<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# MattergenRaggedDenseScatter

Mattergen/GemNet 的 ragged 到 dense 位拷贝算子，保持公开 Torch 接口：

```python
out = torch.ops.npu.ragged_dense_scatter(src, id_edge, id_slot, num_edges, kmax)
```

语义为：

```python
out = src.new_zeros((num_edges, kmax, src.shape[1]))
out[id_edge, id_slot] = src
```

## 公开契约

| 参数 | 契约 |
| --- | --- |
| `src` | `[T,C]`，ND；正式 ACLNN/OpDef 当前限 float32，Torch direct 支持 float32/float16/bfloat16 |
| `id_edge`、`id_slot` | `[T]`，int64；合法输入分别满足 `0 <= id_edge < num_edges`、`0 <= id_slot < kmax` |
| `num_edges`、`kmax` | 非负 int64；各维及 kernel 索引字段须能由 uint32 表示，乘法和 workspace 大小做溢出检查 |
| `out` | `[num_edges,kmax,C]`，dtype 与 `src` 相同；纯位拷贝，不做数值转换 |

当前 CANN 8.5.2 的 opbuild 多 dtype 组合会退化为 `TensorType::ALL()` 并无法生成有效支持信息，因此正式 OPP/ACLNN 首期限定 FP32；这不是对 Torch direct 已有 FP16/BF16 能力的删除。非 FP32 ACLNN 输入会明确拒绝，不能用 Torch 的 dtype 范围推断正式包支持范围。

- `(id_edge[t], id_slot[t])` 必须唯一；重复目标不属于确定性契约。
- `T==0` 且输出非空时输出全零；`num_edges==0`、`kmax==0` 或 `C==0` 时返回空张量。非空 `src` 不允许配合空 edge/slot 目标域。
- Torch 通路将三个输入分别 `.contiguous()` 物化；直接 ACLNN 通路要求 contiguous ND，非连续或其他 format 明确拒绝。
- 负标量、错误 rank/dtype/长度、错误输出 shape、溢出、空指针和不足 workspace 均在 host 拒绝。索引“值”位于 device，公开接口不做 D2H 同步检查；调用者必须保证索引合法，kernel 另有越界写防御。CPU/C++ 和 PyTorch golden 会检查非法索引值。
- 当前 Torch 注册保持源接口，不新增 Meta/fake 或其他公开 Torch 算子。

## OpDef / ACLNN / OPP 结构

只有一个公开 OpDef：`MattergenRaggedDenseScatter`；`msopgen/mattergen_ragged_dense_scatter_msopgen.json` 只描述该公开接口。`MattergenRaggedDenseScatterZero` 和 `MattergenRaggedDenseScatterCopy` 是包内阶段，不是公开 ACLNN API。

1. **Zero**：按 128 B 核间粒度清零 `out`，同时把 `(edge,slot)` 预计算为 int64 flat 目标行。
2. **Copy**：消费 flat 行号，沿用源实现的连续 run 检测、跨核 run 所有权和 16 KiB UB 分块 DMA，将 `src` 行位拷贝到已清零的 `out`。
3. 公开 ACLNN 使用 `UniqueExecutor` 保存公开输入和标量属性，组合两个内部 executor，并在调用者传入的**同一 stream**依次 launch。flat 中间量和各阶段自己的 workspace 都位于公开 workspace 的 64 B 对齐切片中，不作为公开输出，也不在 host 分配临时张量。
4. **公开 OpDef 图模式不支持且未验证**：公开 `MattergenRaggedDenseScatterTiling` 固定返回 `ge::GRAPH_FAILED`，公开 `mattergen_ragged_dense_scatter` kernel 仅保留完整签名的 no-op，不执行部分计算。正式计算只由上述公开 ACLNN 入口在同一 stream 依次执行 Zero/Copy。
5. `op_api_exports.map` 仅导出 `aclnnMattergenRaggedDenseScatterGetWorkspaceSize` 和 `aclnnMattergenRaggedDenseScatter`；生成的内部 ACLNN 符号均被隐藏，安装头文件也只保留公开头。

## 目录

```text
mattergen_ragged_dense_scatter/
├── CMakeLists.txt
├── msopgen/mattergen_ragged_dense_scatter_msopgen.json
├── op_host/                 # 公开/内部 OpDef、shape、tiling、ACLNN 组合器、导出表
├── op_kernel/               # 公开 no-op 占位入口（图模式不支持）、内部 zero/copy 及共享实现
├── op_extension/            # 可选 Torch direct-invoke；仅注册原公开接口
├── scripts/test_torch.py    # 稳定 NPU Torch smoke 入口
├── examples/test_aclnn_mattergen_ragged_dense_scatter.cpp
└── tests/
    ├── golden_torch.py
    ├── test_mattergen_ragged_dense_scatter.py
    ├── smoke_torch_binding_npu.py
    ├── cpu_reference.h
    └── ut/op_kernel/test_mattergen_ragged_dense_scatter.cpp
```

## 构建

顶层使用 `MATTERGEN_BUILD_TORCH`，默认 `OFF`。正式 OPP 分支预留并引用
`../../cmake/op_prelude.cmake`、`../../cmake/operator.cmake`；Torch 分支引用
`../../cmake/MattergenTorchExtension.cmake`。

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest

# 可选 Torch 集成
cmake -S . -B build -DMATTERGEN_BUILD_TORCH=ON -DCMAKE_BUILD_TYPE=Release \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build -j
# 产物：build/libmattergen_ragged_dense_scatter_ops.so

# JSON 可由 msopgen 单独做 schema/模板检查；正式工程使用上述 OPP 分支。
msopgen gen -i msopgen/mattergen_ragged_dense_scatter_msopgen.json -f aclnn \
  -c ai_core-ascend910c -lan cpp -out build/msopgen_check
```

声明 `ascend910b`、`ascend910_93`、`ascend910c` 只表示编译配置，不代表各 SOC 已完成真机验证。

## 测试

```bash
# 无 NPU 的独立 C++ reference + 自动发现的 CPU pytest
cmake -S . -B build-cpu -DBUILD_TESTS=ON -DMATTERGEN_BUILD_TORCH=OFF
cmake --build build-cpu --target mattergen_ragged_dense_scatter_cpu_reference_test
ctest --test-dir build-cpu --output-on-failure
python3 -m pytest -q tests/test_mattergen_ragged_dense_scatter.py

# 安装/构建 custom OPP 后，在 opp 环境和 op_api include/lib 路径下编译示例：
c++ -std=c++17 examples/test_aclnn_mattergen_ragged_dense_scatter.cpp \
  -I. -I.. -I"$ASCEND_HOME_PATH/aarch64-linux/include" \
  -I"$ASCEND_HOME_PATH/include" -I<installed-op_api/include> \
  -L<installed-op_api/lib> -L"$ASCEND_HOME_PATH/lib64" \
  -lcust_opapi -lascendcl -o build/test_aclnn_mattergen_ragged_dense_scatter
./build/test_aclnn_mattergen_ragged_dense_scatter 0

# Torch/NPU binding（三种 dtype、边界、非连续、错误参数、重复调用）
python3 scripts/test_torch.py \
  --lib build/libmattergen_ragged_dense_scatter_ops.so
```

FP32 ACLNN 示例还覆盖 null workspace、`workspaceSize-1`、空 T、零 workspace 空输出及非连续/错误元数据拒绝。Torch/NPU 三种 dtype 用例与正式 ACLNN 的 FP32 范围分开记录。所有测试均从合成输入生成结果，不依赖 `.pt`、预构建 `.so` 或历史日志。

## 独立正确性基准

来源与改造记录见 [PROVENANCE.md](../../PROVENANCE.md)。

- `tests/golden_torch.py` 按公开语义实现纯 PyTorch golden；`tests/test_mattergen_ragged_dense_scatter.py` 内的 `_loop_reference` 是独立的逐元素循环基准，测试对两者作位级断言，并覆盖边界及非法参数。
- `tests/cpu_reference.h` 提供独立 C++ 串行 reference；`tests/ut/op_kernel/test_mattergen_ragged_dense_scatter.cpp` 使用确定性预期值、位拷贝样例和非法参数断言验证该 reference。这里的 CTest 是 CPU 基准测试，不替代 NPU 算子对拍。
- `tests/smoke_torch_binding_npu.py` 将 Torch/NPU 实际输出与 `golden_torch.py` 逐位比较；`examples/test_aclnn_mattergen_ragged_dense_scatter.cpp` 独立构造公开 ACLNN 的 CPU 预期，并以零容差校验。

验证命令如下，构建和依赖准备见上文：

```bash
ctest --test-dir build-cpu --output-on-failure
python3 -m pytest -q tests/test_mattergen_ragged_dense_scatter.py
python3 scripts/test_torch.py \
  --lib build/libmattergen_ragged_dense_scatter_ops.so  # 需要 NPU 和已构建扩展
./build/test_aclnn_mattergen_ragged_dense_scatter 0  # 需要已安装 custom OPP 和 NPU
```

## 本轮验证

已使用 CANN 8.5.2、`Ascend910_9392` 完成目标仓普通构建、完整 OPP 打包、隔离安装和安装后公开 ACLNN smoke，输出 `max_abs_err=0 max_rel_err=0 mismatch_count=0 nan_count=0`。安装库只导出两个公开函数，安装 include 目录只保留公开头。独立 C++ CPU reference CTest 为 **1/1 passed**，目标仓总 CTest 为 **2/2 passed**，Python golden/契约测试为 **16 passed**；原 Torch direct 重建及三 dtype NPU smoke 通过。

其他 SOC 和公开图模式未验证；FP16/BF16 仅指 Torch direct，不属于当前正式 ACLNN/OPP 的支持声明。完整命令和结果见 `../../docs/test_report.md`。

当前 Torch direct 基本性能测量的规模、计时口径和结果见 [mattergen_benchmark.md](../mattergen_benchmark.md)；不据此声明 ACLNN/OPP 性能或加速比。
