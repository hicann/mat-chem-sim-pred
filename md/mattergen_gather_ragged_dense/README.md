<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# MattergenGatherRaggedDense

将 GemNet 的 `src[id_src]` 与 ragged-dense 写回融合为一次公开调用：

```text
out = zeros(num_edges, kmax, C)
out[id_edge[t], id_slot[t], :] = src[id_src[t], :]    # 0 <= t < T
```

结果只做位拷贝，不做浮点计算。未写入的 `(edge, slot)` 行保持全零。

## 公开接口与约束

- 公开 OpType：`MattergenGatherRaggedDense`；唯一 msopgen 描述位于 `msopgen/`。
- 公开 ACLNN 仅有 `aclnnMattergenGatherRaggedDenseGetWorkspaceSize` 和 `aclnnMattergenGatherRaggedDense`；版本脚本将 zero/gather-copy 的内部 ACLNN 符号隐藏。
- Torch 扩展保持 `torch.ops.npu.gather_ragged_dense(src, id_src, id_edge, id_slot, num_edges, kmax)`。

| 参数 | 契约 |
| --- | --- |
| `src` | FP32、`[E,C]`，且 `E == num_edges` |
| `id_src/id_edge/id_slot` | 等长 `[T]`、int64 |
| `num_edges/kmax` | 非负，且各维度及输出 FP32 word 数满足 kernel 的 uint32 上限 |
| `C` | 正数、8 的倍数，`C * 4 <= 16384` 字节 |
| 索引值 | `0 <= id_src[t],id_edge[t] < E`，`0 <= id_slot[t] < kmax` |
| 目标唯一性 | `(id_edge[t], id_slot[t])` 必须唯一；重复目标不保证确定性 |
| `T == 0` | 非空输出全零，workspace 可为空 |
| `E == 0` 或 `kmax == 0` | 仅允许 `T == 0`，返回空输出，允许 `nullptr + 0` workspace |
| 非连续输入 | Torch 通路调用 `.contiguous()`；公开 ACLNN 只接受连续 ND，其他布局明确拒绝 |

索引值在设备上，异步接口不做 D2H 校验或同步；调用方必须满足值域和唯一性前置条件。独立 CPU reference 会检查这些条件。

## 内部阶段与 workspace

1. **Zero**：清零公开输出，并按源行计算 `flat[t] = id_edge[t] * kmax + id_slot[t]`。
2. **GatherCopy**：读取 `flat`，按连续目标 run 分核；每个源行由 `id_src` 直接搬入 UB，再以不超过 16 KiB 的 chunk 写出。run 不跨核拆分，前一核续写尾部 run，后一核跳过其前缀。

`flat[T]` 是唯一 GM 中间量，位于公开 workspace 的 64 字节对齐区域；不物化 `[T,C]` gather 中间张量。公开 workspace 还按 64 字节对齐拼接内部阶段自身申请的 scratch（当前均为 0）。非空且 `T>0` 时，workspace 至少为 `align_up(T*8,64)`；空指针或不足大小在发射 kernel 前返回错误。

公开 ACLNN 用两个内部 executor 在调用方给出的**同一 stream** 上顺序执行，正式计算只走这一组合接口。公开 OpDef/kernel 仅保留资源入口；public tiling 直接返回 `ge::GRAPH_FAILED`，**不支持图模式直调**，public kernel 不计算部分结果。内部阶段不作为额外公开图接口或 ACLNN API。

## 构建

正式 OPP 构建依赖目标仓公共 `../../cmake/op_prelude.cmake`、`../../cmake/operator.cmake`，使用 `MATCHEM_CANN_AVAILABLE` 和 `add_matchem_operator`。公共构建脚本不在本算子目录内复制。

```bash
cmake -S . -B /tmp/mattergen-grd-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mattergen-grd-build -j2
ctest --test-dir /tmp/mattergen-grd-build --output-on-failure
```

无 CANN 时上述命令仍构建并实际运行独立 C++ CPU reference CTest。正式 OPP 存在时同时编译 `test_aclnn_mattergen_gather_ragged_dense`；只有显式设置 `-DMATTERGEN_ENABLE_NPU_TESTS=ON` 才把设备 smoke 注册到 CTest。

可选 Torch integration：

```bash
cmake -S . -B /tmp/mattergen-grd-torch \
  -DMATTERGEN_BUILD_TORCH=ON -DBUILD_TESTS=OFF \
  -DPython3_EXECUTABLE=/path/to/python-with-torch-npu
cmake --build /tmp/mattergen-grd-torch -j2
```

该路径复用 `../../cmake/MattergenTorchExtension.cmake`，device kernel 按 `dav-2201` 编译。

## 测试

```bash
# 无 Torch 也可单独运行 C++ reference CTest。
ctest --test-dir /tmp/mattergen-grd-build --output-on-failure

# CPU golden；无 Torch 时 pytest 明确显示 skip，而不是 pass。
python -I -m pytest tests -q

# 加载本目录新建扩展后运行 CPU golden 与 NPU 对拍。
python -I scripts/test_torch.py --lib /path/to/libmattergen_gather_ragged_dense_ops.so

# 在安装好 custom OPP 且有设备的环境运行公开 ACLNN smoke。
/tmp/mattergen-grd-build/tests/test_aclnn_mattergen_gather_ragged_dense 0
```

覆盖内容包括：

- 独立 C++ 串行 reference：稀疏写回、全零、空输出、满密度、跨 run 数据、16 KiB 单行边界及非法索引/参数；
- ACLNN smoke：位级对拍、空/短 workspace、空输入、空输出、满密度、UB 边界、空 stream、非连续 ND 和错误 shape/dtype/标量；
- pytest/golden：随机与排序索引、跨核长 run、`K=1`、空输入/输出、非连续 `src` 和三个索引、当前 stream、20 次重复及错误参数。

## 独立正确性基准

来源与改造记录见 [PROVENANCE.md](../../PROVENANCE.md)。

- `tests/golden_torch.py` 是带索引值域和目标唯一性检查的独立 PyTorch CPU golden；`tests/test_mattergen_gather_ragged_dense.py` 在 CPU 上用显式串行循环构造预期并作位级断言，`run_npu` 再用同一 golden 对拍 Torch/NPU 实际输出。
- `tests/cpu_reference.h` 提供独立 C++ 串行 reference，`tests/test_cpu_reference.cpp` 对固定稀疏样例、空输入、满密度、UB 边界和非法参数作断言；`examples/test_aclnn_mattergen_gather_ragged_dense.cpp` 直接调用该 reference，对公开 ACLNN 输出作 `BitEqual` 校验。

验证命令如下，构建和依赖准备见上文：

```bash
ctest --test-dir /tmp/mattergen-grd-build --output-on-failure
python -I -m pytest tests -q
python -I scripts/test_torch.py \
  --lib /path/to/libmattergen_gather_ragged_dense_ops.so  # 需要 NPU 和已构建扩展
/tmp/mattergen-grd-build/tests/test_aclnn_mattergen_gather_ragged_dense 0  # 需要已安装 custom OPP 和 NPU
```

## 验证边界

本轮已实际完成：独立 CTest **1/1**；msopgen JSON 解析；CANN 8.5.2、`Ascend910_9392` 普通构建和完整 OPP 打包；隔离安装后的公开 ACLNN 真机 smoke；动态符号表仅含两个公开 ACLNN 入口；Torch NPU pytest **20/20**（`TASK_QUEUE_ENABLE=2`）。公开 ACLNN 的 sparse、empty、full-density 和 UB 边界用例均 bit-exact。

公开 OpDef 图模式明确不支持，不属于待启用的计算路径。声明 `ascend910b`、`ascend910_93`、`ascend910c` 配置不代表这些 SoC 均已验证，其中仅上述 `Ascend910_9392` 完成本轮构建和真机验证。原源目录中的原型性能数据不作为本正式实现的实测结论，详见 `../../docs/test_report.md`。

当前 Torch direct 基本性能测量的规模、计时口径和结果见 [mattergen_benchmark.md](../mattergen_benchmark.md)；不据此声明 ACLNN/OPP 性能或加速比。

本目录不包含 `.so`、`.pt`、custom OPP 包、日志或历史测试资产；验证所用临时构建物均已删除。
