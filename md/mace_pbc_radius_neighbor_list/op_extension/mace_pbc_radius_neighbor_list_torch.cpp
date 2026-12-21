/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// mace_pbc_radius_neighbor_list 的 torch 通路（PBC v2）
//
// Stream 纪律（同 v1）：stream(true) + 函数调用；输出 at::empty（禁 zeros_like）；
// 无任何 device→host sync。e_max / max_graph_n 由调用方 host 侧预计算显式传入
// （零 D2H 纪律的代价：ptr 的图分解 host 侧已知，kernel 侧 NPU 直读）：
//   e_max      = Σ_b [n_b(n_b−1)·S + n_b·(S−1)]   （输出容量上界；发射侧另有钳位保险丝）
//   max_graph_n = max_b n_b                        （mask 行跨度依据）
// 契约见 docs/PBC_SEMANTICS.md；调用方封装见 npu_patches/cannbot_ops.py。

#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <limits>

#include "../../common/mace_pbc_radius_neighbor_list_tiling.h"
#include "ops.h"
#include "third_party/acl/inc/acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

// 核函数 stub（从 .asc 的签名复制，去 __global__/__vector__）
// ★ CANN 版本约定（2026-11-28 实测）：ASC 编译器对 __global__ 核函数产出的 stub 符号
//   - CANN 8.3.RC1: C++ mangled（_Z30...，v1 注释记录）
//   - CANN 9.1.0  : C 符号（nm 实测 T mace_pbc_radius_nl_mask_kernel）
// 本机现为 cann-9.1.0，故声明为 extern "C"；stream 形参沿用 v1 经验按 void* 传递。
void mace_pbc_radius_nl_mask_kernel(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* positions, uint8_t* ptr,
                                    uint8_t* cell, uint8_t* shifts, uint8_t* mask, uint8_t* rowCounts,
                                    uint8_t* rowGraph, uint8_t* tiling);
void mace_pbc_radius_nl_emit_kernel(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* ptr, uint8_t* shifts,
                                    uint8_t* mask, uint8_t* rowCounts, uint8_t* rowGraph, uint8_t* edgeIndex,
                                    uint8_t* unitShifts, uint8_t* numEdgesPerGraph, uint8_t* numEdgesTotal,
                                    uint8_t* tiling, uint8_t* sidScratch);
void mace_pbc_radius_nl_expand_kernel(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* unitShifts,
                                      uint8_t* numEdgesTotal, uint8_t* shifts, uint8_t* sidScratch, uint8_t* tiling);

namespace ascend_kernel
{

namespace
{

inline uint32_t AlignUp32(uint32_t v) { return (v + 31) / 32 * 32; }

#include "mace_pbc_torch_helpers.inc"

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> mace_pbc_radius_neighbor_list_torch(
    const at::Tensor& positions, const at::Tensor& ptr, const at::Tensor& cell, const at::Tensor& shifts, double cutoff,
    int64_t eMaxArg, int64_t maxGraphNArg)
{
    const auto input = ValidateInputs(positions, ptr, cell, shifts);
    const int64_t n = input.n;
    const int64_t numShifts = input.numShifts;
    const bool hasPtr = ptr.numel() >= 2;
    const int64_t graphs = hasPtr ? (ptr.numel() - 1) : 1;
    at::Tensor cellN = NormalizeCell(cell, graphs);

    const int64_t eMax = eMaxArg;
    const int64_t maxGraphN = maxGraphNArg;
    ValidateCapacityArgs(eMax, maxGraphN, n, numShifts);
    auto tiling = BuildTiling(n, graphs, numShifts, eMax, maxGraphN, cutoff, hasPtr);
    PbcBuffers buffers = AllocateBuffers(positions, eMax, graphs, tiling.maskBytes, n);

    const uint32_t blockNum = GetBlockNum(n);
    CheckUbBudget(n, numShifts, graphs, tiling.data.tileJ, blockNum);
    LaunchPbcKernels(positions, ptr, cellN, shifts, buffers, tiling.data, blockNum);
    return {buffers.edgeIndex, buffers.unitShifts, buffers.numPg, buffers.numTot};
}

}  // namespace ascend_kernel
