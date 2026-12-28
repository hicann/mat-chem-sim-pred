/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <torch/extension.h>

#include <cstdint>
#include <limits>
#include <tuple>

#include "acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/OpCommand.h"

void mattergen_reorder_direct_prep_kernel(uint32_t blockDim, void* l2Ctrl, aclrtStream stream, uint8_t* edgeIndex,
                                          uint8_t* cellOffsets, uint8_t* neighbors, uint8_t* pos, uint8_t* image,
                                          uint8_t* keptPerImage, uint8_t* neighborsNew, uint8_t* numEdgesOut,
                                          uint32_t numEdges, uint32_t numImages);
void mattergen_reorder_direct_write_kernel(uint32_t blockDim, void* l2Ctrl, aclrtStream stream, uint8_t* edgeIndex,
                                           uint8_t* cellOffsets, uint8_t* edgeDist, uint8_t* edgeVector, uint8_t* pos,
                                           uint8_t* image, uint8_t* keptPerImage, uint8_t* numEdgesOut,
                                           uint8_t* edgeIndexOut, uint8_t* cellOffsetsOut, uint8_t* edgeDistOut,
                                           uint8_t* edgeVectorOut, uint32_t numEdges, uint32_t edgeCapacity);

namespace ascend_kernel
{
namespace
{
void CheckReorderDevices(const at::Tensor& edgeIndex, const at::Tensor& cellOffsets, const at::Tensor& neighbors,
                         const at::Tensor& edgeDist, const at::Tensor& edgeVector)
{
    TORCH_CHECK(edgeIndex.is_privateuseone() && cellOffsets.is_privateuseone() && neighbors.is_privateuseone() &&
                    edgeDist.is_privateuseone() && edgeVector.is_privateuseone(),
                "reorder_symmetric_edges_fused: all tensors must be on NPU");
}

void CheckReorderEdgeAndCell(const at::Tensor& edgeIndex, const at::Tensor& cellOffsets, const at::Tensor& neighbors)
{
    TORCH_CHECK(edgeIndex.dim() == 2 && edgeIndex.size(0) == 2 && edgeIndex.scalar_type() == at::kLong,
                "reorder_symmetric_edges_fused: edge_index must be int64 [2,E]");
    const int64_t edges64 = edgeIndex.size(1);
    TORCH_CHECK(
        edges64 <= std::numeric_limits<int32_t>::max() && neighbors.numel() <= std::numeric_limits<int32_t>::max(),
        "reorder_symmetric_edges_fused: shape exceeds kernel limits");
    TORCH_CHECK(cellOffsets.scalar_type() == at::kFloat && cellOffsets.dim() == 2 && cellOffsets.size(0) == edges64 &&
                    cellOffsets.size(1) == 3,
                "reorder_symmetric_edges_fused: cell_offsets must be float32 [E,3]");
}

void CheckReorderNeighborAndPayload(const at::Tensor& edgeIndex, const at::Tensor& neighbors,
                                    const at::Tensor& edgeDist, const at::Tensor& edgeVector)
{
    const int64_t edges64 = edgeIndex.size(1);
    TORCH_CHECK(neighbors.scalar_type() == at::kLong && neighbors.dim() == 1,
                "reorder_symmetric_edges_fused: neighbors must be int64 [B]");
    TORCH_CHECK(edgeDist.scalar_type() == at::kFloat && edgeDist.dim() == 1 && edgeDist.size(0) == edges64,
                "reorder_symmetric_edges_fused: edge_dist must be float32 [E]");
    TORCH_CHECK(edgeVector.scalar_type() == at::kFloat && edgeVector.dim() == 2 && edgeVector.size(0) == edges64 &&
                    edgeVector.size(1) == 3,
                "reorder_symmetric_edges_fused: edge_vector must be float32 [E,3]");
}

struct ReorderInputs
{
    at::Tensor edge, cell, counts, dist, vector;
};

ReorderInputs MakeReorderInputsContiguous(const at::Tensor& edgeIndex, const at::Tensor& cellOffsets,
                                          const at::Tensor& neighbors, const at::Tensor& edgeDist,
                                          const at::Tensor& edgeVector)
{
    return {edgeIndex.contiguous(), cellOffsets.contiguous(), neighbors.contiguous(), edgeDist.contiguous(),
            edgeVector.contiguous()};
}

struct ReorderPrepState
{
    at::Tensor pos, image, kept, neighborsOut, total;
};

ReorderPrepState MakeReorderPrepState(const ReorderInputs& inputs, int64_t edges64)
{
    const auto i32 = at::TensorOptions().dtype(at::kInt).device(inputs.edge.device());
    const auto i64 = at::TensorOptions().dtype(at::kLong).device(inputs.edge.device());
    ReorderPrepState state;
    state.pos = at::empty({edges64}, i64);
    state.image = at::empty({edges64}, i32);
    state.kept = at::empty({inputs.counts.numel()}, i64);
    state.neighborsOut = at::empty({inputs.counts.numel()}, i64);
    state.total = at::empty({1}, i64);
    return state;
}

void LaunchReorderPrep(const ReorderInputs& inputs, const ReorderPrepState& state, aclrtStream stream, uint32_t edges,
                       uint32_t images)
{
    auto prep = [edge = inputs.edge, cell = inputs.cell, counts = inputs.counts, pos = state.pos, image = state.image,
                 kept = state.kept, neighborsOut = state.neighborsOut, total = state.total, stream, edges,
                 images]() -> int
    {
        mattergen_reorder_direct_prep_kernel(
            1, nullptr, stream, reinterpret_cast<uint8_t*>(edge.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(cell.mutable_data_ptr()), reinterpret_cast<uint8_t*>(counts.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(pos.mutable_data_ptr()), reinterpret_cast<uint8_t*>(image.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(kept.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(neighborsOut.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(total.mutable_data_ptr()), edges, images);
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("reorder_symmetric_edges_fused_prep", prep);
}

struct ReorderOutputs
{
    at::Tensor edge, cell, dist, vector;
};

ReorderOutputs MakeReorderOutputs(const ReorderInputs& inputs, int64_t actual)
{
    const auto i64 = at::TensorOptions().dtype(at::kLong).device(inputs.edge.device());
    ReorderOutputs out;
    out.edge = at::empty({2, actual}, i64);
    out.cell = at::empty({actual, 3}, inputs.cell.options());
    out.dist = at::empty({actual}, inputs.dist.options());
    out.vector = at::empty({actual, 3}, inputs.vector.options());
    return out;
}

void LaunchReorderWrite(const ReorderInputs& inputs, const ReorderPrepState& state, const ReorderOutputs& out,
                        aclrtStream stream, uint32_t edges, int64_t actual)
{
    auto write = [edge = inputs.edge, cell = inputs.cell, dist = inputs.dist, vector = inputs.vector, pos = state.pos,
                  image = state.image, kept = state.kept, total = state.total, edgeOut = out.edge, cellOut = out.cell,
                  distOut = out.dist, vectorOut = out.vector, stream, edges, actual]() -> int
    {
        mattergen_reorder_direct_write_kernel(
            1, nullptr, stream, reinterpret_cast<uint8_t*>(edge.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(cell.mutable_data_ptr()), reinterpret_cast<uint8_t*>(dist.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(vector.mutable_data_ptr()), reinterpret_cast<uint8_t*>(pos.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(image.mutable_data_ptr()), reinterpret_cast<uint8_t*>(kept.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(total.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(edgeOut.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(cellOut.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(distOut.mutable_data_ptr()),
            reinterpret_cast<uint8_t*>(vectorOut.mutable_data_ptr()), edges, static_cast<uint32_t>(actual));
        return 0;
    };
    at_npu::native::OpCommand::RunOpApiV2("reorder_symmetric_edges_fused_write", write);
}
}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> reorder_symmetric_edges_fused_torch(
    const at::Tensor& edge_index, const at::Tensor& cell_offsets, const at::Tensor& neighbors,
    const at::Tensor& edge_dist, const at::Tensor& edge_vector)
{
    CheckReorderDevices(edge_index, cell_offsets, neighbors, edge_dist, edge_vector);
    CheckReorderEdgeAndCell(edge_index, cell_offsets, neighbors);
    CheckReorderNeighborAndPayload(edge_index, neighbors, edge_dist, edge_vector);

    const int64_t edges64 = edge_index.size(1);
    const ReorderInputs inputs =
        MakeReorderInputsContiguous(edge_index, cell_offsets, neighbors, edge_dist, edge_vector);
    ReorderPrepState state = MakeReorderPrepState(inputs, edges64);
    const uint32_t edges = static_cast<uint32_t>(edges64);
    const uint32_t images = static_cast<uint32_t>(inputs.counts.numel());
    const aclrtStream stream = c10_npu::getCurrentNPUStream().stream(false);

    LaunchReorderPrep(inputs, state, stream, edges, images);
    const int64_t actual = state.total.to(at::kCPU).item<int64_t>();
    TORCH_CHECK(actual >= 0, "reorder_symmetric_edges_fused: neighbors must be nonnegative and sum to E");

    const ReorderOutputs out = MakeReorderOutputs(inputs, actual);
    if (actual != 0)
    {
        LaunchReorderWrite(inputs, state, out, stream, edges, actual);
    }
    return std::make_tuple(out.edge, out.cell, state.neighborsOut, out.dist, out.vector);
}
}  // namespace ascend_kernel
