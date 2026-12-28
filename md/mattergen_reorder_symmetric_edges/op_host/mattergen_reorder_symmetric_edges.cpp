/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <limits>
#include <vector>

#include "../../common/mattergen_graph_aclnn_utils.h"
#include "../../common/mattergen_graph_workspace.h"
#include "aclnn/opdev/op_dfx.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn_mattergen_reorder_symmetric_edges.h"
#include "aclnn_mattergen_reorder_symmetric_edges_prep.h"
#include "aclnn_mattergen_reorder_symmetric_edges_write.h"

#ifdef ACLNN_WITH_BINARY
#include "MattergenReorderSymmetricEdges_op_resource.h"
#endif

namespace
{
constexpr size_t kStoredInputCount = 6U;
constexpr size_t kPublicOutputCount = 6U;
constexpr int64_t kMaxSize = std::numeric_limits<int32_t>::max();

struct ShapeInfo
{
    int64_t edges = 0;
    int64_t images = 0;
};

struct ShapeSpec
{
    const aclTensor* tensor;
    std::vector<int64_t> expectedDims;
    aclDataType dtype;
};

struct AddressSpec
{
    const aclTensor* tensor;
    bool nonEmpty;
};

template <size_t N>
bool CheckShapes(const ShapeSpec (&specs)[N])
{
    for (const auto& spec : specs)
    {
        if (!mattergen_graph::CheckShape(spec.tensor, spec.expectedDims, spec.dtype))
        {
            return false;
        }
    }
    return true;
}

template <size_t N>
bool CheckAddresses(const AddressSpec (&specs)[N])
{
    for (const auto& spec : specs)
    {
        if (!mattergen_graph::CheckAddress(spec.tensor, spec.nonEmpty))
        {
            return false;
        }
    }
    return true;
}

struct PhaseWorkspace : mattergen_graph::ReorderWorkspace
{
    uint64_t prepSize = 0;
    uint64_t writeSize = 0;
    uint64_t prepOffset = 0;
    uint64_t writeOffset = 0;
    uint64_t totalSize = 0;
};

struct PhaseTensors
{
    aclTensor* pos = nullptr;
    aclTensor* image = nullptr;
    aclTensor* kept = nullptr;
    ~PhaseTensors()
    {
        if (kept != nullptr) (void)aclDestroyTensor(kept);
        if (image != nullptr) (void)aclDestroyTensor(image);
        if (pos != nullptr) (void)aclDestroyTensor(pos);
    }
};

struct PhaseExecutors
{
    aclOpExecutor* prep = nullptr;
    aclOpExecutor* write = nullptr;
    ~PhaseExecutors()
    {
        if (write != nullptr) (void)aclDestroyAclOpExecutor(write);
        if (prep != nullptr) (void)aclDestroyAclOpExecutor(prep);
    }
};

bool Validate(const aclTensor* edgeIndex, const aclTensor* cellOffsets, const aclTensor* neighbors,
              const aclTensor* edgeDist, const aclTensor* edgeVector, int64_t capacity, const aclTensor* edgeIndexOut,
              const aclTensor* cellOffsetsOut, const aclTensor* neighborsNew, const aclTensor* edgeDistOut,
              const aclTensor* edgeVectorOut, const aclTensor* numEdgesOut, ShapeInfo& info)
{
    const auto edgeDims = mattergen_graph::Dims(edgeIndex);
    const auto neighborDims = mattergen_graph::Dims(neighbors);
    if (edgeDims.size() != 2U || edgeDims[0] != 2 || neighborDims.size() != 1U || capacity < 0 || capacity > kMaxSize ||
        edgeDims[1] < 0 || edgeDims[1] > kMaxSize || neighborDims[0] < 0 || neighborDims[0] > kMaxSize ||
        !mattergen_graph::IsType(edgeIndex, ACL_INT64) || !mattergen_graph::IsType(neighbors, ACL_INT64))
    {
        return false;
    }
    info.edges = edgeDims[1];
    info.images = neighborDims[0];
    const ShapeSpec shapes[] = {
        {cellOffsets, {info.edges, 3}, ACL_FLOAT},
        {edgeDist, {info.edges}, ACL_FLOAT},
        {edgeVector, {info.edges, 3}, ACL_FLOAT},
        {edgeIndexOut, {2, capacity}, ACL_INT64},
        {cellOffsetsOut, {capacity, 3}, ACL_FLOAT},
        {neighborsNew, {info.images}, ACL_INT64},
        {edgeDistOut, {capacity}, ACL_FLOAT},
        {edgeVectorOut, {capacity, 3}, ACL_FLOAT},
        {numEdgesOut, {1}, ACL_INT64},
    };
    if (!CheckShapes(shapes))
    {
        return false;
    }
    const AddressSpec addresses[] = {
        {edgeIndex, info.edges > 0},
        {cellOffsets, info.edges > 0},
        {neighbors, info.images > 0},
        {edgeDist, info.edges > 0},
        {edgeVector, info.edges > 0},
        {edgeIndexOut, capacity > 0},
        {cellOffsetsOut, capacity > 0},
        {neighborsNew, info.images > 0},
        {edgeDistOut, capacity > 0},
        {edgeVectorOut, capacity > 0},
        {numEdgesOut, true},
    };
    return CheckAddresses(addresses);
}

bool CreateIntermediates(void* base, bool execution, const PhaseWorkspace& layout, const ShapeInfo& info,
                         PhaseTensors& tensors)
{
    tensors.pos = mattergen_graph::CreateVector(
        info.edges, ACL_INT64, mattergen_graph::IntermediateAddress(base, layout.posOffset, execution));
    tensors.image = mattergen_graph::CreateVector(
        info.edges, ACL_INT32, mattergen_graph::IntermediateAddress(base, layout.imageOffset, execution));
    tensors.kept = mattergen_graph::CreateVector(
        info.images, ACL_INT64, mattergen_graph::IntermediateAddress(base, layout.keptPerImageOffset, execution));
    return tensors.pos != nullptr && tensors.image != nullptr && tensors.kept != nullptr;
}

aclnnStatus QueryPhases(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                        int64_t capacity, const PhaseTensors& tensors, PhaseWorkspace& layout,
                        PhaseExecutors& executors)
{
    aclnnStatus status = aclnnMattergenReorderSymmetricEdgesPrepGetWorkspaceSize(
        inputs[0], inputs[1], inputs[2], tensors.pos, tensors.image, tensors.kept, outputs[2], outputs[5],
        &layout.prepSize, &executors.prep);
    if (status != ACL_SUCCESS)
    {
        return status;
    }
    return aclnnMattergenReorderSymmetricEdgesWriteGetWorkspaceSize(
        inputs[0], inputs[1], inputs[3], inputs[4], tensors.pos, tensors.image, tensors.kept, outputs[5], capacity,
        outputs[0], outputs[1], outputs[3], outputs[4], &layout.writeSize, &executors.write);
}

aclnnStatus PreparePhases(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                          int64_t capacity, const ShapeInfo& info, void* base, bool execution, PhaseWorkspace& layout,
                          PhaseTensors& tensors, PhaseExecutors& executors)
{
    if (!mattergen_graph::MakeReorderWorkspace(info.edges, info.images, layout) ||
        !CreateIntermediates(base, execution, layout, info, tensors))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const aclnnStatus status = QueryPhases(inputs, outputs, capacity, tensors, layout, executors);
    if (status != ACL_SUCCESS)
    {
        return status;
    }
    layout.totalSize = layout.intermediateSize;
    if (!mattergen_graph::AppendPhase(layout.totalSize, layout.prepSize, layout.prepOffset) ||
        !mattergen_graph::AppendPhase(layout.totalSize, layout.writeSize, layout.writeOffset))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

bool SavePublicDescription(UniqueExecutor& publicExecutor, const aclTensor* edgeIndex, const aclTensor* cellOffsets,
                           const aclTensor* neighbors, const aclTensor* edgeDist, const aclTensor* edgeVector,
                           int64_t& edgeCapacity, const aclTensor* edgeIndexOut, const aclTensor* cellOffsetsOut,
                           const aclTensor* neighborsNew, const aclTensor* edgeDistOut, const aclTensor* edgeVectorOut,
                           const aclTensor* numEdgesOut)
{
    const aclTensor* capacityTensor = publicExecutor->AllocHostTensor(&edgeCapacity, 1, op::DataType::DT_INT64);
    if (capacityTensor == nullptr)
    {
        return false;
    }
    publicExecutor->GetInputTensors() = {edgeIndex, cellOffsets, neighbors, edgeDist, edgeVector, capacityTensor};
    publicExecutor->GetOutputTensors() = {edgeIndexOut, cellOffsetsOut, neighborsNew,
                                          edgeDistOut,  edgeVectorOut,  numEdgesOut};
    return true;
}

aclnnStatus PreparePublicWorkspace(UniqueExecutor& publicExecutor, const ShapeInfo& info, int64_t capacity,
                                   const aclTensor* numEdgesOut, uint64_t* workspaceSize, PhaseWorkspace& layout,
                                   PhaseTensors& tensors, PhaseExecutors& executors)
{
    const auto& inputs = publicExecutor->GetInputTensors();
    const auto& outputs = publicExecutor->GetOutputTensors();
    const aclnnStatus status = PreparePhases(inputs, outputs, capacity, info, mattergen_graph::RawAddress(numEdgesOut),
                                             false, layout, tensors, executors);
    if (status != ACL_SUCCESS)
    {
        return status;
    }
    *workspaceSize = layout.totalSize;
    return ACL_SUCCESS;
}

bool ValidateExecutionInputs(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                             int64_t& capacity, ShapeInfo& info)
{
    if (inputs.size() != kStoredInputCount || outputs.size() != kPublicOutputCount)
    {
        return false;
    }
    return mattergen_graph::ReadStoredValue(inputs[5], capacity) &&
           Validate(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], capacity, outputs[0], outputs[1], outputs[2],
                    outputs[3], outputs[4], outputs[5], info);
}

aclnnStatus LaunchReorderPhases(void* workspace, uint64_t workspaceSize, const PhaseWorkspace& layout,
                                const PhaseExecutors& executors, aclrtStream stream)
{
    if (workspaceSize < layout.totalSize || (layout.totalSize != 0U && workspace == nullptr))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    aclnnStatus status = aclnnMattergenReorderSymmetricEdgesPrep(
        mattergen_graph::PhaseAddress(workspace, layout.prepOffset, layout.prepSize), layout.prepSize, executors.prep,
        stream);
    if (status == ACL_SUCCESS)
    {
        status = aclnnMattergenReorderSymmetricEdgesWrite(
            mattergen_graph::PhaseAddress(workspace, layout.writeOffset, layout.writeSize), layout.writeSize,
            executors.write, stream);
    }
    return status;
}
}  // namespace

aclnnStatus aclnnMattergenReorderSymmetricEdgesGetWorkspaceSize(
    const aclTensor* edgeIndex, const aclTensor* cellOffsets, const aclTensor* neighbors, const aclTensor* edgeDist,
    const aclTensor* edgeVector, int64_t edgeCapacity, const aclTensor* edgeIndexOut, const aclTensor* cellOffsetsOut,
    const aclTensor* neighborsNew, const aclTensor* edgeDistOut, const aclTensor* edgeVectorOut,
    const aclTensor* numEdgesOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    *workspaceSize = 0;
    *executor = nullptr;
    ShapeInfo info;
    if (!Validate(edgeIndex, cellOffsets, neighbors, edgeDist, edgeVector, edgeCapacity, edgeIndexOut, cellOffsetsOut,
                  neighborsNew, edgeDistOut, edgeVectorOut, numEdgesOut, info))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
#ifdef ACLNN_WITH_BINARY
    static const uint32_t opTypeId =
        op::GenOpTypeId("MattergenReorderSymmetricEdges", MattergenReorderSymmetricEdges_RESOURCES);
    (void)opTypeId;
#endif
    UniqueExecutor publicExecutor("aclnnMattergenReorderSymmetricEdges");
    if (publicExecutor.get() == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!SavePublicDescription(publicExecutor, edgeIndex, cellOffsets, neighbors, edgeDist, edgeVector, edgeCapacity,
                               edgeIndexOut, cellOffsetsOut, neighborsNew, edgeDistOut, edgeVectorOut, numEdgesOut))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PhaseWorkspace layout;
    PhaseTensors tensors;
    PhaseExecutors executors;
    const aclnnStatus status = PreparePublicWorkspace(publicExecutor, info, edgeCapacity, numEdgesOut, workspaceSize,
                                                      layout, tensors, executors);
    if (status != ACL_SUCCESS)
    {
        return status;
    }
    publicExecutor.ReleaseTo(executor);
    return ACL_SUCCESS;
}

aclnnStatus aclnnMattergenReorderSymmetricEdges(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                aclrtStream stream)
{
    if (executor == nullptr || stream == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const auto& inputs = executor->GetInputTensors();
    const auto& outputs = executor->GetOutputTensors();
    int64_t capacity = 0;
    ShapeInfo info;
    if (!ValidateExecutionInputs(inputs, outputs, capacity, info))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PhaseWorkspace probe;
    if (!mattergen_graph::MakeReorderWorkspace(info.edges, info.images, probe) ||
        workspaceSize < probe.intermediateSize || (probe.intermediateSize != 0U && workspace == nullptr))
    {
        return ACL_ERROR_INVALID_PARAM;
    }

    // Empty graphs have no scratch.  Reuse the count address solely as a non-null
    // metadata anchor for zero-length tensor descriptors.
    void* base = workspace;
    bool offsets = true;
    if (probe.intermediateSize == 0U)
    {
        base = mattergen_graph::RawAddress(outputs[5]);
        offsets = false;
    }
    PhaseWorkspace layout;
    PhaseTensors tensors;
    PhaseExecutors executors;
    aclnnStatus status = PreparePhases(inputs, outputs, capacity, info, base, offsets, layout, tensors, executors);
    return status == ACL_SUCCESS ? LaunchReorderPhases(workspace, workspaceSize, layout, executors, stream) : status;
}
