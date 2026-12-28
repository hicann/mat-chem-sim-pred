/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

#include "../../common/mattergen_graph_aclnn_utils.h"
#include "../op_kernel/mattergen_gather_ragged_dense_tiling.h"
#include "aclnn/acl_meta.h"
#include "aclnn/opdev/op_dfx.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn_mattergen_gather_ragged_dense.h"
#include "aclnn_mattergen_gather_ragged_dense_gather_copy.h"
#include "aclnn_mattergen_gather_ragged_dense_zero.h"
#include "mattergen_gather_ragged_dense_host.h"

#ifdef ACLNN_WITH_BINARY
#include "MattergenGatherRaggedDense_op_resource.h"
#endif

namespace
{
using mattergen_graph::IsContiguousViewNd;
using mattergen_graph::IsType;
using mattergen_graph::ReadStoredValue;
using mattergen_graph::ViewDims;

constexpr size_t kStoredInputCount = 6U;
constexpr size_t kPublicOutputCount = 1U;

struct ShapeInfo
{
    MattergenGrdSchedule schedule;
};

struct PhaseWorkspace
{
    uint64_t flatBytes = 0U;
    uint64_t zeroOffset = 0U;
    uint64_t zeroSize = 0U;
    uint64_t copyOffset = 0U;
    uint64_t copySize = 0U;
    uint64_t totalSize = 0U;
    bool runZero = false;
    bool runCopy = false;
};

struct PhaseExecutors
{
    aclOpExecutor* zero = nullptr;
    aclOpExecutor* copy = nullptr;
    ~PhaseExecutors()
    {
        if (copy != nullptr)
        {
            (void)aclDestroyAclOpExecutor(copy);
        }
        if (zero != nullptr)
        {
            (void)aclDestroyAclOpExecutor(zero);
        }
    }
};

struct FlatTensor
{
    aclTensor* ptr = nullptr;
    ~FlatTensor()
    {
        if (ptr != nullptr)
        {
            (void)aclDestroyTensor(ptr);
        }
    }
};

uint64_t AlignUp(uint64_t size) { return MattergenGrdAlignUp(size, MATTERGEN_GRD_WORKSPACE_ALIGN); }

bool HasAddress(const aclTensor* tensor)
{
    void* address = nullptr;
    return tensor != nullptr && aclGetRawTensorAddr(tensor, &address) == ACL_SUCCESS && address != nullptr;
}

bool ValidateTypeAndContiguity(const aclTensor* src, const aclTensor* idSrc, const aclTensor* idEdge,
                               const aclTensor* idSlot, const aclTensor* out)
{
    const std::array<const aclTensor*, 5> tensors = {src, idSrc, idEdge, idSlot, out};
    return std::all_of(tensors.begin(), tensors.end(), IsContiguousViewNd) && IsType(src, ACL_FLOAT) &&
           IsType(out, ACL_FLOAT) && IsType(idSrc, ACL_INT64) && IsType(idEdge, ACL_INT64) && IsType(idSlot, ACL_INT64);
}

bool ValidateDimensionsAndSchedule(const aclTensor* src, const aclTensor* idSrc, const aclTensor* idEdge,
                                   const aclTensor* idSlot, int64_t numEdges, int64_t kmax, const aclTensor* out,
                                   MattergenGrdSchedule& schedule)
{
    const auto srcDims = ViewDims(src);
    const auto idSrcDims = ViewDims(idSrc);
    const auto idEdgeDims = ViewDims(idEdge);
    const auto idSlotDims = ViewDims(idSlot);
    const auto outDims = ViewDims(out);
    if (srcDims.size() != 2U || idSrcDims.size() != 1U || idEdgeDims.size() != 1U || idSlotDims.size() != 1U ||
        outDims.size() != 3U)
    {
        return false;
    }

    return MattergenGrdBuildSchedule(static_cast<uint64_t>(idSrcDims[0]), static_cast<uint64_t>(numEdges),
                                     static_cast<uint64_t>(kmax), static_cast<uint64_t>(srcDims[1]), 1U, schedule) &&
           srcDims[0] == numEdges && idEdgeDims[0] == idSrcDims[0] && idSlotDims[0] == idSrcDims[0] &&
           outDims[0] == numEdges && outDims[1] == kmax && outDims[2] == srcDims[1];
}

bool ValidateAddresses(const aclTensor* src, const aclTensor* idSrc, const aclTensor* idEdge, const aclTensor* idSlot,
                       const aclTensor* out, const MattergenGrdSchedule& schedule)
{
    return (schedule.numWords == 0U || HasAddress(out)) && (schedule.numRows == 0U || HasAddress(src)) &&
           (schedule.numRows == 0U || (HasAddress(idSrc) && HasAddress(idEdge) && HasAddress(idSlot)));
}

bool Validate(const aclTensor* src, const aclTensor* idSrc, const aclTensor* idEdge, const aclTensor* idSlot,
              int64_t numEdges, int64_t kmax, const aclTensor* out, ShapeInfo& info)
{
    if (!ValidateTypeAndContiguity(src, idSrc, idEdge, idSlot, out))
    {
        return false;
    }
    MattergenGrdSchedule schedule;
    if (!ValidateDimensionsAndSchedule(src, idSrc, idEdge, idSlot, numEdges, kmax, out, schedule) ||
        !ValidateAddresses(src, idSrc, idEdge, idSlot, out, schedule))
    {
        return false;
    }
    info.schedule = schedule;
    return true;
}

aclTensor* CreateFlat(int64_t length, void* data)
{
    const int64_t dims[] = {length};
    const int64_t strides[] = {1};
    return aclCreateTensor(dims, 1, ACL_INT64, strides, 0, ACL_FORMAT_ND, dims, 1, data);
}

void InitializeLayout(const ShapeInfo& info, PhaseWorkspace& layout)
{
    layout.runZero = info.schedule.numWords > 0U;
    layout.runCopy = layout.runZero && info.schedule.numRows > 0U;
    layout.flatBytes = layout.runCopy ? info.schedule.flatBytes : 0U;
    layout.zeroOffset = layout.flatBytes;
}

aclnnStatus QueryPhases(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                        int64_t numEdges, int64_t kmax, const aclTensor* flat, PhaseWorkspace& layout,
                        PhaseExecutors& executors)
{
    if (layout.runZero)
    {
        const aclnnStatus status = aclnnMattergenGatherRaggedDenseZeroGetWorkspaceSize(
            inputs[0], inputs[2], inputs[3], numEdges, kmax, outputs[0], flat, &layout.zeroSize, &executors.zero);
        if (status != ACL_SUCCESS)
        {
            return status;
        }
    }
    if (layout.runCopy)
    {
        const aclnnStatus status = aclnnMattergenGatherRaggedDenseGatherCopyGetWorkspaceSize(
            inputs[0], inputs[1], flat, numEdges, kmax, outputs[0], &layout.copySize, &executors.copy);
        if (status != ACL_SUCCESS)
        {
            return status;
        }
    }
    layout.copyOffset = layout.zeroOffset + AlignUp(layout.zeroSize);
    layout.totalSize = layout.copyOffset + layout.copySize;
    return ACL_SUCCESS;
}

aclnnStatus PreparePhases(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                          int64_t numEdges, int64_t kmax, const ShapeInfo& info, void* workspace, bool useWorkspace,
                          void* emptyFlatAddress, PhaseWorkspace& layout, FlatTensor& flat, PhaseExecutors& executors)
{
    InitializeLayout(info, layout);
    if (!layout.runZero)
    {
        return ACL_SUCCESS;
    }
    void* flatAddress = emptyFlatAddress;
    if (useWorkspace && layout.flatBytes > 0U)
    {
        if (workspace == nullptr)
        {
            return ACL_ERROR_INVALID_PARAM;
        }
        flatAddress = workspace;
    }
    flat.ptr = CreateFlat(info.schedule.numRows, flatAddress);
    if (flat.ptr == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    return QueryPhases(inputs, outputs, numEdges, kmax, flat.ptr, layout, executors);
}

void* PhaseAddress(void* workspace, uint64_t offset, uint64_t size)
{
    return size == 0U ? nullptr : static_cast<uint8_t*>(workspace) + offset;
}

bool ReadStoredAttrs(const std::vector<const aclTensor*>& inputs, int64_t& numEdges, int64_t& kmax)
{
    return inputs.size() == kStoredInputCount && ReadStoredValue(inputs[4], numEdges) &&
           ReadStoredValue(inputs[5], kmax);
}

bool SavePublicDescription(UniqueExecutor& publicExecutor, const aclTensor* src, const aclTensor* idSrc,
                           const aclTensor* idEdge, const aclTensor* idSlot, int64_t& numEdges, int64_t& kmax,
                           const aclTensor* out)
{
    const aclTensor* edges = publicExecutor->AllocHostTensor(&numEdges, 1, op::DataType::DT_INT64);
    const aclTensor* slots = publicExecutor->AllocHostTensor(&kmax, 1, op::DataType::DT_INT64);
    if (edges == nullptr || slots == nullptr)
    {
        return false;
    }
    publicExecutor->GetInputTensors() = {src, idSrc, idEdge, idSlot, edges, slots};
    publicExecutor->GetOutputTensors() = {out};
    return true;
}

bool ValidateExecutionInputs(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                             int64_t& numEdges, int64_t& kmax, ShapeInfo& info)
{
    if (inputs.size() != kStoredInputCount || outputs.size() != kPublicOutputCount)
    {
        return false;
    }
    return ReadStoredAttrs(inputs, numEdges, kmax) &&
           Validate(inputs[0], inputs[1], inputs[2], inputs[3], numEdges, kmax, outputs[0], info);
}

bool ValidateWorkspace(const void* workspace, uint64_t workspaceSize, uint64_t requiredSize)
{
    return workspaceSize >= requiredSize && (requiredSize == 0U || workspace != nullptr);
}

aclnnStatus LaunchGatherPhases(void* workspace, const PhaseWorkspace& layout, const PhaseExecutors& executors,
                               aclrtStream stream)
{
    aclnnStatus status = ACL_SUCCESS;
    if (layout.runZero)
    {
        status = aclnnMattergenGatherRaggedDenseZero(PhaseAddress(workspace, layout.zeroOffset, layout.zeroSize),
                                                     layout.zeroSize, executors.zero, stream);
    }
    if (status == ACL_SUCCESS && layout.runCopy)
    {
        status = aclnnMattergenGatherRaggedDenseGatherCopy(PhaseAddress(workspace, layout.copyOffset, layout.copySize),
                                                           layout.copySize, executors.copy, stream);
    }
    return status;
}

aclnnStatus ComputePublicWorkspaceSize(UniqueExecutor& publicExecutor, const ShapeInfo& info, int64_t numEdges,
                                       int64_t kmax, uint64_t* workspaceSize)
{
    const auto& publicInputs = publicExecutor->GetInputTensors();
    const auto& publicOutputs = publicExecutor->GetOutputTensors();
    PhaseWorkspace initialLayout;
    InitializeLayout(info, initialLayout);
    if (!initialLayout.runZero)
    {
        return ACL_SUCCESS;
    }
    void* outputAddress = nullptr;
    if (aclGetRawTensorAddr(publicOutputs[0], &outputAddress) != ACL_SUCCESS)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PhaseWorkspace layout;
    FlatTensor flat;
    PhaseExecutors executors;
    const aclnnStatus status = PreparePhases(publicInputs, publicOutputs, numEdges, kmax, info, nullptr, false,
                                             outputAddress, layout, flat, executors);
    if (status != ACL_SUCCESS)
    {
        return status;
    }
    *workspaceSize = layout.totalSize;
    return ACL_SUCCESS;
}
}  // namespace

aclnnStatus aclnnMattergenGatherRaggedDenseGetWorkspaceSize(const aclTensor* src, const aclTensor* idSrc,
                                                            const aclTensor* idEdge, const aclTensor* idSlot,
                                                            int64_t numEdges, int64_t kmax, const aclTensor* out,
                                                            uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    *workspaceSize = 0U;
    *executor = nullptr;
    ShapeInfo info;
    if (!Validate(src, idSrc, idEdge, idSlot, numEdges, kmax, out, info))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
#ifdef ACLNN_WITH_BINARY
    static const uint32_t opTypeId =
        op::GenOpTypeId("MattergenGatherRaggedDense", MattergenGatherRaggedDense_RESOURCES);
    (void)opTypeId;
#endif
    UniqueExecutor publicExecutor("aclnnMattergenGatherRaggedDense");
    if (publicExecutor.get() == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!SavePublicDescription(publicExecutor, src, idSrc, idEdge, idSlot, numEdges, kmax, out))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const aclnnStatus status = ComputePublicWorkspaceSize(publicExecutor, info, numEdges, kmax, workspaceSize);
    if (status != ACL_SUCCESS)
    {
        return status;
    }
    publicExecutor.ReleaseTo(executor);
    return ACL_SUCCESS;
}

aclnnStatus aclnnMattergenGatherRaggedDense(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream)
{
    if (executor == nullptr || stream == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const auto& inputs = executor->GetInputTensors();
    const auto& outputs = executor->GetOutputTensors();
    int64_t numEdges = 0;
    int64_t kmax = 0;
    ShapeInfo info;
    if (!ValidateExecutionInputs(inputs, outputs, numEdges, kmax, info))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PhaseWorkspace initialLayout;
    InitializeLayout(info, initialLayout);
    if (!initialLayout.runZero)
    {
        return ACL_SUCCESS;
    }
    if (!ValidateWorkspace(workspace, workspaceSize, initialLayout.flatBytes))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    void* outputAddress = nullptr;
    if (aclGetRawTensorAddr(outputs[0], &outputAddress) != ACL_SUCCESS)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PhaseWorkspace layout;
    FlatTensor flat;
    PhaseExecutors executors;
    aclnnStatus status =
        PreparePhases(inputs, outputs, numEdges, kmax, info, workspace, true, outputAddress, layout, flat, executors);
    if (status == ACL_SUCCESS && !ValidateWorkspace(workspace, workspaceSize, layout.totalSize))
    {
        status = ACL_ERROR_INVALID_PARAM;
    }
    return status == ACL_SUCCESS ? LaunchGatherPhases(workspace, layout, executors, stream) : status;
}
