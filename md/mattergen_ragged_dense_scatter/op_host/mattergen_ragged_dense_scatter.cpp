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
#include <vector>

#include "../../common/mattergen_graph_aclnn_utils.h"
#include "aclnn/acl_meta.h"
#include "aclnn/opdev/op_dfx.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn_mattergen_ragged_dense_scatter.h"
#include "aclnn_mattergen_ragged_dense_scatter_copy.h"
#include "aclnn_mattergen_ragged_dense_scatter_zero.h"
#include "mattergen_ragged_dense_scatter_host.h"
#include "mattergen_ragged_dense_scatter_plan.h"

#ifdef ACLNN_WITH_BINARY
#include "MattergenRaggedDenseScatter_op_resource.h"
#endif

namespace
{
using mattergen_graph::CheckAddress;
using mattergen_graph::CreateVector;
using mattergen_graph::IsContiguousViewNd;
using mattergen_graph::IsType;
using mattergen_graph::PhaseAddress;
using mattergen_graph::ReadStoredValue;
using mattergen_graph::ViewDims;
using mattergen_rds_detail::kWorkspaceAlign;
using mattergen_rds_detail::Plan;

constexpr size_t kStoredInputCount = 5U;
constexpr size_t kPublicOutputCount = 1U;

struct ShapeInfo
{
    Plan plan;
};

struct PhaseSpan
{
    uint64_t offset = 0U;
    uint64_t size = 0U;
    bool run = false;
};

struct PhaseWorkspace
{
    uint64_t flatBytes = 0U;
    PhaseSpan zero;
    PhaseSpan copy;
    uint64_t totalSize = 0U;
};

struct PhaseExecutors
{
    aclOpExecutor* zero = nullptr;
    aclOpExecutor* copy = nullptr;
    ~PhaseExecutors()
    {
        if (copy != nullptr) (void)aclDestroyAclOpExecutor(copy);
        if (zero != nullptr) (void)aclDestroyAclOpExecutor(zero);
    }
};

struct FlatTensor
{
    aclTensor* ptr = nullptr;
    ~FlatTensor()
    {
        if (ptr != nullptr) (void)aclDestroyTensor(ptr);
    }
};

uint64_t AlignUp(uint64_t value)
{
    return value / kWorkspaceAlign * kWorkspaceAlign + (value % kWorkspaceAlign == 0U ? 0U : kWorkspaceAlign);
}

bool IsFloatingType(aclDataType dtype)
{
    // The formal CANN 8.5.2 OPP contract is FP32. The separate Torch direct
    // integration retains FP16/BF16 without weakening ACLNN/OpDef validation.
    return dtype == ACL_FLOAT;
}

uint64_t ElementSize(aclDataType dtype) { return dtype == ACL_FLOAT ? sizeof(float) : sizeof(uint16_t); }

bool HasAddress(const aclTensor* tensor) { return CheckAddress(tensor, true); }

bool ValidateTypeAndContiguity(const aclTensor* src, const aclTensor* idEdge, const aclTensor* idSlot,
                               const aclTensor* out, aclDataType& srcType)
{
    if (!IsContiguousViewNd(src) || !IsContiguousViewNd(idEdge) || !IsContiguousViewNd(idSlot) ||
        !IsContiguousViewNd(out) || !IsType(idEdge, ACL_INT64) || !IsType(idSlot, ACL_INT64))
    {
        return false;
    }
    aclDataType outType = ACL_DT_UNDEFINED;
    return aclGetDataType(src, &srcType) == ACL_SUCCESS && aclGetDataType(out, &outType) == ACL_SUCCESS &&
           IsFloatingType(srcType) && outType == srcType;
}

bool ValidateDimensionsAndMakePlan(const aclTensor* src, const aclTensor* idEdge, const aclTensor* idSlot,
                                   int64_t numEdges, int64_t kmax, const aclTensor* out, aclDataType srcType,
                                   Plan& plan)
{
    const auto srcDims = ViewDims(src);
    const auto edgeDims = ViewDims(idEdge);
    const auto slotDims = ViewDims(idSlot);
    const auto outDims = ViewDims(out);
    if (srcDims.size() != 2U || outDims.size() != 3U || edgeDims.size() != 1U || slotDims.size() != 1U)
    {
        return false;
    }
    return mattergen_rds_detail::MakePlan(srcDims[0], srcDims[1], numEdges, kmax, ElementSize(srcType), 1U, plan) &&
           edgeDims[0] == srcDims[0] && slotDims[0] == srcDims[0] && outDims[0] == numEdges && outDims[1] == kmax &&
           outDims[2] == srcDims[1];
}

bool ValidateAddresses(const aclTensor* src, const aclTensor* idEdge, const aclTensor* idSlot, const aclTensor* out,
                       const Plan& plan)
{
    return (plan.numRows == 0U || (HasAddress(idEdge) && HasAddress(idSlot))) &&
           (plan.numRows == 0U || plan.numCols == 0U || HasAddress(src)) && (plan.outputBytes == 0U || HasAddress(out));
}

bool Validate(const aclTensor* src, const aclTensor* idEdge, const aclTensor* idSlot, int64_t numEdges, int64_t kmax,
              const aclTensor* out, ShapeInfo& info)
{
    aclDataType srcType = ACL_DT_UNDEFINED;
    if (!ValidateTypeAndContiguity(src, idEdge, idSlot, out, srcType))
    {
        return false;
    }
    Plan plan;
    if (!ValidateDimensionsAndMakePlan(src, idEdge, idSlot, numEdges, kmax, out, srcType, plan) ||
        !ValidateAddresses(src, idEdge, idSlot, out, plan))
    {
        return false;
    }
    info.plan = plan;
    return true;
}

bool ReadStoredAttrs(const std::vector<const aclTensor*>& inputs, int64_t& numEdges, int64_t& kmax)
{
    return inputs.size() == kStoredInputCount && ReadStoredValue(inputs[3], numEdges) &&
           ReadStoredValue(inputs[4], kmax);
}

aclTensor* CreateFlat(int64_t length, void* data) { return CreateVector(length, ACL_INT64, data); }

void InitializeLayout(const ShapeInfo& info, PhaseWorkspace& layout)
{
    layout.zero.run = info.plan.outputBytes > 0U;
    layout.copy.run = layout.zero.run && info.plan.numRows > 0U;
    layout.flatBytes = layout.copy.run ? info.plan.flatWorkspaceBytes : 0U;
    layout.zero.offset = layout.flatBytes;
}

aclnnStatus QueryPhases(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                        int64_t numEdges, int64_t kmax, const aclTensor* flat, PhaseWorkspace& layout,
                        PhaseExecutors& executors)
{
    if (layout.zero.run)
    {
        const aclnnStatus status = aclnnMattergenRaggedDenseScatterZeroGetWorkspaceSize(
            inputs[0], inputs[1], inputs[2], numEdges, kmax, outputs[0], flat, &layout.zero.size, &executors.zero);
        if (status != ACL_SUCCESS) return status;
    }
    if (layout.copy.run)
    {
        const aclnnStatus status = aclnnMattergenRaggedDenseScatterCopyGetWorkspaceSize(
            inputs[0], flat, numEdges, kmax, outputs[0], &layout.copy.size, &executors.copy);
        if (status != ACL_SUCCESS) return status;
    }
    layout.copy.offset = layout.zero.offset + AlignUp(layout.zero.size);
    layout.totalSize = layout.copy.offset + layout.copy.size;
    return ACL_SUCCESS;
}

aclnnStatus PreparePhases(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                          int64_t numEdges, int64_t kmax, const ShapeInfo& info, void* workspace, bool useWorkspace,
                          void* emptyFlatAddress, PhaseWorkspace& layout, FlatTensor& flat, PhaseExecutors& executors)
{
    InitializeLayout(info, layout);
    if (!layout.zero.run) return ACL_SUCCESS;
    void* flatAddress = emptyFlatAddress;
    if (useWorkspace && layout.flatBytes > 0U)
    {
        if (workspace == nullptr) return ACL_ERROR_INVALID_PARAM;
        flatAddress = workspace;
    }
    flat.ptr = CreateFlat(static_cast<int64_t>(info.plan.numRows), flatAddress);
    if (flat.ptr == nullptr) return ACL_ERROR_INVALID_PARAM;
    return QueryPhases(inputs, outputs, numEdges, kmax, flat.ptr, layout, executors);
}

aclnnStatus PrepareOutputPhases(const std::vector<const aclTensor*>& inputs,
                                const std::vector<const aclTensor*>& outputs, int64_t numEdges, int64_t kmax,
                                const ShapeInfo& info, void* workspace, bool useWorkspace, PhaseWorkspace& layout,
                                FlatTensor& flat, PhaseExecutors& executors)
{
    void* outputAddress = nullptr;
    if (aclGetRawTensorAddr(outputs[0], &outputAddress) != ACL_SUCCESS)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    return PreparePhases(inputs, outputs, numEdges, kmax, info, workspace, useWorkspace, outputAddress, layout, flat,
                         executors);
}
}  // namespace

aclnnStatus aclnnMattergenRaggedDenseScatterGetWorkspaceSize(const aclTensor* src, const aclTensor* idEdge,
                                                             const aclTensor* idSlot, int64_t numEdges, int64_t kmax,
                                                             const aclTensor* out, uint64_t* workspaceSize,
                                                             aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr) return ACL_ERROR_INVALID_PARAM;
    *workspaceSize = 0U;
    *executor = nullptr;
    ShapeInfo info;
    if (!Validate(src, idEdge, idSlot, numEdges, kmax, out, info)) return ACL_ERROR_INVALID_PARAM;
#ifdef ACLNN_WITH_BINARY
    static const uint32_t opTypeId =
        op::GenOpTypeId("MattergenRaggedDenseScatter", MattergenRaggedDenseScatter_RESOURCES);
    (void)opTypeId;
#endif
    UniqueExecutor publicExecutor("aclnnMattergenRaggedDenseScatter");
    if (publicExecutor.get() == nullptr) return ACL_ERROR_INVALID_PARAM;
    const aclTensor* edges = publicExecutor->AllocHostTensor(&numEdges, 1, op::DataType::DT_INT64);
    const aclTensor* slots = publicExecutor->AllocHostTensor(&kmax, 1, op::DataType::DT_INT64);
    if (edges == nullptr || slots == nullptr) return ACL_ERROR_INVALID_PARAM;
    auto& publicInputs = publicExecutor->GetInputTensors();
    auto& publicOutputs = publicExecutor->GetOutputTensors();
    publicInputs = {src, idEdge, idSlot, edges, slots};
    publicOutputs = {out};

    PhaseWorkspace layout;
    FlatTensor flat;
    PhaseExecutors executors;
    const aclnnStatus status =
        PrepareOutputPhases(publicInputs, publicOutputs, numEdges, kmax, info, nullptr, false, layout, flat, executors);
    if (status != ACL_SUCCESS) return status;
    *workspaceSize = layout.totalSize;
    publicExecutor.ReleaseTo(executor);
    return ACL_SUCCESS;
}

aclnnStatus aclnnMattergenRaggedDenseScatter(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                             aclrtStream stream)
{
    if (executor == nullptr || stream == nullptr) return ACL_ERROR_INVALID_PARAM;
    const auto& inputs = executor->GetInputTensors();
    const auto& outputs = executor->GetOutputTensors();
    if (inputs.size() != kStoredInputCount || outputs.size() != kPublicOutputCount) return ACL_ERROR_INVALID_PARAM;
    int64_t numEdges = 0;
    int64_t kmax = 0;
    ShapeInfo info;
    if (!ReadStoredAttrs(inputs, numEdges, kmax) ||
        !Validate(inputs[0], inputs[1], inputs[2], numEdges, kmax, outputs[0], info))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PhaseWorkspace layout;
    InitializeLayout(info, layout);
    if (!layout.zero.run) return ACL_SUCCESS;
    if (layout.flatBytes > 0U && (workspace == nullptr || workspaceSize < layout.flatBytes))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    FlatTensor flat;
    PhaseExecutors executors;
    aclnnStatus status =
        PrepareOutputPhases(inputs, outputs, numEdges, kmax, info, workspace, true, layout, flat, executors);
    if (status == ACL_SUCCESS && (workspaceSize < layout.totalSize || (workspace == nullptr && layout.totalSize != 0U)))
    {
        status = ACL_ERROR_INVALID_PARAM;
    }
    if (status == ACL_SUCCESS && layout.zero.run)
    {
        status = aclnnMattergenRaggedDenseScatterZero(PhaseAddress(workspace, layout.zero.offset, layout.zero.size),
                                                      layout.zero.size, executors.zero, stream);
    }
    if (status == ACL_SUCCESS && layout.copy.run)
    {
        status = aclnnMattergenRaggedDenseScatterCopy(PhaseAddress(workspace, layout.copy.offset, layout.copy.size),
                                                      layout.copy.size, executors.copy, stream);
    }
    return status;
}
