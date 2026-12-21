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
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

#include "aclnn/acl_meta.h"
#include "aclnn/opdev/op_dfx.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn_mace_pbc_radius_neighbor_list.h"
#include "aclnn_mace_pbc_radius_nl_emit.h"
#include "aclnn_mace_pbc_radius_nl_expand.h"
#include "aclnn_mace_pbc_radius_nl_mask.h"

#ifdef ACLNN_WITH_BINARY
#include "MacePbcRadiusNeighborList_op_resource.h"
#endif

namespace
{
constexpr int64_t kMaxN = 4096;
constexpr int64_t kMaxGraphs = 4096;
constexpr int64_t kMaxShifts = 1024;
constexpr int64_t kMaxGraphN = 256;
constexpr uint64_t kMaxMaskBytes = 1ULL << 30;
constexpr uint64_t kWorkspaceAlign = 64U;
constexpr size_t kStoredInputCount = 7U;
constexpr size_t kPublicOutputCount = 4U;

struct PublicAttrs
{
    float cutoff = 0.0F;
    int64_t eMax = 0;
    int64_t maxGraphN = 0;
};

struct ShapeInfo
{
    int64_t n = 0;
    int64_t graphs = 0;
    int64_t shifts = 0;
    uint64_t maskBytes = 0;
};

struct PhaseWorkspace
{
    uint64_t maskOffset = 0;
    uint64_t maskBytes = 0;
    uint64_t rowCountsOffset = 0;
    uint64_t rowGraphOffset = 0;
    uint64_t sidOffset = 0;
    uint64_t rowBytes = 0;
    uint64_t sidBytes = 0;
    uint64_t intermediateSize = 0;
    uint64_t maskPhaseOffset = 0;
    uint64_t maskPhaseSize = 0;
    uint64_t emitPhaseOffset = 0;
    uint64_t emitPhaseSize = 0;
    uint64_t expandPhaseOffset = 0;
    uint64_t expandPhaseSize = 0;
    uint64_t totalSize = 0;
};

struct PhaseTensors
{
    aclTensor* mask = nullptr;
    aclTensor* rowCounts = nullptr;
    aclTensor* rowGraph = nullptr;
    aclTensor* sid = nullptr;
    ~PhaseTensors()
    {
        if (sid != nullptr) (void)aclDestroyTensor(sid);
        if (rowGraph != nullptr) (void)aclDestroyTensor(rowGraph);
        if (rowCounts != nullptr) (void)aclDestroyTensor(rowCounts);
        if (mask != nullptr) (void)aclDestroyTensor(mask);
    }
};

struct PhaseExecutors
{
    aclOpExecutor* mask = nullptr;
    aclOpExecutor* emit = nullptr;
    aclOpExecutor* expand = nullptr;
    ~PhaseExecutors()
    {
        if (expand != nullptr) (void)aclDestroyAclOpExecutor(expand);
        if (emit != nullptr) (void)aclDestroyAclOpExecutor(emit);
        if (mask != nullptr) (void)aclDestroyAclOpExecutor(mask);
    }
};

uint64_t AlignUp(uint64_t size) { return (size + kWorkspaceAlign - 1U) / kWorkspaceAlign * kWorkspaceAlign; }

std::vector<int64_t> Dims(const aclTensor* tensor)
{
    if (tensor == nullptr) return {};
    int64_t* rawDims = nullptr;
    uint64_t count = 0;
    const aclnnStatus status = aclGetStorageShape(tensor, &rawDims, &count);
    // CWE-401 fix: guard ACL-owned metadata before vector allocation can throw.
    const std::unique_ptr<int64_t[]> dims(rawDims);
    if (status != ACL_SUCCESS || dims == nullptr) return {};
    try
    {
        return std::vector<int64_t>(dims.get(), dims.get() + count);
    }
    catch (...)
    {
        // CWE-755 fix: turn metadata allocation failure into validation failure.
        return {};
    }
}

bool IsType(const aclTensor* tensor, aclDataType expected)
{
    aclDataType actual = ACL_DT_UNDEFINED;
    return tensor != nullptr && aclGetDataType(tensor, &actual) == ACL_SUCCESS && actual == expected;
}

bool CheckShape(const aclTensor* tensor, const std::vector<int64_t>& expected, aclDataType dtype)
{
    return Dims(tensor) == expected && IsType(tensor, dtype);
}

bool ValidatePublicInputs(const aclTensor* positions, const aclTensor* ptr, const aclTensor* cell,
                          const aclTensor* shifts, const PublicAttrs& attrs, ShapeInfo& info)
{
    const auto posDims = Dims(positions);
    const auto ptrDims = Dims(ptr);
    const auto cellDims = Dims(cell);
    const auto shiftDims = Dims(shifts);
    if (posDims.size() != 2U || posDims[1] != 3 || ptrDims.size() != 1U || ptrDims[0] < 2 || cellDims.size() != 3U ||
        cellDims[1] != 3 || cellDims[2] != 3 || shiftDims.size() != 2U || shiftDims[1] != 3 ||
        !IsType(positions, ACL_FLOAT) || !IsType(ptr, ACL_INT32) || !IsType(cell, ACL_FLOAT) ||
        !IsType(shifts, ACL_INT32))
    {
        return false;
    }
    info.n = posDims[0];
    info.graphs = ptrDims[0] - 1;
    info.shifts = shiftDims[0];
    return info.n >= 1 && info.n <= kMaxN && info.graphs >= 1 && info.graphs <= kMaxGraphs &&
           cellDims[0] == info.graphs && info.shifts >= 1 && info.shifts <= kMaxShifts && std::isfinite(attrs.cutoff) &&
           attrs.cutoff > 0.0F && attrs.eMax >= 0 && attrs.eMax <= INT32_MAX && attrs.maxGraphN >= 1 &&
           attrs.maxGraphN <= info.n && attrs.maxGraphN <= kMaxGraphN;
}

bool ValidatePublicOutputs(const PublicAttrs& attrs, const ShapeInfo& info, const aclTensor* edgeIndex,
                           const aclTensor* unitShifts, const aclTensor* numEdgesPerGraph,
                           const aclTensor* numEdgesTotal)
{
    const uint64_t pairBound =
        static_cast<uint64_t>(info.n) * static_cast<uint64_t>(info.n - 1) * static_cast<uint64_t>(info.shifts) +
        static_cast<uint64_t>(info.n) * static_cast<uint64_t>(info.shifts - 1);
    if (pairBound > static_cast<uint64_t>(INT32_MAX)) return false;
    return CheckShape(edgeIndex, {2, attrs.eMax}, ACL_INT32) && CheckShape(unitShifts, {3, attrs.eMax}, ACL_INT32) &&
           CheckShape(numEdgesPerGraph, {info.graphs}, ACL_INT32) && CheckShape(numEdgesTotal, {1}, ACL_INT32);
}

bool Validate(const aclTensor* positions, const aclTensor* ptr, const aclTensor* cell, const aclTensor* shifts,
              const PublicAttrs& attrs, const aclTensor* edgeIndex, const aclTensor* unitShifts,
              const aclTensor* numEdgesPerGraph, const aclTensor* numEdgesTotal, ShapeInfo& info)
{
    ShapeInfo candidate;
    if (!ValidatePublicInputs(positions, ptr, cell, shifts, attrs, candidate) ||
        !ValidatePublicOutputs(attrs, candidate, edgeIndex, unitShifts, numEdgesPerGraph, numEdgesTotal))
        return false;
    const uint64_t tileJ = std::max<uint64_t>(256U, (static_cast<uint64_t>(attrs.maxGraphN) + 63U) / 64U * 64U);
    candidate.maskBytes = static_cast<uint64_t>(candidate.n) * static_cast<uint64_t>(candidate.shifts) * (tileJ / 8U);
    if (candidate.maskBytes > kMaxMaskBytes) return false;
    info = candidate;
    return true;
}

void InitializeLayout(const ShapeInfo& info, int64_t eMax, PhaseWorkspace& layout)
{
    layout.maskBytes = info.maskBytes;
    layout.rowBytes = static_cast<uint64_t>(info.n) * sizeof(int32_t);
    layout.sidBytes = static_cast<uint64_t>(eMax) * sizeof(int32_t);
    layout.maskOffset = 0;
    layout.rowCountsOffset = AlignUp(layout.maskBytes);
    layout.rowGraphOffset = layout.rowCountsOffset + AlignUp(layout.rowBytes);
    layout.sidOffset = layout.rowGraphOffset + AlignUp(layout.rowBytes);
    layout.intermediateSize = layout.sidOffset + AlignUp(layout.sidBytes);
}

aclTensor* CreateVector(int64_t length, aclDataType dtype, void* data)
{
    const int64_t dims[] = {length};
    const int64_t strides[] = {1};
    return aclCreateTensor(dims, 1, dtype, strides, 0, ACL_FORMAT_ND, dims, 1, data);
}

void* IntermediateAddress(void* base, uint64_t offset, bool useOffsets)
{
    return static_cast<uint8_t*>(base) + (useOffsets ? offset : 0U);
}

bool CreateIntermediates(void* base, bool useOffsets, const PhaseWorkspace& layout, int64_t n, int64_t eMax,
                         PhaseTensors& tensors)
{
    if (base == nullptr) return false;
    tensors.mask = CreateVector(static_cast<int64_t>(layout.maskBytes), ACL_UINT8,
                                IntermediateAddress(base, layout.maskOffset, useOffsets));
    tensors.rowCounts = CreateVector(n, ACL_INT32, IntermediateAddress(base, layout.rowCountsOffset, useOffsets));
    tensors.rowGraph = CreateVector(n, ACL_INT32, IntermediateAddress(base, layout.rowGraphOffset, useOffsets));
    tensors.sid = CreateVector(eMax, ACL_INT32, IntermediateAddress(base, layout.sidOffset, useOffsets));
    return tensors.mask != nullptr && tensors.rowCounts != nullptr && tensors.rowGraph != nullptr &&
           tensors.sid != nullptr;
}

aclnnStatus QueryPhases(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                        const PublicAttrs& attrs, const PhaseTensors& tensors, PhaseWorkspace& layout,
                        PhaseExecutors& executors)
{
    aclnnStatus status = aclnnMacePbcRadiusNlMaskGetWorkspaceSize(
        inputs[0], inputs[1], inputs[2], inputs[3], attrs.cutoff, attrs.eMax, attrs.maxGraphN, tensors.mask,
        tensors.rowCounts, tensors.rowGraph, &layout.maskPhaseSize, &executors.mask);
    if (status != ACL_SUCCESS) return status;
    status = aclnnMacePbcRadiusNlEmitGetWorkspaceSize(
        inputs[1], inputs[3], tensors.mask, tensors.rowCounts, tensors.rowGraph, attrs.cutoff, attrs.eMax,
        attrs.maxGraphN, outputs[0], tensors.sid, outputs[2], outputs[3], &layout.emitPhaseSize, &executors.emit);
    if (status != ACL_SUCCESS) return status;
    status = aclnnMacePbcRadiusNlExpandGetWorkspaceSize(tensors.sid, inputs[3], outputs[3], attrs.eMax, outputs[1],
                                                        &layout.expandPhaseSize, &executors.expand);
    return status;
}

aclnnStatus PreparePhases(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                          const PublicAttrs& attrs, const ShapeInfo& info, void* base, bool useOffsets,
                          PhaseWorkspace& layout, PhaseTensors& tensors, PhaseExecutors& executors)
{
    if (!CreateIntermediates(base, useOffsets, layout, info.n, attrs.eMax, tensors))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const aclnnStatus status = QueryPhases(inputs, outputs, attrs, tensors, layout, executors);
    if (status != ACL_SUCCESS) return status;
    layout.maskPhaseOffset = layout.intermediateSize;
    layout.emitPhaseOffset = layout.maskPhaseOffset + AlignUp(layout.maskPhaseSize);
    layout.expandPhaseOffset = layout.emitPhaseOffset + AlignUp(layout.emitPhaseSize);
    layout.totalSize = layout.expandPhaseOffset + layout.expandPhaseSize;
    return ACL_SUCCESS;
}

void* PhaseAddress(void* workspace, uint64_t offset, uint64_t size)
{
    return size == 0U ? nullptr : static_cast<uint8_t*>(workspace) + offset;
}

template <typename T>
bool ReadStoredValue(const aclTensor* tensor, T& value)
{
    void* address = nullptr;
    if (tensor == nullptr || aclGetRawTensorAddr(tensor, &address) != ACL_SUCCESS || address == nullptr)
    {
        return false;
    }
    value = *static_cast<const T*>(address);
    return true;
}

bool ReadStoredAttrs(const std::vector<const aclTensor*>& inputs, PublicAttrs& attrs)
{
    return inputs.size() == kStoredInputCount && ReadStoredValue(inputs[4], attrs.cutoff) &&
           ReadStoredValue(inputs[5], attrs.eMax) && ReadStoredValue(inputs[6], attrs.maxGraphN);
}
}  // namespace

aclnnStatus aclnnMacePbcRadiusNeighborListGetWorkspaceSize(const aclTensor* positions, const aclTensor* ptr,
                                                           const aclTensor* cell, const aclTensor* shifts,
                                                           double cutoff, int64_t eMax, int64_t maxGraphN,
                                                           const aclTensor* edgeIndex, const aclTensor* unitShifts,
                                                           const aclTensor* numEdgesPerGraph,
                                                           const aclTensor* numEdgesTotal, uint64_t* workspaceSize,
                                                           aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr) return ACL_ERROR_INVALID_PARAM;
    *executor = nullptr;
    const PublicAttrs attrs{static_cast<float>(cutoff), eMax, maxGraphN};
    ShapeInfo info;
    if (!Validate(positions, ptr, cell, shifts, attrs, edgeIndex, unitShifts, numEdgesPerGraph, numEdgesTotal, info))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
#ifdef ACLNN_WITH_BINARY
    static const uint32_t opTypeId = op::GenOpTypeId("MacePbcRadiusNeighborList", MacePbcRadiusNeighborList_RESOURCES);
    (void)opTypeId;
#endif
    UniqueExecutor publicExecutor("aclnnMacePbcRadiusNeighborList");
    if (publicExecutor.get() == nullptr) return ACL_ERROR_INVALID_PARAM;
    const aclTensor* cutoffTensor = publicExecutor->AllocHostTensor(&attrs.cutoff, 1, op::DataType::DT_FLOAT);
    const aclTensor* eMaxTensor = publicExecutor->AllocHostTensor(&attrs.eMax, 1, op::DataType::DT_INT64);
    const aclTensor* maxGraphNTensor = publicExecutor->AllocHostTensor(&attrs.maxGraphN, 1, op::DataType::DT_INT64);
    if (cutoffTensor == nullptr || eMaxTensor == nullptr || maxGraphNTensor == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    auto& publicInputs = publicExecutor->GetInputTensors();
    auto& publicOutputs = publicExecutor->GetOutputTensors();
    publicInputs = {positions, ptr, cell, shifts, cutoffTensor, eMaxTensor, maxGraphNTensor};
    publicOutputs = {edgeIndex, unitShifts, numEdgesPerGraph, numEdgesTotal};

    void* queryAddress = nullptr;
    if (aclGetRawTensorAddr(numEdgesTotal, &queryAddress) != ACL_SUCCESS || queryAddress == nullptr)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PhaseWorkspace layout;
    InitializeLayout(info, eMax, layout);
    PhaseTensors tensors;
    PhaseExecutors executors;
    const aclnnStatus status =
        PreparePhases(publicInputs, publicOutputs, attrs, info, queryAddress, false, layout, tensors, executors);
    if (status != ACL_SUCCESS) return status;
    *workspaceSize = layout.totalSize;
    publicExecutor.ReleaseTo(executor);
    return ACL_SUCCESS;
}

aclnnStatus aclnnMacePbcRadiusNeighborList(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream)
{
    if (executor == nullptr || stream == nullptr) return ACL_ERROR_INVALID_PARAM;
    const auto& inputs = executor->GetInputTensors();
    const auto& outputs = executor->GetOutputTensors();
    if (inputs.size() != kStoredInputCount || outputs.size() != kPublicOutputCount)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PublicAttrs attrs;
    ShapeInfo info;
    if (!ReadStoredAttrs(inputs, attrs) || !Validate(inputs[0], inputs[1], inputs[2], inputs[3], attrs, outputs[0],
                                                     outputs[1], outputs[2], outputs[3], info))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PhaseWorkspace layout;
    InitializeLayout(info, attrs.eMax, layout);
    if (workspace == nullptr || workspaceSize < layout.intermediateSize)
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    PhaseTensors tensors;
    PhaseExecutors executors;
    aclnnStatus status = PreparePhases(inputs, outputs, attrs, info, workspace, true, layout, tensors, executors);
    if (status == ACL_SUCCESS && workspaceSize < layout.totalSize)
    {
        status = ACL_ERROR_INVALID_PARAM;
    }
    if (status == ACL_SUCCESS)
    {
        status = aclnnMacePbcRadiusNlMask(PhaseAddress(workspace, layout.maskPhaseOffset, layout.maskPhaseSize),
                                          layout.maskPhaseSize, executors.mask, stream);
    }
    if (status == ACL_SUCCESS)
    {
        status = aclnnMacePbcRadiusNlEmit(PhaseAddress(workspace, layout.emitPhaseOffset, layout.emitPhaseSize),
                                          layout.emitPhaseSize, executors.emit, stream);
    }
    if (status == ACL_SUCCESS)
    {
        status = aclnnMacePbcRadiusNlExpand(PhaseAddress(workspace, layout.expandPhaseOffset, layout.expandPhaseSize),
                                            layout.expandPhaseSize, executors.expand, stream);
    }
    return status;
}
