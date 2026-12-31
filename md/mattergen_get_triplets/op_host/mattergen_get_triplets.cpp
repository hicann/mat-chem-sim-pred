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
#include "aclnn_mattergen_get_triplets.h"
#include "aclnn_mattergen_get_triplets_prep.h"
#include "aclnn_mattergen_get_triplets_write.h"
#ifdef ACLNN_WITH_BINARY
#include "MattergenGetTriplets_op_resource.h"
#endif
namespace
{
constexpr int64_t kMaxSize = std::numeric_limits<int32_t>::max();
struct PhaseWorkspace : mattergen_graph::TripletsWorkspace
{
    uint64_t prepSize = 0, writeSize = 0, prepOffset = 0, writeOffset = 0, totalSize = 0;
};
struct PhaseTensors
{
    aclTensor *degree = nullptr, *start = nullptr, *target = nullptr, *csr = nullptr, *fill = nullptr,
              *offset = nullptr;
    ~PhaseTensors()
    {
        if (offset) (void)aclDestroyTensor(offset);
        if (fill) (void)aclDestroyTensor(fill);
        if (csr) (void)aclDestroyTensor(csr);
        if (target) (void)aclDestroyTensor(target);
        if (start) (void)aclDestroyTensor(start);
        if (degree) (void)aclDestroyTensor(degree);
    }
};
struct PhaseExecutors
{
    aclOpExecutor *prep = nullptr, *write = nullptr;
    ~PhaseExecutors()
    {
        if (write) (void)aclDestroyAclOpExecutor(write);
        if (prep) (void)aclDestroyAclOpExecutor(prep);
    }
};
bool Validate(const aclTensor* edge, int64_t atoms, int64_t capacity, const aclTensor* ba, const aclTensor* ca,
              const aclTensor* ragged, const aclTensor* count, int64_t& edges)
{
    const auto dims = mattergen_graph::Dims(edge);
    if (dims.size() != 2U || dims[0] != 2 || dims[1] < 0 || dims[1] > kMaxSize || atoms <= 0 || atoms > kMaxSize ||
        capacity < 0 || capacity > kMaxSize || !mattergen_graph::IsType(edge, ACL_INT64))
        return false;
    edges = dims[1];
    return mattergen_graph::CheckShape(ba, {capacity}, ACL_INT64) &&
           mattergen_graph::CheckShape(ca, {capacity}, ACL_INT64) &&
           mattergen_graph::CheckShape(ragged, {capacity}, ACL_INT64) &&
           mattergen_graph::CheckShape(count, {1}, ACL_INT64) && mattergen_graph::CheckAddress(edge, edges > 0) &&
           mattergen_graph::CheckAddress(ba, capacity > 0) && mattergen_graph::CheckAddress(ca, capacity > 0) &&
           mattergen_graph::CheckAddress(ragged, capacity > 0) && mattergen_graph::CheckAddress(count, true);
}
bool CreateIntermediates(void* base, bool execution, const PhaseWorkspace& l, int64_t e, int64_t n, PhaseTensors& t)
{
    t.degree = mattergen_graph::CreateVector(n, ACL_INT64,
                                             mattergen_graph::IntermediateAddress(base, l.degreeOffset, execution));
    t.start = mattergen_graph::CreateVector(n + 1, ACL_INT64,
                                            mattergen_graph::IntermediateAddress(base, l.startOffset, execution));
    t.target = mattergen_graph::CreateVector(e, ACL_INT64,
                                             mattergen_graph::IntermediateAddress(base, l.targetOffset, execution));
    t.csr =
        mattergen_graph::CreateVector(e, ACL_INT64, mattergen_graph::IntermediateAddress(base, l.csrOffset, execution));
    t.fill = mattergen_graph::CreateVector(n, ACL_INT64,
                                           mattergen_graph::IntermediateAddress(base, l.fillOffset, execution));
    t.offset = mattergen_graph::CreateVector(
        e + 1, ACL_INT64, mattergen_graph::IntermediateAddress(base, l.outputOffsetOffset, execution));
    return t.degree && t.start && t.target && t.csr && t.fill && t.offset;
}
aclnnStatus Prepare(const std::vector<const aclTensor*>& in, const std::vector<const aclTensor*>& out, int64_t atoms,
                    int64_t capacity, int64_t edges, void* base, bool execution, PhaseWorkspace& l, PhaseTensors& t,
                    PhaseExecutors& x)
{
    if (!mattergen_graph::MakeTripletsWorkspace(edges, atoms, l) ||
        !CreateIntermediates(base, execution, l, edges, atoms, t))
        return ACL_ERROR_INVALID_PARAM;
    aclnnStatus status = aclnnMattergenGetTripletsPrepGetWorkspaceSize(in[0], atoms, t.degree, t.start, t.target, t.csr,
                                                                       t.fill, t.offset, out[3], &l.prepSize, &x.prep);
    if (status != ACL_SUCCESS) return status;
    status = aclnnMattergenGetTripletsWriteGetWorkspaceSize(t.target, t.start, t.csr, t.offset, out[3], atoms, capacity,
                                                            out[0], out[1], out[2], &l.writeSize, &x.write);
    if (status != ACL_SUCCESS) return status;
    l.totalSize = l.intermediateSize;
    if (!mattergen_graph::AppendPhase(l.totalSize, l.prepSize, l.prepOffset) ||
        !mattergen_graph::AppendPhase(l.totalSize, l.writeSize, l.writeOffset))
        return ACL_ERROR_INVALID_PARAM;
    return ACL_SUCCESS;
}
}  // namespace
aclnnStatus aclnnMattergenGetTripletsGetWorkspaceSize(const aclTensor* edgeIndex, int64_t numAtoms,
                                                      int64_t tripletCapacity, const aclTensor* id3Ba,
                                                      const aclTensor* id3Ca, const aclTensor* id3RaggedIdx,
                                                      const aclTensor* numTriplets, uint64_t* workspaceSize,
                                                      aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr) return ACL_ERROR_INVALID_PARAM;
    *workspaceSize = 0;
    *executor = nullptr;
    int64_t edges = 0;
    if (!Validate(edgeIndex, numAtoms, tripletCapacity, id3Ba, id3Ca, id3RaggedIdx, numTriplets, edges))
        return ACL_ERROR_INVALID_PARAM;
#ifdef ACLNN_WITH_BINARY
    static const uint32_t id = op::GenOpTypeId("MattergenGetTriplets", MattergenGetTriplets_RESOURCES);
    (void)id;
#endif
    UniqueExecutor owner("aclnnMattergenGetTriplets");
    if (owner.get() == nullptr) return ACL_ERROR_INVALID_PARAM;
    const aclTensor* atomTensor = owner->AllocHostTensor(&numAtoms, 1, op::DataType::DT_INT64);
    const aclTensor* capTensor = owner->AllocHostTensor(&tripletCapacity, 1, op::DataType::DT_INT64);
    if (atomTensor == nullptr || capTensor == nullptr) return ACL_ERROR_INVALID_PARAM;
    auto& in = owner->GetInputTensors();
    auto& out = owner->GetOutputTensors();
    in = {edgeIndex, atomTensor, capTensor};
    out = {id3Ba, id3Ca, id3RaggedIdx, numTriplets};
    PhaseWorkspace l;
    PhaseTensors t;
    PhaseExecutors x;
    aclnnStatus status =
        Prepare(in, out, numAtoms, tripletCapacity, edges, mattergen_graph::RawAddress(numTriplets), false, l, t, x);
    if (status != ACL_SUCCESS) return status;
    *workspaceSize = l.totalSize;
    owner.ReleaseTo(executor);
    return ACL_SUCCESS;
}
aclnnStatus aclnnMattergenGetTriplets(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                      aclrtStream stream)
{
    if (executor == nullptr || stream == nullptr) return ACL_ERROR_INVALID_PARAM;
    const auto& in = executor->GetInputTensors();
    const auto& out = executor->GetOutputTensors();
    if (in.size() != 3U || out.size() != 4U) return ACL_ERROR_INVALID_PARAM;
    int64_t atoms = 0, capacity = 0, edges = 0;
    if (!mattergen_graph::ReadStoredValue(in[1], atoms) || !mattergen_graph::ReadStoredValue(in[2], capacity) ||
        !Validate(in[0], atoms, capacity, out[0], out[1], out[2], out[3], edges))
        return ACL_ERROR_INVALID_PARAM;
    PhaseWorkspace probe;
    if (!mattergen_graph::MakeTripletsWorkspace(edges, atoms, probe) || workspace == nullptr ||
        workspaceSize < probe.intermediateSize)
        return ACL_ERROR_INVALID_PARAM;
    PhaseWorkspace l;
    PhaseTensors t;
    PhaseExecutors x;
    aclnnStatus status = Prepare(in, out, atoms, capacity, edges, workspace, true, l, t, x);
    if (status == ACL_SUCCESS && workspaceSize < l.totalSize) status = ACL_ERROR_INVALID_PARAM;
    if (status == ACL_SUCCESS)
        status = aclnnMattergenGetTripletsPrep(mattergen_graph::PhaseAddress(workspace, l.prepOffset, l.prepSize),
                                               l.prepSize, x.prep, stream);
    if (status == ACL_SUCCESS)
        status = aclnnMattergenGetTripletsWrite(mattergen_graph::PhaseAddress(workspace, l.writeOffset, l.writeSize),
                                                l.writeSize, x.write, stream);
    return status;
}
