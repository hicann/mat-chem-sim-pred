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
#include "aclnn_mattergen_sorted_csr_triplet_enumerate.h"
#include "aclnn_mattergen_sorted_csr_triplet_enumerate_prep.h"
#include "aclnn_mattergen_sorted_csr_triplet_enumerate_write.h"
#ifdef ACLNN_WITH_BINARY
#include "MattergenSortedCsrTripletEnumerate_op_resource.h"
#endif
namespace
{
constexpr int64_t kMaxSize = std::numeric_limits<int32_t>::max();
struct PhaseWorkspace : mattergen_graph::SortedCsrTripletEnumerateWorkspace
{
    uint64_t prepSize = 0, writeSize = 0, prepOffset = 0, writeOffset = 0, totalSize = 0;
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
bool Validate(const aclTensor* value, const aclTensor* ptr, const aclTensor* query, int64_t cap, const aclTensor* ba,
              const aclTensor* ca, const aclTensor* rag, const aclTensor* count, int64_t& queries)
{
    const auto v = mattergen_graph::Dims(value), p = mattergen_graph::Dims(ptr), q = mattergen_graph::Dims(query);
    if (v.size() != 1U || p.size() != 1U || q.size() != 1U || p[0] < 1 || v[0] < 0 || v[0] > kMaxSize || q[0] < 0 ||
        q[0] > kMaxSize || p[0] - 1 > kMaxSize || cap < 0 || cap > kMaxSize ||
        !mattergen_graph::IsType(value, ACL_INT64) || !mattergen_graph::IsType(ptr, ACL_INT64) ||
        !mattergen_graph::IsType(query, ACL_INT64))
        return false;
    queries = q[0];
    return mattergen_graph::CheckShape(ba, {cap}, ACL_INT64) && mattergen_graph::CheckShape(ca, {cap}, ACL_INT64) &&
           mattergen_graph::CheckShape(rag, {cap}, ACL_INT64) && mattergen_graph::CheckShape(count, {1}, ACL_INT64) &&
           mattergen_graph::CheckAddress(value, v[0] > 0) && mattergen_graph::CheckAddress(ptr, true) &&
           mattergen_graph::CheckAddress(query, queries > 0) && mattergen_graph::CheckAddress(ba, cap > 0) &&
           mattergen_graph::CheckAddress(ca, cap > 0) && mattergen_graph::CheckAddress(rag, cap > 0) &&
           mattergen_graph::CheckAddress(count, true);
}
aclnnStatus Prepare(const std::vector<const aclTensor*>& in, const std::vector<const aclTensor*>& out, int64_t cap,
                    int64_t queries, void* base, bool execution, PhaseWorkspace& l, aclTensor*& offset,
                    PhaseExecutors& x)
{
    if (!mattergen_graph::MakeSortedCsrTripletEnumerateWorkspace(queries, l)) return ACL_ERROR_INVALID_PARAM;
    offset = mattergen_graph::CreateVector(queries + 1, ACL_INT64,
                                           mattergen_graph::IntermediateAddress(base, l.outputOffsetOffset, execution));
    if (offset == nullptr) return ACL_ERROR_INVALID_PARAM;
    aclnnStatus status = aclnnMattergenSortedCsrTripletEnumeratePrepGetWorkspaceSize(in[0], in[1], in[2], offset,
                                                                                     out[3], &l.prepSize, &x.prep);
    if (status != ACL_SUCCESS) return status;
    status = aclnnMattergenSortedCsrTripletEnumerateWriteGetWorkspaceSize(
        in[0], in[1], in[2], offset, out[3], cap, out[0], out[1], out[2], &l.writeSize, &x.write);
    if (status != ACL_SUCCESS) return status;
    l.totalSize = l.intermediateSize;
    if (!mattergen_graph::AppendPhase(l.totalSize, l.prepSize, l.prepOffset) ||
        !mattergen_graph::AppendPhase(l.totalSize, l.writeSize, l.writeOffset))
        return ACL_ERROR_INVALID_PARAM;
    return ACL_SUCCESS;
}
}  // namespace
aclnnStatus aclnnMattergenSortedCsrTripletEnumerateGetWorkspaceSize(
    const aclTensor* sortedValue, const aclTensor* rowptr, const aclTensor* query, int64_t tripletCapacity,
    const aclTensor* id3Ba, const aclTensor* id3Ca, const aclTensor* id3RaggedIdx, const aclTensor* numTriplets,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr) return ACL_ERROR_INVALID_PARAM;
    *workspaceSize = 0;
    *executor = nullptr;
    int64_t queries = 0;
    if (!Validate(sortedValue, rowptr, query, tripletCapacity, id3Ba, id3Ca, id3RaggedIdx, numTriplets, queries))
        return ACL_ERROR_INVALID_PARAM;
#ifdef ACLNN_WITH_BINARY
    static const uint32_t id =
        op::GenOpTypeId("MattergenSortedCsrTripletEnumerate", MattergenSortedCsrTripletEnumerate_RESOURCES);
    (void)id;
#endif
    UniqueExecutor owner("aclnnMattergenSortedCsrTripletEnumerate");
    if (owner.get() == nullptr) return ACL_ERROR_INVALID_PARAM;
    const aclTensor* capTensor = owner->AllocHostTensor(&tripletCapacity, 1, op::DataType::DT_INT64);
    if (capTensor == nullptr) return ACL_ERROR_INVALID_PARAM;
    auto& in = owner->GetInputTensors();
    auto& out = owner->GetOutputTensors();
    in = {sortedValue, rowptr, query, capTensor};
    out = {id3Ba, id3Ca, id3RaggedIdx, numTriplets};
    PhaseWorkspace l;
    aclTensor* offset = nullptr;
    PhaseExecutors x;
    aclnnStatus status =
        Prepare(in, out, tripletCapacity, queries, mattergen_graph::RawAddress(numTriplets), false, l, offset, x);
    if (offset != nullptr) (void)aclDestroyTensor(offset);
    if (status != ACL_SUCCESS) return status;
    *workspaceSize = l.totalSize;
    owner.ReleaseTo(executor);
    return ACL_SUCCESS;
}
aclnnStatus aclnnMattergenSortedCsrTripletEnumerate(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                    aclrtStream stream)
{
    if (executor == nullptr || stream == nullptr) return ACL_ERROR_INVALID_PARAM;
    const auto& in = executor->GetInputTensors();
    const auto& out = executor->GetOutputTensors();
    if (in.size() != 4U || out.size() != 4U) return ACL_ERROR_INVALID_PARAM;
    int64_t cap = 0, queries = 0;
    if (!mattergen_graph::ReadStoredValue(in[3], cap) ||
        !Validate(in[0], in[1], in[2], cap, out[0], out[1], out[2], out[3], queries))
        return ACL_ERROR_INVALID_PARAM;
    PhaseWorkspace probe;
    if (!mattergen_graph::MakeSortedCsrTripletEnumerateWorkspace(queries, probe) || workspace == nullptr ||
        workspaceSize < probe.intermediateSize)
        return ACL_ERROR_INVALID_PARAM;
    PhaseWorkspace l;
    aclTensor* offset = nullptr;
    PhaseExecutors x;
    aclnnStatus status = Prepare(in, out, cap, queries, workspace, true, l, offset, x);
    if (status == ACL_SUCCESS && workspaceSize < l.totalSize) status = ACL_ERROR_INVALID_PARAM;
    if (status == ACL_SUCCESS)
        status = aclnnMattergenSortedCsrTripletEnumeratePrep(
            mattergen_graph::PhaseAddress(workspace, l.prepOffset, l.prepSize), l.prepSize, x.prep, stream);
    if (status == ACL_SUCCESS)
        status = aclnnMattergenSortedCsrTripletEnumerateWrite(
            mattergen_graph::PhaseAddress(workspace, l.writeOffset, l.writeSize), l.writeSize, x.write, stream);
    if (offset != nullptr) (void)aclDestroyTensor(offset);
    return status;
}
