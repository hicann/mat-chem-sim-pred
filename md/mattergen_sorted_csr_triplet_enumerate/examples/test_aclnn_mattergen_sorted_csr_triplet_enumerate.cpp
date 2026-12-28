/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdlib>
#include <iostream>
#include <vector>

#include "../../common/mattergen_acl_smoke_utils.h"
#if __has_include("aclnn_mattergen_sorted_csr_triplet_enumerate.h")
#include "aclnn_mattergen_sorted_csr_triplet_enumerate.h"
#else
#include "op_host/mattergen_sorted_csr_triplet_enumerate_host.h"
#endif
using namespace mattergen_smoke;
namespace
{
struct SortedCaseState
{
    DeviceBuffer valueD, ptrD, queryD, baD, caD, ragD, countD, wsD;
    TensorHandle valueT, ptrT, queryT, baT, caT, ragT, countT;
    ExecutorHandle executor;
    uint64_t ws = 0U;
};

struct SortedHostOutput
{
    std::vector<int64_t> ba, ca, rag, count;
};

bool UploadInputs(SortedCaseState& state)
{
    const std::vector<int64_t> value = {2, 0, 1, 3}, ptr = {0, 3, 4}, query = {0, 0, 0, 1};
    return Upload(state.valueD, value, value.size()) && Upload(state.ptrD, ptr, ptr.size()) &&
           Upload(state.queryD, query, query.size());
}

bool InitializeOutputs(SortedCaseState& state, int64_t cap)
{
    return Upload(state.baD, std::vector<int64_t>(cap, 991), cap) &&
           Upload(state.caD, std::vector<int64_t>(cap, 991), cap) &&
           Upload(state.ragD, std::vector<int64_t>(cap, 991), cap) && Allocate(state.countD, sizeof(int64_t));
}

void CreateCaseTensors(SortedCaseState& state, int64_t cap)
{
    state.valueT.ptr = CreateTensor({4}, ACL_INT64, state.valueD.ptr);
    state.ptrT.ptr = CreateTensor({3}, ACL_INT64, state.ptrD.ptr);
    state.queryT.ptr = CreateTensor({4}, ACL_INT64, state.queryD.ptr);
    state.baT.ptr = CreateTensor({cap}, ACL_INT64, state.baD.ptr);
    state.caT.ptr = CreateTensor({cap}, ACL_INT64, state.caD.ptr);
    state.ragT.ptr = CreateTensor({cap}, ACL_INT64, state.ragD.ptr);
    state.countT.ptr = CreateTensor({1}, ACL_INT64, state.countD.ptr);
}

bool NullQueryRejected(const SortedCaseState& state, const aclTensor* value, const aclTensor* ptr, const aclTensor* ba,
                       int64_t cap)
{
    uint64_t nullWs = 0U;
    ExecutorHandle nullExecutor;
    const aclError status = aclnnMattergenSortedCsrTripletEnumerateGetWorkspaceSize(
        value, ptr, state.queryT.ptr, cap, ba, state.caT.ptr, state.ragT.ptr, state.countT.ptr, &nullWs,
        &nullExecutor.ptr);
    return status != ACL_SUCCESS && nullExecutor.ptr == nullptr && nullWs == 0U;
}

bool RejectNullTensorQueries(const SortedCaseState& state, int64_t cap)
{
    TensorHandle nullValueT{CreateTensor({4}, ACL_INT64, nullptr)};
    TensorHandle nullPtrT{CreateTensor({3}, ACL_INT64, nullptr)};
    TensorHandle nullBaT{CreateTensor({cap}, ACL_INT64, nullptr)};
    if (nullValueT.ptr == nullptr || nullPtrT.ptr == nullptr || nullBaT.ptr == nullptr) return false;
    return NullQueryRejected(state, nullValueT.ptr, state.ptrT.ptr, state.baT.ptr, cap) &&
           NullQueryRejected(state, state.valueT.ptr, nullPtrT.ptr, state.baT.ptr, cap) &&
           NullQueryRejected(state, state.valueT.ptr, state.ptrT.ptr, nullBaT.ptr, cap);
}

bool PrepareWorkspace(SortedCaseState& state, int64_t cap)
{
    if (aclnnMattergenSortedCsrTripletEnumerateGetWorkspaceSize(
            state.valueT.ptr, state.ptrT.ptr, state.queryT.ptr, cap, state.baT.ptr, state.caT.ptr, state.ragT.ptr,
            state.countT.ptr, &state.ws, &state.executor.ptr) != ACL_SUCCESS)
    {
        return false;
    }
    return Allocate(state.wsD, state.ws);
}

bool Execute(SortedCaseState& state, aclrtStream stream)
{
    return aclnnMattergenSortedCsrTripletEnumerate(state.wsD.ptr, state.ws, state.executor.ptr, stream) ==
               ACL_SUCCESS &&
           aclrtSynchronizeStream(stream) == ACL_SUCCESS;
}

bool DownloadOutputs(const SortedCaseState& state, int64_t cap, SortedHostOutput& out)
{
    out.ba.resize(cap);
    out.ca.resize(cap);
    out.rag.resize(cap);
    out.count.resize(1);
    return Download(out.ba, state.baD) && Download(out.ca, state.caD) && Download(out.rag, state.ragD) &&
           Download(out.count, state.countD) && out.count[0] == 6;
}

bool VerifyCapacityFailure(const SortedHostOutput& out)
{
    return out.ba == std::vector<int64_t>(5, 991) && out.ca == std::vector<int64_t>(5, 991) &&
           out.rag == std::vector<int64_t>(5, 991);
}

bool VerifyTriplets(const SortedHostOutput& out, int64_t cap)
{
    const std::vector<int64_t> expectedBa = {2, 1, 2, 0, 0, 1}, expectedCa = {0, 0, 1, 1, 2, 2},
                               expectedRag = {0, 1, 0, 1, 0, 1};
    if (cap != 8) return false;
    for (size_t i = 0; i < 6; ++i)
    {
        if (out.ba[i] != expectedBa[i] || out.ca[i] != expectedCa[i] || out.rag[i] != expectedRag[i]) return false;
    }
    return true;
}

bool VerifyReexecution(SortedCaseState& state, aclrtStream stream)
{
    if (aclnnMattergenSortedCsrTripletEnumerate(state.wsD.ptr, state.ws - 1, state.executor.ptr, stream) ==
            ACL_SUCCESS ||
        aclnnMattergenSortedCsrTripletEnumerate(nullptr, state.ws, state.executor.ptr, stream) == ACL_SUCCESS)
    {
        return false;
    }
    return Execute(state, stream);
}

bool Run(AclContext& context, int64_t cap)
{
    SortedCaseState state;
    if (!UploadInputs(state) || !InitializeOutputs(state, cap)) return false;
    CreateCaseTensors(state, cap);
    if (cap == 8 && !RejectNullTensorQueries(state, cap)) return false;
    if (!PrepareWorkspace(state, cap) || !Execute(state, context.stream)) return false;
    SortedHostOutput out;
    if (!DownloadOutputs(state, cap, out)) return false;
    if (cap == 5) return VerifyCapacityFailure(out);
    if (!VerifyTriplets(out, cap)) return false;
    return VerifyReexecution(state, context.stream);
}
}  // namespace
int main(int argc, char** argv)
{
    AclContext context;
    if (!InitAcl(context, argc > 1 ? std::atoi(argv[1]) : 0) || !Run(context, 8) || !Run(context, 5))
    {
        std::cerr << "MattergenSortedCsrTripletEnumerate ACLNN smoke FAILED\n";
        return 1;
    }
    std::cout << "MattergenSortedCsrTripletEnumerate ACLNN smoke PASSED\n";
    return 0;
}
