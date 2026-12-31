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
#if __has_include("aclnn_mattergen_get_triplets.h")
#include "aclnn_mattergen_get_triplets.h"
#else
#include "op_host/mattergen_get_triplets_host.h"
#endif
using namespace mattergen_smoke;
namespace
{
bool CheckNullInputs(const TensorHandle& edgeT, const TensorHandle& baT, const TensorHandle& caT,
                     const TensorHandle& ragT, const TensorHandle& countT, int64_t cap)
{
    if (cap != 8)
    {
        return true;
    }
    TensorHandle nullEdgeT{CreateTensor({2, 4}, ACL_INT64, nullptr)};
    TensorHandle nullBaT{CreateTensor({cap}, ACL_INT64, nullptr)};
    uint64_t nullWs = 0;
    ExecutorHandle nullExecutor;
    return nullEdgeT.ptr != nullptr && nullBaT.ptr != nullptr &&
           aclnnMattergenGetTripletsGetWorkspaceSize(nullEdgeT.ptr, 2, cap, baT.ptr, caT.ptr, ragT.ptr, countT.ptr,
                                                     &nullWs, &nullExecutor.ptr) != ACL_SUCCESS &&
           nullExecutor.ptr == nullptr && nullWs == 0U &&
           aclnnMattergenGetTripletsGetWorkspaceSize(edgeT.ptr, 2, cap, nullBaT.ptr, caT.ptr, ragT.ptr, countT.ptr,
                                                     &nullWs, &nullExecutor.ptr) != ACL_SUCCESS &&
           nullExecutor.ptr == nullptr && nullWs == 0U;
}

bool CheckCapacityOutputs(const std::vector<int64_t>& ba, const std::vector<int64_t>& ca,
                          const std::vector<int64_t>& rag, int64_t cap)
{
    if (cap == 5)
    {
        return ba == std::vector<int64_t>(5, 991) && ca == std::vector<int64_t>(5, 991) &&
               rag == std::vector<int64_t>(5, 991);
    }
    if (cap != 8)
    {
        return false;
    }
    const std::vector<int64_t> expectedBa = {1, 2, 0, 2, 0, 1}, expectedCa = {0, 0, 1, 1, 2, 2},
                               expectedRag = {0, 1, 0, 1, 0, 1};
    for (size_t i = 0; i < 6; ++i)
    {
        if (ba[i] != expectedBa[i] || ca[i] != expectedCa[i] || rag[i] != expectedRag[i])
        {
            return false;
        }
    }
    return true;
}

bool DownloadAndVerify(const DeviceBuffer& baD, const DeviceBuffer& caD, const DeviceBuffer& ragD,
                       const DeviceBuffer& countD, int64_t cap)
{
    std::vector<int64_t> ba(cap), ca(cap), rag(cap), count(1);
    if (!Download(ba, baD) || !Download(ca, caD) || !Download(rag, ragD) || !Download(count, countD) || count[0] != 6)
    {
        return false;
    }
    return CheckCapacityOutputs(ba, ca, rag, cap);
}

bool CheckExecutionFailures(AclContext& context, const ExecutorHandle& executor, DeviceBuffer& wsD, uint64_t ws)
{
    return aclnnMattergenGetTriplets(wsD.ptr, ws - 1U, executor.ptr, context.stream) != ACL_SUCCESS &&
           aclnnMattergenGetTriplets(nullptr, ws, executor.ptr, context.stream) != ACL_SUCCESS &&
           aclnnMattergenGetTriplets(wsD.ptr, ws, executor.ptr, context.stream) == ACL_SUCCESS &&
           aclrtSynchronizeStream(context.stream) == ACL_SUCCESS;
}

bool RejectBadOutputShape(const TensorHandle& edgeT, const TensorHandle& caT, const TensorHandle& ragT,
                          const TensorHandle& countT, const DeviceBuffer& baD, int64_t cap)
{
    TensorHandle badT{CreateTensor({cap + 1}, ACL_INT64, baD.ptr)};
    uint64_t badWs = 0;
    ExecutorHandle badExecutor;
    return badT.ptr && aclnnMattergenGetTripletsGetWorkspaceSize(edgeT.ptr, 2, cap, badT.ptr, caT.ptr, ragT.ptr,
                                                                 countT.ptr, &badWs, &badExecutor.ptr) != ACL_SUCCESS;
}

bool Run(AclContext& context, int64_t cap)
{
    const std::vector<int64_t> edge = {0, 1, 0, 1, 0, 0, 0, 1};
    DeviceBuffer edgeD;
    if (!Upload(edgeD, edge, edge.size())) return false;
    TensorHandle edgeT{CreateTensor({2, 4}, ACL_INT64, edgeD.ptr)};
    DeviceBuffer baD, caD, ragD, countD, wsD;
    if (!Upload(baD, std::vector<int64_t>(cap, 991), cap) || !Upload(caD, std::vector<int64_t>(cap, 991), cap) ||
        !Upload(ragD, std::vector<int64_t>(cap, 991), cap) || !Allocate(countD, sizeof(int64_t)))
        return false;
    TensorHandle baT{CreateTensor({cap}, ACL_INT64, baD.ptr)}, caT{CreateTensor({cap}, ACL_INT64, caD.ptr)};
    TensorHandle ragT{CreateTensor({cap}, ACL_INT64, ragD.ptr)}, countT{CreateTensor({1}, ACL_INT64, countD.ptr)};
    if (!CheckNullInputs(edgeT, baT, caT, ragT, countT, cap))
    {
        return false;
    }
    uint64_t ws = 0;
    ExecutorHandle executor;
    if (aclnnMattergenGetTripletsGetWorkspaceSize(edgeT.ptr, 2, cap, baT.ptr, caT.ptr, ragT.ptr, countT.ptr, &ws,
                                                  &executor.ptr) != ACL_SUCCESS)
        return false;
    if (!Allocate(wsD, ws) || aclnnMattergenGetTriplets(wsD.ptr, ws, executor.ptr, context.stream) != ACL_SUCCESS ||
        aclrtSynchronizeStream(context.stream) != ACL_SUCCESS)
        return false;
    if (!DownloadAndVerify(baD, caD, ragD, countD, cap))
    {
        return false;
    }
    if (!CheckExecutionFailures(context, executor, wsD, ws))
    {
        return false;
    }
    return RejectBadOutputShape(edgeT, caT, ragT, countT, baD, cap);
}
}  // namespace
int main(int argc, char** argv)
{
    AclContext context;
    if (!InitAcl(context, argc > 1 ? std::atoi(argv[1]) : 0) || !Run(context, 8) || !Run(context, 5))
    {
        std::cerr << "MattergenGetTriplets ACLNN smoke FAILED\n";
        return 1;
    }
    std::cout << "MattergenGetTriplets ACLNN smoke PASSED\n";
    return 0;
}
