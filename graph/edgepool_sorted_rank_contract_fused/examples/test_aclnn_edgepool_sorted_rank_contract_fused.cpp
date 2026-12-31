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
#include <iostream>

#include "acl/acl.h"
#include "edgepool_sorted_rank_contract_fused_host.h"

namespace
{
constexpr int64_t kNodes = 4;
constexpr int64_t kEdges = 3;

struct EdgepoolHostData
{
    int32_t order[kEdges] = {2, 0, 1};
    int32_t edge_index[kEdges * 2] = {0, 1, 2, 1, 2, 3};
    float score[kEdges] = {0.2F, 0.3F, 0.4F};
    int32_t cluster[kNodes] = {};
    int32_t selected_edge[kNodes] = {};
    float cluster_score[kNodes] = {};
    int32_t counts[2] = {};
};

bool FreeBuffers(void* (&buffers)[8])
{
    bool ok = true;
    for (void* buffer : buffers)
    {
        if (buffer != nullptr)
        {
            ok = (aclrtFree(buffer) == ACL_SUCCESS) && ok;
        }
    }
    return ok;
}

bool AllocateBuffers(void* (&buffers)[8], const size_t (&sizes)[8])
{
    for (size_t index = 0; index < 8; ++index)
    {
        void* ptr = nullptr;
        if (aclrtMalloc(&ptr, sizes[index], ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS || !ptr)
        {
            FreeBuffers(buffers);
            return false;
        }
        buffers[index] = ptr;
    }
    return true;
}

bool CopyInputsToDevice(void* (&buffers)[8], const EdgepoolHostData& host)
{
    return aclrtMemcpy(buffers[0], sizeof(host.order), host.order, sizeof(host.order), ACL_MEMCPY_HOST_TO_DEVICE) ==
               ACL_SUCCESS &&
           aclrtMemcpy(buffers[1], sizeof(host.edge_index), host.edge_index, sizeof(host.edge_index),
                       ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
           aclrtMemcpy(buffers[2], sizeof(host.score), host.score, sizeof(host.score), ACL_MEMCPY_HOST_TO_DEVICE) ==
               ACL_SUCCESS;
}

bool CopyOutputsToHost(void* (&buffers)[8], EdgepoolHostData& host)
{
    return aclrtMemcpy(host.cluster, sizeof(host.cluster), buffers[3], sizeof(host.cluster),
                       ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
           aclrtMemcpy(host.selected_edge, sizeof(host.selected_edge), buffers[4], sizeof(host.selected_edge),
                       ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
           aclrtMemcpy(host.cluster_score, sizeof(host.cluster_score), buffers[5], sizeof(host.cluster_score),
                       ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
           aclrtMemcpy(host.counts, sizeof(host.counts), buffers[6], sizeof(host.counts), ACL_MEMCPY_DEVICE_TO_HOST) ==
               ACL_SUCCESS;
}

bool IsSmokePassed(const EdgepoolHostData& host, int32_t undersized, int32_t result)
{
    return undersized == ACL_ERROR_INVALID_PARAM && result == 0 && host.counts[0] == 2 && host.counts[1] == 2 &&
           host.cluster[0] == 1 && host.cluster[1] == 1 && host.cluster[2] == 0 && host.cluster[3] == 0 &&
           host.selected_edge[0] == 2 && host.selected_edge[1] == 0 &&
           host.cluster_score[0] == host.score[2] && host.cluster_score[1] == host.score[0];
}
}  // namespace

int RunSmoke(aclrtStream stream, bool& sync_failed)
{
    EdgepoolHostData host;
    const uint64_t required = aclnnEdgepoolSortedRankContractFusedGetWorkspaceSize(kNodes, kEdges);
    if (required == 0 || required == UINT64_MAX || required > SIZE_MAX) return 3;
    void* buffers[8] = {};
    const size_t sizes[] = {
        sizeof(host.order),         sizeof(host.edge_index),    sizeof(host.score),  sizeof(host.cluster),
        sizeof(host.selected_edge), sizeof(host.cluster_score), sizeof(host.counts), static_cast<size_t>(required)};
    if (!AllocateBuffers(buffers, sizes))
    {
        return 3;
    }
    if (!CopyInputsToDevice(buffers, host))
    {
        FreeBuffers(buffers);
        return 4;
    }
    const int32_t undersized =
        aclnnEdgepoolSortedRankContractFused(buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5],
                                             buffers[6], kNodes, kEdges, buffers[7], required - 1, stream);
    const int32_t result =
        aclnnEdgepoolSortedRankContractFused(buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5],
                                             buffers[6], kNodes, kEdges, buffers[7], required, stream);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS)
    {
        // CWE-416: do not release buffers still in flight; reset this example's device in main.
        sync_failed = true;
        return 5;
    }
    if (result == ACL_SUCCESS && !CopyOutputsToHost(buffers, host))
    {
        FreeBuffers(buffers);
        return 6;
    }
    const bool passed = IsSmokePassed(host, undersized, result);
    std::cout << (passed ? "passed" : "failed") << " result=" << result << " selected=" << host.counts[0]
              << " clusters=" << host.counts[1] << std::endl;
    return FreeBuffers(buffers) && passed ? 0 : 10;
}

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS)
    {
        return 1;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS)
    {
        aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS)
    {
        aclrtResetDevice(0);
        aclFinalize();
        return 2;
    }
    bool sync_failed = false;
    const int result = RunSmoke(stream, sync_failed);
    // Only this standalone example owns the device. If synchronization failed,
    // defer outstanding resources to device teardown, never to a caller-owned stream.
    const bool streamOk = sync_failed || aclrtDestroyStream(stream) == ACL_SUCCESS;
    const auto resetStatus = aclrtResetDevice(0);
    const auto finalStatus = aclFinalize();
    if (!streamOk || resetStatus != ACL_SUCCESS || finalStatus != ACL_SUCCESS)
    {
        std::cerr << "EdgePool cleanup failed: smoke=" << result << " streamOk=" << streamOk
                  << " reset=" << resetStatus << " finalize=" << finalStatus << std::endl;
        return 11;
    }
    return result;
}
