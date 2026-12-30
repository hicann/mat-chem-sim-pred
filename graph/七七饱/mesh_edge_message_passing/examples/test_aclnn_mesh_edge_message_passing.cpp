/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "mesh_edge_message_passing_host.h"

namespace
{

struct DevBuf
{
    void* ptr = nullptr;
    size_t bytes = 0;

    bool Alloc(size_t nBytes, const void* init)
    {
        bytes = nBytes;
        if (aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return false;
        }
        return (init == nullptr) || (aclrtMemcpy(ptr, bytes, init, bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    }

    ~DevBuf()
    {
        if (ptr != nullptr)
        {
            (void)aclrtFree(ptr);
        }
    }
};

bool RunSingleEdgeDemo(aclrtStream stream)
{
    const std::vector<float> node = {1.0F, 0.0F, 0.0F, 2.0F};
    const std::vector<int32_t> idx = {0, 1};
    const std::vector<float> ea = {0.5F};
    const std::vector<float> we(5, 1.0F);
    const std::vector<float> be = {0.0F};
    const std::vector<float> wn(6, 1.0F);
    const std::vector<float> bn = {0.0F, 0.0F};
    const std::vector<float> expNode = {2.0F, 1.0F, 5.5F, 7.5F};
    const uint64_t wsBytes = aclnnMeshEdgeMessagePassingGetWorkspaceSize(2, 1, 2, 1, 0, true);
    DevBuf dNode, dIdx, dEa, dWe, dBe, dWn, dBn, dNodeOut, dEdgeOut, dWs;
    bool ok = (wsBytes > 0ULL) && dNode.Alloc(16, node.data()) && dIdx.Alloc(8, idx.data()) &&
              dEa.Alloc(4, ea.data()) && dWe.Alloc(20, we.data()) && dBe.Alloc(4, be.data()) &&
              dWn.Alloc(24, wn.data()) && dBn.Alloc(8, bn.data()) && dNodeOut.Alloc(16, nullptr) &&
              dEdgeOut.Alloc(4, nullptr) && dWs.Alloc(wsBytes, nullptr);
    ok = ok && (aclnnMeshEdgeMessagePassing(dNode.ptr, dIdx.ptr, dEa.ptr, dWe.ptr, dBe.ptr, dWn.ptr, dBn.ptr,
                                            dNodeOut.ptr, dEdgeOut.ptr, 2, 1, 2, 1, 0, true, dWs.ptr, wsBytes,
                                            stream) == 0);
    std::vector<float> gotNode(4, 0.0F);
    float gotEdge = 0.0F;
    ok = ok && (aclrtSynchronizeStream(stream) == ACL_SUCCESS) &&
         (aclrtMemcpy(gotNode.data(), 16, dNodeOut.ptr, 16, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
         (aclrtMemcpy(&gotEdge, 4, dEdgeOut.ptr, 4, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    for (size_t i = 0; ok && i < 4U; ++i)
    {
        ok = std::fabs(gotNode[i] - expNode[i]) <= 1e-5F;
    }
    return ok && (std::fabs(gotEdge - 3.5F) <= 1e-5F);
}

}  // namespace

int main()
{
    aclrtStream stream = nullptr;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS || aclrtCreateStream(&stream) != ACL_SUCCESS)
    {
        return 1;
    }
    const bool ok = RunSingleEdgeDemo(stream);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    if (!ok)
    {
        std::cerr << "FAIL: mesh_edge_message_passing demo mismatch\n";
        return 1;
    }
    std::cout << "PASS: mesh_edge_message_passing direct example\n";
    return 0;
}
