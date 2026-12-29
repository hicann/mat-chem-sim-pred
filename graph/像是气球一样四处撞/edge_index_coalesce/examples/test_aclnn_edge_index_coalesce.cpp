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
#include "edge_index_coalesce_host.h"

namespace
{

struct DevBuf
{
    void* ptr = nullptr;

    bool Alloc(size_t bytes, const void* init)
    {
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

bool RunBasicDemo(aclrtStream stream)
{
    const std::vector<int32_t> src = {0, 0, 3};
    const std::vector<int32_t> dst = {1, 1, 2};
    const std::vector<float> attr = {1.0F, 2.0F, 5.0F};
    const uint64_t wsBytes = aclnnEdgeIndexCoalesceGetWorkspaceSize(3, 1, 4, 2);
    DevBuf dSrc, dDst, dAttr, dOutSrc, dOutDst, dOutAttr, dInv, dWs;
    bool ok = (wsBytes > 0ULL) && dSrc.Alloc(12, src.data()) && dDst.Alloc(12, dst.data()) &&
              dAttr.Alloc(12, attr.data()) && dOutSrc.Alloc(8, nullptr) && dOutDst.Alloc(8, nullptr) &&
              dOutAttr.Alloc(8, nullptr) && dInv.Alloc(12, nullptr) && dWs.Alloc(wsBytes, nullptr);
    ok = ok && (aclnnEdgeIndexCoalesce(dSrc.ptr, dDst.ptr, dAttr.ptr, dOutSrc.ptr, dOutDst.ptr, dOutAttr.ptr, dInv.ptr,
                                       3, 1, 4, 2, dWs.ptr, wsBytes, stream) == 0);
    std::vector<int32_t> gotSrc(2, -1);
    std::vector<int32_t> gotDst(2, -1);
    std::vector<float> gotAttr(2, 0.0F);
    std::vector<int32_t> gotInv(3, -1);
    ok = ok && (aclrtSynchronizeStream(stream) == ACL_SUCCESS) &&
         (aclrtMemcpy(gotSrc.data(), 8, dOutSrc.ptr, 8, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
         (aclrtMemcpy(gotDst.data(), 8, dOutDst.ptr, 8, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
         (aclrtMemcpy(gotAttr.data(), 8, dOutAttr.ptr, 8, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) &&
         (aclrtMemcpy(gotInv.data(), 12, dInv.ptr, 12, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
    return ok && gotSrc == std::vector<int32_t>({0, 3}) && gotDst == std::vector<int32_t>({1, 2}) &&
           gotInv == std::vector<int32_t>({0, 0, 1}) && std::fabs(gotAttr[0] - 3.0F) <= 1e-5F &&
           std::fabs(gotAttr[1] - 5.0F) <= 1e-5F;
}

}  // namespace

int main()
{
    aclrtStream stream = nullptr;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS || aclrtCreateStream(&stream) != ACL_SUCCESS)
    {
        return 1;
    }
    const bool ok = RunBasicDemo(stream);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(0);
    (void)aclFinalize();
    if (!ok)
    {
        std::cerr << "FAIL: edge_index_coalesce demo mismatch\n";
        return 1;
    }
    std::cout << "PASS: edge_index_coalesce direct example\n";
    return 0;
}
