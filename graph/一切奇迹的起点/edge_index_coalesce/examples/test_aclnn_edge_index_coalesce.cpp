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
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "acl/acl.h"
#include "edge_index_coalesce_host.h"

namespace {

void ReleaseCoalesceBuffers(const std::vector<void*>& memList, aclrtStream st, int32_t dev)
{
    for (size_t idx = 0; idx < memList.size(); ++idx) {
        if (memList[idx] != nullptr) {
            aclrtFree(memList[idx]);
        }
    }
    if (st != nullptr) {
        aclrtDestroyStream(st);
    }
    aclrtResetDevice(dev);
    aclFinalize();
}

void* AllocAndCopyH2D(const void* hostData, size_t nbytes, std::vector<void*>& tracker)
{
    void* devBuf = nullptr;
    size_t req = (nbytes > 0U) ? nbytes : 1U;
    if (aclrtMalloc(&devBuf, req, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return nullptr;
    }
    tracker.push_back(devBuf);
    if (hostData != nullptr && nbytes > 0U) {
        if (aclrtMemcpy(devBuf, nbytes, hostData, nbytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            return nullptr;
        }
    }
    return devBuf;
}

bool VerifyCoalesceOutputs(
    const std::vector<int32_t>& outSrc, const std::vector<int32_t>& outDst,
    const std::vector<float>& outAttr, const std::vector<int32_t>& inverse)
{
    bool keyOk = (outSrc == std::vector<int32_t>({0, 3})) && (outDst == std::vector<int32_t>({1, 2}));
    bool invOk = (inverse == std::vector<int32_t>({0, 0, 1}));
    bool attrOk = (outAttr.size() == 2U) && (std::fabs(outAttr[0] - 3.0F) < 1e-5F) &&
                  (std::fabs(outAttr[1] - 5.0F) < 1e-5F);
    return keyOk && invOk && attrOk;
}

}

int main(int argc, char** argv)
{
    int32_t devId = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(devId) != ACL_SUCCESS) {
        std::fprintf(stderr, "EdgeIndexCoalesce example: device init failed\n");
        return 1;
    }
    aclrtStream st = nullptr;
    if (aclrtCreateStream(&st) != ACL_SUCCESS) {
        aclrtResetDevice(devId);
        aclFinalize();
        return 1;
    }
    std::vector<void*> tracker;
    const std::vector<int32_t> hSrc = {0, 0, 3};
    const std::vector<int32_t> hDst = {1, 1, 2};
    const std::vector<float> hAttr = {1.0F, 2.0F, 5.0F};
    void* dSrc = AllocAndCopyH2D(hSrc.data(), hSrc.size() * sizeof(int32_t), tracker);
    void* dDst = AllocAndCopyH2D(hDst.data(), hDst.size() * sizeof(int32_t), tracker);
    void* dAttr = AllocAndCopyH2D(hAttr.data(), hAttr.size() * sizeof(float), tracker);
    void* dOutSrc = AllocAndCopyH2D(nullptr, 2U * sizeof(int32_t), tracker);
    void* dOutDst = AllocAndCopyH2D(nullptr, 2U * sizeof(int32_t), tracker);
    void* dOutAttr = AllocAndCopyH2D(nullptr, 2U * sizeof(float), tracker);
    void* dInv = AllocAndCopyH2D(nullptr, 3U * sizeof(int32_t), tracker);
    uint64_t wsBytes = aclnnEdgeIndexCoalesceGetWorkspaceSize(3, 2, 1);
    void* dWs = AllocAndCopyH2D(nullptr, static_cast<size_t>(wsBytes), tracker);
    int32_t status = aclnnEdgeIndexCoalesce(
        dSrc, dDst, dAttr, dOutSrc, dOutDst, dOutAttr, dInv, 3, 2, 1, 4, dWs, wsBytes, st);
    bool pass = (status == ACL_SUCCESS) && (aclrtSynchronizeStream(st) == ACL_SUCCESS);
    std::vector<int32_t> outSrc(2, -1);
    std::vector<int32_t> outDst(2, -1);
    std::vector<float> outAttr(2, 0.0F);
    std::vector<int32_t> inv(3, -1);
    if (pass) {
        aclrtMemcpy(outSrc.data(), 2U * sizeof(int32_t), dOutSrc, 2U * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(outDst.data(), 2U * sizeof(int32_t), dOutDst, 2U * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(outAttr.data(), 2U * sizeof(float), dOutAttr, 2U * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(inv.data(), 3U * sizeof(int32_t), dInv, 3U * sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
        pass = VerifyCoalesceOutputs(outSrc, outDst, outAttr, inv);
    }
    ReleaseCoalesceBuffers(tracker, st, devId);
    return pass ? 0 : 1;
}
