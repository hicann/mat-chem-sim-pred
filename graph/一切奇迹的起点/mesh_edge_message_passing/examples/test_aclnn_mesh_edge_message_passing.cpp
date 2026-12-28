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
#include "mesh_edge_message_passing_host.h"

namespace {

struct MeshDemoCtx {
    int32_t devId = 0;
    aclrtStream stream = nullptr;
    std::vector<void*> ptrs;

    bool Open(int32_t dev)
    {
        devId = dev;
        if (aclInit(nullptr) != ACL_SUCCESS) {
            return false;
        }
        if (aclrtSetDevice(devId) != ACL_SUCCESS) {
            aclFinalize();
            return false;
        }
        if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
            aclrtResetDevice(devId);
            aclFinalize();
            return false;
        }
        return true;
    }

    template <typename T>
    void* Upload(const std::vector<T>& host)
    {
        void* dev = nullptr;
        size_t bytes = host.size() * sizeof(T);
        if (aclrtMalloc(&dev, bytes > 0 ? bytes : 1U, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS) {
            return nullptr;
        }
        ptrs.push_back(dev);
        if (bytes > 0 && aclrtMemcpy(dev, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
            return nullptr;
        }
        return dev;
    }

    void* AllocBytes(size_t bytes)
    {
        void* dev = nullptr;
        if (aclrtMalloc(&dev, bytes > 0 ? bytes : 1U, ACL_MEM_MALLOC_NORMAL_ONLY) != ACL_SUCCESS) {
            return nullptr;
        }
        ptrs.push_back(dev);
        return dev;
    }

    ~MeshDemoCtx()
    {
        for (void* p : ptrs) {
            aclrtFree(p);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
            aclrtResetDevice(devId);
            aclFinalize();
        }
    }
};

bool MatchesFloatVec(const std::vector<float>& got, const std::vector<float>& ref)
{
    if (got.size() != ref.size()) {
        return false;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        if (std::fabs(got[i] - ref[i]) > 1e-4F) {
            return false;
        }
    }
    return true;
}

}

int main(int argc, char** argv)
{
    int32_t dev = (argc > 1) ? std::atoi(argv[1]) : 0;
    MeshDemoCtx ctx;
    if (!ctx.Open(dev)) {
        std::fprintf(stderr, "MeshEdgeMessagePassing demo: ACL init failed\n");
        return 1;
    }
    void* dNode = ctx.Upload<float>({1.0F, 0.0F, 0.0F, 2.0F});
    void* dEi = ctx.Upload<int32_t>({0, 1});
    void* dEa = ctx.Upload<float>({0.5F});
    void* dWe = ctx.Upload<float>({1.0F, 1.0F, 1.0F, 1.0F, 1.0F});
    void* dBe = ctx.Upload<float>({0.0F});
    void* dWn = ctx.Upload<float>({1.0F, 1.0F, 1.0F, 1.0F, 1.0F, 1.0F});
    void* dBn = ctx.Upload<float>({0.0F, 0.0F});
    void* dNodeOut = ctx.AllocBytes(4U * sizeof(float));
    void* dEdgeOut = ctx.AllocBytes(1U * sizeof(float));
    uint64_t wsSize = aclnnMeshEdgeMessagePassingGetWorkspaceSize(2, 1, 2, 1);
    void* dWs = ctx.AllocBytes(static_cast<size_t>(wsSize));
    int32_t rc = aclnnMeshEdgeMessagePassing(
        dNode, dEi, dEa, dWe, dBe, dWn, dBn, dNodeOut, dEdgeOut,
        2, 1, 2, 1, 0, true, dWs, wsSize, ctx.stream);
    if (rc != ACL_SUCCESS || aclrtSynchronizeStream(ctx.stream) != ACL_SUCCESS) {
        return 1;
    }
    std::vector<float> nodeOut(4, 0.0F);
    std::vector<float> edgeOut(1, 0.0F);
    aclrtMemcpy(nodeOut.data(), 4U * sizeof(float), dNodeOut, 4U * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    aclrtMemcpy(edgeOut.data(), 1U * sizeof(float), dEdgeOut, 1U * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    bool ok = MatchesFloatVec(edgeOut, {3.5F}) && MatchesFloatVec(nodeOut, {2.0F, 1.0F, 5.5F, 7.5F});
    return ok ? 0 : 1;
}
