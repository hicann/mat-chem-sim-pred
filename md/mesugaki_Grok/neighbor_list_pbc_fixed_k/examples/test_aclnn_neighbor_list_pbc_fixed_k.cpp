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
#include <cstdlib>
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "neighbor_list_pbc_fixed_k_host.h"

namespace {

struct NlpTestDeviceBufs {
    void* pos = nullptr;
    void* box = nullptr;
    void* idx = nullptr;
    void* dist = nullptr;
    void* num = nullptr;
};

struct NlpTestHostData {
    std::vector<float> pos;
    std::vector<float> box;
    std::vector<int32_t> idx;
    std::vector<float> dist;
    std::vector<int32_t> num;
};

void NlpTestCheckAcl(aclError status, const char* callSite)
{
    if (status != ACL_SUCCESS) {
        std::cerr << "[nlp_smoke] " << callSite << " failed with code=" << status << std::endl;
        std::exit(1);
    }
}

void NlpTestAllocAndUpload(const NlpTestHostData& host, NlpTestDeviceBufs& dev)
{
    const size_t posBytes = host.pos.size() * sizeof(float);
    const size_t boxBytes = host.box.size() * sizeof(float);
    NlpTestCheckAcl(aclrtMalloc(&dev.pos, posBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc_pos");
    NlpTestCheckAcl(aclrtMalloc(&dev.box, boxBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc_box");
    NlpTestCheckAcl(aclrtMalloc(&dev.idx, host.idx.size() * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST), "malloc_idx");
    NlpTestCheckAcl(aclrtMalloc(&dev.dist, host.dist.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST), "malloc_dist");
    NlpTestCheckAcl(aclrtMalloc(&dev.num, host.num.size() * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST), "malloc_num");
    NlpTestCheckAcl(aclrtMemcpy(dev.pos, posBytes, host.pos.data(), posBytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d_pos");
    NlpTestCheckAcl(aclrtMemcpy(dev.box, boxBytes, host.box.data(), boxBytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d_box");
}

void NlpTestDownloadResults(const NlpTestDeviceBufs& dev, NlpTestHostData& host)
{
    const size_t idxBytes = host.idx.size() * sizeof(int32_t);
    const size_t distBytes = host.dist.size() * sizeof(float);
    const size_t numBytes = host.num.size() * sizeof(int32_t);
    NlpTestCheckAcl(aclrtMemcpy(host.idx.data(), idxBytes, dev.idx, idxBytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h_idx");
    NlpTestCheckAcl(aclrtMemcpy(host.dist.data(), distBytes, dev.dist, distBytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h_dist");
    NlpTestCheckAcl(aclrtMemcpy(host.num.data(), numBytes, dev.num, numBytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h_num");
}

void NlpTestReleaseAll(NlpTestDeviceBufs& dev, aclrtStream stream, int deviceId)
{
    (void)aclrtFree(dev.pos);
    (void)aclrtFree(dev.box);
    (void)aclrtFree(dev.idx);
    (void)aclrtFree(dev.dist);
    (void)aclrtFree(dev.num);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
}

}  // namespace

int main(int argc, char** argv)
{
    const int deviceId = argc > 1 ? std::atoi(argv[1]) : 0;
    constexpr int64_t batchVal = 1;
    constexpr int64_t atomVal = 2;
    constexpr int64_t kVal = 4;
    constexpr float cutoffVal = 3.0f;

    NlpTestHostData host;
    host.pos = {1.0f, 1.0f, 1.0f, 9.0f, 1.0f, 1.0f};
    host.box = {10.0f, 0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f, 0.0f, 10.0f};
    host.idx.assign(static_cast<size_t>(batchVal * atomVal * kVal), -1);
    host.dist.assign(static_cast<size_t>(batchVal * atomVal * kVal), 0.0f);
    host.num.assign(static_cast<size_t>(batchVal * atomVal), 0);

    NlpTestCheckAcl(aclInit(nullptr), "aclInit");
    NlpTestCheckAcl(aclrtSetDevice(deviceId), "aclrtSetDevice");
    aclrtStream stream = nullptr;
    NlpTestCheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");

    NlpTestDeviceBufs dev;
    NlpTestAllocAndUpload(host, dev);
    const int32_t ret = aclnnNeighborListPbcFixedK(
        dev.pos, dev.box, dev.idx, dev.dist, dev.num, batchVal, atomVal, kVal, cutoffVal, 20, stream);
    int exitCode = 0;
    if (ret != ACL_SUCCESS) {
        std::cerr << "aclnnNeighborListPbcFixedK failed, ret=" << ret << std::endl;
        exitCode = 1;
    } else {
        NlpTestCheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream");
        NlpTestDownloadResults(dev, host);
        if (host.num[0] != 1 || host.idx[0] != 1 || std::fabs(host.dist[0] - 2.0f) > 1e-5f) {
            std::cerr << "smoke mismatch: num=" << host.num[0]
                      << " idx=" << host.idx[0] << " dist=" << host.dist[0] << std::endl;
            exitCode = 1;
        } else {
            std::cout << "NeighborListPbcFixedK ACL smoke OK, min-image dist=" << host.dist[0] << std::endl;
        }
    }
    NlpTestReleaseAll(dev, stream, deviceId);
    return exitCode;
}
