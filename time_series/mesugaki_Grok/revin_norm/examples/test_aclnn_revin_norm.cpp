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
#include <vector>

#include "acl/acl.h"
#include "revin_norm_host.h"

namespace {

struct RevinExampleBuffers {
    void* devX = nullptr;
    void* devY = nullptr;
    void* devMean = nullptr;
    void* devStd = nullptr;
};

int32_t RevinExampleRun(aclrtStream revinStream)
{
    constexpr int64_t kRevinBatch = 2;
    constexpr int64_t kRevinSeq = 16;
    constexpr int64_t kRevinChan = 4;
    const size_t xBytes = static_cast<size_t>(kRevinBatch * kRevinSeq * kRevinChan) * sizeof(float);
    const size_t statBytes = static_cast<size_t>(kRevinBatch * kRevinChan) * sizeof(float);
    std::vector<float> hostIn(static_cast<size_t>(kRevinBatch * kRevinSeq * kRevinChan), 1.0f);
    for (size_t idx = 0; idx < hostIn.size(); ++idx) {
        hostIn[idx] = static_cast<float>(static_cast<int64_t>(idx % 7) - 3) * 0.5f;
    }
    std::vector<float> hostMean(static_cast<size_t>(kRevinBatch * kRevinChan), 0.0f);

    RevinExampleBuffers buf;
    aclrtMalloc(&buf.devX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.devY, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.devMean, statBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.devStd, statBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(buf.devX, xBytes, hostIn.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    int32_t status = aclnnRevInNorm(
        buf.devX, nullptr, nullptr, buf.devY, buf.devMean, buf.devStd,
        kRevinBatch, kRevinSeq, kRevinChan, 1e-5f, false, 20, revinStream);
    aclrtSynchronizeStream(revinStream);
    aclrtMemcpy(hostMean.data(), statBytes, buf.devMean, statBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << "aclnnRevInNorm status=" << status << " mean0=" << hostMean[0] << std::endl;

    aclrtFree(buf.devX);
    aclrtFree(buf.devY);
    aclrtFree(buf.devMean);
    aclrtFree(buf.devStd);
    return status;
}

}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "RevIN example ACL init failed" << std::endl;
        return 1;
    }
    aclrtStream revinStream = nullptr;
    aclrtCreateStream(&revinStream);
    int32_t status = RevinExampleRun(revinStream);
    aclrtDestroyStream(revinStream);
    aclrtResetDevice(0);
    aclFinalize();
    return status == ACL_SUCCESS ? 0 : 1;
}
