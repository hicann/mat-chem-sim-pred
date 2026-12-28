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
#include "sliding_window_gather_host.h"

namespace {

struct SwgExampleSpec {
    int64_t steps;
    int64_t channels;
    int64_t win;
    int64_t stride;
    int64_t dilation;
};

int SwgRunExample(const SwgExampleSpec& spec)
{
    const int64_t winCount = (spec.steps - ((spec.win - 1) * spec.dilation + 1)) / spec.stride + 1;
    std::vector<float> hostSeq(static_cast<size_t>(spec.steps * spec.channels), 0.0f);
    for (size_t i = 0; i < hostSeq.size(); ++i) {
        hostSeq[i] = static_cast<float>(i) * 0.25f;
    }
    std::vector<int32_t> hostIdx(static_cast<size_t>(winCount * spec.win), 0);
    const size_t seqBytes = hostSeq.size() * sizeof(float);
    const size_t outBytes = static_cast<size_t>(winCount * spec.win * spec.channels) * sizeof(float);
    const size_t idxBytes = hostIdx.size() * sizeof(int32_t);

    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    void* devSeq = nullptr;
    void* devOut = nullptr;
    void* devIdx = nullptr;
    aclrtMalloc(&devSeq, seqBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devOut, outBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devIdx, idxBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(devSeq, seqBytes, hostSeq.data(), seqBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    const int32_t rc = aclnnSlidingWindowGather(
        devSeq, devOut, devIdx, spec.steps, spec.channels, spec.win, spec.stride, spec.dilation, 20, stream);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(hostIdx.data(), idxBytes, devIdx, idxBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    std::cout << "aclnnSlidingWindowGather rc=" << rc << " idx[0]=" << hostIdx[0] << std::endl;

    aclrtFree(devSeq);
    aclrtFree(devOut);
    aclrtFree(devIdx);
    aclrtDestroyStream(stream);
    return (rc == ACL_SUCCESS) ? 0 : 1;
}

}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "SwgExample ACL initialization failed" << std::endl;
        return 1;
    }
    const SwgExampleSpec spec{64, 4, 16, 8, 1};
    const int exitCode = SwgRunExample(spec);
    aclrtResetDevice(0);
    aclFinalize();
    return exitCode;
}
