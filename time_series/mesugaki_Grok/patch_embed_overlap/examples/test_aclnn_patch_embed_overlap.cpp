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
#include "patch_embed_overlap_host.h"

namespace {

int32_t PeoTestRunExample(aclrtStream peoStream)
{
    constexpr int64_t kBatch = 2;
    constexpr int64_t kChannels = 4;
    constexpr int64_t kSeqLen = 32;
    constexpr int64_t kPatchLen = 16;
    constexpr int64_t kStride = 8;
    constexpr int64_t kPatches = (kSeqLen - kPatchLen) / kStride + 1;

    std::vector<float> hostSeq(kBatch * kChannels * kSeqLen, 1.0f);
    void* devSeq = nullptr;
    void* devPatches = nullptr;
    void* devMask = nullptr;
    const size_t seqBytes = hostSeq.size() * sizeof(float);
    aclrtMalloc(&devSeq, seqBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devPatches, static_cast<size_t>(kBatch * kChannels * kPatches * kPatchLen) * sizeof(float),
                ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&devMask, static_cast<size_t>(kBatch * kChannels * kPatches) * sizeof(int8_t),
                ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(devSeq, seqBytes, hostSeq.data(), seqBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    const int32_t status = aclnnPatchEmbedOverlap(
        devSeq, devPatches, devMask, kBatch, kChannels, kSeqLen, kPatchLen, kStride, "zero", 20, peoStream);
    aclrtSynchronizeStream(peoStream);
    aclrtFree(devSeq);
    aclrtFree(devPatches);
    aclrtFree(devMask);
    return status;
}

}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "PatchEmbedOverlap example ACL init failed" << std::endl;
        return 1;
    }
    aclrtStream peoStream = nullptr;
    aclrtCreateStream(&peoStream);
    const int32_t peoRc = PeoTestRunExample(peoStream);
    std::cout << "aclnnPatchEmbedOverlap rc=" << peoRc << std::endl;
    aclrtDestroyStream(peoStream);
    aclrtResetDevice(0);
    aclFinalize();
    return peoRc == ACL_SUCCESS ? 0 : 1;
}
