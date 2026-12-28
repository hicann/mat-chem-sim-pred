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
#include "bucket_pack_mask_host.h"

namespace {

struct BpmExampleBufs {
    void* seqs = nullptr;
    void* offsets = nullptr;
    void* packed = nullptr;
    void* mask = nullptr;
    void* inverse = nullptr;
    void* caps = nullptr;
};

int32_t BpmExampleInvoke(aclrtStream bpmStream)
{
    const std::vector<int32_t> hostOffsets = {0, 3, 5};
    const std::vector<float> hostSeqs(5 * 4, 1.0f);
    const int64_t bpmBounds[2] = {2, 4};

    BpmExampleBufs dev{};
    const size_t seqsBytes = hostSeqs.size() * sizeof(float);
    const size_t offBytes = hostOffsets.size() * sizeof(int32_t);
    aclrtMalloc(&dev.seqs, seqsBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dev.offsets, offBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dev.packed, 2 * 3 * 4 * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dev.mask, 2 * 3 * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dev.inverse, 2 * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dev.caps, 2 * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dev.seqs, seqsBytes, hostSeqs.data(), seqsBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dev.offsets, offBytes, hostOffsets.data(), offBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    int32_t rc = aclnnBucketPackMask(
        dev.seqs, dev.offsets, dev.packed, dev.mask, dev.inverse, dev.caps,
        2, 5, 4, 2, 3, false, bpmBounds, 2, 0.0f, 20, bpmStream);
    aclrtSynchronizeStream(bpmStream);

    aclrtFree(dev.seqs);
    aclrtFree(dev.offsets);
    aclrtFree(dev.packed);
    aclrtFree(dev.mask);
    aclrtFree(dev.inverse);
    aclrtFree(dev.caps);
    return rc;
}

}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "bucket_pack_mask example: ACL init failed" << std::endl;
        return 1;
    }
    aclrtStream bpmStream = nullptr;
    aclrtCreateStream(&bpmStream);
    const int32_t status = BpmExampleInvoke(bpmStream);
    std::cout << "aclnnBucketPackMask status=" << status << std::endl;
    aclrtDestroyStream(bpmStream);
    aclrtResetDevice(0);
    aclFinalize();
    return status == ACL_SUCCESS ? 0 : 1;
}
