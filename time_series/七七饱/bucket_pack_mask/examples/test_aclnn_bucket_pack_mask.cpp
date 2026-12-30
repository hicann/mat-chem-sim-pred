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
#include "bucket_pack_mask_host.h"

namespace
{

struct DemoBufs
{
    void* seqs = nullptr;
    void* off = nullptr;
    void* bnd = nullptr;
    void* pack = nullptr;
    void* mask = nullptr;
    void* inv = nullptr;
    void* caps = nullptr;

    ~DemoBufs()
    {
        if (seqs != nullptr) (void)aclrtFree(seqs);
        if (off != nullptr) (void)aclrtFree(off);
        if (bnd != nullptr) (void)aclrtFree(bnd);
        if (pack != nullptr) (void)aclrtFree(pack);
        if (mask != nullptr) (void)aclrtFree(mask);
        if (inv != nullptr) (void)aclrtFree(inv);
        if (caps != nullptr) (void)aclrtFree(caps);
    }
};

bool AllocAndUpload(const std::vector<float>& seqs, const std::vector<int32_t>& offsets,
                    const std::vector<int32_t>& bounds, int64_t batch, int64_t groups, int64_t cap, int64_t channels,
                    DemoBufs* b)
{
    const size_t seqBytes = seqs.size() * sizeof(float);
    const size_t packBytes = static_cast<size_t>(groups * cap * channels) * sizeof(float);
    const size_t maskBytes = static_cast<size_t>(groups * cap);
    const size_t offBytes = offsets.size() * sizeof(int32_t);
    const size_t bndBytes = bounds.size() * sizeof(int32_t);
    const bool allocOk =
        aclrtMalloc(&b->seqs, seqBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&b->off, offBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&b->bnd, bndBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&b->pack, packBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&b->mask, maskBytes, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&b->inv, static_cast<size_t>(batch) * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
        aclrtMalloc(&b->caps, static_cast<size_t>(groups) * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    return allocOk && aclrtMemcpy(b->seqs, seqBytes, seqs.data(), seqBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
           aclrtMemcpy(b->off, offBytes, offsets.data(), offBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
           aclrtMemcpy(b->bnd, bndBytes, bounds.data(), bndBytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

bool CheckDemoOut(const DemoBufs& bufs, int64_t batch, int64_t groups, int64_t cap, int64_t channels, float firstSeq)
{
    std::vector<float> hostPack(static_cast<size_t>(groups * cap * channels), 0.0F);
    std::vector<int8_t> hostMask(static_cast<size_t>(groups * cap), 0);
    std::vector<int32_t> hostInv(static_cast<size_t>(batch), 0);
    std::vector<int32_t> hostCaps(static_cast<size_t>(groups), 0);
    const bool dlOk =
        aclrtMemcpy(hostPack.data(), hostPack.size() * sizeof(float), bufs.pack, hostPack.size() * sizeof(float),
                    ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
        aclrtMemcpy(hostMask.data(), hostMask.size(), bufs.mask, hostMask.size(), ACL_MEMCPY_DEVICE_TO_HOST) ==
            ACL_SUCCESS &&
        aclrtMemcpy(hostInv.data(), hostInv.size() * sizeof(int32_t), bufs.inv, hostInv.size() * sizeof(int32_t),
                    ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
        aclrtMemcpy(hostCaps.data(), hostCaps.size() * sizeof(int32_t), bufs.caps, hostCaps.size() * sizeof(int32_t),
                    ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    const std::vector<int32_t> expectInv = {0, -1, 5, 2, -1};
    const std::vector<int32_t> expectCaps = {5, 5};
    const bool matched = dlOk && hostInv == expectInv && hostCaps == expectCaps && hostMask[0] == 1 &&
                         hostMask[9] == 1 && std::fabs(hostPack[0] - firstSeq) < 1e-6F;
    if (!matched)
    {
        std::cerr << "dlOk=" << dlOk << " caps=" << hostCaps[0] << "," << hostCaps[1] << " inv=" << hostInv[0] << ","
                  << hostInv[1] << "," << hostInv[2] << "," << hostInv[3] << "," << hostInv[4]
                  << " m0=" << static_cast<int>(hostMask[0]) << " m9=" << static_cast<int>(hostMask[9])
                  << " p0=" << hostPack[0] << '\n';
    }
    return matched;
}

bool RunDemoCase(aclrtStream stream)
{
    const std::vector<int32_t> offsets = {0, 2, 2, 7, 10, 20};
    const std::vector<int32_t> bounds = {4, 8};
    const int64_t batch = 5;
    const int64_t rows = 20;
    const int64_t channels = 4;
    const int64_t groups = 2;
    const int64_t cap = 5;
    std::vector<float> seqs(static_cast<size_t>(rows * channels));
    for (size_t i = 0; i < seqs.size(); ++i)
    {
        seqs[i] = static_cast<float>(i) * 0.25F + 1.0F;
    }

    DemoBufs bufs;
    if (!AllocAndUpload(seqs, offsets, bounds, batch, groups, cap, channels, &bufs))
    {
        return false;
    }
    if (aclnnBucketPackMask(bufs.seqs, bufs.off, bufs.bnd, batch, rows, channels, groups, cap, 2, false, -1.5F,
                            bufs.pack, bufs.mask, bufs.inv, bufs.caps, stream) != ACL_SUCCESS)
    {
        return false;
    }
    return CheckDemoOut(bufs, batch, groups, cap, channels, seqs[0]);
}

}  // namespace

int main(int argc, char** argv)
{
    const int32_t deviceId = (argc > 1) ? std::atoi(argv[1]) : 0;
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(deviceId) != ACL_SUCCESS)
    {
        std::cerr << "Failed to initialize ACL device " << deviceId << '\n';
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS)
    {
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return 1;
    }
    const bool ok = RunDemoCase(stream);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    if (!ok)
    {
        std::cerr << "FAIL: BucketPackMask example mismatch\n";
        return 1;
    }
    std::cout << "PASS: BucketPackMask example matched reference\n";
    return 0;
}
