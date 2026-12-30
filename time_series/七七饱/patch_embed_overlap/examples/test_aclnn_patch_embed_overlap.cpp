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
#include "patch_embed_overlap_host.h"

namespace
{

bool VerifyExampleOutputs(const std::vector<float>& hostX, const std::vector<float>& hostZ,
                          const std::vector<int8_t>& hostM, int64_t rows, int64_t length, int64_t patches,
                          int64_t patchLen, int64_t stride, int64_t padMode)
{
    const int8_t expectMask = static_cast<int8_t>((length < patchLen) ? 0 : 1);
    for (int8_t m : hostM)
    {
        if (m != expectMask)
        {
            return false;
        }
    }
    for (int64_t r = 0; r < rows; ++r)
    {
        for (int64_t p = 0; p < patches; ++p)
        {
            for (int64_t d = 0; d < patchLen; ++d)
            {
                const int64_t pos = p * stride + d;
                const float padVal = (padMode == 1) ? hostX[static_cast<size_t>((r + 1) * length - 1)] : 0.0F;
                const float expect = (pos < length) ? hostX[static_cast<size_t>(r * length + pos)] : padVal;
                const float got = hostZ[static_cast<size_t>((r * patches + p) * patchLen + d)];
                if (std::fabs(got - expect) > 0.0F)
                {
                    return false;
                }
            }
        }
    }
    return true;
}

bool RunSingleExample(int64_t batch, int64_t channels, int64_t length, int64_t patchLen, int64_t stride,
                      int64_t padMode, aclrtStream stream)
{
    if (stride <= 0)
    {
        return false;
    }
    const int64_t patches = (stride > 0 && length >= patchLen) ? ((length - patchLen) / stride + 1) : 1;
    const size_t xElems = static_cast<size_t>(batch * channels * length);
    const size_t zElems = static_cast<size_t>(batch * channels * patches * patchLen);
    const size_t mElems = static_cast<size_t>(batch * channels * patches);
    std::vector<float> hostX(xElems);
    for (size_t i = 0; i < xElems; ++i)
    {
        hostX[i] = static_cast<float>(i) * 0.5F - 3.0F;
    }
    void* xDev = nullptr;
    void* zDev = nullptr;
    void* mDev = nullptr;
    bool ok = aclrtMalloc(&xDev, xElems * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&zDev, zElems * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS &&
              aclrtMalloc(&mDev, mElems * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS;
    if (ok)
    {
        ok = aclrtMemcpy(xDev, xElems * sizeof(float), hostX.data(), xElems * sizeof(float),
                         ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS &&
             aclnnPatchEmbedOverlap(xDev, batch, channels, length, zDev, mDev, patchLen, stride, padMode, stream) ==
                 ACL_SUCCESS;
    }
    std::vector<float> hostZ(zElems, 0.0F);
    std::vector<int8_t> hostM(mElems, -1);
    if (ok)
    {
        ok = aclrtMemcpy(hostZ.data(), zElems * sizeof(float), zDev, zElems * sizeof(float),
                         ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS &&
             aclrtMemcpy(hostM.data(), mElems * sizeof(int8_t), mDev, mElems * sizeof(int8_t),
                         ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }
    (void)aclrtFree(xDev);
    (void)aclrtFree(zDev);
    (void)aclrtFree(mDev);
    return ok &&
           VerifyExampleOutputs(hostX, hostZ, hostM, batch * channels, length, patches, patchLen, stride, padMode);
}

}  // namespace

int main(int argc, char** argv)
{
    int32_t deviceId = 0;
    if (argc > 1)
    {
        deviceId = static_cast<int32_t>(std::strtol(argv[1], nullptr, 10));
    }
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(deviceId) != ACL_SUCCESS)
    {
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS)
    {
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
        return 1;
    }
    const bool ok = RunSingleExample(2, 1, 11, 4, 3, 0, stream) && RunSingleExample(1, 1, 2, 4, 2, 1, stream) &&
                    RunSingleExample(16, 8, 336, 16, 8, 0, stream) && RunSingleExample(5, 63, 97, 8, 3, 0, stream);
    (void)aclrtDestroyStream(stream);
    (void)aclrtResetDevice(deviceId);
    (void)aclFinalize();
    if (!ok)
    {
        std::cerr << "FAIL: patch_embed_overlap direct example failed\n";
        return 1;
    }
    std::cout << "PASS: patch_embed_overlap direct example matched reference\n";
    return 0;
}
