/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "body_slice_extract_host.h"

#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace
{
struct SmokeDeviceBuffers
{
    aclrtStream stream = nullptr;
    void* dx = nullptr;
    void* dst = nullptr;
    void* dsz = nullptr;
    void* dsp = nullptr;
    void* dy = nullptr;
    bool devSet = false;
};

bool AllocAndUpload(SmokeDeviceBuffers& buf, const std::vector<float>& hx, const std::vector<int32_t>& hst,
                    const std::vector<int32_t>& hsz, const std::vector<int32_t>& hsp)
{
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        return false;
    }
    buf.devSet = true;
    if (aclrtCreateStream(&buf.stream) != ACL_SUCCESS) {
        return false;
    }
    const bool allocOk =
        (aclrtMalloc(&buf.dx, 256, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
        (aclrtMalloc(&buf.dst, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
        (aclrtMalloc(&buf.dsz, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    const bool allocOk2 =
        (aclrtMalloc(&buf.dsp, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS) &&
        (aclrtMalloc(&buf.dy, 32, ACL_MEM_MALLOC_HUGE_FIRST) == ACL_SUCCESS);
    if (!allocOk || !allocOk2) {
        return false;
    }
    const bool cp1 =
        (aclrtMemcpy(buf.dx, 256, hx.data(), 256, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
        (aclrtMemcpy(buf.dst, 12, hst.data(), 12, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    const bool cp2 =
        (aclrtMemcpy(buf.dsz, 12, hsz.data(), 12, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS) &&
        (aclrtMemcpy(buf.dsp, 12, hsp.data(), 12, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS);
    return cp1 && cp2;
}

void ReleaseDeviceBuffers(SmokeDeviceBuffers& buf)
{
    if (buf.dy != nullptr) {
        aclrtFree(buf.dy);
    }
    if (buf.dsp != nullptr) {
        aclrtFree(buf.dsp);
    }
    if (buf.dsz != nullptr) {
        aclrtFree(buf.dsz);
    }
    if (buf.dst != nullptr) {
        aclrtFree(buf.dst);
    }
    if (buf.dx != nullptr) {
        aclrtFree(buf.dx);
    }
    if (buf.stream != nullptr) {
        aclrtDestroyStream(buf.stream);
    }
    if (buf.devSet) {
        aclrtResetDevice(0);
    }
}
}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return 1;
    }
    int status = 1;
    SmokeDeviceBuffers buf{};
    std::vector<float> hx(64);
    std::vector<float> hy(8, 0.0F);
    for (int i = 0; i < 64; ++i) {
        hx[static_cast<size_t>(i)] = static_cast<float>(i);
    }
    std::vector<int32_t> hst{1, 1, 1};
    std::vector<int32_t> hsz{2, 2, 2};
    std::vector<int32_t> hsp{1, 1, 1};

    if (AllocAndUpload(buf, hx, hst, hsz, hsp)) {
        const int32_t rc = aclnnBodySliceExtractDirect(
            buf.dx, buf.dst, buf.dsz, buf.dsp, buf.dy,
            1, 4, 4, 4, 2, 2, 2, false, 0, 0.0F, buf.stream);
        const bool syncOk = (rc == ACL_SUCCESS) && (aclrtSynchronizeStream(buf.stream) == ACL_SUCCESS);
        const bool d2hOk = syncOk &&
            (aclrtMemcpy(hy.data(), 32, buf.dy, 32, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS);
        if (d2hOk && std::fabs(hy[0] - 21.0F) < 1e-4F && std::fabs(hy[7] - 42.0F) < 1e-4F) {
            status = 0;
            std::puts("PASS: body_slice_extract direct smoke passed");
        }
    }
    ReleaseDeviceBuffers(buf);
    aclFinalize();
    return status;
}
