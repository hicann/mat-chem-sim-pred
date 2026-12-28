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
#include <iostream>
#include <vector>
#include "acl/acl.h"
#include "revin_norm_host.h"

namespace {

struct RnExampleBuffers {
    void* xDev = nullptr;
    void* gDev = nullptr;
    void* bDev = nullptr;
    void* yDev = nullptr;
    void* mDev = nullptr;
    void* sDev = nullptr;
    void* wsDev = nullptr;
};

void RnExampleAllocAndUpload(
    RnExampleBuffers& buf, const std::vector<float>& xH,
    const std::vector<float>& gH, const std::vector<float>& bH)
{
    aclrtMalloc(&buf.xDev, 8, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.gDev, 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.bDev, 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.yDev, 8, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.mDev, 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&buf.sDev, 4, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(buf.xDev, 8, xH.data(), 8, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buf.gDev, 4, gH.data(), 4, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(buf.bDev, 4, bH.data(), 4, ACL_MEMCPY_HOST_TO_DEVICE);
}

void RnExampleFree(RnExampleBuffers& buf)
{
    if (buf.wsDev != nullptr) {
        aclrtFree(buf.wsDev);
    }
    aclrtFree(buf.xDev);
    aclrtFree(buf.gDev);
    aclrtFree(buf.bDev);
    aclrtFree(buf.yDev);
    aclrtFree(buf.mDev);
    aclrtFree(buf.sDev);
}

bool RnExampleCheckAcl(aclError err, const char* stage)
{
    if (err != ACL_SUCCESS) {
        std::cerr << stage << " failed with code " << err << '\n';
        return false;
    }
    return true;
}

bool RnExampleVerify(
    const std::vector<float>& yHost, const std::vector<float>& mHost, const std::vector<float>& sHost)
{
    const float eps = 1e-5f;
    const float expY0 = -1.0f / (1.0f + eps);
    const float expY1 = 1.0f / (1.0f + eps);
    bool okStat = (std::fabs(mHost[0] - 2.0f) < 1e-4f) && (std::fabs(sHost[0] - 1.0f) < 1e-4f);
    bool okY = (std::fabs(yHost[0] - expY0) < 1e-4f) && (std::fabs(yHost[1] - expY1) < 1e-4f);
    return okStat && okY;
}

int RnRunDirectExample(int deviceId, aclrtStream stream)
{
    int64_t cores = 20;
    if (aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS || cores <= 0) {
        cores = 20;
    }
    const int64_t xShape[3] = {1, 2, 1};
    std::vector<float> xHost = {1.0f, 3.0f};
    std::vector<float> gHost = {1.0f};
    std::vector<float> bHost = {0.0f};
    std::vector<float> yHost(2, 0.0f);
    std::vector<float> mHost(1, 0.0f);
    std::vector<float> sHost(1, 0.0f);
    RnExampleBuffers buf;
    RnExampleAllocAndUpload(buf, xHost, gHost, bHost);

    uint64_t wsSize = 0;
    qiji_rn_host::RnDispatchTiling tiling{};
    aclError st = aclnnRevinNormGetWorkspaceSize(
        buf.xDev, xShape, 3, buf.gDev, buf.bDev, 1e-5f, false,
        buf.yDev, buf.mDev, buf.sDev, cores, &wsSize, &tiling);
    if (st == ACL_SUCCESS) {
        st = aclrtMalloc(&buf.wsDev, static_cast<size_t>(wsSize), ACL_MEM_MALLOC_HUGE_FIRST);
    }
    if (st == ACL_SUCCESS) {
        st = aclnnRevinNorm(
            buf.wsDev, wsSize, &tiling, buf.xDev, buf.gDev, buf.bDev, buf.yDev, buf.mDev, buf.sDev, stream);
    }
    if (st == ACL_SUCCESS) {
        st = aclrtSynchronizeStream(stream);
    }
    int rc = 1;
    if (RnExampleCheckAcl(st, "RevinNorm launch")) {
        aclrtMemcpy(yHost.data(), 8, buf.yDev, 8, ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(mHost.data(), 4, buf.mDev, 4, ACL_MEMCPY_DEVICE_TO_HOST);
        aclrtMemcpy(sHost.data(), 4, buf.sDev, 4, ACL_MEMCPY_DEVICE_TO_HOST);
        rc = RnExampleVerify(yHost, mHost, sHost) ? 0 : 1;
    }
    RnExampleFree(buf);
    return rc;
}

}

int main()
{
    const int deviceId = 0;
    if (!RnExampleCheckAcl(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    if (!RnExampleCheckAcl(aclrtSetDevice(deviceId), "aclrtSetDevice")) {
        aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    int rc = 1;
    if (RnExampleCheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream")) {
        rc = RnRunDirectExample(deviceId, stream);
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(deviceId);
    aclFinalize();
    std::cout << ((rc == 0) ? "RevinNorm example PASSED\n" : "RevinNorm example FAILED\n");
    return rc;
}
