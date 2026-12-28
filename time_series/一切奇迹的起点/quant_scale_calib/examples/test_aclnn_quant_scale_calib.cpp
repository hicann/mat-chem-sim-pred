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
#include <vector>
#include "acl/acl.h"
#include "quant_scale_calib_host.h"

namespace {

struct QsExampleBuffers {
    void* xDev = nullptr;
    void* sDev = nullptr;
    void* zDev = nullptr;
    void* qDev = nullptr;
    void* wsDev = nullptr;
    aclrtStream stream = nullptr;
    int32_t devId = 0;

    void Release()
    {
        if (wsDev != nullptr) {
            aclrtFree(wsDev);
        }
        if (qDev != nullptr) {
            aclrtFree(qDev);
        }
        if (zDev != nullptr) {
            aclrtFree(zDev);
        }
        if (sDev != nullptr) {
            aclrtFree(sDev);
        }
        if (xDev != nullptr) {
            aclrtFree(xDev);
        }
        if (stream != nullptr) {
            aclrtDestroyStream(stream);
        }
        aclrtResetDevice(devId);
        aclFinalize();
    }
};

bool QsCheckAcl(aclError err, const char* tag)
{
    if (err != ACL_SUCCESS) {
        std::fprintf(stderr, "ACL error in %s: %d\n", tag, static_cast<int>(err));
        return false;
    }
    return true;
}

bool QsAllocBuffers(QsExampleBuffers& buf, size_t xBytes, size_t cBytes, size_t qBytes, uint64_t wsSize)
{
    bool ok = QsCheckAcl(aclrtMalloc(&buf.xDev, xBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x");
    ok = ok && QsCheckAcl(aclrtMalloc(&buf.sDev, cBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc scale");
    ok = ok && QsCheckAcl(aclrtMalloc(&buf.zDev, cBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc zp");
    ok = ok && QsCheckAcl(aclrtMalloc(&buf.qDev, qBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc q");
    ok = ok && QsCheckAcl(aclrtMalloc(&buf.wsDev, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws");
    return ok;
}

bool QsVerifyOutputs(const QsExampleBuffers& buf, size_t cBytes, size_t qBytes)
{
    std::vector<float> sHost(2, 0.0f);
    std::vector<int32_t> zHost(2, 0);
    std::vector<int8_t> qHost(8, 0);
    bool ok = QsCheckAcl(aclrtMemcpy(sHost.data(), cBytes, buf.sDev, cBytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h s");
    ok = ok && QsCheckAcl(aclrtMemcpy(zHost.data(), cBytes, buf.zDev, cBytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h z");
    ok = ok && QsCheckAcl(aclrtMemcpy(qHost.data(), qBytes, buf.qDev, qBytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h q");
    if (!ok) {
        return false;
    }
    bool match = (std::fabs(sHost[0] - 0.25f) < 1e-5f) && (std::fabs(sHost[1] - 0.5f) < 1e-5f);
    match = match && (zHost[0] == 0) && (zHost[1] == 0) && (qHost[0] == 127) && (qHost[1] == -127);
    std::printf("example scale=(%.4f, %.4f) zp=(%d, %d) ok=%d\n",
        sHost[0], sHost[1], zHost[0], zHost[1], match ? 1 : 0);
    return match;
}

bool QsRunExampleOnDevice(QsExampleBuffers& buf)
{
    const std::vector<int64_t> xShape = {4, 2};
    const std::vector<int64_t> cShape = {2};
    const std::vector<float> xHost = {31.75f, -63.5f, -4.0f, 32.0f, 0.0f, 16.0f, 2.0f, 0.0f};
    qiji_qs_host::QsTensorDesc xDesc = {xShape.data(), 2, ACL_FLOAT};
    qiji_qs_host::QsTensorDesc sDesc = {cShape.data(), 1, ACL_FLOAT};
    qiji_qs_host::QsTensorDesc zDesc = {cShape.data(), 1, ACL_INT32};
    qiji_qs_host::QsTensorDesc qDesc = {xShape.data(), 2, ACL_INT8};

    uint64_t wsSize = 0;
    qiji_qs_host::QsDispatchTiling tiling = {};
    if (!QsCheckAcl(aclnnQuantScaleCalibGetWorkspaceSize(
            &xDesc, 0, -128, 127, 99.99f, &sDesc, &zDesc, &qDesc, &wsSize, &tiling), "GetWorkspaceSize")) {
        return false;
    }
    size_t xBytes = xHost.size() * sizeof(float);
    size_t cBytes = 2 * sizeof(float);
    size_t qBytes = xHost.size() * sizeof(int8_t);
    if (!QsAllocBuffers(buf, xBytes, cBytes, qBytes, wsSize)) {
        return false;
    }
    if (!QsCheckAcl(aclrtMemcpy(buf.xDev, xBytes, xHost.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d x")) {
        return false;
    }
    if (!QsCheckAcl(aclnnQuantScaleCalib(
            buf.wsDev, wsSize, &tiling, buf.xDev, buf.sDev, buf.zDev, buf.qDev, buf.stream), "launch")) {
        return false;
    }
    if (!QsCheckAcl(aclrtSynchronizeStream(buf.stream), "sync")) {
        return false;
    }
    return QsVerifyOutputs(buf, cBytes, qBytes);
}

}

int main()
{
    QsExampleBuffers buf;
    if (!QsCheckAcl(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    if (!QsCheckAcl(aclrtSetDevice(buf.devId), "aclrtSetDevice")) {
        aclFinalize();
        return 1;
    }
    if (!QsCheckAcl(aclrtCreateStream(&buf.stream), "aclrtCreateStream")) {
        buf.Release();
        return 1;
    }
    bool ok = QsRunExampleOnDevice(buf);
    buf.Release();
    return ok ? 0 : 1;
}
