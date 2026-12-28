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
#include "quant_scale_calib_host.h"

namespace {

struct QscTestBuffers {
    void* devX = nullptr;
    void* devScale = nullptr;
    void* devZp = nullptr;
    void* devQ = nullptr;
};

int32_t QscTestRunSample(int64_t qscRows, int64_t qscCols, float& firstScale)
{
    aclrtStream qscStream = nullptr;
    aclrtCreateStream(&qscStream);
    const size_t totalElems = static_cast<size_t>(qscRows * qscCols);
    std::vector<float> hostX(totalElems, 0.0f);
    for (size_t idx = 0; idx < totalElems; ++idx) {
        hostX[idx] = static_cast<float>(static_cast<int64_t>(idx % 15U) - 7) * 0.5f;
    }
    std::vector<float> hostScale(static_cast<size_t>(qscCols), 0.0f);
    QscTestBuffers dev{};
    aclrtMalloc(&dev.devX, totalElems * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dev.devScale, hostScale.size() * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dev.devZp, hostScale.size() * sizeof(int32_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dev.devQ, totalElems * sizeof(int8_t), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dev.devX, totalElems * sizeof(float), hostX.data(), totalElems * sizeof(float),
                ACL_MEMCPY_HOST_TO_DEVICE);
    const int32_t status = aclnnQuantScaleCalib(
        dev.devX, dev.devScale, dev.devZp, dev.devQ,
        qscRows, qscCols, 0, -128, 127, 99.99f, 20, qscStream);
    aclrtSynchronizeStream(qscStream);
    aclrtMemcpy(hostScale.data(), hostScale.size() * sizeof(float), dev.devScale,
                hostScale.size() * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    firstScale = hostScale[0];
    aclrtFree(dev.devX);
    aclrtFree(dev.devScale);
    aclrtFree(dev.devZp);
    aclrtFree(dev.devQ);
    aclrtDestroyStream(qscStream);
    return status;
}

}  // namespace

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS || aclrtSetDevice(0) != ACL_SUCCESS) {
        std::cerr << "QscTest: ACL init failed" << std::endl;
        return 1;
    }
    float firstScale = 0.0f;
    const int32_t status = QscTestRunSample(16, 8, firstScale);
    std::cout << "aclnnQuantScaleCalib status=" << status << " scale0=" << firstScale << std::endl;
    aclrtResetDevice(0);
    aclFinalize();
    return (status == ACL_SUCCESS) ? 0 : 1;
}
