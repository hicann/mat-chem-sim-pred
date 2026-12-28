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
#include "sgemm_fp16_cube_host.h"

namespace {

bool CheckAcl(aclError st, const char* tag)
{
    if (st != ACL_SUCCESS) {
        std::fprintf(stderr, "%s failed: %d\n", tag, static_cast<int>(st));
        return false;
    }
    return true;
}

void FreeBuf(void* ptr)
{
    if (ptr != nullptr) {
        aclrtFree(ptr);
    }
}

bool CheckDiagonalOutput(const std::vector<float>& out, int64_t m, int64_t n)
{
    for (int64_t i = 0; i < m; ++i) {
        for (int64_t j = 0; j < n; ++j) {
            const float ref = (i == j) ? 2.00048828125f : 0.0f;
            if (std::fabs(out[static_cast<size_t>(i * n + j)] - ref) > 1e-4f) {
                return false;
            }
        }
    }
    return true;
}

bool RunDirectCase(aclrtStream stream)
{
    const int64_t m = 16;
    const size_t elems = static_cast<size_t>(m * m);
    std::vector<float> hA(elems, 0.0f);
    std::vector<float> hB(elems, 0.0f);
    std::vector<float> hC(elems, 0.0f);
    for (int64_t i = 0; i < m; ++i) {
        hA[static_cast<size_t>(i * m + i)] = 1.000244140625f;
        hB[static_cast<size_t>(i * m + i)] = 2.0f;
    }
    const size_t bytes = elems * sizeof(float);
    const uint64_t wsBytes = aclnnSgemmFp16CubeGetWorkspaceSize(1, m, m, m, false, false);
    void* dA = nullptr;
    void* dB = nullptr;
    void* dC = nullptr;
    void* dWs = nullptr;
    bool ok = CheckAcl(aclrtMalloc(&dA, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "mallocA") &&
              CheckAcl(aclrtMalloc(&dB, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "mallocB") &&
              CheckAcl(aclrtMalloc(&dC, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "mallocC") &&
              CheckAcl(aclrtMalloc(&dWs, static_cast<size_t>(wsBytes), ACL_MEM_MALLOC_HUGE_FIRST), "mallocWs");
    if (ok) {
        ok = CheckAcl(aclrtMemcpy(dA, bytes, hA.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copyA") &&
             CheckAcl(aclrtMemcpy(dB, bytes, hB.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copyB") &&
             CheckAcl(aclnnSgemmFp16Cube(dA, dB, dC, 1, m, m, m, 11, 11, false, false, dWs, wsBytes, stream),
                      "launch") &&
             CheckAcl(aclrtSynchronizeStream(stream), "sync") &&
             CheckAcl(aclrtMemcpy(hC.data(), bytes, dC, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copyC");
    }
    FreeBuf(dWs);
    FreeBuf(dC);
    FreeBuf(dB);
    FreeBuf(dA);
    return ok && CheckDiagonalOutput(hC, m, m);
}

}

int main()
{
    if (!CheckAcl(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    aclrtStream stream = nullptr;
    bool ok = CheckAcl(aclrtSetDevice(0), "setDevice") &&
              CheckAcl(aclrtCreateStream(&stream), "createStream") &&
              RunDirectCase(stream);
    if (stream != nullptr) {
        aclrtDestroyStream(stream);
    }
    aclrtResetDevice(0);
    aclFinalize();
    return ok ? 0 : 1;
}
