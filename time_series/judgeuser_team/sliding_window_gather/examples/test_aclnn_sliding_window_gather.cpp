/*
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
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

#include "acl/acl.h"
#include "aclnn_sliding_window_gather.h"

namespace {

struct CaseBuffers {
    void* dx = nullptr;
    void* dout = nullptr;
    void* didx = nullptr;
    void* ws = nullptr;
    aclTensor* tx = nullptr;
    aclTensor* tout = nullptr;
    aclTensor* tidx = nullptr;
};

struct CaseSpec {
    const char* name;
    int64_t n;
    int64_t c;
    int64_t win;
    int64_t stride;
    int64_t dilation;
    bool injectNan;
};

bool CheckAcl(aclError ret, const char* what)
{
    if (ret != ACL_SUCCESS) {
        std::cerr << "[FAIL] " << what << " failed with ret=" << ret << "\n";
        return false;
    }
    return true;
}

aclTensor* MakeTensor(const std::vector<int64_t>& shape, aclDataType dtype, void* devPtr)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return aclCreateTensor(
        shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), devPtr);
}

void CleanupBuffers(CaseBuffers& buf)
{
    if (buf.tx != nullptr) aclDestroyTensor(buf.tx);
    if (buf.tout != nullptr) aclDestroyTensor(buf.tout);
    if (buf.tidx != nullptr) aclDestroyTensor(buf.tidx);
    if (buf.ws != nullptr) aclrtFree(buf.ws);
    if (buf.dx != nullptr) aclrtFree(buf.dx);
    if (buf.dout != nullptr) aclrtFree(buf.dout);
    if (buf.didx != nullptr) aclrtFree(buf.didx);
}

bool AllocAndUpload(const CaseSpec& cs, int64_t p, const std::vector<float>& hx, CaseBuffers& buf)
{
    const size_t xBytes = hx.size() * sizeof(float);
    const size_t outBytes = static_cast<size_t>(p * cs.win * cs.c) * sizeof(float);
    const size_t idxBytes = static_cast<size_t>(p * cs.win) * sizeof(int32_t);
    if (!CheckAcl(aclrtMalloc(&buf.dx, xBytes ? xBytes : 1, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x") ||
        !CheckAcl(aclrtMalloc(&buf.dout, outBytes ? outBytes : 1, ACL_MEM_MALLOC_HUGE_FIRST), "malloc out") ||
        !CheckAcl(aclrtMalloc(&buf.didx, idxBytes ? idxBytes : 1, ACL_MEM_MALLOC_HUGE_FIRST), "malloc index")) {
        return false;
    }
    if (xBytes > 0 && !CheckAcl(aclrtMemcpy(buf.dx, xBytes, hx.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D x")) {
        return false;
    }
    if (outBytes > 0 && !CheckAcl(aclrtMemset(buf.dout, outBytes, 0xA5, outBytes), "memset out")) {
        return false;
    }
    if (idxBytes > 0 && !CheckAcl(aclrtMemset(buf.didx, idxBytes, 0xA5, idxBytes), "memset idx")) {
        return false;
    }
    buf.tx = MakeTensor({cs.n, cs.c}, ACL_FLOAT, buf.dx);
    buf.tout = MakeTensor({p, cs.win, cs.c}, ACL_FLOAT, buf.dout);
    buf.tidx = MakeTensor({p, cs.win}, ACL_INT32, buf.didx);
    return buf.tx != nullptr && buf.tout != nullptr && buf.tidx != nullptr;
}

bool InvokeOperator(aclrtStream stream, const CaseSpec& cs, CaseBuffers& buf)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (!CheckAcl(
            aclnnSlidingWindowGatherGetWorkspaceSize(
                buf.tx, cs.win, cs.stride, cs.dilation, buf.tout, buf.tidx, &wsSize, &executor),
            "GetWorkspaceSize")) {
        return false;
    }
    if (wsSize > 0 && !CheckAcl(aclrtMalloc(&buf.ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws")) {
        return false;
    }
    return CheckAcl(aclnnSlidingWindowGather(buf.ws, wsSize, executor, stream), "aclnnSlidingWindowGather") &&
           CheckAcl(aclrtSynchronizeStream(stream), "sync");
}

bool CompareSingleElem(float expVal, float gotVal)
{
    if (std::isnan(expVal)) {
        return std::isnan(gotVal);
    }
    return std::memcmp(&expVal, &gotVal, sizeof(float)) == 0;
}

bool VerifyCaseOutput(const CaseSpec& cs, int64_t p, const std::vector<float>& hx, const CaseBuffers& buf)
{
    const size_t outCount = static_cast<size_t>(p * cs.win * cs.c);
    const size_t idxCount = static_cast<size_t>(p * cs.win);
    std::vector<float> hout(outCount);
    std::vector<int32_t> hidx(idxCount);
    if (!CheckAcl(aclrtMemcpy(hout.data(), outCount * 4, buf.dout, outCount * 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H out") ||
        !CheckAcl(aclrtMemcpy(hidx.data(), idxCount * 4, buf.didx, idxCount * 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H idx")) {
        return false;
    }
    int64_t mismatch = 0;
    int64_t idxDiff = 0;
    for (int64_t pi = 0; pi < p; ++pi) {
        for (int64_t wi = 0; wi < cs.win; ++wi) {
            const int64_t expectedIdx = pi * cs.stride + wi * cs.dilation;
            const size_t idxOff = static_cast<size_t>(pi * cs.win + wi);
            idxDiff += (hidx[idxOff] != static_cast<int32_t>(expectedIdx)) ? 1 : 0;
            for (int64_t ci = 0; ci < cs.c; ++ci) {
                const float expVal = hx[static_cast<size_t>(expectedIdx * cs.c + ci)];
                mismatch += CompareSingleElem(expVal, hout[idxOff * static_cast<size_t>(cs.c) + ci]) ? 0 : 1;
            }
        }
    }
    if (mismatch != 0 || idxDiff != 0) {
        std::cerr << "[FAIL] " << cs.name << " mismatch=" << mismatch << " idx_diff=" << idxDiff << "\n";
        return false;
    }
    std::cout << "[PASS] " << cs.name << " (P=" << p << ", mismatch=0, idx_diff=0)\n";
    return true;
}

bool RunCase(aclrtStream stream, const CaseSpec& cs)
{
    if (cs.n < 0 || cs.c <= 0 || cs.win <= 0 || cs.stride <= 0 || cs.dilation <= 0) {
        std::cerr << "[FAIL] invalid case parameters\n";
        return false;
    }
    const int64_t span = (cs.win - 1) * cs.dilation + 1;
    const int64_t p = (cs.n >= span) ? ((cs.n - span) / cs.stride + 1) : 0;
    std::vector<float> hx(static_cast<size_t>(cs.n * cs.c));
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = static_cast<float>(i) * 0.25f - 1.5f;
    }
    if (cs.injectNan && hx.size() > 3) {
        hx[3] = std::numeric_limits<float>::quiet_NaN();
    }
    CaseBuffers buf;
    bool ok = AllocAndUpload(cs, p, hx, buf) && InvokeOperator(stream, cs, buf);
    if (ok && p == 0) {
        std::cout << "[PASS] " << cs.name << " (empty P=0)\n";
    } else if (ok) {
        ok = VerifyCaseOutput(cs, p, hx, buf);
    }
    CleanupBuffers(buf);
    return ok;
}

}  // namespace

int main(int argc, char** argv)
{
    int device = (argc >= 2) ? std::atoi(argv[1]) : 0;
    if (argc < 2) {
        if (const char* envDev = std::getenv("MATCHEM_SMOKE_DEVICE")) {
            device = std::atoi(envDev);
        }
    }
    if (!CheckAcl(aclInit(nullptr), "aclInit")) {
        return 1;
    }
    aclrtStream stream = nullptr;
    if (!CheckAcl(aclrtSetDevice(device), "aclrtSetDevice") ||
        !CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream")) {
        aclFinalize();
        return 1;
    }
    const CaseSpec cases[] = {
        {"basic_N10_C1_w4_s3_d1", 10, 1, 4, 3, 1, false},
        {"dilated_N30_C1_w3_s4_d2", 30, 1, 3, 4, 2, false},
        {"unaligned_N1000_C13_w64_s32_d1", 1000, 13, 64, 32, 1, false},
        {"nan_passthrough_N32_C2_w4_s2_d1", 32, 2, 4, 2, 1, true},
        {"empty_P0_N512_C1_w1024_s256_d1", 512, 1, 1024, 256, 1, false},
        {"large_win_N10000_C8_w256_s128_d1", 10000, 8, 256, 128, 1, false},
    };
    bool allOk = true;
    for (const auto& cs : cases) {
        allOk &= RunCase(stream, cs);
    }
    aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return allOk ? 0 : 1;
}
