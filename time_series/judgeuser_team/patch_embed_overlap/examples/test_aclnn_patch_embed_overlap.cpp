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
#include "aclnn_patch_embed_overlap.h"

namespace {

struct CaseSpec {
    const char* name;
    int64_t b;
    int64_t c;
    int64_t l;
    int64_t patchLen;
    int64_t stride;
    const char* pad;
    bool injectNan;
};

struct CaseBuf {
    void* dx = nullptr;
    void* dz = nullptr;
    void* dm = nullptr;
    void* ws = nullptr;
    aclTensor* tx = nullptr;
    aclTensor* tz = nullptr;
    aclTensor* tm = nullptr;
};

bool CheckAcl(aclError ret, const char* what)
{
    if (ret != ACL_SUCCESS) {
        std::cerr << "[FAIL] " << what << " ret=" << ret << "\n";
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

void Cleanup(CaseBuf& buf)
{
    if (buf.tx) aclDestroyTensor(buf.tx);
    if (buf.tz) aclDestroyTensor(buf.tz);
    if (buf.tm) aclDestroyTensor(buf.tm);
    if (buf.ws) aclrtFree(buf.ws);
    if (buf.dx) aclrtFree(buf.dx);
    if (buf.dz) aclrtFree(buf.dz);
    if (buf.dm) aclrtFree(buf.dm);
}

bool AllocUpload(const CaseSpec& cs, int64_t p, const std::vector<float>& hx, CaseBuf& buf)
{
    const size_t xCnt = hx.size();
    const size_t zCnt = static_cast<size_t>(cs.b * cs.c * p * cs.patchLen);
    const size_t mCnt = static_cast<size_t>(cs.b * cs.c * p);
    if (!CheckAcl(aclrtMalloc(&buf.dx, xCnt * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc x") ||
        !CheckAcl(aclrtMalloc(&buf.dz, zCnt * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc z") ||
        !CheckAcl(aclrtMalloc(&buf.dm, mCnt, ACL_MEM_MALLOC_HUGE_FIRST), "malloc mask") ||
        !CheckAcl(aclrtMemcpy(buf.dx, xCnt * 4, hx.data(), xCnt * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D x") ||
        !CheckAcl(aclrtMemset(buf.dz, zCnt * 4, 0xA5, zCnt * 4), "memset z") ||
        !CheckAcl(aclrtMemset(buf.dm, mCnt, 0x5A, mCnt), "memset mask")) {
        return false;
    }
    buf.tx = MakeTensor({cs.b, cs.c, cs.l}, ACL_FLOAT, buf.dx);
    buf.tz = MakeTensor({cs.b, cs.c, p, cs.patchLen}, ACL_FLOAT, buf.dz);
    buf.tm = MakeTensor({cs.b, cs.c, p}, ACL_INT8, buf.dm);
    return buf.tx && buf.tz && buf.tm;
}

bool InvokeAclnn(aclrtStream stream, const CaseSpec& cs, CaseBuf& buf)
{
    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    if (!CheckAcl(aclnnPatchEmbedOverlapGetWorkspaceSize(
            buf.tx, cs.patchLen, cs.stride, const_cast<char*>(cs.pad), buf.tz, buf.tm, &wsSize, &exec), "GetWS")) {
        return false;
    }
    if (wsSize > 0 && !CheckAcl(aclrtMalloc(&buf.ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws")) {
        return false;
    }
    return CheckAcl(aclnnPatchEmbedOverlap(buf.ws, wsSize, exec, stream), "aclnnPatchEmbedOverlap") &&
           CheckAcl(aclrtSynchronizeStream(stream), "sync");
}

float ExpectedVal(const std::vector<float>& hx, const CaseSpec& cs, int64_t mi, int64_t pi, int64_t d, bool padLast)
{
    if (cs.l < cs.patchLen) {
        if (d < cs.l) {
            return hx[static_cast<size_t>(mi * cs.l + d)];
        }
        return padLast ? hx[static_cast<size_t>(mi * cs.l + cs.l - 1)] : 0.0f;
    }
    return hx[static_cast<size_t>(mi * cs.l + pi * cs.stride + d)];
}

bool VerifyOut(const CaseSpec& cs, int64_t p, const std::vector<float>& hx, const CaseBuf& buf)
{
    const size_t zCnt = static_cast<size_t>(cs.b * cs.c * p * cs.patchLen);
    const size_t mCnt = static_cast<size_t>(cs.b * cs.c * p);
    std::vector<float> hz(zCnt);
    std::vector<int8_t> hm(mCnt);
    if (!CheckAcl(aclrtMemcpy(hz.data(), zCnt * 4, buf.dz, zCnt * 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H z") ||
        !CheckAcl(aclrtMemcpy(hm.data(), mCnt, buf.dm, mCnt, ACL_MEMCPY_DEVICE_TO_HOST), "D2H mask")) {
        return false;
    }
    const bool padLast = (std::strcmp(cs.pad, "last") == 0);
    const int8_t expMask = (cs.l < cs.patchLen) ? 0 : 1;
    int64_t mismatch = 0;
    int64_t maskDiff = 0;
    for (int64_t mi = 0; mi < cs.b * cs.c; ++mi) {
        for (int64_t pi = 0; pi < p; ++pi) {
            const size_t mo = static_cast<size_t>(mi * p + pi);
            maskDiff += (hm[mo] != expMask) ? 1 : 0;
            for (int64_t d = 0; d < cs.patchLen; ++d) {
                const float expV = ExpectedVal(hx, cs, mi, pi, d, padLast);
                const float gotV = hz[mo * static_cast<size_t>(cs.patchLen) + static_cast<size_t>(d)];
                const bool ok = std::isnan(expV) ? std::isnan(gotV) : (std::memcmp(&expV, &gotV, sizeof(float)) == 0);
                mismatch += ok ? 0 : 1;
            }
        }
    }
    if (mismatch != 0 || maskDiff != 0) {
        std::cerr << "[FAIL] " << cs.name << " mismatch=" << mismatch << " mask_diff=" << maskDiff << "\n";
        return false;
    }
    std::cout << "[PASS] " << cs.name << " (P=" << p << ", mismatch=0, mask_diff=0)\n";
    return true;
}

bool RunCase(aclrtStream stream, const CaseSpec& cs)
{
    if (cs.b <= 0 || cs.c <= 0 || cs.l <= 0 || cs.patchLen <= 0 || cs.stride <= 0) {
        return false;
    }
    const int64_t safeStride = (cs.stride > 0) ? cs.stride : 1;
    const int64_t p = (cs.l < cs.patchLen) ? 1 : ((cs.l - cs.patchLen) / safeStride + 1);
    std::vector<float> hx(static_cast<size_t>(cs.b * cs.c * cs.l));
    for (size_t i = 0; i < hx.size(); ++i) {
        hx[i] = static_cast<float>(i) * 0.5f - 2.0f;
    }
    if (cs.injectNan && hx.size() > 2) {
        hx[2] = std::numeric_limits<float>::quiet_NaN();
    }
    CaseBuf buf;
    const bool ok = AllocUpload(cs, p, hx, buf) && InvokeAclnn(stream, cs, buf) && VerifyOut(cs, p, hx, buf);
    Cleanup(buf);
    return ok;
}

}  // namespace

int main(int argc, char** argv)
{
    int device = (argc >= 2) ? std::atoi(argv[1]) : 0;
    if (argc < 2) {
        if (const char* envDev = std::getenv("MATCHEM_SMOKE_DEVICE")) device = std::atoi(envDev);
    }
    if (!CheckAcl(aclInit(nullptr), "aclInit")) return 1;
    aclrtStream stream = nullptr;
    if (!CheckAcl(aclrtSetDevice(device), "setDevice") || !CheckAcl(aclrtCreateStream(&stream), "createStream")) {
        aclFinalize();
        return 1;
    }
    const CaseSpec cases[] = {
        {"basic_divisible", 1, 1, 8, 4, 4, "zero", false},
        {"overlap_drop_tail", 2, 1, 11, 4, 3, "zero", false},
        {"pad_last_short", 1, 1, 2, 4, 2, "last", false},
        {"pad_zero_short", 1, 1, 3, 8, 2, "zero", false},
        {"unaligned_C63", 5, 63, 97, 8, 3, "zero", false},
        {"nan_passthrough", 2, 2, 16, 4, 2, "zero", true},
        {"large_patch_L512", 8, 4, 512, 512, 512, "zero", false},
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
