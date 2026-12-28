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
#include <iostream>
#include <vector>

#include "acl/acl.h"
#include "aclnn_spherical_harmonics_ylm.h"

namespace {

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

std::vector<float> FillDirections(int64_t mDirs, bool poles)
{
    std::vector<float> hd(static_cast<size_t>(mDirs) * 3U);
    for (int64_t i = 0; i < mDirs; ++i) {
        double vx = 0.0;
        double vy = 0.0;
        double vz = 1.0;
        if (poles) {
            vz = (i % 2 == 0) ? 1.0 : -1.0;
        } else {
            const double th = 0.17 + 0.31 * static_cast<double>((i * 7) % 19);
            const double ph = 0.23 + 0.41 * static_cast<double>((i * 11) % 23);
            vx = std::sin(th) * std::cos(ph);
            vy = std::sin(th) * std::sin(ph);
            vz = std::cos(th);
        }
        hd[static_cast<size_t>(i) * 3U + 0U] = static_cast<float>(vx);
        hd[static_cast<size_t>(i) * 3U + 1U] = static_cast<float>(vy);
        hd[static_cast<size_t>(i) * 3U + 2U] = static_cast<float>(vz);
    }
    return hd;
}

bool CheckDegreeSumRule(
    const std::vector<float>& hy, const char* name, int64_t base, int64_t count, double& maxRel)
{
    constexpr double kPi = 3.14159265358979323846;
    double sumSq = 0.0;
    for (int64_t m = 0; m < count; ++m) {
        const float val = hy[static_cast<size_t>(base + m)];
        if (!std::isfinite(val)) {
            std::cerr << "[FAIL] " << name << " non-finite output\n";
            return false;
        }
        sumSq += static_cast<double>(val) * static_cast<double>(val);
    }
    const double expect = static_cast<double>(count) / (4.0 * kPi);
    const double rel = std::abs(sumSq - expect) / expect;
    if (rel > maxRel) {
        maxRel = rel;
    }
    return true;
}

bool VerifySumRuleHost(const std::vector<float>& hy, const char* name, int64_t mDirs, int64_t lmax, double& maxRel)
{
    const int64_t outC = (lmax + 1) * (lmax + 1);
    maxRel = 0.0;
    for (int64_t i = 0; i < mDirs; ++i) {
        for (int64_t l = 0; l <= lmax; ++l) {
            if (!CheckDegreeSumRule(hy, name, i * outC + l * l, 2 * l + 1, maxRel)) {
                return false;
            }
        }
    }
    return maxRel <= 1e-5;
}

struct YlmBuffers {
    void* dd = nullptr;
    void* dy = nullptr;
    void* ws = nullptr;
    aclTensor* td = nullptr;
    aclTensor* ty = nullptr;
    ~YlmBuffers()
    {
        if (td != nullptr) {
            aclDestroyTensor(td);
        }
        if (ty != nullptr) {
            aclDestroyTensor(ty);
        }
        if (ws != nullptr) {
            aclrtFree(ws);
        }
        if (dd != nullptr) {
            aclrtFree(dd);
        }
        if (dy != nullptr) {
            aclrtFree(dy);
        }
    }
};

bool RunYlmAclnn(aclrtStream stream, YlmBuffers& buf, int64_t lmax)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (!CheckAcl(aclnnSphericalHarmonicsYlmGetWorkspaceSize(buf.td, lmax, buf.ty, &wsSize, &executor), "GetWS")) {
        return false;
    }
    if (wsSize > 0 && !CheckAcl(aclrtMalloc(&buf.ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws")) {
        return false;
    }
    return CheckAcl(aclnnSphericalHarmonicsYlm(buf.ws, wsSize, executor, stream), "aclnn") &&
           CheckAcl(aclrtSynchronizeStream(stream), "sync");
}

bool CheckSumRule(
    aclrtStream stream, const char* name, int64_t b, int64_t n, int64_t k, int64_t lmax, bool poles)
{
    const int64_t mDirs = b * n * k;
    const int64_t outC = (lmax + 1) * (lmax + 1);
    const std::vector<float> hd = FillDirections(mDirs, poles);
    const size_t dBytes = hd.size() * sizeof(float);
    const size_t yCnt = static_cast<size_t>(mDirs) * static_cast<size_t>(outC);
    const size_t yBytes = yCnt * sizeof(float);
    YlmBuffers buf;
    if (!CheckAcl(aclrtMalloc(&buf.dd, dBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc d") ||
        !CheckAcl(aclrtMalloc(&buf.dy, yBytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc y") ||
        !CheckAcl(aclrtMemcpy(buf.dd, dBytes, hd.data(), dBytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D d")) {
        return false;
    }
    buf.td = MakeTensor({b, n, k, 3}, ACL_FLOAT, buf.dd);
    buf.ty = MakeTensor({b, n, k, outC}, ACL_FLOAT, buf.dy);
    if (buf.td == nullptr || buf.ty == nullptr || !RunYlmAclnn(stream, buf, lmax)) {
        return false;
    }
    std::vector<float> hy(yCnt);
    double maxRel = 0.0;
    if (!CheckAcl(aclrtMemcpy(hy.data(), yBytes, buf.dy, yBytes, ACL_MEMCPY_DEVICE_TO_HOST), "D2H y")) {
        return false;
    }
    if (!VerifySumRuleHost(hy, name, mDirs, lmax, maxRel)) {
        std::cerr << "[FAIL] " << name << " sum_rule max_rel=" << maxRel << "\n";
        return false;
    }
    std::cout << "[PASS] " << name << " (sum_rule max_rel=" << maxRel << ")\n";
    return true;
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
    if (!CheckAcl(aclrtSetDevice(device), "setDevice") || !CheckAcl(aclrtCreateStream(&stream), "createStream")) {
        aclFinalize();
        return 1;
    }
    bool allOk = true;
    allOk &= CheckSumRule(stream, "lmax0_single", 1, 1, 1, 0, false);
    allOk &= CheckSumRule(stream, "lmax1_basic", 2, 16, 8, 1, false);
    allOk &= CheckSumRule(stream, "lmax2_basic", 1, 17, 3, 2, false);
    allOk &= CheckSumRule(stream, "lmax3_poles", 1, 4, 1, 3, true);
    allOk &= CheckSumRule(stream, "lmax3_unaligned_K13", 3, 7, 13, 3, false);
    allOk &= CheckSumRule(stream, "lmax4_general", 4, 16, 16, 4, false);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return allOk ? 0 : 1;
}
