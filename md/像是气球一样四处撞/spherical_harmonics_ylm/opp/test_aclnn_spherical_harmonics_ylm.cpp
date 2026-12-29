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

// clang-format off
#include "acl/acl.h"
#include "aclnn_spherical_harmonics_ylm.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

constexpr double kPiD = 3.14159265358979323846;

struct AclEnv
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    bool ready = false;

    explicit AclEnv(int32_t dev) : deviceId(dev)
    {
        ready = (aclInit(nullptr) == ACL_SUCCESS) && (aclrtSetDevice(deviceId) == ACL_SUCCESS) &&
                (aclrtCreateStream(&stream) == ACL_SUCCESS);
    }
    ~AclEnv()
    {
        if (stream != nullptr)
        {
            (void)aclrtDestroyStream(stream);
        }
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
    }
};

template <typename T>
struct DevTensor
{
    void* ptr = nullptr;
    aclTensor* tensor = nullptr;
    size_t bytes = 0;

    bool Init(const std::vector<int64_t>& shape, aclDataType dtype, const std::vector<T>* initData)
    {
        int64_t count = 1;
        for (int64_t d : shape)
        {
            count *= d;
        }
        bytes = static_cast<size_t>(count) * sizeof(T);
        const size_t allocBytes = (bytes > 0) ? bytes : 64U;
        if (aclrtMalloc(&ptr, allocBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return false;
        }
        if (initData != nullptr && bytes > 0 &&
            aclrtMemcpy(ptr, bytes, initData->data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        {
            return false;
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i)
        {
            strides[static_cast<size_t>(i)] =
                strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        }
        tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                 shape.size(), ptr);
        return tensor != nullptr;
    }

    bool Download(std::vector<T>* out) const
    {
        return bytes == 0 || aclrtMemcpy(out->data(), bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }

    ~DevTensor()
    {
        if (tensor != nullptr)
        {
            (void)aclDestroyTensor(tensor);
        }
        if (ptr != nullptr)
        {
            (void)aclrtFree(ptr);
        }
    }
};

double LegendreNoCs(int64_t l, int64_t m, double z)
{
    const double somx2 = std::sqrt(std::max(0.0, 1.0 - z * z));
    double pmm = 1.0;
    for (int64_t i = 1; i <= m; ++i)
    {
        pmm *= static_cast<double>(2 * i - 1) * somx2;
    }
    if (l == m)
    {
        return pmm;
    }
    double pm1m = z * static_cast<double>(2 * m + 1) * pmm;
    if (l == m + 1)
    {
        return pm1m;
    }
    double pll = pm1m;
    for (int64_t ll = m + 2; ll <= l; ++ll)
    {
        const double den = static_cast<double>(ll - m);
        pll = (den > 0.0) ? ((static_cast<double>(2 * ll - 1) * z * pm1m - static_cast<double>(ll + m - 1) * pmm) / den)
                          : 0.0;
        pmm = pm1m;
        pm1m = pll;
    }
    return pll;
}

double NormConst(int64_t l, int64_t m)
{
    double denom = 1.0;
    for (int64_t k = l - m + 1; k <= l + m; ++k)
    {
        denom *= static_cast<double>(k);
    }
    return std::sqrt((denom > 0.0) ? ((static_cast<double>(2 * l + 1) / (4.0 * kPiD)) / denom) : 0.0);
}

std::vector<double> ComputeRef(const std::vector<float>& dirs, int64_t lmax)
{
    const size_t n = dirs.size() / 3U;
    const size_t dim = static_cast<size_t>((lmax + 1) * (lmax + 1));
    std::vector<double> ref(n * dim, 0.0);
    for (size_t i = 0; i < n; ++i)
    {
        const double x = static_cast<double>(dirs[i * 3U]);
        const double y = static_cast<double>(dirs[i * 3U + 1U]);
        const double z0 = static_cast<double>(dirs[i * 3U + 2U]);
        const double r = std::sqrt(x * x + y * y + z0 * z0);
        const double z = (r > 0.0) ? (z0 / r) : 0.0;
        const double phi = (x == 0.0 && y == 0.0) ? 0.0 : std::atan2(y, x);
        size_t pos = i * dim;
        ref[pos++] = 0.5 / std::sqrt(kPiD);
        for (int64_t l = 1; l <= lmax; ++l)
        {
            for (int64_t m = -l; m <= l; ++m)
            {
                const int64_t am = std::llabs(m);
                const double base = NormConst(l, am) * LegendreNoCs(l, am, z);
                if (m == 0)
                {
                    ref[pos++] = base;
                }
                else if (m > 0)
                {
                    ref[pos++] = std::sqrt(2.0) * base * std::cos(static_cast<double>(am) * phi);
                }
                else
                {
                    ref[pos++] = std::sqrt(2.0) * base * std::sin(static_cast<double>(am) * phi);
                }
            }
        }
    }
    return ref;
}

bool ExecAclnn(const aclTensor* dir, int64_t lmax, aclTensor* ylm, aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnSphericalHarmonicsYlmGetWorkspaceSize(dir, lmax, ylm, &wsSize, &executor) != ACL_SUCCESS)
    {
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0 && aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool ok = (aclnnSphericalHarmonicsYlm(ws, wsSize, executor, stream) == ACL_SUCCESS) &&
                    (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    if (ws != nullptr)
    {
        (void)aclrtFree(ws);
    }
    return ok;
}

bool RunCase(const char* name, const std::vector<int64_t>& inShape, const std::vector<float>& dirs, int64_t lmax,
             aclrtStream stream)
{
    const std::vector<double> ref = ComputeRef(dirs, lmax);
    std::vector<int64_t> outShape = inShape;
    outShape[3] = (lmax + 1) * (lmax + 1);
    DevTensor<float> dD, yD;
    bool ok = dD.Init(inShape, ACL_FLOAT, &dirs) && yD.Init(outShape, ACL_FLOAT, nullptr) &&
              ExecAclnn(dD.tensor, lmax, yD.tensor, stream);
    std::vector<float> got(ref.size(), 0.0F);
    ok = ok && yD.Download(&got);
    if (!ok)
    {
        return false;
    }
    double err2 = 0.0;
    double norm2 = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        const double diff = static_cast<double>(got[i]) - ref[i];
        err2 += diff * diff;
        norm2 += ref[i] * ref[i];
    }
    const double err = std::sqrt(err2);
    const double norm = std::sqrt(norm2);
    if ((norm == 0.0 && err > 1e-6) || (norm > 0.0 && err / norm > 1e-5))
    {
        std::cerr << "FAIL [" << name << "]: rel_err=" << (norm > 0.0 ? err / norm : err) << '\n';
        return false;
    }
    return true;
}

bool CheckInvalidRejected()
{
    const std::vector<float> dirs = {0.0F, 0.0F, 1.0F};
    DevTensor<float> dD, yD;
    if (!dD.Init({1, 1, 1, 3}, ACL_FLOAT, &dirs) || !yD.Init({1, 1, 1, 25}, ACL_FLOAT, nullptr))
    {
        return false;
    }
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    return aclnnSphericalHarmonicsYlmGetWorkspaceSize(dD.tensor, 5, yD.tensor, &wsSize, &executor) != ACL_SUCCESS;
}

bool RunAllCases(aclrtStream stream)
{
    const std::vector<float> poles = {0.0F, 0.0F, 1.0F, 0.0F, 0.0F, -1.0F, 1.0F, 0.0F, 0.0F, 0.8F, 0.6F, 0.0F};
    if (!RunCase("lmax0", {1, 2, 2, 3}, poles, 0, stream) || !RunCase("lmax1_axes", {1, 2, 2, 3}, poles, 1, stream) ||
        !RunCase("lmax2_poles", {1, 2, 2, 3}, poles, 2, stream) ||
        !RunCase("lmax3_poles", {1, 2, 2, 3}, poles, 3, stream))
    {
        return false;
    }
    std::vector<float> grid(3 * 7 * 13 * 3);
    for (size_t i = 0; i < 3 * 7 * 13; ++i)
    {
        const double th = 0.05 + static_cast<double>(i % 29) * 0.105;
        const double ph = -kPiD + static_cast<double>(i % 37) * 0.17;
        grid[i * 3U + 0U] = static_cast<float>(std::sin(th) * std::cos(ph));
        grid[i * 3U + 1U] = static_cast<float>(std::sin(th) * std::sin(ph));
        grid[i * 3U + 2U] = static_cast<float>(std::cos(th));
    }
    return RunCase("lmax4_unaligned", {3, 7, 13, 3}, grid, 4, stream) && CheckInvalidRejected();
}

}  // namespace

int main(int argc, char** argv)
{
    int32_t deviceId = 0;
    const char* envDev = std::getenv("MATCHEM_SMOKE_DEVICE");
    if (envDev != nullptr && envDev[0] != '\0')
    {
        deviceId = std::atoi(envDev);
    }
    else if (argc > 1)
    {
        deviceId = std::atoi(argv[1]);
    }
    AclEnv env(deviceId);
    if (!env.ready || !RunAllCases(env.stream))
    {
        return 1;
    }
    std::cout << "PASS: all ACLNN output elements match\n";
    return 0;
}
