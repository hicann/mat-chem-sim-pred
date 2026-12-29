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
#include "aclnn_sgemm_fp16_cube.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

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

struct DevTensor
{
    void* ptr = nullptr;
    aclTensor* tensor = nullptr;
    size_t bytes = 0;

    bool Init(const std::vector<int64_t>& shape, const std::vector<float>* initData)
    {
        int64_t count = 1;
        for (int64_t d : shape)
        {
            count *= d;
        }
        bytes = static_cast<size_t>(count) * sizeof(float);
        if (aclrtMalloc(&ptr, (bytes > 0) ? bytes : 64U, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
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
        tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                 shape.size(), ptr);
        return tensor != nullptr;
    }

    bool Download(std::vector<float>* out) const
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

struct GemmCase
{
    const char* name;
    int64_t b, m, n, k, sA, sB;
    bool tA, tB;
    float amp;
};

std::vector<double> ComputeRef64(const GemmCase& c, const std::vector<float>& a, const std::vector<float>& b)
{
    std::vector<double> ref(static_cast<size_t>(c.b * c.m * c.n), 0.0);
    for (int64_t bi = 0; bi < c.b; ++bi)
    {
        const int64_t aBase = bi * c.m * c.k;
        const int64_t bBase = bi * c.k * c.n;
        const int64_t cBase = bi * c.m * c.n;
        for (int64_t i = 0; i < c.m; ++i)
        {
            for (int64_t j = 0; j < c.n; ++j)
            {
                double acc = 0.0;
                for (int64_t kk = 0; kk < c.k; ++kk)
                {
                    const int64_t aIdx = c.tA ? (aBase + kk * c.m + i) : (aBase + i * c.k + kk);
                    const int64_t bIdx = c.tB ? (bBase + j * c.k + kk) : (bBase + kk * c.n + j);
                    acc += static_cast<double>(a[static_cast<size_t>(aIdx)]) *
                           static_cast<double>(b[static_cast<size_t>(bIdx)]);
                }
                ref[static_cast<size_t>(cBase + i * c.n + j)] = acc;
            }
        }
    }
    return ref;
}

bool ExecAclnn(const aclTensor* a, const aclTensor* b, int64_t sA, int64_t sB, bool tA, bool tB, aclTensor* c,
               aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnSgemmFp16CubeGetWorkspaceSize(a, b, sA, sB, tA, tB, c, &wsSize, &executor) != ACL_SUCCESS)
    {
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0 && aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool ok = (aclnnSgemmFp16Cube(ws, wsSize, executor, stream) == ACL_SUCCESS) &&
                    (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    if (ws != nullptr)
    {
        (void)aclrtFree(ws);
    }
    return ok;
}

bool RunCase(const GemmCase& c, aclrtStream stream)
{
    std::vector<float> a(static_cast<size_t>(c.b * c.m * c.k));
    std::vector<float> b(static_cast<size_t>(c.b * c.k * c.n));
    for (size_t i = 0; i < a.size(); ++i)
    {
        a[i] = std::sin(static_cast<float>(i + 1) * 0.17F) * c.amp;
    }
    for (size_t i = 0; i < b.size(); ++i)
    {
        b[i] = std::cos(static_cast<float>(i + 2) * 0.13F) * c.amp;
    }
    const std::vector<double> ref = ComputeRef64(c, a, b);
    const std::vector<int64_t> sA = c.tA ? std::vector<int64_t>{c.b, c.k, c.m} : std::vector<int64_t>{c.b, c.m, c.k};
    const std::vector<int64_t> sB = c.tB ? std::vector<int64_t>{c.b, c.n, c.k} : std::vector<int64_t>{c.b, c.k, c.n};
    DevTensor aD, bD, cD;
    std::vector<float> got(ref.size(), 0.0F);
    const bool ok = aD.Init(sA, &a) && bD.Init(sB, &b) && cD.Init({c.b, c.m, c.n}, nullptr) &&
                    ExecAclnn(aD.tensor, bD.tensor, c.sA, c.sB, c.tA, c.tB, cD.tensor, stream) && cD.Download(&got);
    if (!ok)
    {
        std::cerr << "FAIL [" << c.name << "]: ACLNN exec failed\n";
        return false;
    }
    double diffSq = 0.0;
    double refSq = 0.0;
    for (size_t i = 0; i < got.size(); ++i)
    {
        const double d = static_cast<double>(got[i]) - ref[i];
        diffSq += d * d;
        refSq += ref[i] * ref[i];
    }
    const double rel = (refSq > 0.0) ? std::sqrt(diffSq / refSq) : std::sqrt(diffSq);
    const double tol = 4.0 * std::sqrt(static_cast<double>(c.k)) * std::ldexp(1.0, -24);
    if (rel > tol)
    {
        std::cerr << "FAIL [" << c.name << "]: rel=" << rel << " tol=" << tol << '\n';
        return false;
    }
    return true;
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
    const GemmCase cases[] = {
        {"k1_small", 1, 1, 1, 1, 11, 11, false, false, 1.0F},
        {"scale_1e-4", 1, 32, 32, 64, 11, 11, false, false, 1e-4F},
        {"unaligned_tail", 2, 17, 13, 35, 11, 7, false, false, 0.2F},
        {"trans_nn", 2, 32, 48, 64, 11, 11, false, false, 0.1F},
        {"trans_nt", 2, 32, 48, 64, 11, 11, false, true, 0.1F},
        {"trans_tn", 2, 32, 48, 64, 11, 11, true, false, 0.1F},
        {"trans_tt", 2, 32, 48, 64, 11, 11, true, true, 0.1F},
    };
    if (!env.ready)
    {
        return 1;
    }
    for (const GemmCase& c : cases)
    {
        if (!RunCase(c, env.stream))
        {
            return 1;
        }
    }
    std::cout << "PASS: all ACLNN output elements match\n";
    return 0;
}
