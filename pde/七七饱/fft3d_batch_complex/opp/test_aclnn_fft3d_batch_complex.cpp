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
#include "aclnn_fft3d_batch_complex.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

constexpr double kTwoPi = 6.28318530717958647692;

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

void Dft1dDouble(const std::vector<double>& inR, const std::vector<double>& inI, std::vector<double>* outR,
                 std::vector<double>* outI, bool inverse)
{
    const size_t n = inR.size();
    if (n == 0U)
    {
        outR->clear();
        outI->clear();
        return;
    }
    const double sign = inverse ? 1.0 : -1.0;
    outR->assign(n, 0.0);
    outI->assign(n, 0.0);
    for (size_t k = 0; k < n; ++k)
    {
        double sr = 0.0;
        double si = 0.0;
        for (size_t j = 0; j < n; ++j)
        {
            const size_t idx = (n > 0U) ? ((k * j) % n) : 0U;
            const double ang = (n > 0U) ? (sign * kTwoPi * static_cast<double>(idx) / static_cast<double>(n)) : 0.0;
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            sr += inR[j] * c - inI[j] * s;
            si += inR[j] * s + inI[j] * c;
        }
        (*outR)[k] = sr;
        (*outI)[k] = si;
    }
}

void ApplyAxisRef(std::vector<double>* re, std::vector<double>* im, int64_t b, int64_t nx, int64_t ny, int64_t nz,
                  int axis, bool inverse)
{
    const int64_t len = (axis == 0) ? nx : ((axis == 1) ? ny : nz);
    const int64_t stride = (axis == 0) ? (ny * nz) : ((axis == 1) ? nz : 1);
    const int64_t outer = (axis == 0) ? ny : nx;
    const int64_t inner = (axis == 2) ? ny : nz;
    std::vector<double> lineR(static_cast<size_t>(len));
    std::vector<double> lineI(static_cast<size_t>(len));
    std::vector<double> oR, oI;
    for (int64_t bi = 0; bi < b; ++bi)
    {
        const int64_t bOff = bi * nx * ny * nz;
        for (int64_t u = 0; u < outer; ++u)
        {
            for (int64_t v = 0; v < inner; ++v)
            {
                const int64_t base = bOff + ((axis == 0) ? (u * nz + v)
                                                         : ((axis == 1) ? (u * ny * nz + v) : (u * ny * nz + v * nz)));
                for (int64_t k = 0; k < len; ++k)
                {
                    lineR[static_cast<size_t>(k)] = (*re)[static_cast<size_t>(base + k * stride)];
                    lineI[static_cast<size_t>(k)] = (*im)[static_cast<size_t>(base + k * stride)];
                }
                Dft1dDouble(lineR, lineI, &oR, &oI, inverse);
                for (int64_t k = 0; k < len; ++k)
                {
                    (*re)[static_cast<size_t>(base + k * stride)] = oR[static_cast<size_t>(k)];
                    (*im)[static_cast<size_t>(base + k * stride)] = oI[static_cast<size_t>(k)];
                }
            }
        }
    }
}

std::vector<float> ComputeRef(const std::vector<float>& x, int64_t b, int64_t nx, int64_t ny, int64_t nz, bool inverse,
                              int64_t normMode, int64_t axesMask)
{
    const size_t vol = static_cast<size_t>(b * nx * ny * nz);
    std::vector<double> re(vol);
    std::vector<double> im(vol);
    for (size_t i = 0; i < vol; ++i)
    {
        re[i] = x[i * 2];
        im[i] = x[i * 2 + 1];
    }
    double prod = 1.0;
    const int64_t dims[3] = {nx, ny, nz};
    for (int a = 0; a < 3; ++a)
    {
        if ((axesMask & (1LL << a)) != 0)
        {
            ApplyAxisRef(&re, &im, b, nx, ny, nz, a, inverse);
            prod *= static_cast<double>(dims[a]);
        }
    }
    const double scale = (normMode == 1) ? (1.0 / std::sqrt(prod)) : (inverse ? (1.0 / prod) : 1.0);
    std::vector<float> out(vol * 2);
    for (size_t i = 0; i < vol; ++i)
    {
        out[i * 2] = static_cast<float>(re[i] * scale);
        out[i * 2 + 1] = static_cast<float>(im[i] * scale);
    }
    return out;
}

bool ExecAclnn(const aclTensor* x, bool inverse, int64_t normMode, int64_t axesMask, aclTensor* y, aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnFft3dBatchComplexGetWorkspaceSize(x, inverse, normMode, axesMask, y, &wsSize, &executor) != ACL_SUCCESS)
    {
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0 && aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool ok = (aclnnFft3dBatchComplex(ws, wsSize, executor, stream) == ACL_SUCCESS) &&
                    (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    if (ws != nullptr)
    {
        (void)aclrtFree(ws);
    }
    return ok;
}

bool CheckCase(const char* name, int64_t b, int64_t nx, int64_t ny, int64_t nz, bool inverse, int64_t normMode,
               int64_t axesMask, float amp, aclrtStream stream)
{
    const size_t nFloats = static_cast<size_t>(b * nx * ny * nz * 2);
    std::vector<float> x(nFloats);
    for (size_t i = 0; i < nFloats; ++i)
    {
        x[i] = std::sin(static_cast<float>(i + 1) * 0.37F) * amp;
    }
    const std::vector<float> ref = ComputeRef(x, b, nx, ny, nz, inverse, normMode, axesMask);
    DevTensor xD, yD;
    std::vector<float> got(nFloats, 0.0F);
    std::vector<float> xAfter(nFloats, 0.0F);
    const bool ok = xD.Init({b, nx, ny, nz, 2}, &x) && yD.Init({b, nx, ny, nz, 2}, nullptr) &&
                    ExecAclnn(xD.tensor, inverse, normMode, axesMask, yD.tensor, stream) && yD.Download(&got) &&
                    xD.Download(&xAfter);
    if (!ok || got.size() != ref.size() || xAfter != x)
    {
        std::cerr << "FAIL [" << name << "]: exec or input immutability failed\n";
        return false;
    }
    double diffSq = 0.0;
    double refSq = 0.0;
    for (size_t i = 0; i < nFloats; ++i)
    {
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        diffSq += d * d;
        refSq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double rel = (refSq > 0.0) ? std::sqrt(diffSq / refSq) : std::sqrt(diffSq);
    if (rel > 1e-5)
    {
        std::cerr << "FAIL [" << name << "]: rel=" << rel << '\n';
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
    const bool ok = env.ready && CheckCase("tiny_4x4x4_fwd", 1, 4, 4, 4, false, 0, 7, 1.0F, env.stream) &&
                    CheckCase("nonpow2_135_ortho", 2, 135, 1, 1, false, 1, 7, 1.0F, env.stream) &&
                    CheckCase("subset_axes_inv", 2, 4, 6, 8, true, 0, 3, 1.0F, env.stream) &&
                    CheckCase("tiny_amp_1e-4", 2, 8, 8, 8, false, 1, 7, 1e-4F, env.stream) &&
                    CheckCase("large_amp_1e3_135", 1, 135, 1, 1, false, 0, 7, 1e3F, env.stream);
    if (!ok)
    {
        return 1;
    }
    std::cout << "PASS: all ACLNN output elements match\n";
    return 0;
}
