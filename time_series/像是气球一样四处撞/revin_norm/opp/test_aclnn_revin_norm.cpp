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
#include <limits>
#include <string>
#include <vector>

// clang-format off
#include "acl/acl.h"
#include "aclnn_revin_norm.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

template <typename T>
struct DevTensor
{
    void* ptr = nullptr;
    aclTensor* tensor = nullptr;
    size_t count = 0U;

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

    bool Init(const std::vector<T>& host, const std::vector<int64_t>& shape, aclDataType dtype)
    {
        count = host.size();
        const size_t bytes = (count == 0U) ? 1U : count * sizeof(T);
        if (aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return false;
        }
        if (count > 0U && aclrtMemcpy(ptr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        {
            return false;
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size(); i > 1U; --i)
        {
            strides[i - 2U] = strides[i - 1U] * shape[i - 1U];
        }
        tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                 shape.size(), ptr);
        return tensor != nullptr;
    }

    bool Download(std::vector<T>* out) const
    {
        out->assign(count, T{});
        return count == 0U || aclrtMemcpy(out->data(), count * sizeof(T), ptr, count * sizeof(T),
                                          ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }
};

struct CaseSpec
{
    std::string name;
    int64_t batch;
    int64_t length;
    int64_t channels;
    float eps;
    bool affine;
    int mode;  // 0=normal, 1=constant, 2=nan_mix, 3=all_nan_ch0, 4=large_1e6, 5=small_std
};

std::vector<float> BuildInput(const CaseSpec& c)
{
    const size_t n = static_cast<size_t>(c.batch * c.length * c.channels);
    std::vector<float> x(n, 0.0F);
    for (int64_t b = 0; b < c.batch; ++b)
    {
        for (int64_t t = 0; t < c.length; ++t)
        {
            for (int64_t ch = 0; ch < c.channels; ++ch)
            {
                const size_t idx = static_cast<size_t>((b * c.length + t) * c.channels + ch);
                const float raw = static_cast<float>(((b * 7 + t * 13 + ch * 5) % 29) - 14) * 0.25F;
                if (c.mode == 1)
                {
                    x[idx] = 2.5F;
                }
                else if (c.mode == 4)
                {
                    x[idx] = ((t & 1) == 0) ? 1.0e6F : -1.0e6F;
                }
                else if (c.mode == 5)
                {
                    x[idx] = raw * 1.0e-6F;
                }
                else
                {
                    x[idx] = raw;
                }
            }
        }
    }
    if (c.mode == 2 && c.length > 1)
    {
        for (int64_t b = 0; b < c.batch; ++b)
        {
            x[static_cast<size_t>((b * c.length + 0) * c.channels)] = std::numeric_limits<float>::quiet_NaN();
        }
    }
    if (c.mode == 3)
    {
        for (int64_t b = 0; b < c.batch; ++b)
        {
            for (int64_t t = 0; t < c.length; ++t)
            {
                x[static_cast<size_t>((b * c.length + t) * c.channels)] = std::numeric_limits<float>::quiet_NaN();
            }
        }
    }
    return x;
}

void FillRefNormalizedChannel(const std::vector<float>& x, const CaseSpec& c, int64_t b, int64_t ch, double mn,
                              double sd, float gVal, float bVal, std::vector<float>* refY)
{
    for (int64_t t = 0; t < c.length; ++t)
    {
        const size_t idx = static_cast<size_t>((b * c.length + t) * c.channels + ch);
        const float v = x[idx];
        if (std::isnan(v))
        {
            (*refY)[idx] = v;
            continue;
        }
        const double den = sd + static_cast<double>(c.eps);
        double nv = (sd != 0.0 && den != 0.0) ? ((static_cast<double>(v) - mn) / den) : 0.0;
        if (c.affine)
        {
            nv = nv * static_cast<double>(gVal) + static_cast<double>(bVal);
        }
        (*refY)[idx] = static_cast<float>(nv);
    }
}

void ComputeRefChannel(const std::vector<float>& x, const std::vector<float>& gamma, const std::vector<float>& beta,
                       const CaseSpec& c, int64_t b, int64_t ch, std::vector<float>* refY, std::vector<float>* refM,
                       std::vector<float>* refS)
{
    double sum = 0.0;
    int64_t cnt = 0;
    for (int64_t t = 0; t < c.length; ++t)
    {
        const float v = x[static_cast<size_t>((b * c.length + t) * c.channels + ch)];
        if (!std::isnan(v))
        {
            sum += static_cast<double>(v);
            ++cnt;
        }
    }
    const size_t scIdx = static_cast<size_t>(b * c.channels + ch);
    if (cnt == 0)
    {
        (*refM)[scIdx] = std::numeric_limits<float>::quiet_NaN();
        (*refS)[scIdx] = std::numeric_limits<float>::quiet_NaN();
        for (int64_t t = 0; t < c.length; ++t)
        {
            (*refY)[static_cast<size_t>((b * c.length + t) * c.channels + ch)] =
                std::numeric_limits<float>::quiet_NaN();
        }
        return;
    }
    const double cntD = static_cast<double>(cnt);
    const double mn = (cntD > 0.0) ? (sum / cntD) : 0.0;
    double vsum = 0.0;
    for (int64_t t = 0; t < c.length; ++t)
    {
        const float v = x[static_cast<size_t>((b * c.length + t) * c.channels + ch)];
        if (!std::isnan(v))
        {
            const double d = static_cast<double>(v) - mn;
            vsum += d * d;
        }
    }
    const double sd = std::sqrt((cntD > 0.0) ? (vsum / cntD) : 0.0);
    (*refM)[scIdx] = static_cast<float>(mn);
    (*refS)[scIdx] = static_cast<float>(sd);
    FillRefNormalizedChannel(x, c, b, ch, mn, sd, gamma[static_cast<size_t>(ch)], beta[static_cast<size_t>(ch)], refY);
}

void ComputeRef(const std::vector<float>& x, const std::vector<float>& gamma, const std::vector<float>& beta,
                const CaseSpec& c, std::vector<float>* refY, std::vector<float>* refM, std::vector<float>* refS)
{
    refY->assign(x.size(), 0.0F);
    refM->assign(static_cast<size_t>(c.batch * c.channels), 0.0F);
    refS->assign(static_cast<size_t>(c.batch * c.channels), 0.0F);
    for (int64_t b = 0; b < c.batch; ++b)
    {
        for (int64_t ch = 0; ch < c.channels; ++ch)
        {
            ComputeRefChannel(x, gamma, beta, c, b, ch, refY, refM, refS);
        }
    }
}

bool CheckClose(const std::vector<float>& got, const std::vector<float>& ref, const std::string& label)
{
    double errSq = 0.0;
    double refSq = 0.0;
    for (size_t i = 0U; i < ref.size(); ++i)
    {
        if (std::isnan(ref[i]))
        {
            if (!std::isnan(got[i]))
            {
                std::cerr << "FAIL [" << label << "]: expected NaN at " << i << '\n';
                return false;
            }
            continue;
        }
        if (std::isnan(got[i]))
        {
            std::cerr << "FAIL [" << label << "]: unexpected NaN at " << i << '\n';
            return false;
        }
        const double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        errSq += d * d;
        refSq += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    const double err = std::sqrt(errSq);
    const double norm = std::sqrt(refSq);
    if ((norm == 0.0 && err > 1e-6) || (norm > 0.0 && err / norm > 1e-5))
    {
        std::cerr << "FAIL [" << label << "]: rel_err=" << (norm > 0.0 ? err / norm : err) << '\n';
        return false;
    }
    return true;
}

bool LaunchCase(const DevTensor<float>& xDev, aclTensor* gTen, aclTensor* bTen, const DevTensor<float>& yDev,
                const DevTensor<float>& mDev, const DevTensor<float>& sDev, const CaseSpec& c, aclrtStream stream)
{
    uint64_t wsSize = 0U;
    aclOpExecutor* executor = nullptr;
    if (aclnnRevinNormGetWorkspaceSize(xDev.tensor, gTen, bTen, c.eps, c.affine, yDev.tensor, mDev.tensor, sDev.tensor,
                                       &wsSize, &executor) != ACL_SUCCESS)
    {
        std::cerr << "FAIL [" << c.name << "]: GetWorkspaceSize failed\n";
        return false;
    }
    void* wsDev = nullptr;
    if (wsSize > 0U && aclrtMalloc(&wsDev, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const aclError execRet = aclnnRevinNorm(wsDev, wsSize, executor, stream);
    const aclError syncRet = (execRet == ACL_SUCCESS) ? aclrtSynchronizeStream(stream) : execRet;
    if (wsDev != nullptr)
    {
        (void)aclrtFree(wsDev);
    }
    return syncRet == ACL_SUCCESS;
}

bool RunValidCase(const CaseSpec& c, aclrtStream stream)
{
    const std::vector<float> hostX = BuildInput(c);
    const std::vector<float> hostG(static_cast<size_t>(c.channels), 2.0F);
    const std::vector<float> hostB(static_cast<size_t>(c.channels), 1.0F);
    const size_t statN = static_cast<size_t>(c.batch * c.channels);

    DevTensor<float> xDev;
    DevTensor<float> gDev;
    DevTensor<float> bDev;
    DevTensor<float> yDev;
    DevTensor<float> mDev;
    DevTensor<float> sDev;
    if (!xDev.Init(hostX, {c.batch, c.length, c.channels}, ACL_FLOAT) ||
        !yDev.Init(std::vector<float>(hostX.size(), -99.0F), {c.batch, c.length, c.channels}, ACL_FLOAT) ||
        !mDev.Init(std::vector<float>(statN, -99.0F), {c.batch, c.channels}, ACL_FLOAT) ||
        !sDev.Init(std::vector<float>(statN, -99.0F), {c.batch, c.channels}, ACL_FLOAT))
    {
        return false;
    }
    if (c.affine && (!gDev.Init(hostG, {c.channels}, ACL_FLOAT) || !bDev.Init(hostB, {c.channels}, ACL_FLOAT)))
    {
        return false;
    }
    if (!LaunchCase(xDev, c.affine ? gDev.tensor : nullptr, c.affine ? bDev.tensor : nullptr, yDev, mDev, sDev, c,
                    stream))
    {
        return false;
    }
    std::vector<float> gotY;
    std::vector<float> gotM;
    std::vector<float> gotS;
    if (!yDev.Download(&gotY) || !mDev.Download(&gotM) || !sDev.Download(&gotS))
    {
        return false;
    }
    std::vector<float> refY;
    std::vector<float> refM;
    std::vector<float> refS;
    ComputeRef(hostX, hostG, hostB, c, &refY, &refM, &refS);
    return CheckClose(gotY, refY, c.name + ":y") && CheckClose(gotM, refM, c.name + ":mean") &&
           CheckClose(gotS, refS, c.name + ":std");
}

bool CheckInvalidRejected()
{
    DevTensor<float> xDev;
    DevTensor<float> yDev;
    DevTensor<float> mDev;
    DevTensor<float> sDev;
    if (!xDev.Init(std::vector<float>(8, 1.0F), {2, 2, 2}, ACL_FLOAT) ||
        !yDev.Init(std::vector<float>(8, 0.0F), {2, 2, 2}, ACL_FLOAT) ||
        !mDev.Init(std::vector<float>(4, 0.0F), {2, 2}, ACL_FLOAT) ||
        !sDev.Init(std::vector<float>(4, 0.0F), {2, 2}, ACL_FLOAT))
    {
        return false;
    }
    uint64_t wsSize = 0U;
    aclOpExecutor* executor = nullptr;
    return aclnnRevinNormGetWorkspaceSize(xDev.tensor, nullptr, nullptr, -1.0F, false, yDev.tensor, mDev.tensor,
                                          sDev.tensor, &wsSize, &executor) != ACL_SUCCESS;
}

int32_t ResolveDeviceId(int argc, char** argv)
{
    if (const char* envDev = std::getenv("MATCHEM_SMOKE_DEVICE"); envDev != nullptr && envDev[0] != '\0')
    {
        return static_cast<int32_t>(std::strtol(envDev, nullptr, 10));
    }
    return (argc > 1) ? static_cast<int32_t>(std::strtol(argv[1], nullptr, 10)) : 0;
}

bool RunAllCases(aclrtStream stream)
{
    const std::vector<CaseSpec> cases = {
        {"basic_l2_c1", 1, 2, 1, 1e-5F, false, 0},
        {"mainline_l512_c4", 8, 512, 4, 1e-5F, false, 0},
        {"constant_std0", 2, 3, 2, 1e-5F, false, 1},
        {"nan_mix", 4, 3, 2, 1e-5F, false, 2},
        {"affine_c3", 2, 16, 3, 1e-5F, true, 0},
        {"all_nan_ch0", 2, 8, 2, 1e-5F, false, 3},
        {"perf_c1_l512", 128, 512, 1, 1e-5F, false, 0},
        {"wide_c64_l512", 2, 512, 64, 1e-5F, false, 0},
        {"wide_c64_affine", 2, 128, 64, 1e-5F, true, 2},
        {"large_1e6", 2, 64, 2, 1e-5F, false, 4},
        {"small_std_1e6", 2, 32, 2, 1e-5F, false, 5},
        {"single_point_l1", 8, 1, 3, 1e-5F, false, 0},
        {"single_point_l1_affine", 4, 1, 3, 1e-5F, true, 0},
        {"unaligned_c3_l7", 5, 7, 3, 1e-5F, false, 0},
        {"stream_general_l2048_c5", 2, 2048, 5, 1e-5F, false, 0},
    };
    for (const auto& c : cases)
    {
        if (!RunValidCase(c, stream))
        {
            return false;
        }
    }
    return CheckInvalidRejected();
}

struct AclEnv
{
    int32_t dev = 0;
    aclrtStream stream = nullptr;
    bool ready = false;

    explicit AclEnv(int32_t id) : dev(id)
    {
        if (aclInit(nullptr) == ACL_SUCCESS && aclrtSetDevice(dev) == ACL_SUCCESS &&
            aclrtCreateStream(&stream) == ACL_SUCCESS)
        {
            ready = true;
        }
    }

    ~AclEnv()
    {
        if (stream != nullptr)
        {
            (void)aclrtDestroyStream(stream);
        }
        (void)aclrtResetDevice(dev);
        (void)aclFinalize();
    }
};

}  // namespace

int main(int argc, char** argv)
{
    AclEnv env(ResolveDeviceId(argc, argv));
    if (!env.ready || !RunAllCases(env.stream))
    {
        return 1;
    }
    std::cout << "PASS: all ACLNN output elements match\n";
    return 0;
}
