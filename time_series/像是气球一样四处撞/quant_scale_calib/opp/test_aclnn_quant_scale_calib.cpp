/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

// clang-format off
#include "acl/acl.h"
#include "aclnn_quant_scale_calib.h"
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

double LinearPercentile(std::vector<double> vals, double pct)
{
    std::sort(vals.begin(), vals.end());
    const double pos = static_cast<double>(vals.size() - 1U) * pct / 100.0;
    const size_t lo = static_cast<size_t>(pos);
    const double frac = pos - static_cast<double>(lo);
    if (frac > 0.0 && lo + 1U < vals.size())
    {
        return vals[lo] + (vals[lo + 1U] - vals[lo]) * frac;
    }
    return vals[lo];
}

void CalibrateRefChannel(const std::vector<double>& vals, int64_t mode, int64_t qmin, int64_t qmax, double pct,
                         float* outS, int32_t* outZ)
{
    const double lo = *std::min_element(vals.begin(), vals.end());
    const double hi = *std::max_element(vals.begin(), vals.end());
    if (mode == 1)
    {
        const double span = static_cast<double>(qmax - qmin);
        double s = 1.0;
        int64_t z = qmin;
        if (lo > 0.0)
        {
            s = (span > 0.0) ? (hi / span) : 1.0;
            z = qmin;
        }
        else if (hi < 0.0)
        {
            s = (span > 0.0) ? (std::fabs(lo) / span) : 1.0;
            z = qmax;
        }
        else
        {
            s = (span > 0.0) ? ((hi - lo) / span) : 1.0;
            z = (s > 0.0) ? static_cast<int64_t>(std::nearbyint(static_cast<double>(qmin) - lo / s)) : qmin;
        }
        *outS = static_cast<float>((s > 0.0) ? s : 1.0);
        *outZ = static_cast<int32_t>(std::max(qmin, std::min(qmax, z)));
        return;
    }
    double rad = std::max(std::fabs(lo), std::fabs(hi));
    if (mode == 2)
    {
        rad = std::max(std::fabs(LinearPercentile(vals, 100.0 - pct)), std::fabs(LinearPercentile(vals, pct)));
    }
    double s = (rad > 0.0 && qmax > 0) ? (rad / static_cast<double>(qmax)) : 1.0;
    if (mode == 3 && rad > 0.0)
    {
        s = std::exp2(std::nearbyint(std::log2(s)));
        while (s * static_cast<double>(qmax) < rad)
        {
            s *= 2.0;
        }
    }
    *outS = static_cast<float>(s);
    *outZ = 0;
}

void ComputeRef(const std::vector<float>& x, int64_t rows, int64_t cols, int64_t mode, int64_t qmin, int64_t qmax,
                float pct, std::vector<float>* refS, std::vector<int32_t>* refZ, std::vector<int8_t>* refQ)
{
    refS->assign(static_cast<size_t>(cols), 1.0F);
    refZ->assign(static_cast<size_t>(cols), 0);
    refQ->assign(x.size(), 0);
    for (int64_t c = 0; c < cols; ++c)
    {
        std::vector<double> vals;
        for (int64_t r = 0; r < rows; ++r)
        {
            const float v = x[static_cast<size_t>(r * cols + c)];
            if (!std::isnan(v))
            {
                vals.push_back(static_cast<double>(v));
            }
        }
        if (vals.empty())
        {
            continue;
        }
        CalibrateRefChannel(vals, mode, qmin, qmax, static_cast<double>(pct), &(*refS)[static_cast<size_t>(c)],
                            &(*refZ)[static_cast<size_t>(c)]);
        const float sc = (*refS)[static_cast<size_t>(c)];
        const int32_t zv = (*refZ)[static_cast<size_t>(c)];
        for (int64_t r = 0; r < rows; ++r)
        {
            const float v = x[static_cast<size_t>(r * cols + c)];
            if (std::isnan(v))
            {
                (*refQ)[static_cast<size_t>(r * cols + c)] = 0;
                continue;
            }
            const float ratio = (sc > 0.0F) ? (v / sc) : 0.0F;
            const int64_t code = std::max(qmin, std::min(qmax, static_cast<int64_t>(std::nearbyint(ratio)) + zv));
            (*refQ)[static_cast<size_t>(r * cols + c)] = static_cast<int8_t>(code);
        }
    }
}

bool ExecAclnn(const aclTensor* x, int64_t mode, int64_t qmin, int64_t qmax, float pct, aclTensor* s, aclTensor* z,
               aclTensor* q, aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnQuantScaleCalibGetWorkspaceSize(x, mode, qmin, qmax, pct, s, z, q, &wsSize, &executor) != ACL_SUCCESS)
    {
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0 && aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool ok = (aclnnQuantScaleCalib(ws, wsSize, executor, stream) == ACL_SUCCESS) &&
                    (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    if (ws != nullptr)
    {
        (void)aclrtFree(ws);
    }
    return ok;
}

bool RunCase(const char* name, const std::vector<int64_t>& shape, const std::vector<float>& hostX, int64_t mode,
             int64_t qmin, int64_t qmax, float pct, aclrtStream stream)
{
    const int64_t cols = shape.back();
    const int64_t rows = (cols > 0) ? (static_cast<int64_t>(hostX.size()) / cols) : 0;
    std::vector<float> refS;
    std::vector<int32_t> refZ;
    std::vector<int8_t> refQ;
    ComputeRef(hostX, rows, cols, mode, qmin, qmax, pct, &refS, &refZ, &refQ);

    DevTensor<float> xD, sD;
    DevTensor<int32_t> zD;
    DevTensor<int8_t> qD;
    bool ok = xD.Init(shape, ACL_FLOAT, &hostX) && sD.Init({cols}, ACL_FLOAT, nullptr) &&
              zD.Init({cols}, ACL_INT32, nullptr) && qD.Init(shape, ACL_INT8, nullptr) &&
              ExecAclnn(xD.tensor, mode, qmin, qmax, pct, sD.tensor, zD.tensor, qD.tensor, stream);
    std::vector<float> gotS(static_cast<size_t>(cols), 0.0F);
    std::vector<int32_t> gotZ(static_cast<size_t>(cols), 0);
    std::vector<int8_t> gotQ(hostX.size(), 0);
    ok = ok && sD.Download(&gotS) && zD.Download(&gotZ) && qD.Download(&gotQ);
    if (!ok || gotZ != refZ || gotQ != refQ)
    {
        std::cerr << "FAIL [" << name << "]: zp/q mismatch\n";
        return false;
    }
    for (size_t c = 0; c < gotS.size(); ++c)
    {
        const double denom = std::max(1e-30, std::fabs(static_cast<double>(refS[c])));
        if (std::fabs(static_cast<double>(gotS[c]) - static_cast<double>(refS[c])) > 1e-6 * denom)
        {
            std::cerr << "FAIL [" << name << "]: scale mismatch at c=" << c << '\n';
            return false;
        }
    }
    return true;
}

bool CheckInvalidRejected()
{
    const std::vector<float> x(8, 1.0F);
    DevTensor<float> xD, sD;
    DevTensor<int32_t> zD;
    DevTensor<int8_t> qD;
    if (!xD.Init({4, 2}, ACL_FLOAT, &x) || !sD.Init({2}, ACL_FLOAT, nullptr) || !zD.Init({2}, ACL_INT32, nullptr) ||
        !qD.Init({4, 2}, ACL_INT8, nullptr))
    {
        return false;
    }
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    return aclnnQuantScaleCalibGetWorkspaceSize(xD.tensor, 5, -128, 127, 99.99F, sD.tensor, zD.tensor, qD.tensor,
                                                &wsSize, &executor) != ACL_SUCCESS;
}

bool RunBasicAndAsymCases(aclrtStream stream)
{
    const float nanF = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> x1(64);
    for (size_t i = 0; i < x1.size(); ++i)
    {
        x1[i] = static_cast<float>(static_cast<int32_t>(i % 19) - 9) * 0.37F;
    }
    x1[2] = nanF;
    if (!RunCase("mode0_3d_nan", {4, 2, 8}, x1, 0, -128, 127, 99.99F, stream) ||
        !RunCase("mode3_pow2", {4, 2, 8}, x1, 3, -128, 127, 99.99F, stream))
    {
        return false;
    }
    std::vector<float> x2(64);
    for (size_t r = 0; r < 16; ++r)
    {
        x2[r * 4 + 0] = 1.2F + static_cast<float>(r) * 0.23F;
        x2[r * 4 + 1] = -0.8F - static_cast<float>(r) * 0.17F;
        x2[r * 4 + 2] = nanF;
        x2[r * 4 + 3] = 2.5F;
    }
    const std::vector<float> xTie = {12.7F, 0.05F, 0.15F, 0.25F};
    return RunCase("mode1_mixed_allnan_const", {16, 4}, x2, 1, -8, 7, 99.99F, stream) &&
           RunCase("mode0_round_half_even_tie", {4, 1}, xTie, 0, -128, 127, 99.99F, stream);
}

bool RunAllCases(aclrtStream stream)
{
    if (!RunBasicAndAsymCases(stream))
    {
        return false;
    }
    std::vector<float> xPct(512 * 4);
    for (size_t r = 0; r < 512; ++r)
    {
        for (size_t c = 0; c < 4; ++c)
        {
            xPct[r * 4 + c] = std::sin(static_cast<float>(r * 7 + c * 13) * 0.11F) * 2.1F;
        }
    }
    xPct[0] = -15.0F;
    xPct[5] = 18.0F;
    if (!RunCase("mode2_percentile", {512, 4}, xPct, 2, -128, 127, 99.5F, stream))
    {
        return false;
    }
    std::vector<float> xWide(64 * 256);
    for (size_t i = 0; i < xWide.size(); ++i)
    {
        xWide[i] = static_cast<float>(static_cast<int32_t>(i % 41) - 20) * 0.19F;
    }
    return RunCase("wide64_multicore", {64, 256}, xWide, 0, -128, 127, 99.99F, stream) && CheckInvalidRejected();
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
