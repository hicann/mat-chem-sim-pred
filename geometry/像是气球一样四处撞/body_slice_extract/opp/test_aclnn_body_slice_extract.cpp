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
#include <stdexcept>
#include <string>
#include <vector>

// clang-format off
#include "acl/acl.h"
#include "aclnn_body_slice_extract.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

uint16_t FloatToHalfBits(float value)
{
    union FloatBits
    {
        float f;
        uint32_t u;
    };
    FloatBits conv{};
    conv.f = value;
    const uint32_t sign = (conv.u >> 16U) & 0x8000U;
    const uint32_t exp = (conv.u >> 23U) & 0xFFU;
    const uint32_t mant = conv.u & 0x7FFFFFU;
    if (exp == 0xFFU)
    {
        return static_cast<uint16_t>(sign | 0x7C00U | (mant != 0U ? 0x0200U : 0U));
    }
    const int32_t newExp = static_cast<int32_t>(exp) - 127 + 15;
    if (newExp >= 31)
    {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (newExp <= 0)
    {
        return static_cast<uint16_t>(sign);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(newExp) << 10U) | (mant >> 13U));
}

struct DeviceHalfTensor
{
    void* dev = nullptr;
    aclTensor* tensor = nullptr;

    ~DeviceHalfTensor()
    {
        if (tensor != nullptr)
        {
            aclDestroyTensor(tensor);
        }
        if (dev != nullptr)
        {
            aclrtFree(dev);
        }
    }
};

DeviceHalfTensor MakeHalfTensor(const std::vector<int64_t>& shape, const std::vector<int64_t>& strides,
                                const std::vector<uint16_t>* host)
{
    DeviceHalfTensor out{};
    size_t elems = 1U;
    for (int64_t d : shape)
    {
        elems *= static_cast<size_t>(d);
    }
    const size_t bytes = elems * sizeof(uint16_t);
    opp_smoke::Check(aclrtMalloc(&out.dev, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc fp16");
    if (host != nullptr)
    {
        opp_smoke::Check(aclrtMemcpy(out.dev, bytes, host->data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "H2D fp16");
    }
    out.tensor = aclCreateTensor(shape.data(), shape.size(), ACL_FLOAT16, strides.data(), 0, ACL_FORMAT_ND,
                                 shape.data(), shape.size(), out.dev);
    return out;
}

void RunFloat32Case(opp_smoke::Session& s, const std::vector<int64_t>& xShape, const std::vector<float>& xHost,
                    const std::vector<int32_t>& startsHost, const std::vector<int32_t>& sizesHost,
                    const std::vector<int32_t>& stepsHost, const std::vector<int64_t>& yShape, int64_t mode,
                    double padValue, const std::vector<float>& expected)
{
    const int64_t batch = xShape[0];
    auto* x = s.Tensor<float>(xShape, xHost);
    auto* starts = s.Tensor<int32_t>({batch, 3}, startsHost);
    auto* sizes = s.Tensor<int32_t>({batch, 3}, sizesHost);
    auto* steps = s.Tensor<int32_t>({batch, 3}, stepsHost);
    auto* y = s.Tensor<float>(yShape);
    uint64_t bytes = 0U;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(
        aclnnBodySliceExtractGetWorkspaceSize(x, starts, sizes, steps, mode, padValue, y, &bytes, &executor),
        "aclnnBodySliceExtractGetWorkspaceSize");
    s.Execute(aclnnBodySliceExtract, bytes, executor);
    s.Expect<float>(y, expected, 1e-6);
}

void TestFloat16Case(opp_smoke::Session& s)
{
    std::vector<uint16_t> xBits(16U);
    for (size_t i = 0U; i < xBits.size(); ++i)
    {
        xBits[i] = FloatToHalfBits(static_cast<float>(i + 1U));
    }
    DeviceHalfTensor x = MakeHalfTensor({1, 2, 2, 4}, {16, 8, 4, 1}, &xBits);
    DeviceHalfTensor y = MakeHalfTensor({1, 2, 2, 2}, {8, 4, 2, 1}, nullptr);
    auto* starts = s.Tensor<int32_t>({1, 3}, {0, 0, 1});
    auto* sizes = s.Tensor<int32_t>({1, 3}, {2, 2, 2});
    auto* steps = s.Tensor<int32_t>({1, 3}, {1, 1, 1});

    uint64_t bytes = 0U;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(
        aclnnBodySliceExtractGetWorkspaceSize(x.tensor, starts, sizes, steps, 1, 0.0, y.tensor, &bytes, &executor),
        "aclnnBodySliceExtractGetWorkspaceSize fp16");
    s.Execute(aclnnBodySliceExtract, bytes, executor);

    std::vector<uint16_t> actual(8U, 0U);
    opp_smoke::Check(aclrtMemcpy(actual.data(), actual.size() * sizeof(uint16_t), y.dev,
                                 actual.size() * sizeof(uint16_t), ACL_MEMCPY_DEVICE_TO_HOST),
                     "D2H fp16 y");
    const std::vector<uint16_t> expected{xBits[1], xBits[2],  xBits[5],  xBits[6],
                                         xBits[9], xBits[10], xBits[13], xBits[14]};
    for (size_t i = 0U; i < expected.size(); ++i)
    {
        if (actual[i] != expected[i])
        {
            throw std::runtime_error("fp16 mismatch at index " + std::to_string(i));
        }
    }
}

void TestBasicAndPadCases(opp_smoke::Session& s)
{
    std::vector<float> xSmall(24U);
    for (size_t i = 0U; i < xSmall.size(); ++i)
    {
        xSmall[i] = static_cast<float>(i);
    }
    RunFloat32Case(s, {1, 2, 3, 4}, xSmall, {0, -1, 3}, {2, 2, 2}, {1, -1, -2}, {1, 2, 2, 2}, 1, 0.0,
                   {11.0F, 9.0F, 7.0F, 5.0F, 23.0F, 21.0F, 19.0F, 17.0F});
    RunFloat32Case(s, {1, 2, 3, 4}, xSmall, {0, 1, 2}, {2, 3, 4}, {1, 1, 1}, {1, 2, 3, 4}, 0, -7.5,
                   {6.0F,  7.0F,  -7.5F, -7.5F, 10.0F, 11.0F, -7.5F, -7.5F, -7.5F, -7.5F, -7.5F, -7.5F,
                    18.0F, 19.0F, -7.5F, -7.5F, 22.0F, 23.0F, -7.5F, -7.5F, -7.5F, -7.5F, -7.5F, -7.5F});
    RunFloat32Case(s, {1, 2, 2, 4}, std::vector<float>(16U, 1.0F), {5, 0, 0}, {2, 4, 8}, {1, 1, 1}, {1, 2, 4, 8}, 0,
                   3.25, std::vector<float>(64U, 3.25F));
}

void TestStripAndVolumeCases(opp_smoke::Session& s)
{
    std::vector<float> xStrip(2U * 4U * 8U * 16U);
    for (size_t i = 0U; i < xStrip.size(); ++i)
    {
        xStrip[i] = static_cast<float>(i % 251U);
    }
    std::vector<float> expStrip;
    expStrip.reserve(2U * 2U * 4U * 8U);
    const int32_t stripStarts[2][3] = {{1, 2, 3}, {2, 1, 5}};
    for (int b = 0; b < 2; ++b)
    {
        for (int i = 0; i < 2; ++i)
        {
            for (int j = 0; j < 4; ++j)
            {
                for (int k = 0; k < 8; ++k)
                {
                    const size_t idx =
                        ((static_cast<size_t>(b) * 4U + static_cast<size_t>(stripStarts[b][0] + i)) * 8U +
                         static_cast<size_t>(stripStarts[b][1] + j)) *
                            16U +
                        static_cast<size_t>(stripStarts[b][2] + k);
                    expStrip.push_back(xStrip[idx]);
                }
            }
        }
    }
    RunFloat32Case(s, {2, 4, 8, 16}, xStrip, {1, 2, 3, 2, 1, 5}, {2, 4, 8, 2, 4, 8}, {1, 1, 1, 1, 1, 1}, {2, 2, 4, 8},
                   1, 0.0, expStrip);

    std::vector<float> xVol(32U * 32U * 32U);
    for (size_t i = 0U; i < xVol.size(); ++i)
    {
        xVol[i] = static_cast<float>((i * 7U) % 997U);
    }
    RunFloat32Case(s, {1, 32, 32, 32}, xVol, {0, 0, 0}, {32, 32, 32}, {1, 1, 1}, {1, 32, 32, 32}, 1, 0.0, xVol);
    std::vector<float> expTail(xVol.begin() + 8U * 32U * 32U, xVol.begin() + 24U * 32U * 32U);
    RunFloat32Case(s, {1, 32, 32, 32}, xVol, {8, 0, 0}, {16, 32, 32}, {1, 1, 1}, {1, 16, 32, 32}, 1, 0.0, expTail);
}

void TestWideAndInvalidCases(opp_smoke::Session& s)
{
    std::vector<float> xWide(16U * 32U * 64U);
    for (size_t i = 0U; i < xWide.size(); ++i)
    {
        xWide[i] = static_cast<float>(i % 509U);
    }
    std::vector<float> expWide;
    expWide.reserve(16U * 16U * 32U);
    for (size_t i = 0U; i < 16U; ++i)
    {
        for (size_t j = 0U; j < 16U; ++j)
        {
            for (size_t k = 0U; k < 32U; ++k)
            {
                expWide.push_back(xWide[((i * 32U) + (8U + j)) * 64U + (16U + k)]);
            }
        }
    }
    RunFloat32Case(s, {1, 16, 32, 64}, xWide, {0, 8, 16}, {16, 16, 32}, {1, 1, 1}, {1, 16, 16, 32}, 1, 0.0, expWide);

    auto* xBad = s.Tensor<float>({1, 2, 2, 2}, std::vector<float>(8U, 0.0F));
    auto* stBad = s.Tensor<int32_t>({1, 3}, {0, 0, 0});
    auto* szBad = s.Tensor<int32_t>({1, 3}, {2, 2, 2});
    auto* spBad = s.Tensor<int32_t>({1, 3}, {1, 1, 1});
    auto* yBad = s.Tensor<float>({1, 2, 2, 2});
    uint64_t badBytes = 0U;
    aclOpExecutor* badExec = nullptr;
    if (aclnnBodySliceExtractGetWorkspaceSize(xBad, stBad, szBad, spBad, 2, 0.0, yBad, &badBytes, &badExec) ==
        ACL_SUCCESS)
    {
        throw std::runtime_error("invalid mode=2 was accepted");
    }
}

void Test(opp_smoke::Session& s)
{
    TestBasicAndPadCases(s);
    TestStripAndVolumeCases(s);
    TestWideAndInvalidCases(s);
    TestFloat16Case(s);
}

}  // namespace

int main() { return opp_smoke::Run(Test); }
