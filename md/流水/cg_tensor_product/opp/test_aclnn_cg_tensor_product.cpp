/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_cg_tensor_product.h"
#include "../../../../common/inc/opp_smoke.h"

#include <cmath>
#include <cstdint>
#include <vector>

struct RefCaseData
{
    int64_t bn;
    int64_t w1;
    int64_t w2;
    int64_t loDim;
    int64_t outWidth;
    std::vector<float> aVals;
    std::vector<float> bVals;
    std::vector<float> wVals;
    std::vector<int32_t> pathFlat;
};

static RefCaseData BuildCaseData(int64_t bn, int64_t w1, int64_t w2, int64_t loDim, int64_t outWidth,
                                 const std::vector<std::vector<int32_t>>& paths)
{
    const int64_t p = static_cast<int64_t>(paths.size());
    RefCaseData d{bn, w1, w2, loDim, outWidth, {}, {}, {}, {}};
    d.aVals.resize(static_cast<size_t>(bn * w1));
    d.bVals.resize(static_cast<size_t>(bn * w2));
    d.wVals.resize(static_cast<size_t>(p * loDim * w1 * w2));
    d.pathFlat.resize(static_cast<size_t>(p * 4));
    for (size_t i = 0; i < d.aVals.size(); ++i) d.aVals[i] = std::sin(static_cast<double>(i) * 0.13 + 0.2);
    for (size_t i = 0; i < d.bVals.size(); ++i) d.bVals[i] = std::cos(static_cast<double>(i) * 0.17 - 0.1);
    for (size_t i = 0; i < d.wVals.size(); ++i)
    {
        d.wVals[i] = 0.25F * static_cast<float>(std::sin(static_cast<double>(i) * 0.29 + 0.5));
    }
    for (int64_t pi = 0; pi < p; ++pi)
    {
        for (int64_t j = 0; j < 4; ++j)
        {
            const auto pj = static_cast<size_t>(j);
            d.pathFlat[static_cast<size_t>(pi * 4 + j)] = paths[static_cast<size_t>(pi)][pj];
        }
    }
    return d;
}

static double EvalChannelDot(const RefCaseData& d, int64_t n, int64_t pi, int32_t mo, int32_t oa, int32_t ob)
{
    double acc = 0.0;
    for (int64_t m1 = 0; m1 < d.w1; ++m1)
    {
        const double av = d.aVals[static_cast<size_t>(n * d.w1 + oa + m1)];
        for (int64_t m2 = 0; m2 < d.w2; ++m2)
        {
            const double bv = d.bVals[static_cast<size_t>(n * d.w2 + ob + m2)];
            const size_t wIdx = static_cast<size_t>((((pi * d.loDim + mo) * d.w1) + m1) * d.w2 + m2);
            acc += av * bv * static_cast<double>(d.wVals[wIdx]);
        }
    }
    return acc;
}

static std::vector<float> ComputeRefOutput(const RefCaseData& d, const std::vector<std::vector<int32_t>>& paths)
{
    const int64_t p = static_cast<int64_t>(paths.size());
    std::vector<float> expOut(static_cast<size_t>(d.bn * d.outWidth), 0.0F);
    for (int64_t n = 0; n < d.bn; ++n)
    {
        for (int64_t pi = 0; pi < p; ++pi)
        {
            const auto& row = paths[static_cast<size_t>(pi)];
            const int32_t wo = 2 * row[0] + 1;
            for (int32_t mo = 0; mo < wo; ++mo)
            {
                const double acc = EvalChannelDot(d, n, pi, mo, row[1], row[2]);
                expOut[static_cast<size_t>(n * d.outWidth + row[3] + mo)] += static_cast<float>(acc);
            }
        }
    }
    return expOut;
}

static void RunCase(opp_smoke::Session& s, int64_t bn, int64_t l1, int64_t l2, int64_t maxLo,
                    const std::vector<std::vector<int32_t>>& paths, int64_t outWidth, double atol = 1e-3)
{
    const int64_t w1 = 2 * l1 + 1;
    const int64_t w2 = 2 * l2 + 1;
    const int64_t loDim = 2 * maxLo + 1;
    const int64_t p = static_cast<int64_t>(paths.size());
    const RefCaseData d = BuildCaseData(bn, w1, w2, loDim, outWidth, paths);
    const std::vector<float> expOut = ComputeRefOutput(d, paths);

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* a = s.Tensor<float>({bn, w1}, d.aVals);
    auto* b = s.Tensor<float>({bn, w2}, d.bVals);
    auto* w = s.Tensor<float>({p, loDim, w1, w2}, d.wVals);
    auto* path = s.Tensor<int32_t>({p, 4}, d.pathFlat);
    auto* out = s.Tensor<float>({bn, outWidth});
    opp_smoke::Check(
        aclnnCgTensorProductGetWorkspaceSize(a, b, w, path, l1, l2, outWidth, out, &wsBytes, &executor),
        "aclnnCgTensorProductGetWorkspaceSize");
    s.Execute(aclnnCgTensorProduct, wsBytes, executor);
    s.Expect<float>(out, expOut, atol);
}

static void Test(opp_smoke::Session& s)
{
    RunCase(s, 1, 0, 0, 0, {{0, 0, 0, 0}}, 1);  // ScalarOne
    RunCase(s, 1, 1, 0, 1, {{1, 0, 0, 0}}, 3);  // RowOneW2Eq1
    RunCase(s, 1, 1, 1, 2, {{0, 0, 0, 0}, {2, 0, 0, 1}}, 6);  // RowOneK9
    RunCase(s, 16, 1, 1, 1, {{1, 0, 0, 0}}, 3);  // SmallSoa
    RunCase(s, 64, 1, 1, 2, {{0, 0, 0, 0}, {1, 0, 0, 1}, {2, 0, 0, 4}, {2, 0, 0, 4}}, 9);  // Vbrcb3x3
    RunCase(s, 73, 2, 1, 2, {{0, 0, 0, 0}, {1, 0, 0, 1}, {2, 0, 0, 4}}, 9);  // GeneralFallback non-aligned
    RunCase(s, 2048, 2, 2, 2, {{0, 0, 0, 0}, {1, 0, 0, 1}, {2, 0, 0, 4}}, 9, 2e-3);  // Cube5Mad + GetUserWorkspace
}

int main()
{
    return opp_smoke::Run(Test);
}
