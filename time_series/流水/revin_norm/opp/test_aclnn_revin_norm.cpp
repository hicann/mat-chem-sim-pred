/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_revin_norm.h"
#include "../../../../common/inc/opp_smoke.h"

#include <cmath>
#include <cstdint>
#include <vector>

struct CaseShape
{
    int64_t b;
    int64_t l;
    int64_t c;
    float eps;
    bool affine;
};

static double SafeDivF64(double num, double den)
{
    if (den == 0.0) {
        return 0.0;
    }
    return num / den;
}

static void InitCaseInputs(const CaseShape& sh, std::vector<float>& xVals,
                           std::vector<float>& gammaVals, std::vector<float>& betaVals)
{
    xVals.resize(static_cast<size_t>(sh.b * sh.l * sh.c));
    for (int64_t bi = 0; bi < sh.b; ++bi)
    {
        for (int64_t li = 0; li < sh.l; ++li)
        {
            for (int64_t ci = 0; ci < sh.c; ++ci)
            {
                const size_t idx = static_cast<size_t>((bi * sh.l + li) * sh.c + ci);
                xVals[idx] = std::sin(static_cast<float>(idx) * 0.13F + 0.5F) * 2.0F +
                             static_cast<float>(ci) * 0.3F;
            }
        }
    }
    gammaVals.assign(static_cast<size_t>(sh.c), 1.0F);
    betaVals.assign(static_cast<size_t>(sh.c), 0.0F);
    if (!sh.affine)
    {
        return;
    }
    for (int64_t ci = 0; ci < sh.c; ++ci)
    {
        gammaVals[static_cast<size_t>(ci)] = 1.5F + 0.25F * static_cast<float>(ci);
        betaVals[static_cast<size_t>(ci)] = -0.5F + 0.1F * static_cast<float>(ci);
    }
}

static void ComputeChannelRef(const CaseShape& sh, int64_t bi, int64_t ci,
                              const std::vector<float>& xVals, const std::vector<float>& gammaVals,
                              const std::vector<float>& betaVals, std::vector<float>& expY,
                              std::vector<float>& expMean, std::vector<float>& expStd)
{
    const double lenD = static_cast<double>(sh.l);
    double sum = 0.0;
    for (int64_t li = 0; li < sh.l; ++li)
    {
        sum += xVals[static_cast<size_t>((bi * sh.l + li) * sh.c + ci)];
    }
    const double m = SafeDivF64(sum, lenD);
    double var = 0.0;
    for (int64_t li = 0; li < sh.l; ++li)
    {
        const double diff = xVals[static_cast<size_t>((bi * sh.l + li) * sh.c + ci)] - m;
        var += diff * diff;
    }
    const double sd = std::sqrt(SafeDivF64(var, lenD));
    expMean[static_cast<size_t>(bi * sh.c + ci)] = static_cast<float>(m);
    expStd[static_cast<size_t>(bi * sh.c + ci)] = static_cast<float>(sd);
    const double denom = sd + static_cast<double>(sh.eps);
    for (int64_t li = 0; li < sh.l; ++li)
    {
        const size_t idx = static_cast<size_t>((bi * sh.l + li) * sh.c + ci);
        double yv = (sd == 0.0) ? 0.0 : SafeDivF64(xVals[idx] - m, denom);
        if (sh.affine)
        {
            yv = yv * gammaVals[static_cast<size_t>(ci)] + betaVals[static_cast<size_t>(ci)];
        }
        expY[idx] = static_cast<float>(yv);
    }
}

static void RunCase(opp_smoke::Session& s, int64_t b, int64_t l, int64_t c, float eps, bool affine,
                    double atol = 1e-4)
{
    const CaseShape sh{b, l, c, eps, affine};
    std::vector<float> xVals;
    std::vector<float> gammaVals;
    std::vector<float> betaVals;
    InitCaseInputs(sh, xVals, gammaVals, betaVals);

    std::vector<float> expY(static_cast<size_t>(b * l * c));
    std::vector<float> expMean(static_cast<size_t>(b * c));
    std::vector<float> expStd(static_cast<size_t>(b * c));
    for (int64_t bi = 0; bi < b; ++bi)
    {
        for (int64_t ci = 0; ci < c; ++ci)
        {
            ComputeChannelRef(sh, bi, ci, xVals, gammaVals, betaVals, expY, expMean, expStd);
        }
    }

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* x = s.Tensor<float>({b, l, c}, xVals);
    auto* g = s.Tensor<float>({c}, gammaVals);
    auto* bt = s.Tensor<float>({c}, betaVals);
    auto* y = s.Tensor<float>({b, l, c});
    auto* mean = s.Tensor<float>({b, c});
    auto* sd = s.Tensor<float>({b, c});
    opp_smoke::Check(
        aclnnRevinNormGetWorkspaceSize(x, g, bt, static_cast<double>(eps), affine, y, mean, sd, &wsBytes, &executor),
        "aclnnRevinNormGetWorkspaceSize");
    s.Execute(aclnnRevinNorm, wsBytes, executor);
    s.Expect<float>(y, expY, atol);
    s.Expect<float>(mean, expMean, atol);
    s.Expect<float>(sd, expStd, atol);
}

static void Test(opp_smoke::Session& s)
{
    RunCase(s, 1, 2, 1, 1e-5F, false);      // MIX TinyHorizonOp (tag 10)
    RunCase(s, 4, 32, 2, 1e-5F, false);     // MIX CompactVecOp (tag 11)
    RunCase(s, 8, 512, 4, 1e-5F, false);    // MIX DualBatchFmaOp (tag 12)
    RunCase(s, 2, 16, 3, 1e-5F, true);      // MIX AffineAndGeneralOp packed affine (tag 30)
    RunCase(s, 5, 7, 3, 1e-5F, false);      // MIX General non-aligned (tag 30)
    RunCase(s, 64, 3, 2, 1e-5F, false);     // AIV BatchTripletVaOp (tag 20)
    RunCase(s, 2, 512, 64, 1e-5F, false);   // AIV SeqSplitFmaC64Op (tag 22)
}

int main()
{
    return opp_smoke::Run(Test);
}
