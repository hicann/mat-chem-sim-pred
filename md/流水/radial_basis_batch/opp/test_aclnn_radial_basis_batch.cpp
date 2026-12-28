/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_radial_basis_batch.h"
#include "../../../../common/inc/opp_smoke.h"

#include <cmath>
#include <cstdint>
#include <vector>

namespace
{
void BuildSmokeInputs(size_t nEdges, int64_t n, float rC, float rMin, bool includeEmpty,
                      std::vector<float>& dVals, std::vector<int32_t>& iVals)
{
    dVals.resize(nEdges);
    iVals.resize(nEdges);
    if (n == 0 || n < 0)
    {
        return;
    }
    const size_t nMod = static_cast<size_t>(n);
    if (nMod == 0U)
    {
        return;
    }
    for (size_t i = 0; i < nEdges; ++i)
    {
        const double frac = static_cast<double>((i * 17 + 3) % 100) / 100.0;
        dVals[i] = static_cast<float>(rMin + 0.05 + frac * (rC - rMin - 0.1));
        iVals[i] = static_cast<int32_t>(i % nMod);
    }
    if (includeEmpty && nEdges >= 4)
    {
        iVals[0] = -1;
        dVals[1] = rC + 0.5F;
        dVals[2] = 0.2F * rMin;
    }
}

std::vector<float> ComputeExpectedRbf(const std::vector<float>& dVals, const std::vector<int32_t>& iVals,
                                      float rC, float rMin, int64_t nB, int64_t orderP)
{
    const size_t nEdges = dVals.size();
    std::vector<float> expRbf(nEdges * static_cast<size_t>(nB), 0.0F);
    const double span = static_cast<double>(rC) - static_cast<double>(rMin);
    const double rCD = static_cast<double>(rC);
    const bool badSpan = (span == 0.0 || span < 0.0);
    const bool badRc = (rCD == 0.0 || rCD < 0.0 || nB <= 0);
    if (badSpan || badRc)
    {
        return expRbf;
    }
    const double norm = std::sqrt(2.0 / span);
    const double pi = 3.14159265358979323846;
    for (size_t i = 0; i < nEdges; ++i)
    {
        const double r = std::max(static_cast<double>(dVals[i]), static_cast<double>(rMin));
        if (iVals[i] == -1 || r >= rCD)
        {
            continue;
        }
        const double env = std::pow(std::max(1.0 - r / rCD, 0.0), static_cast<double>(orderP));
        const double dr = r - static_cast<double>(rMin);
        for (int64_t bi = 0; bi < nB; ++bi)
        {
            const double bn = static_cast<double>(bi + 1);
            const double phi =
                (dr == 0.0 || dr < 0.0) ? (norm * bn * pi / span) : (norm * std::sin(bn * pi * dr / span) / dr);
            expRbf[i * static_cast<size_t>(nB) + static_cast<size_t>(bi)] = static_cast<float>(phi * env);
        }
    }
    return expRbf;
}
}  // namespace

static void RunCase(opp_smoke::Session& s, int64_t b, int64_t n, int64_t k, float rC, float rMin, int64_t nB,
                    int64_t orderP, bool includeEmpty, double atol = 3e-4)
{
    const size_t nEdges = static_cast<size_t>(b * n * k);
    std::vector<float> dVals;
    std::vector<int32_t> iVals;
    BuildSmokeInputs(nEdges, n, rC, rMin, includeEmpty, dVals, iVals);
    const std::vector<float> expRbf = ComputeExpectedRbf(dVals, iVals, rC, rMin, nB, orderP);

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* d = s.Tensor<float>({b, n, k}, dVals);
    auto* idx = s.Tensor<int32_t>({b, n, k}, iVals);
    auto* rbf = s.Tensor<float>({b, n, k, nB});
    opp_smoke::Check(
        aclnnRadialBasisBatchGetWorkspaceSize(d, idx, static_cast<double>(rC), static_cast<double>(rMin), nB, orderP,
                                              rbf, &wsBytes, &executor),
        "aclnnRadialBasisBatchGetWorkspaceSize");
    s.Execute(aclnnRadialBasisBatch, wsBytes, executor);
    s.Expect<float>(rbf, expRbf, atol);
}

static void Test(opp_smoke::Session& s)
{
    RunCase(s, 2, 16, 8, 5.0F, 0.5F, 8, 5, true);    // SingleTileF32Narrow + empty/clamp/ge_rc
    RunCase(s, 1, 8, 8, 5.0F, 0.5F, 1, 5, false);    // N_b=1
    RunCase(s, 2, 32, 16, 5.0F, 0.5F, 16, 5, true);  // SingleTileF32Wide N_b=16
    RunCase(s, 1, 8, 8, 5.0F, 0.5F, 8, 4, false);    // envelope p=4
    RunCase(s, 3, 7, 13, 5.0F, 0.5F, 13, 5, true);   // non-aligned tail
    RunCase(s, 4, 64, 16, 5.0F, 0.5F, 8, 5, true);   // Pipelined8F32 streaming path
}

int main()
{
    return opp_smoke::Run(Test);
}
