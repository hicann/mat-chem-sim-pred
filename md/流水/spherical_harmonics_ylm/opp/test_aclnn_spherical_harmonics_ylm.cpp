/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_spherical_harmonics_ylm.h"
#include "../../../../common/inc/opp_smoke.h"

#include <cmath>
#include <cstdint>
#include <vector>

static double FactLn(int n)
{
    double out = 0.0;
    for (int k = 1; k <= n; ++k) out += std::log(static_cast<double>(k));
    return out;
}

static double LegendreNoCs(int l, int m, double z)
{
    const double somx2 = std::sqrt(std::max(0.0, 1.0 - z * z));
    double pmm = 1.0;
    for (int i = 1; i <= m; ++i) pmm *= (2 * i - 1) * somx2;
    if (l == m) return pmm;
    double pm1m = z * (2 * m + 1) * pmm;
    if (l == m + 1) return pm1m;
    double pll = pmm;
    for (int ll = m + 2; ll <= l; ++ll)
    {
        const int denom = ll - m;
        if (denom == 0 || denom < 0) return 0.0;
        pll = ((2 * ll - 1) * z * pm1m - (ll + m - 1) * pmm) / static_cast<double>(denom);
        pmm = pm1m;
        pm1m = pll;
    }
    return pll;
}

static void EvalPointYlm(double vx, double vy, double vz, int64_t lmax, float* out)
{
    constexpr double kPi = 3.14159265358979323846;
    constexpr double kFourPi = 4.0 * kPi;
    constexpr double kInvTwoSqrtPi = 0.28209479177387814347;
    const double phi = std::atan2(vy, vx);
    size_t pos = 0;
    out[pos++] = static_cast<float>(kInvTwoSqrtPi);
    for (int l = 1; l <= static_cast<int>(lmax); ++l)
    {
        for (int m = -l; m <= l; ++m)
        {
            const int am = std::abs(m);
            const double pv = LegendreNoCs(l, am, vz);
            const double nv = std::sqrt((2 * l + 1) / kFourPi * std::exp(FactLn(l - am) - FactLn(l + am)));
            double val = nv * pv;
            if (m > 0) val *= std::sqrt(2.0) * std::cos(am * phi);
            else if (m < 0) val *= std::sqrt(2.0) * std::sin(am * phi);
            out[pos++] = static_cast<float>(val);
        }
    }
}

static void FillReferenceCase(size_t total, int64_t lmax, size_t comp,
                              std::vector<float>& dirs, std::vector<float>& expYlm)
{
    for (size_t i = 0; i < total; ++i)
    {
        double vx = std::sin(static_cast<double>(i) * 0.37 + 0.2);
        double vy = std::cos(static_cast<double>(i) * 0.53 + 0.7);
        double vz = std::sin(static_cast<double>(i) * 0.71 - 0.4);
        if (i == 0 && total >= 2) { vx = 0.0; vy = 0.0; vz = 1.0; }
        if (i == 1 && total >= 2) { vx = 0.6; vy = 0.8; vz = 0.0; }
        const double r = std::sqrt(vx * vx + vy * vy + vz * vz);
        if (r == 0.0 || r < 0.0) continue;
        vx /= r; vy /= r; vz /= r;
        dirs[i * 3 + 0] = static_cast<float>(vx);
        dirs[i * 3 + 1] = static_cast<float>(vy);
        dirs[i * 3 + 2] = static_cast<float>(vz);
        EvalPointYlm(vx, vy, vz, lmax, &expYlm[i * comp]);
    }
}

static void RunCase(opp_smoke::Session& s, int64_t b, int64_t n, int64_t k, int64_t lmax, double atol = 1e-4)
{
    const size_t total = static_cast<size_t>(b * n * k);
    const size_t comp = static_cast<size_t>((lmax + 1) * (lmax + 1));
    std::vector<float> dirs(total * 3);
    std::vector<float> expYlm(total * comp);
    FillReferenceCase(total, lmax, comp, dirs, expYlm);

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* d = s.Tensor<float>({b, n, k, 3}, dirs);
    auto* ylm = s.Tensor<float>({b, n, k, static_cast<int64_t>(comp)});
    opp_smoke::Check(
        aclnnSphericalHarmonicsYlmGetWorkspaceSize(d, lmax, ylm, &wsBytes, &executor),
        "aclnnSphericalHarmonicsYlmGetWorkspaceSize");
    s.Execute(aclnnSphericalHarmonicsYlm, wsBytes, executor);
    s.Expect<float>(ylm, expYlm, atol);
}

static void Test(opp_smoke::Session& s)
{
    RunCase(s, 1, 1, 1, 0);     // lmax=0 single
    RunCase(s, 1, 1, 1, 1);     // lmax=1 single
    RunCase(s, 2, 16, 8, 1);    // lmax=1 reduce
    RunCase(s, 1, 8, 1, 2);     // lmax=2 short16
    RunCase(s, 3, 7, 13, 3);    // lmax=3 non-aligned
    RunCase(s, 4, 64, 16, 4);   // lmax=4 full streaming
}

int main()
{
    return opp_smoke::Run(Test);
}
