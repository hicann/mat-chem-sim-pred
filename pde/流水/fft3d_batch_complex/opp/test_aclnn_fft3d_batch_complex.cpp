/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_fft3d_batch_complex.h"
#include "../../../../common/inc/opp_smoke.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

static void Dft1D(const std::complex<double>* in, std::complex<double>* out, int64_t n, int64_t stride, bool inv)
{
    const double pi = 3.14159265358979323846;
    const double sign = inv ? 1.0 : -1.0;
    for (int64_t k = 0; k < n; ++k)
    {
        std::complex<double> acc(0.0, 0.0);
        for (int64_t t = 0; t < n; ++t)
        {
            const double ang = sign * 2.0 * pi * static_cast<double>(k * t) / static_cast<double>(n);
            acc += in[t * stride] * std::complex<double>(std::cos(ang), std::sin(ang));
        }
        out[k * stride] = acc;
    }
}

static void TransformAxes(std::vector<std::complex<double>>& cur, int64_t b, int64_t nx, int64_t ny, int64_t nz,
                          bool inv, int64_t axesMask, double& denom)
{
    std::vector<std::complex<double>> tmp(cur.size());
    denom = 1.0;
    if ((axesMask & 4) != 0 && nz > 1)
    {
        denom *= static_cast<double>(nz);
        for (int64_t bi = 0; bi < b * nx * ny; ++bi)
            Dft1D(&cur[static_cast<size_t>(bi * nz)], &tmp[static_cast<size_t>(bi * nz)], nz, 1, inv);
        cur.swap(tmp);
    }
    if ((axesMask & 2) != 0 && ny > 1)
    {
        denom *= static_cast<double>(ny);
        for (int64_t bi = 0; bi < b * nx; ++bi)
            for (int64_t z = 0; z < nz; ++z)
                Dft1D(&cur[static_cast<size_t>(bi * ny * nz + z)],
                      &tmp[static_cast<size_t>(bi * ny * nz + z)], ny, nz, inv);
        cur.swap(tmp);
    }
    if ((axesMask & 1) != 0 && nx > 1)
    {
        denom *= static_cast<double>(nx);
        for (int64_t bi = 0; bi < b; ++bi)
            for (int64_t yz = 0; yz < ny * nz; ++yz)
                Dft1D(&cur[static_cast<size_t>(bi * nx * ny * nz + yz)],
                      &tmp[static_cast<size_t>(bi * nx * ny * nz + yz)], nx, ny * nz, inv);
        cur.swap(tmp);
    }
}

static std::vector<float> ComputeFft3dRef(const std::vector<float>& xVals, int64_t b, int64_t nx, int64_t ny,
                                          int64_t nz, bool inv, int64_t normMode, int64_t axesMask)
{
    const size_t nComplex = static_cast<size_t>(b * nx * ny * nz);
    std::vector<std::complex<double>> cur(nComplex);
    for (size_t i = 0; i < nComplex; ++i)
    {
        cur[i] = std::complex<double>(static_cast<double>(xVals[i * 2]), static_cast<double>(xVals[i * 2 + 1]));
    }
    double denom = 1.0;
    TransformAxes(cur, b, nx, ny, nz, inv, axesMask, denom);
    double scale = inv ? (1.0 / denom) : 1.0;
    if (normMode == 2) scale = 1.0 / std::sqrt(denom);
    else if (normMode == 1) scale = inv ? 1.0 : (1.0 / denom);

    std::vector<float> expY(nComplex * 2);
    for (size_t i = 0; i < nComplex; ++i)
    {
        expY[i * 2 + 0] = static_cast<float>(cur[i].real() * scale);
        expY[i * 2 + 1] = static_cast<float>(cur[i].imag() * scale);
    }
    return expY;
}

static void RunCase(opp_smoke::Session& s, int64_t b, int64_t nx, int64_t ny, int64_t nz,
                    bool inv, int64_t normMode, int64_t axesMask, double atol = 2e-3)
{
    const size_t nComplex = static_cast<size_t>(b * nx * ny * nz);
    std::vector<float> xVals(nComplex * 2);
    for (size_t i = 0; i < nComplex; ++i)
    {
        xVals[i * 2 + 0] = static_cast<float>(std::sin(static_cast<double>(i) * 0.23 + 0.1));
        xVals[i * 2 + 1] = static_cast<float>(std::cos(static_cast<double>(i) * 0.31 - 0.2));
    }
    const std::vector<float> expY = ComputeFft3dRef(xVals, b, nx, ny, nz, inv, normMode, axesMask);

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* x = s.Tensor<float>({b, nx, ny, nz, 2}, xVals);
    auto* y = s.Tensor<float>({b, nx, ny, nz, 2});
    opp_smoke::Check(
        aclnnFft3dBatchComplexGetWorkspaceSize(x, inv, normMode, axesMask, y, &wsBytes, &executor),
        "aclnnFft3dBatchComplexGetWorkspaceSize");
    s.Execute(aclnnFft3dBatchComplex, wsBytes, executor);
    s.Expect<float>(y, expY, atol);
}

static void Test(opp_smoke::Session& s)
{
    RunCase(s, 1, 4, 1, 1, false, 0, 7);          // MIX_1_1 line4
    RunCase(s, 1, 2, 2, 1, false, 0, 7);          // MIX_1_1 grid2x2
    RunCase(s, 1, 4, 4, 4, false, 0, 7);          // MIX_1_1 vol4_s
    RunCase(s, 4, 4, 4, 4, true, 2, 7);           // MIX_1_1 vol4_b inverse ortho
    RunCase(s, 2, 8, 8, 8, false, 1, 7);          // MIX_1_1 vol8_b forward
    RunCase(s, 2, 1, 8, 8, false, 0, 6);          // MIX_1_1 pl8_b
    RunCase(s, 2, 5, 6, 7, false, 0, 7, 5e-3);    // MIX_1_2 general arbitrary prime/composite dims
    RunCase(s, 1, 3, 5, 4, true, 0, 5, 3e-3);     // MIX_1_2 partial axes inverse
}

int main()
{
    return opp_smoke::Run(Test);
}
