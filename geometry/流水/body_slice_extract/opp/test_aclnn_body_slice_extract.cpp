/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_body_slice_extract.h"
#include "../../../../common/inc/opp_smoke.h"

#include <cstdint>
#include <vector>

namespace
{
struct SliceCaseSpec
{
    int64_t b;
    int64_t d1;
    int64_t d2;
    int64_t d3;
    int64_t s1;
    int64_t s2;
    int64_t s3;
    int64_t padMode;
    float padVal;
};

void FillBatchExpected(const SliceCaseSpec& cfg, int64_t bi, const std::vector<float>& xVals,
                       const int64_t st[3], const int64_t sp[3], std::vector<float>& expY)
{
    for (int64_t i = 0; i < cfg.s1; ++i) {
        const int64_t xi = st[0] + i * sp[0];
        const bool okI = (xi >= 0) && (xi < cfg.d1);
        for (int64_t j = 0; j < cfg.s2; ++j) {
            const int64_t xj = st[1] + j * sp[1];
            const bool okIJ = okI && (xj >= 0) && (xj < cfg.d2);
            for (int64_t k = 0; k < cfg.s3; ++k) {
                const int64_t xk = st[2] + k * sp[2];
                const size_t oIdx = static_cast<size_t>((((bi * cfg.s1 + i) * cfg.s2 + j) * cfg.s3) + k);
                const bool inBounds = okIJ && (xk >= 0) && (xk < cfg.d3);
                if (inBounds) {
                    const size_t iIdx = static_cast<size_t>((((bi * cfg.d1 + xi) * cfg.d2 + xj) * cfg.d3) + xk);
                    expY[oIdx] = xVals[iIdx];
                } else {
                    expY[oIdx] = cfg.padVal;
                }
            }
        }
    }
}

std::vector<float> ComputeExpected(const SliceCaseSpec& cfg, const std::vector<float>& xVals,
                                   const std::vector<int32_t>& starts, const std::vector<int32_t>& steps)
{
    std::vector<float> expY(static_cast<size_t>(cfg.b * cfg.s1 * cfg.s2 * cfg.s3), cfg.padVal);
    const int64_t dims[3] = {cfg.d1, cfg.d2, cfg.d3};
    for (int64_t bi = 0; bi < cfg.b; ++bi) {
        const size_t base = static_cast<size_t>(bi * 3);
        int64_t st[3] = {starts[base], starts[base + 1U], starts[base + 2U]};
        const int64_t sp[3] = {steps[base], steps[base + 1U], steps[base + 2U]};
        for (int a = 0; a < 3; ++a) {
            if (st[a] < 0) {
                st[a] += dims[a];
            }
            if (cfg.padMode == 0 && st[a] < 0) {
                st[a] = 0;
            }
        }
        FillBatchExpected(cfg, bi, xVals, st, sp, expY);
    }
    return expY;
}
}  // namespace

static void RunCase(opp_smoke::Session& s, int64_t b, int64_t d1, int64_t d2, int64_t d3,
                    const std::vector<int32_t>& starts, const std::vector<int32_t>& sizes,
                    const std::vector<int32_t>& steps, int64_t padMode, float padVal,
                    int64_t s1, int64_t s2, int64_t s3)
{
    std::vector<float> xVals(static_cast<size_t>(b * d1 * d2 * d3));
    for (size_t i = 0; i < xVals.size(); ++i) {
        xVals[i] = static_cast<float>((i * 13 + 7) % 97) * 0.25F - 5.0F;
    }
    const SliceCaseSpec cfg{b, d1, d2, d3, s1, s2, s3, padMode, padVal};
    const std::vector<float> expY = ComputeExpected(cfg, xVals, starts, steps);

    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    auto* x = s.Tensor<float>({b, d1, d2, d3}, xVals);
    auto* tSt = s.Tensor<int32_t>({b, 3}, starts);
    auto* tSz = s.Tensor<int32_t>({b, 3}, sizes);
    auto* tSp = s.Tensor<int32_t>({b, 3}, steps);
    auto* y = s.Tensor<float>({b, s1, s2, s3});
    opp_smoke::Check(
        aclnnBodySliceExtractGetWorkspaceSize(x, tSt, tSz, tSp, padMode, static_cast<double>(padVal),
                                              s1, s2, s3, y, &wsBytes, &executor),
        "aclnnBodySliceExtractGetWorkspaceSize");
    s.Execute(aclnnBodySliceExtract, wsBytes, executor);
    s.Expect<float>(y, expY, 0.0);
}

static void Test(opp_smoke::Session& s)
{
    // MIX: tiny vol3d crop
    RunCase(s, 1, 10, 10, 10, {1, 2, 3}, {4, 4, 4}, {1, 1, 1}, 0, 0.0F, 4, 4, 4);
    // MIX: pad OOB
    RunCase(s, 1, 6, 6, 6, {-1, 2, 4}, {4, 4, 4}, {1, 1, 1}, 1, -9.5F, 4, 4, 4);
    // MIX: strided-2 crop
    RunCase(s, 1, 12, 12, 16, {1, 0, 2}, {4, 4, 4}, {2, 2, 2}, 0, 0.0F, 4, 4, 4);
    // AIV: plane1d full-plane crop
    RunCase(s, 2, 16, 16, 16, {2, 0, 0, 4, 0, 0}, {8, 16, 16, 8, 16, 16}, {1, 1, 1, 1, 1, 1}, 0, 0.0F, 8, 16, 16);
    // AIV: row2d crop
    RunCase(s, 2, 12, 24, 32, {1, 3, 0, 2, 5, 0}, {8, 12, 32, 8, 12, 32}, {1, 1, 1, 1, 1, 1}, 0, 0.0F, 8, 12, 32);
    // AIV: 3D subblock crop (mp_la_vcopy / general)
    RunCase(s, 2, 16, 24, 64, {2, 4, 8, 1, 3, 16}, {8, 12, 16, 8, 12, 16}, {1, 1, 1, 1, 1, 1}, 0, 0.0F, 8, 12, 16);
    // AIV: pad mode negative step fallback
    RunCase(s, 2, 8, 8, 8, {5, 6, 7, 4, 5, 6}, {5, 5, 5, 5, 5, 5}, {-1, -1, -1, -1, -1, -1}, 1, 3.25F, 5, 5, 5);
}

int main()
{
    return opp_smoke::Run(Test);
}
