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
#include <cstdio>
#include <vector>

#include "sgemm_fp16_cube_tiling.h"

namespace {

void CpuGemmRef(
    const std::vector<float>& a, const std::vector<float>& b, std::vector<float>& c,
    int32_t m, int32_t n, int32_t k, bool tA, bool tB)
{
    for (int32_t row = 0; row < m; ++row) {
        for (int32_t col = 0; col < n; ++col) {
            float acc = 0.0f;
            for (int32_t kk = 0; kk < k; ++kk) {
                const float va = tA ? a[static_cast<size_t>(kk * m + row)] : a[static_cast<size_t>(row * k + kk)];
                const float vb = tB ? b[static_cast<size_t>(col * k + kk)] : b[static_cast<size_t>(kk * n + col)];
                acc += va * vb;
            }
            c[static_cast<size_t>(row * n + col)] = acc;
        }
    }
}

bool VerifyRouteSelection()
{
    SgemmFp16CubeTiling plan{};
    sg_tiling::BuildSgemmTilingPlan(1, 1, 1, 1, 11, 11, false, false, 20, plan);
    if (plan.route != sg_tiling::ROUTE_TINY || plan.blockDim != 1U) {
        return false;
    }
    sg_tiling::BuildSgemmTilingPlan(1, 64, 64, 64, 11, 11, false, false, 20, plan);
    if (plan.route != sg_tiling::ROUTE_MICRO) {
        return false;
    }
    sg_tiling::BuildSgemmTilingPlan(1, 1024, 1024, 1024, 11, 11, false, false, 20, plan);
    if (plan.route != sg_tiling::ROUTE_DEKKER || plan.workspaceBytes == 0ULL) {
        return false;
    }
    sg_tiling::BuildSgemmTilingPlan(3, 177, 13, 1000, 11, 11, false, false, 20, plan);
    if (plan.route != sg_tiling::ROUTE_SLIM_RHS32 || plan.workspaceBytes == 0ULL) {
        return false;
    }
    sg_tiling::BuildSgemmTilingPlan(1, 256, 256, 1, 11, 11, false, false, 20, plan);
    if (plan.route != sg_tiling::ROUTE_OUTER_K1) {
        return false;
    }
    sg_tiling::BuildSgemmTilingPlan(2, 32, 48, 64, 11, 11, true, true, 20, plan);
    return plan.route == sg_tiling::ROUTE_MICRO;
}

bool VerifyCpuSanity()
{
    const std::vector<float> a = {1.0f, 2.0f, 3.0f, 4.0f};
    const std::vector<float> b = {5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> c(4U, 0.0f);
    CpuGemmRef(a, b, c, 2, 2, 2, false, false);
    const std::vector<float> expected = {19.0f, 22.0f, 43.0f, 50.0f};
    for (size_t i = 0U; i < expected.size(); ++i) {
        if (std::fabs(c[i] - expected[i]) > 1e-5f) {
            return false;
        }
    }
    return true;
}

}

int main()
{
    if (!VerifyRouteSelection() || !VerifyCpuSanity()) {
        std::fprintf(stderr, "sgemm_fp16_cube UT failed\n");
        return 1;
    }
    std::puts("sgemm_fp16_cube UT passed");
    return 0;
}
