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
#include <iostream>
#include <vector>
#include "spherical_harmonics_ylm_host.h"

namespace qiji_sh_ut {

static bool ExpectEq(int64_t got, int64_t want, const char* label) {
    if (got != want) {
        std::cerr << label << " expected " << want << " got " << got << "\n";
        return false;
    }
    return true;
}

struct TilingCase {
    int64_t b;
    int64_t n;
    int64_t k;
    int32_t lmax;
    int32_t expectPath;
    const char* label;
};

static bool RunTilingTable(const TilingCase* cases, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        qiji_sh_host::ShYlmTilingSpec s{};
        if (!qiji_sh_host::BuildShYlmTiling(
            cases[i].b, cases[i].n, cases[i].k, cases[i].lmax, 24, s)) {
            return false;
        }
        if (!ExpectEq(s.pathKind, cases[i].expectPath, cases[i].label)) {
            return false;
        }
    }
    return true;
}

static bool TestTilingPathSelection() {
    const TilingCase cases[] = {
        {1, 1, 1, 0, qiji_sh_host::SH_PATH_L0_ONE, "l0_one"},
        {2, 16, 8, 0, qiji_sh_host::SH_PATH_L0_VEC, "l0_vec"},
        {1, 1, 1, 1, qiji_sh_host::SH_PATH_L1_ONE, "l1_one"},
        {1, 12, 1, 1, qiji_sh_host::SH_PATH_L1_TINY21, "l1_tiny21"},
        {2, 16, 8, 1, qiji_sh_host::SH_PATH_L1_VG64, "l1_vg64"},
        {4, 64, 64, 1, qiji_sh_host::SH_PATH_L1_MC_UB, "l1_mc"},
        {1, 2, 1, 2, qiji_sh_host::SH_PATH_L2_SMALL1B, "l2_small"},
        {1, 8, 1, 2, qiji_sh_host::SH_PATH_L2_TINY21, "l2_tiny21"},
        {2, 16, 8, 2, qiji_sh_host::SH_PATH_L2_MC_UB, "l2_mc"}
    };
    return RunTilingTable(cases, sizeof(cases) / sizeof(cases[0]));
}

static bool TestTilingHighOrderPaths() {
    const TilingCase cases[] = {
        {1, 4, 1, 3, qiji_sh_host::SH_PATH_L3_SMALL1B, "l3_small"},
        {1, 16, 1, 3, qiji_sh_host::SH_PATH_L3_TINY21, "l3_tiny21"},
        {3, 7, 13, 3, qiji_sh_host::SH_PATH_L3_VG64, "l3_vg64"},
        {8, 4096, 64, 3, qiji_sh_host::SH_PATH_L3_VN_LIN_PP, "l3_vn"},
        {1, 8, 1, 4, qiji_sh_host::SH_PATH_L4_SMALL1B, "l4_small"},
        {1, 45, 1, 4, qiji_sh_host::SH_PATH_L4_VG64, "l4_vg64_1b"},
        {2, 64, 1, 4, qiji_sh_host::SH_PATH_L4_VG64, "l4_vg64_mc"},
        {4, 2048, 64, 4, qiji_sh_host::SH_PATH_L4_OVL768, "l4_ovl768"}
    };
    return RunTilingTable(cases, sizeof(cases) / sizeof(cases[0]));
}

static bool TestShapeAndValidation() {
    int64_t inShape[4] = {3, 7, 13, 3};
    int64_t outShape[4] = {0, 0, 0, 0};
    if (!qiji_sh_host::InferShYlmOutputShape(inShape, 4, outShape)) {
        return false;
    }
    if (!ExpectEq(outShape[3], 25, "out_ch_l4")) {
        return false;
    }
    if (qiji_sh_host::ValidateShYlmAttrs(-1) || qiji_sh_host::ValidateShYlmAttrs(5)) {
        return false;
    }
    qiji_sh_host::ShTensorDesc dDesc{3, 7, 13, 3};
    qiji_sh_host::ShTensorDesc yDesc{3, 7, 13, 16};
    uint64_t ws = 99ULL;
    if (qiji_sh_host::aclnnSphericalHarmonicsYlmGetWorkspaceSize(&dDesc, 3, &yDesc, &ws) != ACL_SUCCESS) {
        return false;
    }
    return (ws == 0ULL);
}

static bool TestReferenceSumOfSquares() {
    std::vector<float> dirs = {
        0.0f, 0.0f, 1.0f,
        0.6f, 0.8f, 0.0f,
        0.26726124f, 0.53452248f, 0.80178373f
    };
    std::vector<float> out(3 * 25, 0.0f);
    if (!qiji_sh_host::ComputeShYlmReferenceHost(dirs.data(), 3, 4, out.data())) {
        return false;
    }
    constexpr double pi = 3.14159265358979323846;
    for (int p = 0; p < 3; ++p) {
        for (int l = 0; l <= 4; ++l) {
            double sum = 0.0;
            for (int m = -l; m <= l; ++m) {
                int idx = l * l + (l + m);
                double v = static_cast<double>(out[p * 25 + idx]);
                sum += v * v;
            }
            double target = static_cast<double>(2 * l + 1) / (4.0 * pi);
            if (std::fabs(sum - target) > 1e-5) {
                std::cerr << "Sum-of-squares failed at p=" << p << " l=" << l << "\n";
                return false;
            }
        }
    }
    return true;
}

}

int main() {
    bool ok = qiji_sh_ut::TestTilingPathSelection()
        && qiji_sh_ut::TestTilingHighOrderPaths()
        && qiji_sh_ut::TestShapeAndValidation()
        && qiji_sh_ut::TestReferenceSumOfSquares();
    if (!ok) {
        std::cerr << "UT spherical_harmonics_ylm FAILED.\n";
        return 1;
    }
    std::cout << "UT spherical_harmonics_ylm PASSED.\n";
    return 0;
}
