/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "spherical_harmonics_ylm_host.h"

#include <cmath>

namespace qiji_sh_host {

namespace {

constexpr double SH_PI = 3.1415926535897932384626433832795;

double RefFactLn(int n) {
    double acc = 0.0;
    for (int k = 1; k <= n; ++k) {
        acc += std::log(static_cast<double>(k));
    }
    return acc;
}

double RefLegendreNoCs(int l, int m, double z) {
    double oneMinusZ2 = 1.0 - z * z;
    double somx2 = std::sqrt((oneMinusZ2 > 0.0) ? oneMinusZ2 : 0.0);
    double pmm = 1.0;
    for (int i = 1; i <= m; ++i) {
        pmm *= static_cast<double>(2 * i - 1) * somx2;
    }
    if (l == m) {
        return pmm;
    }
    double pm1m = z * static_cast<double>(2 * m + 1) * pmm;
    if (l == m + 1) {
        return pm1m;
    }
    double pll = pmm;
    for (int ll = m + 2; ll <= l; ++ll) {
        int den = ll - m;
        if (den == 0) {
            return 0.0;
        }
        pll = (static_cast<double>(2 * ll - 1) * z * pm1m
            - static_cast<double>(ll + m - 1) * pmm) / static_cast<double>(den);
        pmm = pm1m;
        pm1m = pll;
    }
    return pll;
}

void RefEvalSinglePoint(double x, double y, double z, int32_t lmax, float* outPt) {
    double r = std::sqrt(x * x + y * y + z * z);
    double zn = (r == 0.0) ? 0.0 : (z / r);
    double phi = std::atan2(y, x);
    outPt[0] = static_cast<float>(0.5 / std::sqrt(SH_PI));
    int idx = 1;
    double sqrt2 = std::sqrt(2.0);
    for (int l = 1; l <= lmax; ++l) {
        for (int m = -l; m <= l; ++m) {
            int am = (m < 0) ? -m : m;
            double p = RefLegendreNoCs(l, am, zn);
            double norm = std::sqrt(
                (static_cast<double>(2 * l + 1) / (4.0 * SH_PI))
                * std::exp(RefFactLn(l - am) - RefFactLn(l + am)));
            double val = norm * p;
            if (m > 0) {
                val *= sqrt2 * std::cos(static_cast<double>(am) * phi);
            } else if (m < 0) {
                val *= sqrt2 * std::sin(static_cast<double>(am) * phi);
            }
            outPt[idx] = static_cast<float>(val);
            ++idx;
        }
    }
}

bool ValidateShDescriptors(
    const ShTensorDesc* dirDesc, int64_t lmax, const ShTensorDesc* ylmDesc) {
    if (dirDesc == nullptr || ylmDesc == nullptr) {
        return false;
    }
    if (lmax < 0 || lmax > 4) {
        return false;
    }
    if (dirDesc->b <= 0 || dirDesc->n <= 0 || dirDesc->k <= 0) {
        return false;
    }
    if (dirDesc->c != 3) {
        return false;
    }
    int64_t expectedCh = (lmax + 1) * (lmax + 1);
    if (ylmDesc->b != dirDesc->b || ylmDesc->n != dirDesc->n) {
        return false;
    }
    if (ylmDesc->k != dirDesc->k || ylmDesc->c != expectedCh) {
        return false;
    }
    return true;
}

int64_t QueryVectorCoreNum() {
    int32_t devId = 0;
    if (aclrtGetDevice(&devId) != ACL_SUCCESS) {
        devId = 0;
    }
    int64_t cores = 0;
    if (aclrtGetDeviceInfo(
        static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS) {
        return 24;
    }
    return (cores > 0) ? cores : 24;
}

}

aclError LaunchSphericalHarmonicsYlm(
    const void* directionDev,
    void* ylmDev,
    int64_t b,
    int64_t n,
    int64_t k,
    int32_t lmax,
    int64_t coreNum,
    aclrtStream stream) {
    if (directionDev == nullptr || ylmDev == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    ShYlmTilingSpec spec{};
    if (!BuildShYlmTiling(b, n, k, lmax, coreNum, spec)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    uint32_t ret = aclrtlaunch_spherical_harmonics_ylm_kernel(
        spec.blockDim,
        stream,
        const_cast<void*>(directionDev),
        ylmDev,
        spec.totalPoints,
        spec.chunkPoints,
        spec.lmax,
        spec.pathKind);
    return (ret == 0U) ? ACL_SUCCESS : ACL_ERROR_FAILURE;
}

aclError aclnnSphericalHarmonicsYlmGetWorkspaceSize(
    const ShTensorDesc* dirDesc,
    int64_t lmax,
    const ShTensorDesc* ylmDesc,
    uint64_t* workspaceSize) {
    if (workspaceSize == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!ValidateShDescriptors(dirDesc, lmax, ylmDesc)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *workspaceSize = 0ULL;
    return ACL_SUCCESS;
}

aclError aclnnSphericalHarmonicsYlm(
    void* workspace,
    uint64_t workspaceSize,
    const void* directionDev,
    const ShTensorDesc* dirDesc,
    int64_t lmax,
    void* ylmDev,
    const ShTensorDesc* ylmDesc,
    aclrtStream stream) {
    (void)workspace;
    (void)workspaceSize;
    if (!ValidateShDescriptors(dirDesc, lmax, ylmDesc)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t coreNum = QueryVectorCoreNum();
    return LaunchSphericalHarmonicsYlm(
        directionDev,
        ylmDev,
        dirDesc->b,
        dirDesc->n,
        dirDesc->k,
        static_cast<int32_t>(lmax),
        coreNum,
        stream);
}

bool ComputeShYlmReferenceHost(
    const float* direction,
    int64_t totalPoints,
    int32_t lmax,
    float* ylmOut) {
    if (direction == nullptr || ylmOut == nullptr) {
        return false;
    }
    if (totalPoints <= 0 || lmax < 0 || lmax > 4) {
        return false;
    }
    int64_t outCh = static_cast<int64_t>(lmax + 1) * static_cast<int64_t>(lmax + 1);
    for (int64_t p = 0; p < totalPoints; ++p) {
        double x = static_cast<double>(direction[p * 3 + 0]);
        double y = static_cast<double>(direction[p * 3 + 1]);
        double z = static_cast<double>(direction[p * 3 + 2]);
        RefEvalSinglePoint(x, y, z, lmax, ylmOut + p * outCh);
    }
    return true;
}

}
