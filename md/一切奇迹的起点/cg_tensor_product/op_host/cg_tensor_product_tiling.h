/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_CG_TENSOR_PRODUCT_TILING_H
#define QIJI_CG_TENSOR_PRODUCT_TILING_H

#include <cstdint>

namespace qiji_cg_host {

constexpr int32_t kCgRouteS1 = 0;
constexpr int32_t kCgRouteBn1 = 1;
constexpr int32_t kCgRouteW1 = 2;
constexpr int32_t kCgRouteR8 = 3;
constexpr int32_t kCgRouteVec64 = 4;
constexpr int32_t kCgRouteC13 = 5;
constexpr int32_t kCgRouteC14Cube = 6;
constexpr int32_t kCgRouteC14Fast = 7;
constexpr int32_t kCgRouteGeneral = 8;

struct CgProdTilingCfg {
    int64_t bn;
    int32_t w1;
    int32_t w2;
    int32_t pCnt;
    int32_t loRows;
    int32_t width;
    int32_t routeMode;
    uint32_t blockDim;
};

inline bool IsPositiveCgShape(
    int64_t bn, int32_t w1, int32_t w2, int32_t pCnt, int32_t loRows, int32_t width) {
    if (bn <= 0 || pCnt <= 0 || width <= 0) {
        return false;
    }
    return (w1 > 0 && w2 > 0 && loRows > 0);
}

inline bool MatchSingleOrW1Route(
    int64_t bn, int32_t pCnt, int32_t loRows, int32_t width,
    int32_t kDim, int64_t pLo, int32_t& routeOut) {
    if ((bn | pCnt | kDim | loRows | width) == 1) {
        routeOut = kCgRouteS1;
        return true;
    }
    const bool k139 = (kDim == 1 || kDim == 3 || kDim == 9);
    if (bn == 1 && k139 && pLo <= 16) {
        routeOut = kCgRouteBn1;
        return true;
    }
    if (width == 1 && bn <= 8 && pCnt <= 2 && kDim == 9) {
        if (loRows <= 1) {
            routeOut = kCgRouteW1;
            return true;
        }
    }
    return false;
}

inline bool MatchSmallCgRoute(
    int64_t bn, int32_t w1, int32_t w2, int32_t pCnt,
    int32_t loRows, int32_t width, int32_t kDim, int64_t pLo, int32_t& routeOut) {
    if (w1 > 3 || w2 > 3 || width > 16) {
        return false;
    }
    if (MatchSingleOrW1Route(bn, pCnt, loRows, width, kDim, pLo, routeOut)) {
        return true;
    }
    const bool k39 = (kDim == 3 || kDim == 9);
    if (bn <= 16 && pCnt <= 4 && k39 && pLo <= 24) {
        routeOut = kCgRouteR8;
        return true;
    }
    if (bn <= 64 && pCnt <= 4 && kDim == 9 && pLo <= 24) {
        routeOut = kCgRouteVec64;
        return true;
    }
    return false;
}

inline bool MatchC13CgRoute(
    int64_t bn, int32_t w1, int32_t w2, int32_t pCnt,
    int32_t width, int64_t pLo, int64_t coreNum, CgProdTilingCfg& cfg) {
    if (bn > 1024 || w1 != 3 || w2 != 3) {
        return false;
    }
    if (pCnt > 32 || pLo > 256 || width > 16) {
        return false;
    }
    if (coreNum > 0 && bn > coreNum * 128LL) {
        return false;
    }
    uint32_t nbAic = static_cast<uint32_t>((bn + 127LL) >> 7);
    if (nbAic < 1u) {
        nbAic = 1u;
    }
    const uint32_t cap = (coreNum > 0 && coreNum < 10) ? static_cast<uint32_t>(coreNum) : 10u;
    cfg.routeMode = kCgRouteC13;
    cfg.blockDim = (nbAic > cap) ? cap : nbAic;
    return true;
}

inline bool MatchC14CgRoute(
    int64_t bn, int32_t w1, int32_t w2, int32_t pCnt,
    int32_t loRows, int32_t width, int64_t coreNum, CgProdTilingCfg& cfg) {
    if (w1 != 7 || w2 != 7 || bn < 4096) {
        return false;
    }
    if (pCnt > 256 || loRows > 16 || width > 31) {
        return false;
    }
    int64_t aicCap = (coreNum > 0) ? coreNum : 20LL;
    if (aicCap > 24LL) {
        aicCap = 24LL;
    }
    uint32_t nbAic = static_cast<uint32_t>((bn + 1023LL) >> 10);
    if (nbAic < 1u) {
        nbAic = 1u;
    }
    if (nbAic > static_cast<uint32_t>(aicCap)) {
        nbAic = static_cast<uint32_t>(aicCap);
    }
    const bool fastFit = (nbAic >= 16u && bn >= 16384LL && bn <= static_cast<int64_t>(nbAic) * 5632LL);
    cfg.routeMode = fastFit ? kCgRouteC14Fast : kCgRouteC14Cube;
    cfg.blockDim = nbAic;
    return true;
}

inline bool ComputeCgProdTiling(
    int64_t bn, int32_t w1, int32_t w2, int32_t pCnt,
    int32_t loRows, int32_t width, int64_t coreNum, CgProdTilingCfg& cfg) {
    cfg = {bn, w1, w2, pCnt, loRows, width, kCgRouteGeneral, 0u};
    if (!IsPositiveCgShape(bn, w1, w2, pCnt, loRows, width)) {
        return true;
    }
    int32_t kDim = 0;
    int64_t pLo = 0;
    if (__builtin_mul_overflow(w1, w2, &kDim)) {
        return false;
    }
    if (__builtin_mul_overflow(static_cast<int64_t>(pCnt), static_cast<int64_t>(loRows), &pLo)) {
        return false;
    }
    int32_t smallRoute = kCgRouteGeneral;
    if (MatchSmallCgRoute(bn, w1, w2, pCnt, loRows, width, kDim, pLo, smallRoute)) {
        cfg.routeMode = smallRoute;
        cfg.blockDim = 1u;
        return true;
    }
    if (MatchC13CgRoute(bn, w1, w2, pCnt, width, pLo, coreNum, cfg)) {
        return true;
    }
    if (MatchC14CgRoute(bn, w1, w2, pCnt, loRows, width, coreNum, cfg)) {
        return true;
    }
    int64_t gCap = (coreNum > 0) ? coreNum : 20LL;
    gCap = (gCap > 24LL) ? 24LL : gCap;
    uint32_t nbG = static_cast<uint32_t>((bn + 31LL) >> 5);
    nbG = (nbG < 1u) ? 1u : nbG;
    cfg.blockDim = (nbG > static_cast<uint32_t>(gCap)) ? static_cast<uint32_t>(gCap) : nbG;
    return true;
}

}

#endif
