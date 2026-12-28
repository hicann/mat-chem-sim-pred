/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_ME_COMMON_H
#define KUNIT_ME_COMMON_H

#include <cmath>
#include <cstdint>
#include "kernel_operator.h"

namespace me_mp_dev {

static constexpr int32_t kMeCubeTile64 = 64;
static constexpr int32_t kMeCubeTile32 = 128;

static constexpr int32_t kMePathCubeStream = 1;
static constexpr int32_t kMePathUbGraph = 2;
static constexpr int32_t kMePathGeneral = 3;

static constexpr int32_t kMeSubCompact64 = 1;
static constexpr int32_t kMeSubLarge64 = 2;
static constexpr int32_t kMeSubLowNode32 = 3;

static constexpr int32_t kMeSubWide64 = 1;
static constexpr int32_t kMeSubHighEdge = 2;
static constexpr int32_t kMeSubFastSmall = 3;
static constexpr int32_t kMeSubGenSmall = 4;

struct MeExecArgs {
    GM_ADDR gmNode;
    GM_ADDR gmEi;
    GM_ADDR gmEa;
    GM_ADDR gmWe;
    GM_ADDR gmBe;
    GM_ADDR gmWn;
    GM_ADDR gmBn;
    GM_ADDR gmNout;
    GM_ADDR gmEout;
    int32_t numNodes;
    int32_t numEdges;
    int32_t dimN;
    int32_t dimE;
    int32_t actMode;
    int32_t useRes;
    int32_t blkId;
    int32_t numAic;
};

struct MeRange3 {
    int32_t lo;
    int32_t mid;
    int32_t hi;
    int32_t maxSub;
};

__aicore__ __attribute__((always_inline)) inline int32_t MeSafeDivI32(int32_t num, int32_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

__aicore__ __attribute__((always_inline)) inline MeRange3 MeSplitBlk16Pair(
    int32_t baseOff, int32_t totalLen, int32_t blk, int32_t gAiv)
{
    MeRange3 r{baseOff, baseOff, baseOff, 0};
    if (gAiv <= 0) {
        return r;
    }
    int32_t blks = totalLen >> 4;
    r.lo = baseOff + (MeSafeDivI32(blks * (blk * 2), gAiv) << 4);
    r.mid = baseOff + (MeSafeDivI32(blks * (blk * 2 + 1), gAiv) << 4);
    r.hi = baseOff + (MeSafeDivI32(blks * (blk * 2 + 2), gAiv) << 4);
    int32_t left = r.mid - r.lo;
    int32_t right = r.hi - r.mid;
    r.maxSub = (left > right) ? left : right;
    return r;
}

__aicore__ __attribute__((always_inline)) inline void MeSplitRange(
    int32_t total, int32_t idx, int32_t groups, int32_t& lo, int32_t& hi)
{
    if (groups <= 0) {
        lo = 0;
        hi = 0;
        return;
    }
    lo = MeSafeDivI32(total * idx, groups);
    hi = MeSafeDivI32(total * (idx + 1), groups);
}

__aicore__ __attribute__((always_inline)) inline void MeSplitBlkShift(
    int32_t total, int32_t shift, int32_t idx, int32_t groups, int32_t& lo, int32_t& hi)
{
    if (groups <= 0) {
        lo = 0;
        hi = 0;
        return;
    }
    int32_t blks = total >> shift;
    lo = MeSafeDivI32(blks * idx, groups) << shift;
    hi = MeSafeDivI32(blks * (idx + 1), groups) << shift;
}

}

#endif
