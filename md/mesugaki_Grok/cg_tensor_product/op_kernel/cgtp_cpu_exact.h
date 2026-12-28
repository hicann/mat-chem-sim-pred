/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "cgtp_common.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && defined(ASCENDC_CPU_DEBUG)

static __attribute__((always_inline)) __aicore__ inline bool CpuValidatePaths(
    const __gm__ int32_t* pg, const Params& p) {
    uint32_t seenMask = 0U;
    int32_t maxlo = -1;
    int32_t limit = (static_cast<int32_t>(p.ca + p.cb) - 2) / 2;
    if (limit > 4) limit = 4;
    for (uint32_t j = 0U; j < p.paths; ++j) {
        int32_t lo = pg[j * 4U], oa = pg[j * 4U + 1U], ob = pg[j * 4U + 2U];
        if (lo < 0 || lo > limit || oa != 0 || ob != 0) return false;
        seenMask |= (1U << static_cast<uint32_t>(lo));
        if (lo > maxlo) maxlo = lo;
    }
    uint32_t offsets[5], wtot = 0U;
    for (uint32_t lo = 0U; lo < 5U; ++lo) {
        offsets[lo] = wtot;
        if (seenMask & (1U << lo)) wtot += 2U * lo + 1U;
    }
    if (wtot != p.width || static_cast<uint32_t>(2 * maxlo + 1) > p.wm) return false;
    for (uint32_t j = 0U; j < p.paths; ++j) {
        if (pg[j * 4U + 3U] != static_cast<int32_t>(offsets[pg[j * 4U]])) return false;
    }
    return true;
}

static __attribute__((always_inline)) __aicore__ inline float CpuContractOneMo(
    const float* ar, const float* br, const __gm__ float* wg,
    uint64_t wbase, uint32_t mo, uint32_t ca, uint32_t cb) {
    float wr[7], tmp[7];
    for (uint32_t c = 0U; c < ca; ++c) {
        uint64_t wb = wbase + static_cast<uint64_t>(mo * ca + c) * cb;
        for (uint32_t k = 0U; k < cb; ++k) wr[k] = wg[wb + k];
        tmp[c] = cg_exact::Dot4Exact(br, wr, cb);
    }
    return cg_exact::Dot4Exact(tmp, ar, ca);
}

static __attribute__((always_inline)) __aicore__ inline void CpuContractPathRows(
    const __gm__ float* ag, const __gm__ float* bg, const __gm__ float* wg,
    __gm__ float* og, const Params& p, uint64_t wbase, uint32_t oo, uint32_t moCnt) {
    float ar[7], br[7];
    for (uint32_t r = 0U; r < p.rows; ++r) {
        for (uint32_t c = 0U; c < p.ca; ++c) ar[c] = ag[static_cast<uint64_t>(r) * p.ca + c];
        for (uint32_t k = 0U; k < p.cb; ++k) br[k] = bg[static_cast<uint64_t>(r) * p.cb + k];
        uint64_t obase = static_cast<uint64_t>(r) * p.width + oo;
        for (uint32_t mo = 0U; mo < moCnt; ++mo) {
            og[obase + mo] += CpuContractOneMo(ar, br, wg, wbase, mo, p.ca, p.cb);
        }
    }
}

static __attribute__((always_inline)) __aicore__ inline void RunCpuExact(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, const Params& p) {
    if (p.rows == 0U || p.paths == 0U) return;
    const __gm__ float* ag = reinterpret_cast<const __gm__ float*>(a);
    const __gm__ float* bg = reinterpret_cast<const __gm__ float*>(b);
    const __gm__ float* wg = reinterpret_cast<const __gm__ float*>(w);
    const __gm__ int32_t* pg = reinterpret_cast<const __gm__ int32_t*>(path);
    __gm__ float* og = reinterpret_cast<__gm__ float*>(out);
    if (!CpuValidatePaths(pg, p)) return;

    uint32_t nw = p.wm * p.ca * p.cb;
    for (uint64_t i = 0ULL; i < static_cast<uint64_t>(p.rows) * p.width; ++i) og[i] = 0.0f;
    for (uint32_t j = 0U; j < p.paths; ++j) {
        uint32_t moCnt = static_cast<uint32_t>(2 * pg[j * 4U] + 1);
        uint32_t oo = static_cast<uint32_t>(pg[j * 4U + 3U]);
        CpuContractPathRows(ag, bg, wg, og, p, static_cast<uint64_t>(j) * nw, oo, moCnt);
    }
}

#endif  // !__DAV_C220_CUBE__ && ASCENDC_CPU_DEBUG

}  // namespace cg_v19
