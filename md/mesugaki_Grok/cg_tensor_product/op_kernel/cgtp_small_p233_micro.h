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

#include "cgtp_small_33_common.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

struct P233PathCfg {
    uint32_t oo0;
    uint32_t mc0;
    uint32_t oo1;
    uint32_t mc1;
    bool sameLo;
};

static __attribute__((always_inline)) __aicore__ inline Small33VecUb MakeP233VecUb() {
    Small33VecUb u;
    u.a0 = UbAt<float>(0x0D00U); u.a1 = UbAt<float>(0x0F00U); u.a2 = UbAt<float>(0x1100U);
    u.b0 = UbAt<float>(0x1200U); u.b1 = UbAt<float>(0x1400U); u.b2 = UbAt<float>(0x1600U);
    u.t0 = UbAt<float>(0x2400U); u.t1 = UbAt<float>(0x2A00U); u.t2 = UbAt<float>(0x3000U);
    u.p1 = UbAt<float>(0x3700U); u.p2 = UbAt<float>(0x3D00U); u.p3 = UbAt<float>(0x4300U);
    u.p4 = UbAt<float>(0x4900U); u.p5 = UbAt<float>(0x4F00U); u.p6 = UbAt<float>(0x5500U);
    u.q1 = UbAt<float>(0x5C00U); u.q2 = UbAt<float>(0x6200U);
    return u;
}

static __attribute__((always_inline)) __aicore__ inline bool P233ValidateOrder(
    uint32_t lo0, uint32_t lo1, const P233PathCfg& cfg) {
    if (cfg.sameLo) return cfg.oo0 == 0U && cfg.oo1 == 0U;
    if (lo0 < lo1) return cfg.oo0 == 0U && cfg.oo1 == cfg.mc0;
    return cfg.oo1 == 0U && cfg.oo0 == cfg.mc1;
}

static __attribute__((always_inline)) __aicore__ inline bool P233ValidatePaths(
    const __ubuf__ uint64_t* ploc64, const Params& p, P233PathCfg& cfg) {
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    uint64_t q00 = ploc64[0], q01 = ploc64[1];
    uint32_t lo0 = static_cast<uint32_t>(q00);
    cfg.oo0 = static_cast<uint32_t>(q01 >> 32);
    if (lo0 > 2U || ((q00 >> 32) | (q01 & 0xFFFFFFFFULL)) != 0ULL) return false;
    cfg.mc0 = 2U * lo0 + 1U;
    if (p.paths == 1U) {
        return cfg.oo0 == 0U && cfg.mc0 == p.width && cfg.mc0 <= p.wm;
    }
    uint64_t q10 = ploc64[2], q11 = ploc64[3];
    uint32_t lo1 = static_cast<uint32_t>(q10);
    cfg.oo1 = static_cast<uint32_t>(q11 >> 32);
    if (lo1 > 2U || ((q10 >> 32) | (q11 & 0xFFFFFFFFULL)) != 0ULL) return false;
    cfg.mc1 = 2U * lo1 + 1U;
    cfg.sameLo = (lo0 == lo1);
    uint32_t expW = cfg.sameLo ? cfg.mc0 : (cfg.mc0 + cfg.mc1);
    uint32_t maxM = (cfg.mc0 > cfg.mc1) ? cfg.mc0 : cfg.mc1;
    if (expW != p.width || maxM > p.wm) return false;
    return P233ValidateOrder(lo0, lo1, cfg);
}

static __attribute__((always_inline)) __aicore__ inline void P233RunOnePath(
    const Small33VecUb& u, __ubuf__ float* wBrcb, __ubuf__ float* outSoa,
    uint8_t mc, uint32_t oo, uint32_t wOff, bool addToOut) {
    Small33ContractVec<8U, 0, 9, false>(u, wBrcb + wOff, mc);
    if (addToOut) {
        vadd(u.p1, u.p1, u.q2, mc, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(outSoa + oo * 64U, outSoa + oo * 64U, u.p1, mc, 1, 1, 1, 8, 8, 8);
    } else {
        vadd(outSoa + oo * 64U, u.p1, u.q2, mc, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void P233LoadAndDeint(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, const Params& p,
    const Small33VecUb& u, uint32_t row0, uint32_t nr, uint32_t nw, bool skipPath) {
    __ubuf__ float* ain_p = UbAt<float>(0x0200U), *bin_p = UbAt<float>(0x0600U);
    if (!skipPath) { Load32B(UbAt<uint64_t>(0x0000U), path, p.paths * 16U); set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); }
    if (row0 == 0U) { Load32B(ain_p, a, nr * 12U); Load32B(bin_p, b, nr * 12U); }
    else {
        LoadBytesB32(ain_p, reinterpret_cast<const __gm__ float*>(a) + static_cast<uint64_t>(row0) * 3U, nr * 12U);
        LoadBytesB32(bin_p, reinterpret_cast<const __gm__ float*>(b) + static_cast<uint64_t>(row0) * 3U, nr * 12U);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    Load32B(UbAt<float>(0x0A00U), w, p.paths * nw * 4U); set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    WriteDeint3Masks(UbAt<uint64_t>(0x0040U), UbAt<uint64_t>(0x0060U), UbAt<uint64_t>(0x0080U));
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    uint32_t m16 = (1U << p.width) - 1U;
    VecMask64(); vector_dup(UbAt<uint32_t>(0x0100U), m16 | (m16 << 16), 1, 1, 1, 8, 0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2); wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    Deint3PairUb(u.a0, u.a1, u.a2, u.b0, u.b1, u.b2, ain_p, bin_p, nr,
                 UbAt<uint64_t>(0x0040U), UbAt<uint64_t>(0x0060U), UbAt<uint64_t>(0x0080U));
    VecMask64();
}

static __attribute__((always_inline)) __aicore__ inline void RunP233DirectV4(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, const Params& p) {
    uint32_t bnum = static_cast<uint32_t>(get_block_num());
    uint32_t row0 = 0U, nr = p.rows;
    if (bnum > 1U) {
        uint32_t bid = static_cast<uint32_t>(get_block_idx());
        uint32_t baseR = p.rows / bnum, rem = p.rows % bnum;
        row0 = bid * baseR + (bid < rem ? bid : rem);
        nr = baseR + (bid < rem ? 1U : 0U);
        if (nr == 0U) return;
    }
    uint32_t nw = p.wm * 9U;
    Small33VecUb u = MakeP233VecUb();
    bool skipPath = (p.paths == 1U && p.width == p.wm);
    P233LoadAndDeint(a, b, w, path, p, u, row0, nr, nw, skipPath);

    P233PathCfg cfg = {0U, p.width, 0U, 0U, false};
    if (!skipPath && !P233ValidatePaths(UbAt<uint64_t>(0x0000U), p, cfg)) {
        RunSmall33ScalarFallback(out, UbAt<uint64_t>(0x0000U), UbAt<float>(0x0200U), UbAt<float>(0x0600U),
                                 UbAt<float>(0x0A00U), UbAt<float>(0x8800U), p, row0, nr, nw);
        return;
    }
    __ubuf__ float* wBrcb = UbAt<float>(0x1700U), *outSoa = UbAt<float>(0x6800U);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(wBrcb), reinterpret_cast<__ubuf__ uint32_t*>(UbAt<float>(0x0A00U)),
          1, 8, static_cast<uint8_t>((p.paths * nw + 7U) >> 3));
    pipe_barrier(PIPE_V);
    P233RunOnePath(u, wBrcb, outSoa, static_cast<uint8_t>(cfg.mc0), cfg.oo0, 0U, false);
    if (p.paths == 2U) {
        P233RunOnePath(u, wBrcb, outSoa, static_cast<uint8_t>(cfg.mc1), cfg.oo1, nw * 8U, cfg.sameLo);
    }
    Small33PackOut16AndStore(outSoa, 64U, UbAt<float>(0x7800U), UbAt<float>(0x8800U),
                             UbAt<uint32_t>(0x0100U), out, row0, nr, p.width);
}

static __attribute__((always_inline)) __aicore__ inline float MicroExactContractMo(
    const float* ar, const float* br, const __ubuf__ float* wloc,
    uint32_t wbase, uint32_t mo, uint32_t ca, uint32_t cb) {
    float wr[7], tmp[7];
    for (uint32_t c = 0U; c < ca; ++c) {
        uint32_t wb = wbase + (mo * ca + c) * cb;
        for (uint32_t k = 0U; k < cb; ++k) wr[k] = wloc[wb + k];
        tmp[c] = cg_exact::Dot4Exact(br, wr, cb);
    }
    return cg_exact::Dot4Exact(tmp, ar, ca);
}

static __attribute__((always_inline)) __aicore__ inline void MicroExactRunPath(
    const __ubuf__ float* aloc, const __ubuf__ float* bloc, const __ubuf__ float* wloc,
    __ubuf__ float* oloc, const Params& p, uint32_t wbase, uint32_t oo, uint32_t moCnt) {
    float ar[7], br[7];
    for (uint32_t r = 0U; r < p.rows; ++r) {
        for (uint32_t c = 0U; c < p.ca; ++c) ar[c] = aloc[r * p.ca + c];
        for (uint32_t k = 0U; k < p.cb; ++k) br[k] = bloc[r * p.cb + k];
        uint32_t obase = r * p.width + oo;
        for (uint32_t mo = 0U; mo < moCnt; ++mo) {
            oloc[obase + mo] += MicroExactContractMo(ar, br, wloc, wbase, mo, p.ca, p.cb);
        }
    }
}

static __attribute__((always_inline)) __aicore__ inline void RunMicroExactNpu(
    GM_ADDR a, GM_ADDR b, GM_ADDR w, GM_ADDR path, GM_ADDR out, const Params& p) {
    __ubuf__ int32_t* ploc = UbAt<int32_t>(0x0000U);
    __ubuf__ float* wloc   = UbAt<float>(0x0800U);
    __ubuf__ float* aloc   = UbAt<float>(0x1800U);
    __ubuf__ float* bloc   = UbAt<float>(0x1900U);
    __ubuf__ float* oloc   = UbAt<float>(0x1A00U);

    uint32_t nw = p.wm * p.ca * p.cb;
    LoadBytesB32(ploc, path, p.paths * 16U);
    LoadBytesB32(wloc, w, p.paths * nw * 4U);
    LoadBytesB32(aloc, a, p.rows * p.ca * 4U);
    LoadBytesB32(bloc, b, p.rows * p.cb * 4U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t offsets[5];
    uint32_t seenMask = 0U;
    if (!ValidatePathsUb(ploc, p, offsets, seenMask)) return;
    uint32_t totalOut = p.rows * p.width;
    for (uint32_t i = 0U; i < totalOut; ++i) oloc[i] = 0.0f;
    for (uint32_t j = 0U; j < p.paths; ++j) {
        uint32_t moCnt = static_cast<uint32_t>(2 * ploc[j * 4U] + 1);
        uint32_t oo = static_cast<uint32_t>(ploc[j * 4U + 3U]);
        MicroExactRunPath(aloc, bloc, wloc, oloc, p, j * nw, oo, moCnt);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    StoreBytesB32(out, oloc, totalOut * 4U);
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
