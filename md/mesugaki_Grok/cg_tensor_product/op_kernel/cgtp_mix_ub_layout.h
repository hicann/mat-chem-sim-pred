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

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __attribute__((always_inline)) __aicore__ inline void SplitVecRaw(
    __ubuf__ float* x, __ubuf__ float* xh, __ubuf__ float* xl,
    __ubuf__ float* t, __ubuf__ float* u, uint8_t reps) {
    vmuls(t, x, 4097.0f, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(u, t, x, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(xh, t, u, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(xl, x, xh, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void Fma15Banked(
    __ubuf__ float* dst, __ubuf__ float* a, __ubuf__ float* ah, __ubuf__ float* al,
    __ubuf__ float* b, __ubuf__ float* scr, uint8_t reps) {
    uint32_t slotFloats = (static_cast<uint32_t>(reps) << 6);
    if ((slotFloats & 127U) == 0U) slotFloats += 64U;
    __ubuf__ float* s0 = scr, *s1 = scr + slotFloats, *s2 = scr + 2U * slotFloats;
    __ubuf__ float* s3 = scr + 3U * slotFloats, *s4 = scr + 4U * slotFloats;
    __ubuf__ float* s5 = scr + 5U * slotFloats, *s6 = scr + 6U * slotFloats, *s7 = scr + 7U * slotFloats;

    vmuls(s1, b, 4097.0f, reps, 1, 1, 8, 8);
    vmul(s2, a, b, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s0, s1, b, reps, 1, 1, 1, 8, 8, 8);
    vadd(s6, dst, s2, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s3, s1, s0, reps, 1, 1, 1, 8, 8, 8);
    vsub(s5, s6, dst, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s4, b, s3, reps, 1, 1, 1, 8, 8, 8);
    vsub(s0, s6, s5, reps, 1, 1, 1, 8, 8, 8);
    vsub(s7, s2, s5, reps, 1, 1, 1, 8, 8, 8);
    vmul(s1, ah, s3, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s2, s1, s2, reps, 1, 1, 1, 8, 8, 8);
    vsub(s0, dst, s0, reps, 1, 1, 1, 8, 8, 8);
    vmul(s5, ah, s4, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s2, s2, s5, reps, 1, 1, 1, 8, 8, 8);
    vadd(s7, s0, s7, reps, 1, 1, 1, 8, 8, 8);
    vmul(s1, al, s3, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s2, s2, s1, reps, 1, 1, 1, 8, 8, 8);
    vmul(s5, al, s4, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s2, s2, s5, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s1, s2, s7, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dst, s6, s1, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

// ---- STRICT DISJOINT UB MEMORY MAP (Total 192 KiB = 0x30000) ----
constexpr uint32_t P0_WRAW0     = 0x00000U;
constexpr uint32_t P0_WRAW1     = 0x07000U;
constexpr uint32_t P0_WOFF      = 0x0E000U;
constexpr uint32_t P0_WUNP      = 0x17000U;
constexpr uint32_t P0_WEG_HI    = 0x20000U;
constexpr uint32_t P0_WEG_LO    = 0x22000U;
constexpr uint32_t P0_WSG       = 0x24000U;
constexpr uint32_t P0_TS_B      = 0x26000U;
constexpr uint32_t P0_TS_S      = 0x28000U;
constexpr uint32_t P0_TS_T      = 0x2C000U;
constexpr uint32_t P0_TS_V      = 0x2E000U;
constexpr uint32_t P0_WT_HI     = 0x00000U;
constexpr uint32_t P0_WT_LO     = 0x02000U;
constexpr uint32_t P0_WEFFSQ    = 0x04000U;
constexpr uint32_t P0_SQUB      = 0x04100U;

constexpr uint32_t UB_AB0       = 0x00000U;
constexpr uint32_t UB_AB1       = 0x08000U;
constexpr uint32_t UB_OUT_T     = 0x10000U;
constexpr uint32_t UB_Y2_0      = 0x13400U;
constexpr uint32_t UB_Y2_1      = 0x16800U;
constexpr uint32_t UB_RN2_OP    = 0x00000U;
constexpr uint32_t UB_RN2_AOS   = 0x02000U;
constexpr uint32_t UB_TV1       = 0x19C00U;
constexpr uint32_t UB_RN_STAT_R = 0x1B600U;
constexpr uint32_t UB_SQ_A      = 0x1BE00U;
constexpr uint32_t UB_SQ_B      = 0x1CE00U;
constexpr uint32_t UB_NORMA     = 0x1DE00U;
constexpr uint32_t UB_NORMB     = 0x1E100U;
constexpr uint32_t UB_APAD      = 0x1E400U;
constexpr uint32_t UB_BPAD      = 0x1F500U;

constexpr uint32_t UB_AIN0       = 0x20600U;
constexpr uint32_t UB_AIN1       = 0x21500U;
constexpr uint32_t UB_BIN0       = 0x22400U;
constexpr uint32_t UB_BIN1       = 0x23300U;
constexpr uint32_t UB_TH1_AOS    = 0x24200U;
constexpr uint32_t UB_IDX_A      = 0x25C00U;
constexpr uint32_t UB_IDX_B      = 0x26C00U;
constexpr uint32_t UB_COMP_MSK   = 0x27C00U;
constexpr uint32_t UB_CMP_MSK1_0 = 0x2A100U;
constexpr uint32_t UB_CMP_MSK1_1 = 0x2A300U;
constexpr uint32_t UB_RN2_RING   = 0x2A500U;

constexpr uint32_t SB_SCR       = 0x00000U;
constexpr uint32_t SB_LANEB     = 0x17B00U;
constexpr uint32_t SB_ACCB6     = 0x1D000U;
constexpr uint32_t SB_LANEM6    = 0x1FB00U;
constexpr uint32_t SB_A46_6     = 0x21300U;
constexpr uint32_t SB_AH46_6    = 0x22500U;
constexpr uint32_t SB_AL46_6    = 0x23800U;
constexpr uint32_t SB_ACCO      = 0x24A00U;
constexpr uint32_t SB_ASOA      = 0x24B00U;
constexpr uint32_t SB_BSOA      = 0x25400U;
constexpr uint32_t SB_BH46      = 0x25C00U;
constexpr uint32_t SB_BL46      = 0x26000U;
constexpr uint32_t SB_WBRCB0    = 0x26300U;
constexpr uint32_t SB_WBRCB1    = 0x26F00U;
constexpr uint32_t SB_WBRCB2    = 0x27900U;
constexpr uint32_t SB_WBRCB3    = 0x28300U;
constexpr uint32_t SB_ROW_FL    = 0x28C00U;
constexpr uint32_t SB_WFLAT_FL  = 0x28D00U;
constexpr uint32_t SB_FIX0      = 0x28C00U;
constexpr uint32_t SB_FIX1      = 0x29400U;
constexpr uint32_t SB_MY_ROWS   = 0x29C00U;
constexpr uint32_t SB_AIN0      = 0x2A000U;
constexpr uint32_t SB_BIN0      = 0x2A800U;
constexpr uint32_t SB_AIN1      = 0x2C000U;
constexpr uint32_t SB_BIN1      = 0x2C800U;
constexpr uint32_t SB_WFLAT_PH2 = 0x2D000U;

constexpr uint32_t UB_PLOC      = 0x2AD00U;
constexpr uint32_t UB_OFFSETS   = 0x2B500U;
constexpr uint32_t UB_COL_GROUP = 0x2B520U;
constexpr uint32_t UB_GCNT      = 0x2B5A0U;
constexpr uint32_t UB_TH1       = 0x2B5C0U;
constexpr uint32_t UB_META      = 0x2B700U;
constexpr uint32_t UB_GPATHS    = 0x2B800U;
constexpr uint32_t UB_LOC_META  = 0x2BB00U;
constexpr uint32_t UB_CUR_OFF   = 0x2BC00U;
constexpr uint32_t UB_TOT_BUF   = 0x2BD00U;
constexpr uint32_t UB_SLICE_N   = 0x2BE00U;

constexpr uint32_t UB_Q_PK      = 0x2C000U;
constexpr uint32_t SB_WOFF0_PH2 = 0x2B000U;
constexpr uint32_t UB_ALL_META  = 0x10000U;

struct BatchArgs {
    const __gm__ float* aGm;
    const __gm__ float* bGm;
    const __gm__ float* wGm;
    __gm__ float*       outGm;
    __ubuf__ float*     aInBuf;
    __ubuf__ float*     bInBuf;
    const __ubuf__ uint32_t* rowBatch;
    __ubuf__ float*     nextABuf;
    __ubuf__ float*     nextBBuf;
    const __ubuf__ uint32_t* nextRowBatch;
    uint32_t o;
    uint32_t cnt;
    uint32_t abSlot;
    uint32_t nextCnt;
    uint32_t nextAbSlot;
    uint32_t wFlatAddr;
    uint32_t maxChunk;
    uint32_t fixSlot;
    uint32_t flags;
};

struct ColBatchUb {
    __ubuf__ float* scr_p;
    __ubuf__ float* laneb_p;
    __ubuf__ float* accb6_p;
    __ubuf__ float* lanem6;
    __ubuf__ float* a46_6;
    __ubuf__ float* ah46_6;
    __ubuf__ float* al46_6;
    __ubuf__ float* acco_p;
    __ubuf__ float* aSoa;
    __ubuf__ float* bSoa;
    __ubuf__ float* bh46;
    __ubuf__ float* bl46;
    __ubuf__ float* wBrcb0;
    __ubuf__ float* wBrcb1;
    __ubuf__ float* wBrcb2;
    __ubuf__ float* wBrcb3;
    __ubuf__ float* s0;
    __ubuf__ float* s1;
    __ubuf__ float* s2;
    __ubuf__ float* s3;
    __ubuf__ float* s4;
    __ubuf__ float* s5;
};

static __attribute__((always_inline)) __aicore__ inline ColBatchUb MakeColBatchUb() {
    ColBatchUb u;
    u.scr_p   = UbAt<float>(SB_SCR);
    u.laneb_p = UbAt<float>(SB_LANEB);
    u.accb6_p = UbAt<float>(SB_ACCB6);
    u.lanem6  = UbAt<float>(SB_LANEM6);
    u.a46_6   = UbAt<float>(SB_A46_6);
    u.ah46_6  = UbAt<float>(SB_AH46_6);
    u.al46_6  = UbAt<float>(SB_AL46_6);
    u.acco_p  = UbAt<float>(SB_ACCO);
    u.aSoa    = UbAt<float>(SB_ASOA);
    u.bSoa    = UbAt<float>(SB_BSOA);
    u.bh46    = UbAt<float>(SB_BH46);
    u.bl46    = UbAt<float>(SB_BL46);
    u.wBrcb0  = UbAt<float>(SB_WBRCB0);
    u.wBrcb1  = UbAt<float>(SB_WBRCB1);
    u.wBrcb2  = UbAt<float>(SB_WBRCB2);
    u.wBrcb3  = UbAt<float>(SB_WBRCB3);
    u.s0 = u.scr_p;          u.s1 = u.scr_p + 4032U;  u.s2 = u.scr_p + 8064U;
    u.s3 = u.scr_p + 12096U; u.s4 = u.scr_p + 16128U; u.s5 = u.scr_p + 20160U;
    return u;
}

static __attribute__((always_inline)) __aicore__ inline void PrefetchABBatch(
    const Params& p, const __gm__ float* aGm, const __gm__ float* bGm,
    __ubuf__ float* aDst, __ubuf__ float* bDst,
    const __ubuf__ uint32_t* rowBatch, uint32_t cnt, uint32_t slot) {
    uint32_t caBytes = p.ca * 4U, cbBytes = p.cb * 4U;
    uint32_t i = 0U;
    for (; i + 4U <= cnt; i += 4U) {
        uint64_t r0 = rowBatch[i + 0U], r1 = rowBatch[i + 1U], r2 = rowBatch[i + 2U], r3 = rowBatch[i + 3U];
        LoadBytesB32(aDst + (i + 0U) * 8U, aGm + r0 * p.ca, caBytes);
        LoadBytesB32(bDst + (i + 0U) * 8U, bGm + r0 * p.cb, cbBytes);
        LoadBytesB32(aDst + (i + 1U) * 8U, aGm + r1 * p.ca, caBytes);
        LoadBytesB32(bDst + (i + 1U) * 8U, bGm + r1 * p.cb, cbBytes);
        LoadBytesB32(aDst + (i + 2U) * 8U, aGm + r2 * p.ca, caBytes);
        LoadBytesB32(bDst + (i + 2U) * 8U, bGm + r2 * p.cb, cbBytes);
        LoadBytesB32(aDst + (i + 3U) * 8U, aGm + r3 * p.ca, caBytes);
        LoadBytesB32(bDst + (i + 3U) * 8U, bGm + r3 * p.cb, cbBytes);
    }
    for (; i < cnt; ++i) {
        uint64_t r64 = rowBatch[i];
        LoadBytesB32(aDst + i * 8U, aGm + r64 * p.ca, caBytes);
        LoadBytesB32(bDst + i * 8U, bGm + r64 * p.cb, cbBytes);
    }
    if (slot == 0U) set_flag(PIPE_MTE2, PIPE_V, EVENT_ID4);
    else            set_flag(PIPE_MTE2, PIPE_V, EVENT_ID5);
}

static __attribute__((always_inline)) __aicore__ inline float ComputeNonFinOnePath(
    const Params& p, const __gm__ float* wGm, __ubuf__ float* fallW,
    const float* ar, const float* br, uint32_t pid, uint32_t mo, uint32_t K) {
    float wr[7], tmp[7];
    LoadBytesB32(fallW, wGm + (static_cast<uint64_t>(pid) * p.wm + mo) * K, K * 4U);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID7);
    for (uint32_t c = 0U; c < p.ca; ++c) {
        for (uint32_t k = 0U; k < p.cb; ++k) wr[k] = fallW[c * p.cb + k];
        tmp[c] = cg_exact::Dot4Exact(br, wr, p.cb);
    }
    return cg_exact::Dot4Exact(tmp, ar, p.ca);
}

static __attribute__((noinline)) __aicore__ void ComputeNonFinFallback(
    const Params& p, const __gm__ float* wGm,
    __ubuf__ float* aSoa, __ubuf__ float* bSoa, __ubuf__ float* fallW, __ubuf__ float* fix_p,
    uint32_t g, uint32_t mo, uint32_t gcnt, uint32_t cnt, uint64_t nonFin) {
    __ubuf__ uint32_t* gOffUb   = UbAt<uint32_t>(UB_META + 128U);
    __ubuf__ uint32_t* gPaths32 = UbAt<uint32_t>(UB_GPATHS);
    uint32_t K = p.ca * p.cb;
    for (uint32_t i = 0U; i < cnt; ++i) {
        if (((nonFin >> i) & 1ULL) == 0ULL) continue;
        float ar[7], br[7];
        for (uint32_t c = 0U; c < p.ca; ++c) ar[c] = aSoa[c * 64U + i];
        for (uint32_t k = 0U; k < p.cb; ++k) br[k] = bSoa[k * 64U + i];
        float exactAcc = 0.0f;
        for (uint32_t pi = 0U; pi < gcnt; ++pi) {
            exactAcc += ComputeNonFinOnePath(p, wGm, fallW, ar, br, gPaths32[gOffUb[g] + pi], mo, K);
        }
        fix_p[i * 8U] = exactAcc;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
}

static __attribute__((always_inline)) __aicore__ inline float StrictMulUbF(
    volatile __ubuf__ float* s, float x, float y) { *s = x * y; return *s; }

static __attribute__((always_inline)) __aicore__ inline float Dot4HwFmaUb(
    const __ubuf__ float* x, const __ubuf__ float* y, uint32_t n, volatile __ubuf__ float* su) {
    float l0 = StrictMulUbF(su, x[0], y[0]);
    float l1 = (n > 1U) ? StrictMulUbF(su, x[1], y[1]) : 0.0f;
    float l2 = (n > 2U) ? StrictMulUbF(su, x[2], y[2]) : 0.0f;
    float l3 = (n > 3U) ? StrictMulUbF(su, x[3], y[3]) : 0.0f;
    if (n > 4U) {
        l0 = x[4] * y[4] + l0;
        if (n > 5U) l1 = x[5] * y[5] + l1;
        if (n > 6U) l2 = x[6] * y[6] + l2;
    }
    return (l0 + l1) + (l2 + l3);
}

static __attribute__((always_inline)) __aicore__ inline void SyncMte3_03(uint32_t id) {
    if (id == 0U)      ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x2, 0));
    else if (id == 1U) ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x2, 1));
    else if (id == 2U) ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x2, 2));
    else               ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x2, 3));
}

static __attribute__((always_inline)) __aicore__ inline void WaitDev69(uint32_t id) {
    if (id == 0U)      wait_flag_dev(6);
    else if (id == 1U) wait_flag_dev(7);
    else if (id == 2U) wait_flag_dev(8);
    else               wait_flag_dev(9);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
