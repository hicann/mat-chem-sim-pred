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

#include "cgtp_mix_col_batch.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __attribute__((always_inline)) __aicore__ inline void BuildPhase1ThOnly(
    const Params& p, uint32_t op, uint8_t B) {
    __ubuf__ float*    th1Ub   = UbAt<float>(UB_TH1);
    __ubuf__ float*    rn2_op  = UbAt<float>(UB_RN2_OP);
    __ubuf__ float*    th1_aos = UbAt<float>(UB_TH1_AOS);
    __ubuf__ uint32_t* compMsk = UbAt<uint32_t>(UB_COMP_MSK);
    if (p.width == 1U) {
        VecMask64();
        vector_dup(th1_aos, static_cast<float>(th1Ub[0]), 1, 1, 1, 8, 0);
    } else if (p.width == op) {
        VecMaskN(op);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(th1_aos),
              reinterpret_cast<__ubuf__ uint32_t*>(th1Ub), 64, 1, 1, B, 0);
    } else {
        VecMaskN(op);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(rn2_op),
              reinterpret_cast<__ubuf__ uint32_t*>(th1Ub), 64, 1, 1, B, 0);
        pipe_barrier(PIPE_V);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(64U * op));
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(th1_aos),
                  reinterpret_cast<__ubuf__ uint32_t*>(rn2_op), compMsk, 1, 1, 0, 8, 0);
    }
    VecMask64();
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void BuildIdxDoubling(
    __ubuf__ int32_t* idxI, __ubuf__ int32_t* step0, __ubuf__ int32_t* step1) {
    VecMaskN(8U);
    vadd(idxI + 8U, idxI, step0, 1, 1, 1, 0, 8, 8, 0);
    vadd(step1, step0, step0, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    VecMaskN(16U);
    vadd(idxI + 16U, idxI, step1, 1, 1, 1, 0, 8, 8, 0);
    VecMaskN(8U);
    vadd(step0, step1, step1, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    VecMaskN(32U);
    vadd(idxI + 32U, idxI, step0, 1, 1, 1, 0, 8, 8, 0);
    VecMaskN(8U);
    vadd(step1, step0, step0, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    VecMask64();
    __ubuf__ int32_t* st[2] = { step1, step0 };
    uint32_t sIdx = 0U;
    for (uint32_t b = 1U; b < 16U; b <<= 1) {
        vadd(idxI + b * 64U, idxI, st[sIdx], static_cast<uint8_t>(b), 1, 1, 0, 8, 8, 0);
        if ((b << 1) < 16U) {
            vadd(st[sIdx ^ 1U], st[sIdx], st[sIdx], 1, 1, 1, 1, 8, 8, 8);
        }
        sIdx ^= 1U;
        pipe_barrier(PIPE_V);
    }
}

static __attribute__((always_inline)) __aicore__ inline void BuildPhase1IdxOnly(
    const Params& p, uint32_t op) {
    __ubuf__ uint32_t* compMsk = UbAt<uint32_t>(UB_COMP_MSK);
    __ubuf__ uint32_t* idxA    = UbAt<uint32_t>(UB_IDX_A);
    __ubuf__ uint32_t* idxB    = (p.ca == p.cb) ? idxA : UbAt<uint32_t>(UB_IDX_B);
    __ubuf__ int32_t*  step0A  = UbAt<int32_t>(UB_APAD);
    __ubuf__ int32_t*  step1A  = step0A + 64U;
    __ubuf__ int32_t*  step0B  = step0A + 128U;
    __ubuf__ int32_t*  step1B  = step0A + 192U;

    if (p.width > 1U && p.width < op) {
        uint32_t m = (1U << p.width) - 1U;
        uint32_t pat32 = (op == 8U) ? (m * 0x01010101U) : ((op == 16U) ? (m | (m << 16)) : m);
        VecMask64();
        vector_dup(compMsk, pat32, 1, 1, 1, 8, 0);
    }
    uint32_t sentA = 128U * p.ca * 4U;
    int32_t rowStepA1 = static_cast<int32_t>(p.ca * 4U);
    for (uint32_t c = 0U; c < 8U; ++c) {
        idxA[c]   = (c < p.ca) ? (c * 4U) : sentA;
        step0A[c] = (c < p.ca) ? rowStepA1 : 0;
    }
    if (p.ca != p.cb) {
        uint32_t sentB = 128U * p.cb * 4U;
        int32_t rowStepB1 = static_cast<int32_t>(p.cb * 4U);
        for (uint32_t c = 0U; c < 8U; ++c) {
            idxB[c]   = (c < p.cb) ? (c * 4U) : sentB;
            step0B[c] = (c < p.cb) ? rowStepB1 : 0;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    BuildIdxDoubling(reinterpret_cast<__ubuf__ int32_t*>(idxA), step0A, step1A);
    if (p.ca != p.cb) BuildIdxDoubling(reinterpret_cast<__ubuf__ int32_t*>(idxB), step0B, step1B);
}

static __attribute__((always_inline)) __aicore__ inline void Phase0PrepPathConstants(
    int32_t limit) {
    __ubuf__ int32_t* iotaI = UbAt<int32_t>(0x10000U);
    __ubuf__ float*   cVec  = UbAt<float>(0x0F400U);
    for (uint32_t k = 0U; k < 8U; ++k) iotaI[k] = static_cast<int32_t>(k);
    set_flag(PIPE_S, PIPE_V, EVENT_ID1);
    VecMask64();
    vector_dup(UbAt<uint32_t>(0x0E000U), 0x11111111U, 1, 1, 1, 8, 0);
    vector_dup(UbAt<uint32_t>(0x0E100U), 0x22222222U, 1, 1, 1, 8, 0);
    vector_dup(UbAt<uint32_t>(0x0E200U), 0x44444444U, 1, 1, 1, 8, 0);
    vector_dup(UbAt<uint32_t>(0x0E300U), 0x88888888U, 1, 1, 1, 8, 0);
    vector_dup(cVec + 0U * 64U, 0.0f, 1, 1, 1, 8, 0);
    vector_dup(cVec + 1U * 64U, 1.0f, 1, 1, 1, 8, 0);
    vector_dup(cVec + 2U * 64U, 2.0f, 1, 1, 1, 8, 0);
    vector_dup(cVec + 3U * 64U, 3.0f, 1, 1, 1, 8, 0);
    vector_dup(cVec + 4U * 64U, 4.0f, 1, 1, 1, 8, 0);
    vector_dup(cVec + 5U * 64U, static_cast<float>(limit), 1, 1, 1, 8, 0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    VecMaskN(8U);  vadds(iotaI + 8U,  iotaI, 8,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    VecMaskN(16U); vadds(iotaI + 16U, iotaI, 16, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    VecMaskN(32U); vadds(iotaI + 32U, iotaI, 32, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    VecMask64();   vadds(iotaI + 64U, iotaI, 64, 1, 1, 1, 8, 8);
}

static __attribute__((always_inline)) __aicore__ inline void Phase0DeintAndCmpPloc(
    const Params& p, uint8_t pR) {
    __ubuf__ int32_t*  ploc = UbAt<int32_t>(UB_PLOC);
    __ubuf__ int32_t*  loI = UbAt<int32_t>(0x0E400U), *oaI = UbAt<int32_t>(0x0E600U);
    __ubuf__ int32_t*  obI = UbAt<int32_t>(0x0E800U), *ooI = UbAt<int32_t>(0x0EA00U);
    __ubuf__ float*    loF = UbAt<float>(0x0EC00U),   *oaF = UbAt<float>(0x0EE00U);
    __ubuf__ float*    obF = UbAt<float>(0x0F000U),   *ooF = UbAt<float>(0x0F200U);
    __ubuf__ float*    cVec   = UbAt<float>(0x0F400U);
    __ubuf__ uint8_t*  mskOut = UbAt<uint8_t>(0x0FC00U);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(p.paths * 4U));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(loI), reinterpret_cast<__ubuf__ uint32_t*>(ploc), UbAt<uint32_t>(0x0E000U), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(oaI), reinterpret_cast<__ubuf__ uint32_t*>(ploc), UbAt<uint32_t>(0x0E100U), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(obI), reinterpret_cast<__ubuf__ uint32_t*>(ploc), UbAt<uint32_t>(0x0E200U), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(ooI), reinterpret_cast<__ubuf__ uint32_t*>(ploc), UbAt<uint32_t>(0x0E300U), 1, 1, 0, 8, 0);
    VecMask64();
    pipe_barrier(PIPE_V);
    vconv_s322f32(loF, loI, pR, 1, 1, 8, 8); vconv_s322f32(oaF, oaI, pR, 1, 1, 8, 8);
    vconv_s322f32(obF, obI, pR, 1, 1, 8, 8); vconv_s322f32(ooF, ooI, pR, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpv_eq(mskOut + 0U * 32U, oaF, cVec + 0U * 64U, pR, 1, 1, 1, 8, 8, 0);
    vcmpv_eq(mskOut + 1U * 32U, obF, cVec + 0U * 64U, pR, 1, 1, 1, 8, 8, 0);
    vcmpv_ge(mskOut + 2U * 32U, loF, cVec + 0U * 64U, pR, 1, 1, 1, 8, 8, 0);
    vcmpv_le(mskOut + 3U * 32U, loF, cVec + 5U * 64U, pR, 1, 1, 1, 8, 8, 0);
    for (uint32_t g = 0U; g < 5U; ++g) {
        vcmpv_eq(mskOut + (4U + g) * 32U, loF, cVec + g * 64U, pR, 1, 1, 1, 8, 8, 0);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

static __attribute__((always_inline)) __aicore__ inline bool Phase0ExtractAndCheckOo(
    const Params& p, uint8_t pR, uint64_t vLo, uint64_t vHi) {
    __ubuf__ uint32_t* offsetsUb = UbAt<uint32_t>(UB_OFFSETS);
    __ubuf__ uint32_t* gCntUb    = UbAt<uint32_t>(UB_GCNT);
    __ubuf__ uint32_t* gOffUb    = UbAt<uint32_t>(UB_META + 128U);
    __ubuf__ uint32_t* gPaths32  = UbAt<uint32_t>(UB_GPATHS);
    __ubuf__ float*    ooF       = UbAt<float>(0x0F200U);
    __ubuf__ float*    cVec      = UbAt<float>(0x0F400U);
    __ubuf__ uint8_t*  mskOut    = UbAt<uint8_t>(0x0FC00U);
    __ubuf__ uint8_t*  ooMsk     = UbAt<uint8_t>(0x0FE00U);

    VecMask64();
    for (uint32_t g = 0U; g < 5U; ++g) {
        if (gCntUb[g] > 0U) {
            vector_dup(cVec + g * 64U, static_cast<float>(static_cast<int32_t>(offsetsUb[g])), 1, 1, 1, 8, 0);
        }
    }
    pipe_barrier(PIPE_V);
    for (uint32_t g = 0U; g < 5U; ++g) {
        if (gCntUb[g] > 0U) vcmpv_eq(ooMsk + g * 32U, ooF, cVec + g * 64U, pR, 1, 1, 1, 8, 8, 0);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(p.paths));
    for (uint32_t g = 0U; g < 5U; ++g) {
        if (gCntUb[g] > 0U) {
            vreducev2(gPaths32 + gOffUb[g], UbAt<uint32_t>(0x10000U),
                      reinterpret_cast<__ubuf__ uint32_t*>(mskOut + (4U + g) * 32U), 1, 1, 0, 8, 0);
        }
    }
    VecMask64();
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const __ubuf__ uint64_t* m64 = reinterpret_cast<const __ubuf__ uint64_t*>(mskOut);
    const __ubuf__ uint64_t* om64 = reinterpret_cast<const __ubuf__ uint64_t*>(ooMsk);
    bool okP = true;
    for (uint32_t g = 0U; g < 5U; ++g) {
        if (gCntUb[g] == 0U) continue;
        uint64_t gLo = m64[(4U + g) * 4U] & vLo, gHi = m64[(4U + g) * 4U + 1U] & vHi;
        if (((om64[g * 4U] & gLo) != gLo) || ((om64[g * 4U + 1U] & gHi) != gHi)) { okP = false; break; }
    }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    return okP;
}

static __attribute__((always_inline)) __aicore__ inline bool Phase0ValidatePaths(
    const Params& p, GM_ADDR path) {
    LoadBytesB32(UbAt<int32_t>(UB_PLOC), path, p.paths * 16U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    int32_t limit = (static_cast<int32_t>(p.ca + p.cb) - 2) / 2;
    if (limit > 4) limit = 4;
    uint8_t pR = (p.paths > 64U) ? 2U : 1U;
    Phase0PrepPathConstants(limit);
    Phase0DeintAndCmpPloc(p, pR);

    uint64_t vLo = (p.paths >= 64U) ? ~0ULL : ((1ULL << p.paths) - 1ULL);
    uint64_t vHi = (p.paths > 64U) ? ((p.paths == 128U) ? ~0ULL : ((1ULL << (p.paths - 64U)) - 1ULL)) : 0ULL;
    const __ubuf__ uint64_t* m64 = UbAt<uint64_t>(0x0FC00U);
    uint64_t chkLo = m64[0] & m64[4] & m64[8]  & m64[12];
    uint64_t chkHi = m64[1] & m64[5] & m64[9]  & m64[13];
    if (((chkLo & vLo) != vLo) || ((chkHi & vHi) != vHi)) return false;

    __ubuf__ uint32_t* offsetsUb  = UbAt<uint32_t>(UB_OFFSETS);
    __ubuf__ uint32_t* colGroupUb = UbAt<uint32_t>(UB_COL_GROUP);
    __ubuf__ uint32_t* gCntUb     = UbAt<uint32_t>(UB_GCNT);
    __ubuf__ uint32_t* gOffUb     = UbAt<uint32_t>(UB_META + 128U);
    uint32_t wAcc = 0U, runOff = 0U, maxlo = 0U;
    for (uint32_t g = 0U; g < 5U; ++g) {
        uint32_t cnt = static_cast<uint32_t>(__builtin_popcountll(m64[(4U + g) * 4U] & vLo)) +
                       static_cast<uint32_t>(__builtin_popcountll(m64[(4U + g) * 4U + 1U] & vHi));
        offsetsUb[g] = wAcc; gCntUb[g] = cnt; gOffUb[g] = runOff;
        if (cnt > 0U) {
            maxlo = g;
            uint32_t mc = 2U * g + 1U;
            for (uint32_t m = 0U; m < mc; ++m) colGroupUb[wAcc + m] = g;
            wAcc += mc;
            runOff = Align8(runOff + cnt);
        }
    }
    if (wAcc != p.width || (2U * maxlo + 1U) > p.wm) return false;
    return Phase0ExtractAndCheckOo(p, pR, vLo, vHi);
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
