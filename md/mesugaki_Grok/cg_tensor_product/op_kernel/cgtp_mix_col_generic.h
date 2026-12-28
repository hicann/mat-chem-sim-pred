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

#include "cgtp_mix_ub_layout.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

template <uint8_t WBlk, uint8_t WRep>
static __attribute__((always_inline)) __aicore__ inline void VecFma46TwoSumTail(
    __ubuf__ float* laneb, __ubuf__ float* s0, __ubuf__ float* s1,
    __ubuf__ float* s2, __ubuf__ float* s3, __ubuf__ float* s4, __ubuf__ float* s5,
    __ubuf__ float* bl46, __ubuf__ float* wHiB, __ubuf__ float* wLoB,
    uint32_t cb46, uint8_t nChunkVecR, uint32_t laneKFloats, uint32_t wStep, uint8_t rep46) {
    pipe_barrier(PIPE_V);
    vadd(s4, laneb, s2, rep46, 1, 1, 1, 8, 8, 8);
    vsub(s0, s1, s2, rep46, 1, 1, 1, 8, 8, 8);
    for (uint32_t k = 0U; k < cb46; ++k) {
        vmul(s5 + k * laneKFloats, bl46 + k * 64U, wHiB + k * wStep, nChunkVecR, 1, 1, WBlk, 8, 0, WRep);
    }
    pipe_barrier(PIPE_V);
    vsub(s1, s4, laneb, rep46, 1, 1, 1, 8, 8, 8);
    vadd(s0, s0, s3, rep46, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s3, s2, s1, rep46, 1, 1, 1, 8, 8, 8);
    vadd(s0, s0, s5, rep46, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(s2, s4, s1, rep46, 1, 1, 1, 8, 8, 8);
    for (uint32_t k = 0U; k < cb46; ++k) {
        vmul(s5 + k * laneKFloats, bl46 + k * 64U, wLoB + k * wStep, nChunkVecR, 1, 1, WBlk, 8, 0, WRep);
    }
    pipe_barrier(PIPE_V);
    vsub(s2, laneb, s2, rep46, 1, 1, 1, 8, 8, 8);
    vadd(s0, s0, s5, rep46, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s1, s2, s3, rep46, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(s3, s0, s1, rep46, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(laneb, s4, s3, rep46, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void GenericBroadcastTripleW(
    const ColBatchUb& u, uint32_t cb03, uint32_t cb46, bool isT2,
    uint32_t wStride, uint32_t wOffF, uint8_t brcbR,
    __ubuf__ float* wFlat, __ubuf__ float* whFlat, __ubuf__ float* wlFlat) {
    for (uint32_t k = 0U; k < cb03; ++k) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.wBrcb0 + k * 192U),
              reinterpret_cast<__ubuf__ uint32_t*>(wFlat + k * wStride + wOffF), 1, 8, brcbR);
    }
    for (uint32_t k = 0U; k < cb46; ++k) {
        vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.wBrcb1 + k * 192U),
              reinterpret_cast<__ubuf__ uint32_t*>(wFlat + (4U + k) * wStride + wOffF), 1, 8, brcbR);
    }
    if (isT2) {
        for (uint32_t k = 0U; k < cb46; ++k) {
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.wBrcb2 + k * 192U),
                  reinterpret_cast<__ubuf__ uint32_t*>(whFlat + k * wStride + wOffF), 1, 8, brcbR);
            vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.wBrcb3 + k * 192U),
                  reinterpret_cast<__ubuf__ uint32_t*>(wlFlat + k * wStride + wOffF), 1, 8, brcbR);
        }
    }
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void GenericReduceTripleB(
    const ColBatchUb& u, const Params& p, uint32_t bp0, uint32_t np,
    uint8_t nChunkVecR, uint32_t laneKFloats) {
    uint8_t caR = static_cast<uint8_t>(p.ca);
    uint32_t ca64 = p.ca * 64U;
    __ubuf__ float* dst0 = u.accb6_p + bp0 * 64U;
    __ubuf__ float* dst1 = u.accb6_p + (bp0 + 1U) * 64U;
    __ubuf__ float* dst2 = u.accb6_p + (bp0 + 2U) * 64U;
    if (p.cb == 1U) {
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(dst0), reinterpret_cast<__ubuf__ uint32_t*>(u.laneb_p), caR, 1, 1, 48, 8);
        if (np >= 2U) vcopy(reinterpret_cast<__ubuf__ uint32_t*>(dst1), reinterpret_cast<__ubuf__ uint32_t*>(u.laneb_p + ca64), caR, 1, 1, 48, 8);
        if (np >= 3U) vcopy(reinterpret_cast<__ubuf__ uint32_t*>(dst2), reinterpret_cast<__ubuf__ uint32_t*>(u.laneb_p + 2U * ca64), caR, 1, 1, 48, 8);
    } else if (p.cb == 3U) {
        vadd(u.s0, u.laneb_p, u.laneb_p + laneKFloats, nChunkVecR, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(dst0, u.s0, u.laneb_p + 2U * laneKFloats, caR, 1, 1, 1, 48, 8, 8);
        if (np >= 2U) vadd(dst1, u.s0 + ca64, u.laneb_p + 2U * laneKFloats + ca64, caR, 1, 1, 1, 48, 8, 8);
        if (np >= 3U) vadd(dst2, u.s0 + 2U * ca64, u.laneb_p + 2U * laneKFloats + 2U * ca64, caR, 1, 1, 1, 48, 8, 8);
    } else {
        vadd(u.s0, u.laneb_p, u.laneb_p + laneKFloats, nChunkVecR, 1, 1, 1, 8, 8, 8);
        vadd(u.s1, u.laneb_p + 2U * laneKFloats, u.laneb_p + 3U * laneKFloats, nChunkVecR, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(dst0, u.s0, u.s1, caR, 1, 1, 1, 48, 8, 8);
        if (np >= 2U) vadd(dst1, u.s0 + ca64, u.s1 + ca64, caR, 1, 1, 1, 48, 8, 8);
        if (np >= 3U) vadd(dst2, u.s0 + 2U * ca64, u.s1 + 2U * ca64, caR, 1, 1, 1, 48, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void GenericProcessTriple(
    const ColBatchUb& u, const Params& p, bool isT2, uint32_t pb, uint32_t nBp, uint32_t tr,
    uint32_t wStride, __ubuf__ float* wFlat, __ubuf__ float* whFlat, __ubuf__ float* wlFlat) {
    uint32_t cb03 = (p.cb < 4U) ? p.cb : 4U, cb46 = (p.cb > 4U) ? (p.cb - 4U) : 0U;
    uint32_t nChunkVec = 3U * p.ca, laneKFloats = nChunkVec * 64U;
    uint8_t nChunkVecR = static_cast<uint8_t>(nChunkVec), rep46 = static_cast<uint8_t>(cb46 * nChunkVec);
    uint32_t pi0 = pb + tr * 3U;
    uint32_t np = (pb + nBp - pi0 >= 3U) ? 3U : (pb + nBp - pi0);
    uint8_t brcbR = static_cast<uint8_t>((np * p.ca + 7U) >> 3);
    GenericBroadcastTripleW(u, cb03, cb46, isT2, wStride, (pi0 / 3U) * 24U, brcbR, wFlat, whFlat, wlFlat);
    for (uint32_t k = 0U; k < cb03; ++k) {
        vmul(u.laneb_p + k * laneKFloats, u.bSoa + k * 64U, u.wBrcb0 + k * 192U, nChunkVecR, 1, 1, 0, 8, 0, 1);
    }
    if (isT2 && cb46 > 0U) {
        for (uint32_t k = 0U; k < cb46; ++k) {
            uint32_t kOff = k * laneKFloats, wk = k * 192U;
            vmul(u.s2 + kOff, u.bSoa + (4U + k) * 64U, u.wBrcb1 + wk, nChunkVecR, 1, 1, 0, 8, 0, 1);
            vmul(u.s1 + kOff, u.bh46 + k * 64U,        u.wBrcb2 + wk, nChunkVecR, 1, 1, 0, 8, 0, 1);
            vmul(u.s3 + kOff, u.bh46 + k * 64U,        u.wBrcb3 + wk, nChunkVecR, 1, 1, 0, 8, 0, 1);
        }
        VecFma46TwoSumTail<0, 1>(u.laneb_p, u.s0, u.s1, u.s2, u.s3, u.s4, u.s5,
                                 u.bl46, u.wBrcb2, u.wBrcb3, cb46, nChunkVecR, laneKFloats, 192U, rep46);
    } else if (cb46 > 0U) {
        for (uint32_t k = 0U; k < cb46; ++k) {
            vmul(u.s0 + k * laneKFloats, u.bSoa + (4U + k) * 64U, u.wBrcb1 + k * 192U, nChunkVecR, 1, 1, 0, 8, 0, 1);
        }
        pipe_barrier(PIPE_V);
        vadd(u.laneb_p, u.laneb_p, u.s0, rep46, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        pipe_barrier(PIPE_V);
    }
    GenericReduceTripleB(u, p, tr * 3U, np, nChunkVecR, laneKFloats);
}

static __attribute__((always_inline)) __aicore__ inline void GenericReduceOuterA(
    const ColBatchUb& u, const Params& p, bool isT2, uint32_t nBp) {
    uint32_t ca03 = (p.ca < 4U) ? p.ca : 4U, ca46 = (p.ca > 4U) ? (p.ca - 4U) : 0U;
    for (uint32_t c = 0U; c < ca03; ++c) {
        vmul(u.lanem6 + c * 384U, u.accb6_p + c * 384U, u.aSoa + c * 64U, 6, 1, 1, 1, 8, 8, 0);
    }
    if (isT2 && ca46 > 0U) {
        pipe_barrier(PIPE_V);
        Fma15Banked(u.lanem6, u.a46_6, u.ah46_6, u.al46_6, u.accb6_p + 24U * 64U, u.scr_p, static_cast<uint8_t>(ca46 * 6U));
    } else if (ca46 > 0U) {
        vmul(u.scr_p, u.accb6_p + 24U * 64U, u.a46_6, static_cast<uint8_t>(ca46 * 6U), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(u.lanem6, u.lanem6, u.scr_p, static_cast<uint8_t>(ca46 * 6U), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        pipe_barrier(PIPE_V);
    }
    __ubuf__ float* pv = u.scr_p;
    if (p.ca == 1U) {
        pv = u.lanem6;
    } else if (p.ca == 3U) {
        vadd(u.scr_p, u.lanem6, u.lanem6 + 384U, 6, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
        vadd(u.scr_p, u.scr_p, u.lanem6 + 768U, 6, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    } else {
        vadd(u.scr_p, u.lanem6, u.lanem6 + 384U, 6, 1, 1, 1, 8, 8, 8);
        vadd(u.scr_p + 384U, u.lanem6 + 768U, u.lanem6 + 1152U, 6, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(u.scr_p, u.scr_p, u.scr_p + 384U, 6, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    for (uint32_t bp = 0U; bp < nBp; ++bp) {
        vadd(u.acco_p, u.acco_p, pv + bp * 64U, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __attribute__((noinline)) __aicore__ void ComputeGenericChunk(
    const Params& p, bool isT2, uint32_t chunkLen, uint32_t wStride,
    __ubuf__ float* wFlat, __ubuf__ float* whFlat, __ubuf__ float* wlFlat) {
    ColBatchUb u = MakeColBatchUb();
    for (uint32_t pb = 0U; pb < chunkLen; pb += 6U) {
        uint32_t nBp = (chunkLen - pb > 6U) ? 6U : (chunkLen - pb);
        uint32_t nTriples = (nBp + 2U) / 3U;
        for (uint32_t tr = 0U; tr < nTriples; ++tr) {
            GenericProcessTriple(u, p, isT2, pb, nBp, tr, wStride, wFlat, whFlat, wlFlat);
        }
        GenericReduceOuterA(u, p, isT2, nBp);
    }
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
