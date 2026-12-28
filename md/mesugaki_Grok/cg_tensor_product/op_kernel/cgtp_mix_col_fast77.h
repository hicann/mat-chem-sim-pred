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

#include "cgtp_mix_col_generic.h"

namespace cg_v19 {

#if !defined(__DAV_C220_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

struct Pack2Offsets {
    uint32_t o0;
    uint32_t o1;
    uint32_t o2;
    uint32_t o3;
    uint32_t nP;
    uint32_t nV64;
    uint8_t nV;
    uint8_t bR;
};

static __attribute__((always_inline)) __aicore__ inline void Col77ReduceOuterCommon(
    const ColBatchUb& u) {
    vmul(u.lanem6 + 0U,    u.accb6_p + 0U,    u.aSoa + 0U,   6, 1, 1, 1, 8, 8, 0);
    vmul(u.lanem6 + 384U,  u.accb6_p + 384U,  u.aSoa + 64U,  6, 1, 1, 1, 8, 8, 0);
    vmul(u.lanem6 + 768U,  u.accb6_p + 768U,  u.aSoa + 128U, 6, 1, 1, 1, 8, 8, 0);
    vmul(u.lanem6 + 1152U, u.accb6_p + 1152U, u.aSoa + 192U, 6, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    Fma15Banked(u.lanem6, u.a46_6, u.ah46_6, u.al46_6, u.accb6_p + 1536U, u.scr_p, 18);
    vadd(u.scr_p,        u.lanem6,        u.lanem6 + 384U,  6, 1, 1, 1, 8, 8, 8);
    vadd(u.scr_p + 384U, u.lanem6 + 768U, u.lanem6 + 1152U, 6, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(u.scr_p, u.scr_p, u.scr_p + 384U, 6, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void Pack2CopyPlane(
    __ubuf__ float* dst, __ubuf__ float* tb, const Pack2Offsets& po) {
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(dst),       reinterpret_cast<__ubuf__ uint32_t*>(tb + po.o0), 7, 1, 0, 8, 1);
    vcopy(reinterpret_cast<__ubuf__ uint32_t*>(dst + 32U), reinterpret_cast<__ubuf__ uint32_t*>(tb + po.o1), 7, 1, 0, 8, 1);
    if (po.nP == 2U) {
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(dst + 448U), reinterpret_cast<__ubuf__ uint32_t*>(tb + po.o2), 7, 1, 0, 8, 1);
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(dst + 480U), reinterpret_cast<__ubuf__ uint32_t*>(tb + po.o3), 7, 1, 0, 8, 1);
    }
}

static __attribute__((always_inline)) __aicore__ inline void Pack2PrepWave1And2(
    const ColBatchUb& u, const Pack2Offsets& po, uint32_t wOffF, uint32_t wStride,
    __ubuf__ float* wFlat, __ubuf__ float* whFlat,
    __ubuf__ float* wV0, __ubuf__ float* wV1, __ubuf__ float* lb32) {
    __ubuf__ float* tb0 = u.wBrcb0, *tb1 = tb0 + 384U, *tb2 = tb1 + 384U;
    __ubuf__ float* tb3 = tb2 + 384U, *tb4 = tb3 + 384U, *tb5 = tb4 + 384U;
    __ubuf__ float* wp = wFlat + wOffF;
    VecMask64();
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb0), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR); wp += wStride;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb1), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR); wp += wStride;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb2), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR); wp += wStride;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb3), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR); wp += wStride;
    pipe_barrier(PIPE_V);
    VecMaskN(32U);
    Pack2CopyPlane(wV0 + 0U * po.nV64, tb0, po); Pack2CopyPlane(wV0 + 1U * po.nV64, tb1, po);
    Pack2CopyPlane(wV0 + 2U * po.nV64, tb2, po); Pack2CopyPlane(wV1,                tb3, po);
    pipe_barrier(PIPE_V);

    VecMask64();
    vmul(lb32 + 0U * po.nV64, u.bSoa + 0U,   wV0 + 0U * po.nV64, po.nV, 1, 1, 1, 8, 0, 8);
    vmul(lb32 + 1U * po.nV64, u.bSoa + 64U,  wV0 + 1U * po.nV64, po.nV, 1, 1, 1, 8, 0, 8);
    vmul(lb32 + 2U * po.nV64, u.bSoa + 128U, wV0 + 2U * po.nV64, po.nV, 1, 1, 1, 8, 0, 8);
    vmul(lb32 + 3U * po.nV64, u.bSoa + 192U, wV1,                po.nV, 1, 1, 1, 8, 0, 8);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb0), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR); wp += wStride;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb1), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR); wp += wStride;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb2), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR);
    wp = whFlat + wOffF;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb3), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR); wp += wStride;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb4), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR); wp += wStride;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb5), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR);
    pipe_barrier(PIPE_V);
    VecMaskN(32U);
    Pack2CopyPlane(wV0 + 0U * po.nV64, tb0, po); Pack2CopyPlane(wV0 + 1U * po.nV64, tb1, po);
    Pack2CopyPlane(wV0 + 2U * po.nV64, tb2, po); Pack2CopyPlane(wV1 + 0U * po.nV64, tb3, po);
    Pack2CopyPlane(wV1 + 1U * po.nV64, tb4, po); Pack2CopyPlane(wV1 + 2U * po.nV64, tb5, po);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void Pack2PrepWaves(
    const ColBatchUb& u, const Pack2Offsets& po, uint32_t wOffF, uint32_t wStride,
    __ubuf__ float* wFlat, __ubuf__ float* whFlat, __ubuf__ float* wlFlat,
    __ubuf__ float* wV0, __ubuf__ float* wV1, __ubuf__ float* wV2, __ubuf__ float* lb32) {
    Pack2PrepWave1And2(u, po, wOffF, wStride, wFlat, whFlat, wV0, wV1, lb32);
    __ubuf__ float* tb0 = u.wBrcb0, *tb1 = tb0 + 384U, *tb2 = tb1 + 384U;
    VecMask64();
    __ubuf__ float* wp = wlFlat + wOffF;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb0), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR); wp += wStride;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb1), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR); wp += wStride;
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(tb2), reinterpret_cast<__ubuf__ uint32_t*>(wp), 1, 8, po.bR);
    pipe_barrier(PIPE_V);
    VecMaskN(32U);
    Pack2CopyPlane(wV2 + 0U * po.nV64, tb0, po);
    Pack2CopyPlane(wV2 + 1U * po.nV64, tb1, po);
    Pack2CopyPlane(wV2 + 2U * po.nV64, tb2, po);
    pipe_barrier(PIPE_V);
    VecMask64();
}

static __attribute__((always_inline)) __aicore__ inline void Pack2ProcessBlock(
    const ColBatchUb& u, uint32_t pb, uint32_t nPairs, uint32_t blk, uint32_t nP3, uint32_t wStride,
    __ubuf__ float* wFlat, __ubuf__ float* whFlat, __ubuf__ float* wlFlat) {
    uint32_t pair0 = blk * 2U;
    uint32_t nP = (nPairs - pair0 >= 2U) ? 2U : 1U;
    uint8_t nV = static_cast<uint8_t>(nP * 7U);
    uint32_t nV64 = static_cast<uint32_t>(nV) * 64U;
    uint32_t trStart = (pb / 3U) + blk;
    Pack2Offsets po;
    po.o0 = (blk == 0U) ? 0U   : ((blk == 1U) ? 56U  : 112U);
    po.o1 = (blk == 0U) ? 56U  : ((blk == 1U) ? 112U : 192U);
    po.o2 = (blk == 0U) ? 112U : ((blk == 1U) ? 192U : 248U);
    po.o3 = (blk == 0U) ? 192U : ((blk == 1U) ? 248U : 304U);
    po.nP = nP; po.nV64 = nV64; po.nV = nV;
    po.bR = (trStart + 1U < nP3) ? 6U : 3U;
    if (trStart + 1U >= nP3) {
        if (po.o1 >= 192U) po.o1 = 0U;
        if (po.o2 >= 192U) po.o2 = 0U;
        if (po.o3 >= 192U) po.o3 = 0U;
    }
    __ubuf__ float* p0s = UbAt<float>(0x00000U), *p1s = UbAt<float>(0x02B00U), *p2s = UbAt<float>(0x05600U);
    __ubuf__ float* p3s = UbAt<float>(0x08100U), *p4s = UbAt<float>(0x0AC00U), *p5s = UbAt<float>(0x0D700U);
    __ubuf__ float* wV0 = UbAt<float>(0x10300U), *wV1 = UbAt<float>(0x12D00U), *wV2 = UbAt<float>(0x15700U);
    __ubuf__ float* lb32 = UbAt<float>(0x18100U);

    Pack2PrepWaves(u, po, trStart * 24U, wStride, wFlat, whFlat, wlFlat, wV0, wV1, wV2, lb32);
    for (uint32_t k = 0U; k < 3U; ++k) {
        vmul(p2s + k * nV64, u.bSoa + (4U + k) * 64U, wV0 + k * nV64, nV, 1, 1, 1, 8, 0, 8);
        vmul(p1s + k * nV64, u.bh46 + k * 64U,        wV1 + k * nV64, nV, 1, 1, 1, 8, 0, 8);
        vmul(p3s + k * nV64, u.bh46 + k * 64U,        wV2 + k * nV64, nV, 1, 1, 1, 8, 0, 8);
    }
    VecFma46TwoSumTail<1, 8>(lb32, p0s, p1s, p2s, p3s, p4s, p5s,
                             u.bl46, wV1, wV2, 3U, nV, nV64, nV64, static_cast<uint8_t>(3U * nV));
    vadd(p0s, lb32,             lb32 + 1U * nV64, nV, 1, 1, 1, 8, 8, 8);
    vadd(p1s, lb32 + 2U * nV64, lb32 + 3U * nV64, nV, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(u.accb6_p + pair0 * 64U, p0s, p1s, 7, 1, 1, 1, 48, 8, 8);
    if (nP == 2U) vadd(u.accb6_p + (pair0 + 1U) * 64U, p0s + 448U, p1s + 448U, 7, 1, 1, 1, 48, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void RunColPack2_32(
    uint32_t chunkLen, uint32_t wStride,
    __ubuf__ float* wFlat, __ubuf__ float* whFlat, __ubuf__ float* wlFlat) {
    uint32_t nP3 = (chunkLen + 2U) / 3U;
    ColBatchUb u = MakeColBatchUb();
    for (uint32_t pb = 0U; pb < chunkLen; pb += 12U) {
        uint32_t nBp = (chunkLen - pb > 12U) ? 12U : (chunkLen - pb);
        uint32_t nPairs = (nBp + 1U) >> 1;
        uint32_t nBlks = (nPairs + 1U) >> 1;
        for (uint32_t blk = 0U; blk < nBlks; ++blk) {
            Pack2ProcessBlock(u, pb, nPairs, blk, nP3, wStride, wFlat, whFlat, wlFlat);
        }
        Col77ReduceOuterCommon(u);
        VecMaskN(32U);
        for (uint32_t pr = 0U; pr < nPairs; ++pr) {
            vadd(u.acco_p, u.acco_p, u.scr_p + pr * 64U, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if (pr * 2U + 1U < nBp) {
                vadd(u.acco_p, u.acco_p, u.scr_p + pr * 64U + 32U, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }
        VecMask64();
    }
}

static __attribute__((always_inline)) __aicore__ inline void Fast77ProcessTriple(
    const ColBatchUb& u, uint32_t pb, uint32_t nBp, uint32_t tr, uint32_t wStride,
    __ubuf__ float* wFlat, __ubuf__ float* whFlat, __ubuf__ float* wlFlat) {
    uint32_t pi0 = pb + tr * 3U;
    uint32_t np = (pb + nBp - pi0 >= 3U) ? 3U : (pb + nBp - pi0);
    uint8_t brcbR = (np == 3U) ? 3U : ((np == 2U) ? 2U : 1U);
    uint32_t wOffF = (pi0 / 3U) * 24U;
    GenericBroadcastTripleW(u, 4U, 3U, true, wStride, wOffF, brcbR, wFlat, whFlat, wlFlat);

    vmul(u.laneb_p + 0U,    u.bSoa + 0U,   u.wBrcb0 + 0U,   21, 1, 1, 0, 8, 0, 1);
    vmul(u.laneb_p + 1344U, u.bSoa + 64U,  u.wBrcb0 + 192U, 21, 1, 1, 0, 8, 0, 1);
    vmul(u.laneb_p + 2688U, u.bSoa + 128U, u.wBrcb0 + 384U, 21, 1, 1, 0, 8, 0, 1);
    vmul(u.laneb_p + 4032U, u.bSoa + 192U, u.wBrcb0 + 576U, 21, 1, 1, 0, 8, 0, 1);
    for (uint32_t k = 0U; k < 3U; ++k) {
        vmul(u.s2 + k * 1344U, u.bSoa + (4U + k) * 64U, u.wBrcb1 + k * 192U, 21, 1, 1, 0, 8, 0, 1);
        vmul(u.s1 + k * 1344U, u.bh46 + k * 64U,        u.wBrcb2 + k * 192U, 21, 1, 1, 0, 8, 0, 1);
        vmul(u.s3 + k * 1344U, u.bh46 + k * 64U,        u.wBrcb3 + k * 192U, 21, 1, 1, 0, 8, 0, 1);
    }
    VecFma46TwoSumTail<0, 1>(u.laneb_p, u.s0, u.s1, u.s2, u.s3, u.s4, u.s5,
                             u.bl46, u.wBrcb2, u.wBrcb3, 3U, 21, 1344U, 192U, 63);
    vadd(u.s0, u.laneb_p, u.laneb_p + 1344U, 21, 1, 1, 1, 8, 8, 8);
    vadd(u.s1, u.laneb_p + 2688U, u.laneb_p + 4032U, 21, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    uint32_t bp0 = tr * 3U;
    vadd(u.accb6_p + bp0 * 64U, u.s0, u.s1, 7, 1, 1, 1, 48, 8, 8);
    if (np >= 2U) vadd(u.accb6_p + (bp0 + 1U) * 64U, u.s0 + 448U, u.s1 + 448U, 7, 1, 1, 1, 48, 8, 8);
    if (np >= 3U) vadd(u.accb6_p + (bp0 + 2U) * 64U, u.s0 + 896U, u.s1 + 896U, 7, 1, 1, 1, 48, 8, 8);
    pipe_barrier(PIPE_V);
}

static __attribute__((always_inline)) __aicore__ inline void RunColFast77_64(
    uint32_t chunkLen, uint32_t wStride,
    __ubuf__ float* wFlat, __ubuf__ float* whFlat, __ubuf__ float* wlFlat) {
    ColBatchUb u = MakeColBatchUb();
    for (uint32_t pb = 0U; pb < chunkLen; pb += 6U) {
        uint32_t nBp = (chunkLen - pb > 6U) ? 6U : (chunkLen - pb);
        uint32_t nTriples = (nBp + 2U) / 3U;
        for (uint32_t tr = 0U; tr < nTriples; ++tr) {
            Fast77ProcessTriple(u, pb, nBp, tr, wStride, wFlat, whFlat, wlFlat);
        }
        Col77ReduceOuterCommon(u);
        for (uint32_t bp = 0U; bp < nBp; ++bp) {
            vadd(u.acco_p, u.acco_p, u.scr_p + bp * 64U, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
}

#endif  // !__DAV_C220_CUBE__ && !ASCENDC_CPU_DEBUG

}  // namespace cg_v19
