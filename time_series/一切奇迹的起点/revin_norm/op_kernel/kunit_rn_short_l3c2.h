/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_SHORT_L3C2_H
#define QIJI_RN_SHORT_L3C2_H

#include "kunit_rn_vec_ops.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((cold, noinline)) static void RnShortL3C2NanSlow(uint32_t nb, float epsVal)
{
    __ubuf__ RnShortL3C2Ub* const ub = reinterpret_cast<__ubuf__ RnShortL3C2Ub*>(0u);
    #pragma nounroll
    for (uint32_t b = 0u; b < nb; ++b) {
        for (uint32_t c = 0u; c < 2u; ++c) {
            uint32_t off = b * 6u + c;
            uint32_t mc = b * 2u + c;
            RnScalarNormalizeSeries(
                &ub->xIn[off], &ub->yOut[off], 3u, 2u, epsVal, 1.0f, 0.0f,
                &ub->meanOut[mc], &ub->stdOut[mc]);
        }
    }
}

__aicore__ static inline void RnShortL3C2FillUnpackQuad(
    uint64_t* dst, uint64_t baseA, uint64_t offA, uint64_t baseB, uint64_t offB,
    uint64_t baseC, uint64_t offC, uint64_t baseD, uint64_t offD)
{
    dst[0] = baseA + offA;
    dst[1] = baseA + offA + 32ULL;
    dst[2] = baseA + offA + 256ULL;
    dst[3] = baseA + offA + 288ULL;
    dst[4] = baseB + offB;
    dst[5] = baseB + offB + 32ULL;
    dst[6] = baseB + offB + 256ULL;
    dst[7] = baseB + offB + 288ULL;
    dst[8] = baseC + offC;
    dst[9] = baseC + offC + 32ULL;
    dst[10] = baseC + offC + 256ULL;
    dst[11] = baseC + offC + 288ULL;
    dst[12] = baseD + offD;
    dst[13] = baseD + offD + 32ULL;
    dst[14] = baseD + offD + 256ULL;
    dst[15] = baseD + offD + 288ULL;
}

__aicore__ static inline void RnShortL3C2UnpackX(__ubuf__ RnShortL3C2Ub* ub, uint8_t nT)
{
    uint64_t xBase = reinterpret_cast<uint64_t>(&ub->xIn[0]);
    uint64_t x0Base = reinterpret_cast<uint64_t>(&ub->x0[0]);
    uint64_t x1Base = reinterpret_cast<uint64_t>(&ub->x1[0]);
    uint64_t x2Base = reinterpret_cast<uint64_t>(&ub->x2[0]);
    uint64_t s0[16];
    uint64_t d0[16];
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        s0[r] = xBase + r * 96ULL;
    }
    RnShortL3C2FillUnpackQuad(d0, x0Base, 0ULL, x1Base, 0ULL, x2Base, 0ULL, x0Base, 512ULL);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d0 + 8);
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s0 + 8);
    scatter_vnchwconv_b32(VA0, VA2, nT, 2, 48);

    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        s0[r] += 32ULL;
    }
    RnShortL3C2FillUnpackQuad(d0, x1Base, 512ULL, x2Base, 512ULL, x0Base, 1024ULL, x1Base, 1024ULL);
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d0 + 8);
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s0 + 8);
    scatter_vnchwconv_b32(VA0, VA2, nT, 2, 48);

    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        s0[r] += 32ULL;
    }
    RnShortL3C2FillUnpackQuad(d0, x2Base, 1024ULL, x0Base, 1536ULL, x1Base, 1536ULL, x2Base, 1536ULL);
    set_va_reg_sb(VA0, d0);
    set_va_reg_sb(VA1, d0 + 8);
    set_va_reg_sb(VA2, s0);
    set_va_reg_sb(VA3, s0 + 8);
    scatter_vnchwconv_b32(VA0, VA2, nT, 2, 48);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnShortL3C2ScatterStat(
    __ubuf__ float* srcStat, __ubuf__ float* dstStat, uint8_t nT)
{
    uint64_t sBase = reinterpret_cast<uint64_t>(srcStat);
    uint64_t dBase = reinterpret_cast<uint64_t>(dstStat);
    uint64_t ms[16];
    uint64_t md[16];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        ms[k] = sBase + k * 256ULL;
        ms[k + 8u] = sBase + k * 256ULL + 32ULL;
        md[k * 2u] = dBase + k * 32ULL;
        md[k * 2u + 1u] = dBase + (k + 8u) * 32ULL;
    }
    set_va_reg_sb(VA0, md);
    set_va_reg_sb(VA1, md + 8);
    set_va_reg_sb(VA2, ms);
    set_va_reg_sb(VA3, ms + 8);
    scatter_vnchwconv_b32(VA0, VA2, nT, 16, 2);
}

__aicore__ static inline void RnShortL3C2RepackPass(
    uint64_t* yd, uint64_t b0, uint64_t o0, uint64_t b1, uint64_t o1,
    uint64_t b2, uint64_t o2, uint64_t b3, uint64_t o3, uint8_t nT)
{
    uint64_t ys[16];
    ys[0] = b0 + o0;
    ys[1] = b0 + o0 + 256ULL;
    ys[2] = b1 + o1;
    ys[3] = b1 + o1 + 256ULL;
    ys[4] = b2 + o2;
    ys[5] = b2 + o2 + 256ULL;
    ys[6] = b3 + o3;
    ys[7] = b3 + o3 + 256ULL;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        ys[k + 8u] = ys[k] + 32ULL;
    }
    set_va_reg_sb(VA0, yd);
    set_va_reg_sb(VA1, yd + 8);
    set_va_reg_sb(VA2, ys);
    set_va_reg_sb(VA3, ys + 8);
    scatter_vnchwconv_b32(VA0, VA2, nT, 48, 2);
}

__aicore__ static inline void RnShortL3C2RepackY(__ubuf__ RnShortL3C2Ub* ub, uint8_t nT)
{
    uint64_t yBase = reinterpret_cast<uint64_t>(&ub->yOut[0]);
    uint64_t x0Base = reinterpret_cast<uint64_t>(&ub->x0[0]);
    uint64_t x1Base = reinterpret_cast<uint64_t>(&ub->x1[0]);
    uint64_t x2Base = reinterpret_cast<uint64_t>(&ub->x2[0]);
    uint64_t yd[16];
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        yd[k * 2u] = yBase + k * 96ULL;
        yd[k * 2u + 1u] = yBase + (k + 8u) * 96ULL;
    }
    RnShortL3C2RepackPass(yd, x0Base, 0ULL, x1Base, 0ULL, x2Base, 0ULL, x0Base, 512ULL, nT);
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        yd[r] += 32ULL;
    }
    RnShortL3C2RepackPass(yd, x1Base, 512ULL, x2Base, 512ULL, x0Base, 1024ULL, x1Base, 1024ULL, nT);
    #pragma unroll
    for (uint32_t r = 0u; r < 16u; ++r) {
        yd[r] += 32ULL;
    }
    RnShortL3C2RepackPass(yd, x2Base, 1024ULL, x0Base, 1536ULL, x1Base, 1536ULL, x2Base, 1536ULL, nT);
}

__aicore__ static inline void RnShortL3C2VecMean(
    __ubuf__ RnShortL3C2Ub* ub, __gm__ float* gm, uint32_t nCh, uint8_t nT)
{
    float oneThird = 0.3333333432674408f;
    vsub(&ub->tmpA[0], &ub->x0[0], &ub->x1[0], 8, 1, 1, 1, 8, 8, 8);
    vsub(&ub->tmpB[0], &ub->x1[0], &ub->x2[0], 8, 1, 1, 1, 8, 8, 8);
    vsub(&ub->tmpC[0], &ub->x2[0], &ub->x0[0], 8, 1, 1, 1, 8, 8, 8);
    vadd(&ub->meanBuf[0], &ub->x0[0], &ub->x1[0], 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->tmpA[0], &ub->tmpA[0], &ub->tmpA[0], 8, 1, 1, 1, 8, 8, 8);
    vmul(&ub->tmpB[0], &ub->tmpB[0], &ub->tmpB[0], 8, 1, 1, 1, 8, 8, 8);
    vmul(&ub->tmpC[0], &ub->tmpC[0], &ub->tmpC[0], 8, 1, 1, 1, 8, 8, 8);
    vadd(&ub->meanBuf[0], &ub->meanBuf[0], &ub->x2[0], 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(&ub->meanBuf[0], &ub->meanBuf[0], oneThird, 8, 1, 1, 8, 8);
    vadd(&ub->tmpA[0], &ub->tmpA[0], &ub->tmpB[0], 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RnShortL3C2ScatterStat(&ub->meanBuf[0], &ub->meanOut[0], nT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    vcmpv_eq(&ub->mFinite[0], &ub->meanBuf[0], &ub->meanBuf[0], 8, 1, 1, 1, 8, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    vadd(&ub->tmpA[0], &ub->tmpA[0], &ub->tmpC[0], 8, 1, 1, 1, 8, 8, 8);
    vsub(&ub->x0[0], &ub->x0[0], &ub->meanBuf[0], 8, 1, 1, 1, 8, 8, 8);
    vsub(&ub->x1[0], &ub->x1[0], &ub->meanBuf[0], 8, 1, 1, 1, 8, 8, 8);
    vsub(&ub->x2[0], &ub->x2[0], &ub->meanBuf[0], 8, 1, 1, 1, 8, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(gm, &ub->meanOut[0], 0, 1, static_cast<uint16_t>(nCh >> 3), 0, 0);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnShortL3C2VecStdScale(
    __ubuf__ RnShortL3C2Ub* ub, __gm__ float* gs, uint32_t nCh, uint8_t nT, float epsVal)
{
    float oneNinth = 0.1111111119389534f;
    vmuls(&ub->tmpA[0], &ub->tmpA[0], oneNinth, 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsqrt(&ub->stdBuf[0], &ub->tmpA[0], 8, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    RnShortL3C2ScatterStat(&ub->stdBuf[0], &ub->stdOut[0], nT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    vadds(&ub->tmpA[0], &ub->stdBuf[0], epsVal, 8, 1, 1, 8, 8);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gs, &ub->stdOut[0], 0, 1, static_cast<uint16_t>(nCh >> 3), 0, 0);
    pipe_barrier(PIPE_V);
    vdiv(&ub->invBuf[0], &ub->cOne[0], &ub->tmpA[0], 8, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vmul(&ub->x0[0], &ub->x0[0], &ub->invBuf[0], 8, 1, 1, 1, 8, 8, 8);
    vmul(&ub->x1[0], &ub->x1[0], &ub->invBuf[0], 8, 1, 1, 1, 8, 8, 8);
    vmul(&ub->x2[0], &ub->x2[0], &ub->invBuf[0], 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ static inline void RnShortL3C2CheckNan(
    __ubuf__ RnShortL3C2Ub* ub, __gm__ float* gy, __gm__ float* gm, __gm__ float* gs,
    uint32_t nb, uint32_t nCh, uint32_t nEl, uint32_t nGrp, float epsVal)
{
    wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
    __ubuf__ uint64_t* f64 = reinterpret_cast<__ubuf__ uint64_t*>(&ub->mFinite[0]);
    uint64_t need = (nGrp >= 64u) ? ~0ULL : ((1ULL << nGrp) - 1ULL);
    uint64_t allOk = f64[0] & f64[1] & f64[2] & f64[3] & f64[4] & f64[5] & f64[6] & f64[7];
    if (__builtin_expect((allOk & need) != need, 0)) {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
        RnShortL3C2NanSlow(nb, epsVal);
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm(gm, &ub->meanOut[0], 0, 1, static_cast<uint16_t>(nCh >> 3), 0, 0);
        copy_ubuf_to_gm(gs, &ub->stdOut[0], 0, 1, static_cast<uint16_t>(nCh >> 3), 0, 0);
        copy_ubuf_to_gm(gy, &ub->yOut[0], 0, 1, static_cast<uint16_t>(nEl >> 3), 0, 0);
    }
}

__aicore__ static inline void RnRunShortL3C2(
    GM_ADDR xGm, GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm, uint64_t workPack, float epsVal)
{
    uint32_t wid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    uint32_t totalW = static_cast<uint32_t>(workPack & 0xFFFFULL);
    if (wid >= totalW) {
        return;
    }
    uint32_t baseC = static_cast<uint32_t>((workPack >> 16) & 0xFFFFULL);
    uint32_t remC = static_cast<uint32_t>((workPack >> 32) & 0xFFFFULL);
    uint32_t cStart = wid * baseC + ((wid < remC) ? wid : remC);
    uint32_t cCnt = baseC + ((wid < remC) ? 1u : 0u);
    if (cCnt == 0u) {
        return;
    }
    uint32_t b0 = cStart << 4;
    uint32_t nb = cCnt << 4;
    uint32_t nCh = nb * 2u;
    uint32_t nEl = nb * 6u;
    uint32_t nGrp = nb >> 2;
    uint8_t nT = static_cast<uint8_t>((nGrp + 15u) >> 4);

    __ubuf__ RnShortL3C2Ub* const ub = reinterpret_cast<__ubuf__ RnShortL3C2Ub*>(0u);
    __gm__ float* const gx = reinterpret_cast<__gm__ float*>(xGm) + static_cast<uint64_t>(b0) * 6u;
    __gm__ float* const gy = reinterpret_cast<__gm__ float*>(yGm) + static_cast<uint64_t>(b0) * 6u;
    __gm__ float* const gm = reinterpret_cast<__gm__ float*>(meanGm) + static_cast<uint64_t>(b0) * 2u;
    __gm__ float* const gs = reinterpret_cast<__gm__ float*>(stdGm) + static_cast<uint64_t>(b0) * 2u;

    copy_gm_to_ubuf(&ub->xIn[0], gx, 0, 1, static_cast<uint16_t>(nEl >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    float oneVal = 1.0f;
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vector_dup(&ub->cOne[0], oneVal, 1, 1, 1, 8, 8);
    RnShortL3C2UnpackX(ub, nT);
    RnShortL3C2VecMean(ub, gm, nCh, nT);
    RnShortL3C2VecStdScale(ub, gs, nCh, nT, epsVal);
    RnShortL3C2RepackY(ub, nT);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(gy, &ub->yOut[0], 0, 1, static_cast<uint16_t>(nEl >> 3), 0, 0);
    RnShortL3C2CheckNan(ub, gy, gm, gs, nb, nCh, nEl, nGrp, epsVal);
}

#endif

}

#endif
