/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace NsDirectTile {

__aicore__ inline void TileDSGatherNoPwl(uint64_t ubBase, const DsQueue* q, int32_t N, int32_t N_pad, uint32_t strP)
{
    __ubuf__ uint32_t* pJ = UbPtr<uint32_t>(ubBase, WsOff(6));
    __ubuf__ float* pwhIBase = UbPtr<float>(ubBase, WsOff(7));
    __ubuf__ float* pwhJBase = UbPtr<float>(ubBase, WsOff(13));
    __ubuf__ float* ubPwh = UbPtr<float>(ubBase, OFF_PWH);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(N));
    for (int32_t di = 0; di < q->nDS; ++di) {
        uint32_t r = q->rows[di], off = q->off[di];
        __ubuf__ uint32_t* fm = UbPtr<uint32_t>(ubBase, OFF_FINAL_MASK + r * 32U);
        CompactB32(pJ + off, UbPtr<void>(ubBase, OFF_IDX_RAMP), fm);
        CompactB32(pwhJBase + off, ubPwh, fm);
        CompactB32(pwhJBase + strP + off, ubPwh + N_pad, fm);
        CompactB32(pwhJBase + 2U * strP + off, ubPwh + 2 * N_pad, fm);
    }
    uint32_t prevMa = 0U;
    __ubuf__ float* bPwh0 = UbPtr<float>(ubBase, OFF_BRCB_PWH);
    __ubuf__ float* bPwh1 = UbPtr<float>(ubBase, OFF_BRCB_PWH + BRCB_AXIS_BYTES);
    __ubuf__ float* bPwh2 = UbPtr<float>(ubBase, OFF_BRCB_PWH + 2U * BRCB_AXIS_BYTES);
    for (int32_t di = 0; di < q->nDS; ++di) {
        uint32_t ma = q->ma[di];
        if (ma != prevMa) { set_vector_mask(0ULL, static_cast<uint64_t>(ma)); prevMa = ma; }
        uint32_t rel8 = (static_cast<uint32_t>(q->globalI[di]) - q->brcbBase) * 8U;
        uint32_t off = q->off[di];
        vadds(pwhIBase + off, bPwh0 + rel8, 0.0f, 1U, 1U, 0U, 8U, 0U);
        vadds(pwhIBase + strP + off, bPwh1 + rel8, 0.0f, 1U, 1U, 0U, 8U, 0U);
        vadds(pwhIBase + 2U * strP + off, bPwh2 + rel8, 0.0f, 1U, 1U, 0U, 8U, 0U);
    }
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
}

__aicore__ inline void TileDSGatherPwl(uint64_t ubBase, const DsQueue* q, int32_t N, int32_t N_pad, uint32_t strP)
{
    __ubuf__ uint32_t* pJ = UbPtr<uint32_t>(ubBase, WsOff(6));
    __ubuf__ float* pwhIBase = UbPtr<float>(ubBase, WsOff(7));
    __ubuf__ float* pwlIBase = UbPtr<float>(ubBase, WsOff(10));
    __ubuf__ float* pwhJBase = UbPtr<float>(ubBase, WsOff(13));
    __ubuf__ float* pwlJBase = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ float* ubPwh = UbPtr<float>(ubBase, OFF_PWH);
    __ubuf__ float* ubPwl = UbPtr<float>(ubBase, OFF_PWL);
    for (int a = 0; a < 3; ++a) {
        vbrcb(UbPtr<uint32_t>(ubBase, WsOff(26) + static_cast<uint32_t>(a) * BRCB_AXIS_BYTES),
              reinterpret_cast<__ubuf__ uint32_t*>(ubPwl + a * N_pad + q->brcbBase), 1U, 8U, q->brcbReps);
    }
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(N));
    for (int32_t di = 0; di < q->nDS; ++di) {
        uint32_t r = q->rows[di], off = q->off[di];
        __ubuf__ uint32_t* fm = UbPtr<uint32_t>(ubBase, OFF_FINAL_MASK + r * 32U);
        CompactB32(pJ + off, UbPtr<void>(ubBase, OFF_IDX_RAMP), fm);
        for (int a = 0; a < 3; ++a) {
            uint32_t sOff = static_cast<uint32_t>(a * N_pad), dOff = static_cast<uint32_t>(a) * strP + off;
            CompactB32(pwhJBase + dOff, ubPwh + sOff, fm);
            CompactB32(pwlJBase + dOff, ubPwl + sOff, fm);
        }
    }
    uint32_t prevMa = 0U;
    for (int32_t di = 0; di < q->nDS; ++di) {
        uint32_t ma = q->ma[di];
        if (ma != prevMa) { set_vector_mask(0ULL, static_cast<uint64_t>(ma)); prevMa = ma; }
        uint32_t rel8 = (static_cast<uint32_t>(q->globalI[di]) - q->brcbBase) * 8U, off = q->off[di];
        for (int a = 0; a < 3; ++a) {
            uint32_t dOff = static_cast<uint32_t>(a) * strP + off;
            __ubuf__ float* bPwh = UbPtr<float>(ubBase, OFF_BRCB_PWH + static_cast<uint32_t>(a) * BRCB_AXIS_BYTES);
            __ubuf__ float* bPwl = UbPtr<float>(ubBase, WsOff(26) + static_cast<uint32_t>(a) * BRCB_AXIS_BYTES);
            vadds(pwhIBase + dOff, bPwh + rel8, 0.0f, 1U, 1U, 0U, 8U, 0U);
            vadds(pwlIBase + dOff, bPwl + rel8, 0.0f, 1U, 1U, 0U, 8U, 0U);
        }
    }
    set_mask_norm(); set_vector_mask(~0ULL, ~0ULL); pipe_barrier(PIPE_V);
}

__aicore__ inline void TileDSOrthoWrap(uint64_t ubBase, BoxMeta& meta, uint32_t strP, uint8_t repP, uint8_t rep3P)
{
    __ubuf__ float* dvh = UbPtr<float>(ubBase, WsOff(0)), *dvl = UbPtr<float>(ubBase, WsOff(3));
    __ubuf__ float* pwhI = UbPtr<float>(ubBase, WsOff(7)), *pwlI = UbPtr<float>(ubBase, WsOff(10));
    __ubuf__ float* pwhJ = UbPtr<float>(ubBase, WsOff(13)), *pwlJ = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ float* kw = UbPtr<float>(ubBase, WsOff(19)), *t3 = UbPtr<float>(ubBase, WsOff(22));
    __ubuf__ float* shO = UbPtr<float>(ubBase, WsOff(25));

    vsub(dvh, pwhI, pwhJ, rep3P, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pwlI, dvh, pwhI, rep3P, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(kw, dvh, meta.inv32[0], repP, 1U, 1U, 8U, 8U);
    vmuls(kw + strP, dvh + strP, meta.inv32[4], repP, 1U, 1U, 8U, 8U);
    vmuls(kw + 2U * strP, dvh + 2U * strP, meta.inv32[8], repP, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pwlJ, dvh, pwlI, rep3P, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(dvl, pwhJ, pwlI, rep3P, 1U, 1U, 1U, 8U, 8U, 8U);
    vconv_f322f32r(kw, kw, rep3P, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pwlI, pwhI, pwlJ, rep3P, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(shO, kw, meta.B[0], repP, 1U, 1U, 8U, 8U);
    vmuls(shO + strP, kw + strP, meta.B[4], repP, 1U, 1U, 8U, 8U);
    vmuls(shO + 2U * strP, kw + 2U * strP, meta.B[8], repP, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(dvl, pwlI, dvl, rep3P, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    if (!meta.pwlAllZero) {
        vadd(dvl, dvl, t3, rep3P, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    }
    VecTwoDiff(pwhI, pwlI, dvh, shO, pwhJ, pwlJ, rep3P);
    vadd(pwlI, pwlI, dvl, rep3P, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    VecFastTwoSum(dvh, dvl, pwhI, pwlI, rep3P);
}

__aicore__ inline void TileDSLowerTriPrepKw(
    uint64_t ubBase, BoxMeta& meta, uint32_t strP, uint8_t repP, uint8_t rep3P)
{
    __ubuf__ float* dvh = UbPtr<float>(ubBase, WsOff(0)), *dvl = UbPtr<float>(ubBase, WsOff(3));
    __ubuf__ float* pwhI = UbPtr<float>(ubBase, WsOff(7)), *pwlI = UbPtr<float>(ubBase, WsOff(10));
    __ubuf__ float* pwhJ = UbPtr<float>(ubBase, WsOff(13)), *pwlJ = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ float* kw = UbPtr<float>(ubBase, WsOff(19)), *t3 = UbPtr<float>(ubBase, WsOff(22));
    __ubuf__ float* u0 = UbPtr<float>(ubBase, WsOff(25));
    __ubuf__ float* u1 = UbPtr<float>(ubBase, WsOff(26));
    __ubuf__ float* u2 = UbPtr<float>(ubBase, WsOff(27));
    __ubuf__ float* kw1 = kw + strP, *kw2 = kw + 2U * strP;
    __ubuf__ float* dph1 = dvh + strP, *dph2 = dvh + 2U * strP;

    vsub(dvh, pwhI, pwhJ, rep3P, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pwlI, dvh, pwhI, rep3P, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(kw, dvh, meta.inv32[0], repP, 1U, 1U, 8U, 8U);
    vmuls(u0, dph1, meta.inv32[3], repP, 1U, 1U, 8U, 8U);
    vmuls(u1, dph2, meta.inv32[6], repP, 1U, 1U, 8U, 8U);
    vmuls(kw1, dph1, meta.inv32[4], repP, 1U, 1U, 8U, 8U);
    vmuls(u2, dph2, meta.inv32[7], repP, 1U, 1U, 8U, 8U);
    vmuls(kw2, dph2, meta.inv32[8], repP, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pwlJ, dvh, pwlI, rep3P, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(dvl, pwhJ, pwlI, rep3P, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(kw, kw, u0, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(kw1, kw1, u2, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(pwlI, pwhI, pwlJ, rep3P, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(kw, kw, u1, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(dvl, pwlI, dvl, rep3P, 1U, 1U, 1U, 8U, 8U, 8U);
    vconv_f322f32r(kw, kw, rep3P, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    if (!meta.pwlAllZero) { vadd(dvl, dvl, t3, rep3P, 1U, 1U, 1U, 8U, 8U, 8U); }
    vmuls(UbPtr<float>(ubBase, WsOff(13)), kw, meta.B[0], repP, 1U, 1U, 8U, 8U);
    vmuls(UbPtr<float>(ubBase, WsOff(14)), kw1, meta.B[3], repP, 1U, 1U, 8U, 8U);
    vmuls(UbPtr<float>(ubBase, WsOff(15)), kw2, meta.B[6], repP, 1U, 1U, 8U, 8U);
    vmuls(UbPtr<float>(ubBase, WsOff(16)), kw1, meta.B[4], repP, 1U, 1U, 8U, 8U);
    vmuls(UbPtr<float>(ubBase, WsOff(17)), kw2, meta.B[7], repP, 1U, 1U, 8U, 8U);
    vmuls(UbPtr<float>(ubBase, WsOff(18)), kw2, meta.B[8], repP, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void TileDSLowerTriCombineErr(uint64_t ubBase, uint8_t repP)
{
    __ubuf__ float* dph0 = UbPtr<float>(ubBase, WsOff(0)), *dph1 = dph0 + static_cast<uint32_t>(repP) * 64U;
    __ubuf__ float* dph2 = dph1 + static_cast<uint32_t>(repP) * 64U;
    __ubuf__ float* u0h = UbPtr<float>(ubBase, WsOff(7)), *u1h = UbPtr<float>(ubBase, WsOff(8));
    __ubuf__ float* u2h = UbPtr<float>(ubBase, WsOff(9)), *u0l = UbPtr<float>(ubBase, WsOff(10));
    __ubuf__ float* u1l = UbPtr<float>(ubBase, WsOff(11)), *u2l = UbPtr<float>(ubBase, WsOff(12));
    __ubuf__ float* q00 = UbPtr<float>(ubBase, WsOff(13)), *q10 = UbPtr<float>(ubBase, WsOff(14));
    __ubuf__ float* q20 = UbPtr<float>(ubBase, WsOff(15)), *q11 = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ float* q22 = UbPtr<float>(ubBase, WsOff(18)), *a3 = UbPtr<float>(ubBase, WsOff(19));
    __ubuf__ float* b3 = UbPtr<float>(ubBase, WsOff(20)), *b2 = UbPtr<float>(ubBase, WsOff(21));
    __ubuf__ float* a0 = UbPtr<float>(ubBase, WsOff(22)), *b0 = UbPtr<float>(ubBase, WsOff(23));
    __ubuf__ float* v0h = UbPtr<float>(ubBase, WsOff(24)), *v0l = UbPtr<float>(ubBase, WsOff(25));
    __ubuf__ float* a1 = UbPtr<float>(ubBase, WsOff(26)), *b1 = UbPtr<float>(ubBase, WsOff(27));
    __ubuf__ float* a2 = UbPtr<float>(ubBase, WsOff(28));
    vsub(b0, u0h, a0, repP, 1U, 1U, 1U, 8U, 8U, 8U); vadd(u0l, q00, a0, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(b1, v0h, a1, repP, 1U, 1U, 1U, 8U, 8U, 8U); vsub(v0l, q20, a1, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(b2, u1h, a2, repP, 1U, 1U, 1U, 8U, 8U, 8U); vadd(u1l, q11, a2, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(b3, u2h, a3, repP, 1U, 1U, 1U, 8U, 8U, 8U); vadd(u2l, q22, a3, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vsub(a0, dph0, b0, repP, 1U, 1U, 1U, 8U, 8U, 8U); vsub(a1, q10, b1, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(a2, dph1, b2, repP, 1U, 1U, 1U, 8U, 8U, 8U); vsub(a3, dph2, b3, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void TileDSLowerTriCombine(uint64_t ubBase, uint32_t strP, uint8_t repP)
{
    __ubuf__ float* dph0 = UbPtr<float>(ubBase, WsOff(0)), *dph1 = dph0 + strP, *dph2 = dph0 + 2U * strP;
    __ubuf__ float* dpl0 = UbPtr<float>(ubBase, WsOff(3)), *dpl1 = dpl0 + strP, *dpl2 = dpl0 + 2U * strP;
    __ubuf__ float* u0h = UbPtr<float>(ubBase, WsOff(7)), *u1h = UbPtr<float>(ubBase, WsOff(8));
    __ubuf__ float* u2h = UbPtr<float>(ubBase, WsOff(9)), *u0l = UbPtr<float>(ubBase, WsOff(10));
    __ubuf__ float* u1l = UbPtr<float>(ubBase, WsOff(11)), *u2l = UbPtr<float>(ubBase, WsOff(12));
    __ubuf__ float* q00 = UbPtr<float>(ubBase, WsOff(13)), *q10 = UbPtr<float>(ubBase, WsOff(14));
    __ubuf__ float* q20 = UbPtr<float>(ubBase, WsOff(15)), *q11 = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ float* q21 = UbPtr<float>(ubBase, WsOff(17)), *q22 = UbPtr<float>(ubBase, WsOff(18));
    __ubuf__ float* a3 = UbPtr<float>(ubBase, WsOff(19)), *a0 = UbPtr<float>(ubBase, WsOff(22));
    __ubuf__ float* v0h = UbPtr<float>(ubBase, WsOff(24)), *v0l = UbPtr<float>(ubBase, WsOff(25));
    __ubuf__ float* a1 = UbPtr<float>(ubBase, WsOff(26)), *a2 = UbPtr<float>(ubBase, WsOff(28));
    vsub(u0h, dph0, q00, repP, 1U, 1U, 1U, 8U, 8U, 8U); vadd(v0h, q10, q20, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(u1h, dph1, q11, repP, 1U, 1U, 1U, 8U, 8U, 8U); vsub(u2h, dph2, q22, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vsub(a0, u0h, dph0, repP, 1U, 1U, 1U, 8U, 8U, 8U); vsub(a1, v0h, q10, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(a2, u1h, dph1, repP, 1U, 1U, 1U, 8U, 8U, 8U); vsub(a3, u2h, dph2, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    TileDSLowerTriCombineErr(ubBase, repP);
    vsub(u0l, a0, u0l, repP, 1U, 1U, 1U, 8U, 8U, 8U); vadd(v0l, a1, v0l, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(u1l, a2, u1l, repP, 1U, 1U, 1U, 8U, 8U, 8U); vsub(u2l, a3, u2l, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadd(u0l, u0l, dpl0, repP, 1U, 1U, 1U, 8U, 8U, 8U); vadd(u1l, u1l, dpl1, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(u2l, u2l, dpl2, repP, 1U, 1U, 1U, 8U, 8U, 8U); vsub(a0, u0h, v0h, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(a2, u1h, q21, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void TileDSLowerTriFinish(uint64_t ubBase, uint32_t strP, uint8_t repP)
{
    __ubuf__ float* dph0 = UbPtr<float>(ubBase, WsOff(0));
    __ubuf__ float* dph1 = dph0 + strP, *dph2 = dph0 + 2U * strP;
    __ubuf__ float* dpl0 = UbPtr<float>(ubBase, WsOff(3));
    __ubuf__ float* dpl1 = dpl0 + strP, *dpl2 = dpl0 + 2U * strP;
    __ubuf__ float* u0h = UbPtr<float>(ubBase, WsOff(7)), *u1h = UbPtr<float>(ubBase, WsOff(8));
    __ubuf__ float* u2h = UbPtr<float>(ubBase, WsOff(9)), *u0l = UbPtr<float>(ubBase, WsOff(10));
    __ubuf__ float* u1l = UbPtr<float>(ubBase, WsOff(11)), *u2l = UbPtr<float>(ubBase, WsOff(12));
    __ubuf__ float* q21 = UbPtr<float>(ubBase, WsOff(17)), *a3 = UbPtr<float>(ubBase, WsOff(19));
    __ubuf__ float* b3 = UbPtr<float>(ubBase, WsOff(20)), *b2 = UbPtr<float>(ubBase, WsOff(21));
    __ubuf__ float* a0 = UbPtr<float>(ubBase, WsOff(22)), *b0 = UbPtr<float>(ubBase, WsOff(23));
    __ubuf__ float* v0h = UbPtr<float>(ubBase, WsOff(24)), *v0l = UbPtr<float>(ubBase, WsOff(25));
    __ubuf__ float* a1 = UbPtr<float>(ubBase, WsOff(26)), *b1 = UbPtr<float>(ubBase, WsOff(27));
    __ubuf__ float* a2 = UbPtr<float>(ubBase, WsOff(28));

    vsub(b0, a0, u0h, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(b2, a2, u1h, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(u0l, u0l, v0l, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(dph2, u2h, u2l, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(a1, a0, b0, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(b1, v0h, b0, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(a3, a2, b2, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(b3, q21, b2, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dpl2, dph2, u2h, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(b0, u0h, a1, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(b2, u1h, a3, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dpl2, u2l, dpl2, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(b0, b0, b1, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(b2, b2, b3, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(u0l, b0, u0l, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(u1l, b2, u1l, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(dph0, a0, u0l, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(dph1, a2, u1l, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(dpl0, dph0, a0, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dpl1, dph1, a2, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(dpl0, u0l, dpl0, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(dpl1, u1l, dpl1, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void TileDSGeneralWrap(uint64_t ubBase, BoxMeta& meta, uint32_t strP, uint8_t repP, uint8_t rep3P)
{
    __ubuf__ float* dvh = UbPtr<float>(ubBase, WsOff(0)), *dvl = UbPtr<float>(ubBase, WsOff(3));
    __ubuf__ float* pwhI = UbPtr<float>(ubBase, WsOff(7)), *pwlI = UbPtr<float>(ubBase, WsOff(10));
    __ubuf__ float* pwhJ = UbPtr<float>(ubBase, WsOff(13)), *pwlJ = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ float* kwBase = UbPtr<float>(ubBase, WsOff(19)), *t3 = UbPtr<float>(ubBase, WsOff(22));
    __ubuf__ float* dph[3] = {dvh, dvh + strP, dvh + 2U * strP};
    __ubuf__ float* dpl[3] = {dvl, dvl + strP, dvl + 2U * strP};
    __ubuf__ float* kw[3] = {kwBase, kwBase + strP, kwBase + 2U * strP};
    __ubuf__ float* shH[3] = {pwhJ, pwhJ + strP, pwhJ + 2U * strP};
    __ubuf__ float* shL[3] = {pwlJ, pwlJ + strP, pwlJ + 2U * strP};
    __ubuf__ float* q0 = UbPtr<float>(ubBase, WsOff(22)), *q1 = UbPtr<float>(ubBase, WsOff(23));
    __ubuf__ float* q2 = UbPtr<float>(ubBase, WsOff(24)), *th = UbPtr<float>(ubBase, WsOff(25));
    __ubuf__ float* tl = UbPtr<float>(ubBase, WsOff(26)), *s0 = UbPtr<float>(ubBase, WsOff(27));
    __ubuf__ float* s1 = UbPtr<float>(ubBase, WsOff(28));

    VecTwoDiff(dvh, dvl, pwhI, pwhJ, pwlI, pwlJ, rep3P);
    if (!meta.pwlAllZero) { vadd(dvl, dvl, t3, rep3P, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V); }
    VecMatMul3(kw, dph, q0, q1, q2, meta.inv32, false, false, repP);
    vconv_f322f32r(kwBase, kwBase, rep3P, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    for (int c = 0; c < 3; ++c) {
        vmuls(q0, kw[0], meta.B[0 * 3 + c], repP, 1U, 1U, 8U, 8U);
        vmuls(q1, kw[1], meta.B[1 * 3 + c], repP, 1U, 1U, 8U, 8U);
        vmuls(q2, kw[2], meta.B[2 * 3 + c], repP, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
        VecTwoSum(th, tl, q0, q1, s0, s1, repP);
        VecTwoSum(shH[c], q0, th, q2, s0, s1, repP);
        vadd(shL[c], tl, q0, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
        VecDSSubFast(pwhI + static_cast<uint32_t>(c) * strP, pwlI + static_cast<uint32_t>(c) * strP,
                     dph[c], dpl[c], shH[c], shL[c], q0, q1, q2, th, repP);
    }
    vadds(dvh, pwhI, 0.0f, rep3P, 1U, 1U, 8U, 8U);
    vadds(dvl, pwlI, 0.0f, rep3P, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
}

__aicore__ inline void TileDSBuildValidMask(uint64_t ubBase, const DsQueue* q, uint8_t repP)
{
    uint64_t vWords[20];
    for (uint32_t w = 0U; w < static_cast<uint32_t>(repP); ++w) { vWords[w] = 0ULL; }
    for (int32_t di = 0; di < q->nDS; ++di) {
        uint32_t rem = q->M[di], pos = q->off[di];
        while (rem > 0U) {
            uint32_t wIdx = pos >> 6U, bOff = pos & 63U;
            uint32_t take = 64U - bOff;
            if (take > rem) { take = rem; }
            uint64_t m = (take == 64U) ? ~0ULL : ((1ULL << take) - 1ULL);
            vWords[wIdx] |= (m << bOff);
            pos += take;
            rem -= take;
        }
    }
    __ubuf__ uint64_t* pVM = UbPtr<uint64_t>(ubBase, OFF_AUX_MASK2);
    for (uint32_t w = 0U; w < static_cast<uint32_t>(repP); ++w) { pVM[w] = vWords[w]; }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
}

__aicore__ inline void TileDSSqSumAndCompare(uint64_t ubBase, const DsQueue* q, BoxMeta& meta, uint32_t strP,
                                             uint8_t repP, uint8_t rep3P)
{
    __ubuf__ float* sqh = UbPtr<float>(ubBase, WsOff(7)), *sql = UbPtr<float>(ubBase, WsOff(10));
    __ubuf__ float* d2h = UbPtr<float>(ubBase, WsOff(0)), *d2l = UbPtr<float>(ubBase, WsOff(1));
    VecExactSqNoNorm(sqh, sql, d2h, UbPtr<float>(ubBase, WsOff(3)), UbPtr<float>(ubBase, WsOff(13)),
                     UbPtr<float>(ubBase, WsOff(16)), UbPtr<float>(ubBase, WsOff(19)),
                     UbPtr<float>(ubBase, WsOff(22)), UbPtr<float>(ubBase, WsOff(25)), rep3P);
    __ubuf__ float* s01 = UbPtr<float>(ubBase, WsOff(13)), *e01 = UbPtr<float>(ubBase, WsOff(14));
    __ubuf__ float* s012 = UbPtr<float>(ubBase, WsOff(15)), *e012 = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ float* lo01 = UbPtr<float>(ubBase, WsOff(17)), *hiT = UbPtr<float>(ubBase, WsOff(18));
    __ubuf__ float* loT = UbPtr<float>(ubBase, WsOff(19));

    vadd(lo01, sql, sql + strP, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vmax(hiT, sqh, sqh + strP, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vmin(loT, sqh, sqh + strP, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    VecFastTwoSum(s01, e01, hiT, loT, repP);
    vadd(lo01, lo01, e01, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vmax(hiT, s01, sqh + 2U * strP, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vmin(loT, s01, sqh + 2U * strP, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(lo01, lo01, sql + 2U * strP, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    VecFastTwoSum(s012, e012, hiT, loT, repP);
    vadd(lo01, lo01, e012, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    VecFastTwoSum(d2h, d2l, s012, lo01, repP);
    (void)q; (void)meta;
}

__aicore__ inline void TileDSApplyValidAndSelect(
    uint64_t ubBase, const DsQueue* q, __ubuf__ float* s0, __ubuf__ float* negD32,
    __ubuf__ float* negS0_2x, __ubuf__ float* stA, uint8_t repP)
{
    TileDSBuildValidMask(ubBase, q, repP);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    vand(UbPtr<uint16_t>(ubBase, OFF_AUX_MASK), UbPtr<uint16_t>(ubBase, OFF_AUX_MASK),
         UbPtr<uint16_t>(ubBase, OFF_AUX_MASK2), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vdiv(stA, stA, negS0_2x, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    set_cmpmask(UbPtr<float>(ubBase, OFF_CONST_M1)); pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    __ubuf__ uint8_t* pMk = UbPtr<uint8_t>(ubBase, OFF_AUX_MASK);
    __ubuf__ uint32_t* pJ = UbPtr<uint32_t>(ubBase, WsOff(6));
    vsub(negD32, stA, s0, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsel(reinterpret_cast<__ubuf__ float*>(pJ), reinterpret_cast<__ubuf__ float*>(pJ),
         pMk, repP, 1U, 1U, 1U, 8U, 8U, 8U, 1U);
    set_cmpmask(UbPtr<float>(ubBase, OFF_CONST_NINF)); pipe_barrier(PIPE_V);
    vsel(negD32, negD32, pMk, repP, 1U, 1U, 1U, 8U, 8U, 8U, 1U); pipe_barrier(PIPE_V);
}

__aicore__ inline void TileDSNewtonCompare(uint64_t ubBase, const DsQueue* q, BoxMeta& meta, uint8_t repP)
{
    __ubuf__ float* d2h = UbPtr<float>(ubBase, WsOff(0)), *d2l = UbPtr<float>(ubBase, WsOff(1));
    __ubuf__ float* s0 = UbPtr<float>(ubBase, WsOff(2)), *negD32 = UbPtr<float>(ubBase, WsOff(3));
    __ubuf__ float* s0_1 = UbPtr<float>(ubBase, WsOff(4)), *s0_2 = UbPtr<float>(ubBase, WsOff(5));
    __ubuf__ float* c_rc = UbPtr<float>(ubBase, WsOff(7)), *c_s = UbPtr<float>(ubBase, WsOff(8));
    __ubuf__ float* c_v = UbPtr<float>(ubBase, WsOff(9)), *c_t1 = UbPtr<float>(ubBase, WsOff(10));
    __ubuf__ float* c_e = UbPtr<float>(ubBase, WsOff(11)), *c_dl = UbPtr<float>(ubBase, WsOff(12));
    __ubuf__ float* p0h = UbPtr<float>(ubBase, WsOff(13)), *p0l = UbPtr<float>(ubBase, WsOff(14));
    __ubuf__ float* negS0_2x = UbPtr<float>(ubBase, WsOff(15)), *stA = UbPtr<float>(ubBase, WsOff(16));
    __ubuf__ float* stB = UbPtr<float>(ubBase, WsOff(17)), *stC = UbPtr<float>(ubBase, WsOff(18));
    float rc2Hi = meta.rc2_hi, negRc2Lo = -meta.rc2_lo;
    vsqrt(s0, d2h, repP, 1U, 1U, 8U, 8U); vector_dup(c_rc, rc2Hi, repP, 1U, 1U, 8U, 8U);
    vadds(c_dl, d2l, negRc2Lo, repP, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vmuls(stA, s0, 4097.0f, repP, 1U, 1U, 8U, 8U); vmaxs(negS0_2x, s0, 1e-30f, repP, 1U, 1U, 8U, 8U);
    vsub(c_s, d2h, c_rc, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(s0_2, stA, s0, repP, 1U, 1U, 1U, 8U, 8U, 8U); vmuls(negS0_2x, negS0_2x, -2.0f, repP, 1U, 1U, 8U, 8U);
    vsub(c_v, c_s, d2h, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(s0_1, stA, s0_2, repP, 1U, 1U, 1U, 8U, 8U, 8U); vsub(c_t1, c_s, c_v, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(c_e, c_rc, c_v, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(s0_2, s0, s0_1, repP, 1U, 1U, 1U, 8U, 8U, 8U); vsub(c_v, d2h, c_t1, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(p0h, s0, s0, repP, 1U, 1U, 1U, 8U, 8U, 8U); vmul(p0l, s0_1, s0_1, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(stA, s0_1, s0_2, repP, 1U, 1U, 1U, 8U, 8U, 8U); vmul(stB, s0_2, s0_2, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vsub(c_e, c_v, c_e, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(p0l, p0l, p0h, repP, 1U, 1U, 1U, 8U, 8U, 8U); vmuls(stA, stA, 2.0f, repP, 1U, 1U, 8U, 8U);
    vsub(stC, d2h, p0h, repP, 1U, 1U, 1U, 8U, 8U, 8U); vadd(c_e, c_e, c_dl, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadd(p0l, p0l, stA, repP, 1U, 1U, 1U, 8U, 8U, 8U); vadd(stC, stC, d2l, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(c_s, c_s, c_e, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    vadd(p0l, p0l, stB, repP, 1U, 1U, 1U, 8U, 8U, 8U);
    vcmpvs_lt(UbPtr<uint8_t>(ubBase, OFF_AUX_MASK), c_s, 0.0f, repP, 1U, 1U, 8U, 8U); pipe_barrier(PIPE_V);
    vsub(stA, stC, p0l, repP, 1U, 1U, 1U, 8U, 8U, 8U); pipe_barrier(PIPE_V);
    TileDSApplyValidAndSelect(ubBase, q, s0, negD32, negS0_2x, stA, repP);
}

static __aicore__ __attribute__((noinline)) void FlushDirectDS48(
    const AscendC::LocalTensor<uint8_t>& root, uint64_t ubBase, const DsQueue* q,
    int32_t N, int32_t N_pad, uint32_t K, uint32_t K_ub, BoxMeta* pMeta)
{
    if (q->nDS <= 0) { return; }
    BoxMeta& meta = *pMeta;
    const uint8_t repP = static_cast<uint8_t>((q->totalDS + 63U) >> 6U);
    const uint8_t rep3P = static_cast<uint8_t>(repP * 3U);
    const uint32_t strP = static_cast<uint32_t>(repP) * 64U;
    if (meta.pwlAllZero) {
        TileDSGatherNoPwl(ubBase, q, N, N_pad, strP);
    } else {
        TileDSGatherPwl(ubBase, q, N, N_pad, strP);
        vsub(UbPtr<float>(ubBase, WsOff(22)), UbPtr<float>(ubBase, WsOff(10)),
             UbPtr<float>(ubBase, WsOff(16)), rep3P, 1U, 1U, 1U, 8U, 8U, 8U);
    }
    if (meta.noWrap) {
        VecTwoDiff(UbPtr<float>(ubBase, WsOff(0)), UbPtr<float>(ubBase, WsOff(3)),
                   UbPtr<float>(ubBase, WsOff(7)), UbPtr<float>(ubBase, WsOff(13)),
                   UbPtr<float>(ubBase, WsOff(10)), UbPtr<float>(ubBase, WsOff(16)), rep3P);
    } else if (meta.isOrtho) {
        TileDSOrthoWrap(ubBase, meta, strP, repP, rep3P);
    } else if (meta.isUpperZero) {
        TileDSLowerTriPrepKw(ubBase, meta, strP, repP, rep3P);
        TileDSLowerTriCombine(ubBase, strP, repP);
        TileDSLowerTriFinish(ubBase, strP, repP);
    } else {
        TileDSGeneralWrap(ubBase, meta, strP, repP, rep3P);
    }
    TileDSSqSumAndCompare(ubBase, q, meta, strP, repP, rep3P);
    TileDSNewtonCompare(ubBase, q, meta, repP);
    SortAndExtractDS(root, ubBase, q, K, K_ub);
}

} // namespace NsDirectTile
