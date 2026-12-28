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

#include "kunit_rb_types.h"

namespace qiji_rb_eval {

#ifdef __DAV_C220_VEC__

struct RbEstrinLeaf3Bufs {
    __ubuf__ float* u0;
    __ubuf__ float* tBuf;
    __ubuf__ float* dBuf;
    __ubuf__ int32_t* idxBuf;
    __ubuf__ uint8_t* maskBuf;
    __ubuf__ float* rBuf;
    __ubuf__ float* qBuf;
    __ubuf__ float* s2Buf;
    __ubuf__ float* sBuf;
    __ubuf__ float* hmBuf;
    __ubuf__ float* gBuf;
    __ubuf__ float* envB;
    __ubuf__ float* q2Buf;
};

struct RbEstrinLeaf4Bufs {
    __ubuf__ float* u0;
    __ubuf__ float* tBuf;
    __ubuf__ float* dBuf;
    __ubuf__ int32_t* idxBuf;
    __ubuf__ uint8_t* maskBuf;
    __ubuf__ float* rBuf;
    __ubuf__ float* qBuf;
    __ubuf__ float* s2Buf;
    __ubuf__ float* h4Buf;
    __ubuf__ float* sBuf;
    __ubuf__ float* hmBuf;
    __ubuf__ float* gmBuf;
    __ubuf__ float* gBuf;
    __ubuf__ float* envB;
    __ubuf__ float* g4Buf;
};

struct RbGeneralDeg4Bufs {
    __ubuf__ float* u0;
    __ubuf__ float* tBuf;
    __ubuf__ float* dBuf;
    __ubuf__ int32_t* idxBuf;
    __ubuf__ uint8_t* maskBuf;
    __ubuf__ float* rBuf;
    __ubuf__ float* qBuf;
    __ubuf__ float* sBuf;
    __ubuf__ float* s2Buf;
    __ubuf__ float* hmBuf;
    __ubuf__ float* gmBuf;
    __ubuf__ float* envA;
    __ubuf__ float* envB;
};

__aicore__ __attribute__((always_inline)) inline void SetRbMaskFull()
{
    set_mask_norm();
    set_vector_mask(static_cast<uint64_t>(-1), static_cast<uint64_t>(-1));
}

__aicore__ __attribute__((always_inline)) inline void SetRbMaskLowN(uint32_t n)
{
    set_mask_norm();
    if (n >= 64U) {
        set_vector_mask(0ULL, static_cast<uint64_t>(-1));
    } else {
        set_vector_mask(0ULL, (1ULL << n) - 1ULL);
    }
}

__aicore__ __attribute__((always_inline)) inline void InitRbZeroCmpMask(__ubuf__ float* zero32B)
{
    float zeroVal = 0.0f;
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    vector_dup(zero32B, zeroVal, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(zero32B);
    SetRbMaskFull();
    pipe_barrier(PIPE_V);
}

template <bool HAVE_EQ_MASK>
__aicore__ __attribute__((always_inline)) inline void PrepRbLeafClampAndSq(
    __ubuf__ float* dBuf,
    __ubuf__ int32_t* idxBuf,
    __ubuf__ uint8_t* maskBuf,
    __ubuf__ float* rBuf,
    __ubuf__ float* qBuf,
    __ubuf__ float* sBuf,
    __ubuf__ float* q2Out,
    float rMin,
    float rc,
    uint8_t rep)
{
    float vRMin = rMin;
    float vRc = rc;
    float negRc = -rc;
    float negRMin = -rMin;
    int32_t emptySlot = -1;
    vmaxs(rBuf, dBuf, vRMin, rep, 1, 1, 8, 8);
    if constexpr (!HAVE_EQ_MASK) {
        vcmpvs_eq(maskBuf, idxBuf, emptySlot, rep, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vmins(rBuf, rBuf, vRc, rep, 1, 1, 8, 8);
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(maskBuf),
         reinterpret_cast<__ubuf__ uint16_t*>(maskBuf), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(qBuf, rBuf, negRc, rep, 1, 1, 8, 8);
    vadds(rBuf, rBuf, negRMin, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(sBuf, rBuf, rBuf, rep, 1, 1, 1, 8, 8, 8);
    vmul(q2Out, qBuf, qBuf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <bool NEED_T>
__aicore__ __attribute__((always_inline)) inline void FinishRbEstrinLeaf3(
    const RbEstrinLeaf3Bufs& b,
    float cG2,
    uint8_t rep)
{
    float negTwoVal = -2.0f;
    vsel(b.envB, b.envB, b.maskBuf, rep, 1, 1, 1, 8, 8, 8, 1);
    vmla(b.tBuf, b.hmBuf, b.s2Buf, rep, 1, 1, 1, 8, 8, 8);
    vaxpy(b.gBuf, b.s2Buf, cG2, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(b.u0, b.envB, b.gBuf, rep, 1, 1, 1, 8, 8, 8);
    if constexpr (NEED_T) {
        vmul(b.hmBuf, b.tBuf, b.tBuf, rep, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);

    vmul(b.u0, b.u0, b.tBuf, rep, 1, 1, 1, 8, 8, 8);
    if constexpr (NEED_T) {
        vadds(b.tBuf, b.hmBuf, negTwoVal, rep, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <bool NEED_T, bool HAVE_EQ_MASK = false>
__aicore__ __attribute__((always_inline)) inline void ComputeRbEstrinLeaf3(
    const RbEstrinLeaf3Bufs& b,
    float rMin,
    float rc,
    const RbPoly3Coeff& c,
    int32_t envOrder,
    uint8_t rep)
{
    PrepRbLeafClampAndSq<HAVE_EQ_MASK>(
        b.dBuf, b.idxBuf, b.maskBuf, b.rBuf, b.qBuf, b.sBuf, b.q2Buf, rMin, rc, rep);

    float cH1 = c.h1;
    float cH2 = c.h2;
    float cH3 = c.h3;
    float cG0 = c.g0;
    float cG1 = c.g1;
    float cG2 = c.g2;
    float twoVal = 2.0f;

    vmul(b.envB, b.q2Buf, b.q2Buf, rep, 1, 1, 1, 8, 8, 8);
    vmul(b.s2Buf, b.sBuf, b.sBuf, rep, 1, 1, 1, 8, 8, 8);
    vmuls(b.tBuf, b.sBuf, cH1, rep, 1, 1, 8, 8);
    vmuls(b.gBuf, b.sBuf, cG1, rep, 1, 1, 8, 8);
    vmuls(b.hmBuf, b.sBuf, cH3, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    if (envOrder == 5) {
        vmul(b.envB, b.envB, b.qBuf, rep, 1, 1, 1, 8, 8, 8);
    }
    vadds(b.tBuf, b.tBuf, twoVal, rep, 1, 1, 8, 8);
    vadds(b.gBuf, b.gBuf, cG0, rep, 1, 1, 8, 8);
    vadds(b.hmBuf, b.hmBuf, cH2, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    FinishRbEstrinLeaf3<NEED_T>(b, cG2, rep);
}

__aicore__ __attribute__((always_inline)) inline void EvalRbEstrinLeaf4Terms(
    const RbEstrinLeaf4Bufs& b,
    const RbPoly4Coeff& c,
    int32_t envOrder,
    uint8_t rep)
{
    float cH1 = c.h1;
    float cH2 = c.h2;
    float cH3 = c.h3;
    float cH4 = c.h4;
    float cG0 = c.g0;
    float cG1 = c.g1;
    float cG2 = c.g2;
    float cG3 = c.g3;
    float cG4 = c.g4;
    float twoVal = 2.0f;

    vmul(b.envB, b.envB, b.envB, rep, 1, 1, 1, 8, 8, 8);
    vmul(b.s2Buf, b.sBuf, b.sBuf, rep, 1, 1, 1, 8, 8, 8);
    vmuls(b.tBuf, b.sBuf, cH1, rep, 1, 1, 8, 8);
    vmuls(b.gBuf, b.sBuf, cG1, rep, 1, 1, 8, 8);
    vmuls(b.hmBuf, b.sBuf, cH3, rep, 1, 1, 8, 8);
    vmuls(b.gmBuf, b.sBuf, cG3, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    if (envOrder == 5) {
        vmul(b.envB, b.envB, b.qBuf, rep, 1, 1, 1, 8, 8, 8);
    }
    vadds(b.tBuf, b.tBuf, twoVal, rep, 1, 1, 8, 8);
    vadds(b.gBuf, b.gBuf, cG0, rep, 1, 1, 8, 8);
    vadds(b.hmBuf, b.hmBuf, cH2, rep, 1, 1, 8, 8);
    vadds(b.gmBuf, b.gmBuf, cG2, rep, 1, 1, 8, 8);
    vmuls(b.h4Buf, b.s2Buf, cH4, rep, 1, 1, 8, 8);
    vmuls(b.g4Buf, b.s2Buf, cG4, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void ComputeRbEstrinLeaf4(
    const RbEstrinLeaf4Bufs& b,
    float rMin,
    float rc,
    const RbPoly4Coeff& c,
    int32_t envOrder,
    uint8_t rep)
{
    PrepRbLeafClampAndSq<false>(
        b.dBuf, b.idxBuf, b.maskBuf, b.rBuf, b.qBuf, b.sBuf, b.envB, rMin, rc, rep);
    EvalRbEstrinLeaf4Terms(b, c, envOrder, rep);

    float negTwoVal = -2.0f;
    vsel(b.envB, b.envB, b.maskBuf, rep, 1, 1, 1, 8, 8, 8, 1);
    vadd(b.hmBuf, b.hmBuf, b.h4Buf, rep, 1, 1, 1, 8, 8, 8);
    vadd(b.gmBuf, b.gmBuf, b.g4Buf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmla(b.tBuf, b.hmBuf, b.s2Buf, rep, 1, 1, 1, 8, 8, 8);
    vmla(b.gBuf, b.gmBuf, b.s2Buf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(b.u0, b.envB, b.gBuf, rep, 1, 1, 1, 8, 8, 8);
    vmul(b.hmBuf, b.tBuf, b.tBuf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(b.u0, b.u0, b.tBuf, rep, 1, 1, 1, 8, 8, 8);
    vadds(b.tBuf, b.hmBuf, negTwoVal, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void PrepRbGeneralNormalized(
    const RbGeneralDeg4Bufs& b,
    float rMin,
    float rc,
    float invSpan,
    uint8_t rep)
{
    float vRMin = rMin;
    float vRc = rc;
    float negRMin = -rMin;
    float vInvSpan = invSpan;
    float negOne = -1.0f;
    int32_t emptySlot = -1;

    vmaxs(b.rBuf, b.dBuf, vRMin, rep, 1, 1, 8, 8);
    vcmpvs_eq(b.maskBuf, b.idxBuf, emptySlot, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmins(b.rBuf, b.rBuf, vRc, rep, 1, 1, 8, 8);
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(b.maskBuf),
         reinterpret_cast<__ubuf__ uint16_t*>(b.maskBuf), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(b.rBuf, b.rBuf, negRMin, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmuls(b.rBuf, b.rBuf, vInvSpan, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(b.qBuf, b.rBuf, negOne, rep, 1, 1, 8, 8);
    vmul(b.sBuf, b.rBuf, b.rBuf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void EvalRbGeneralPolyStage(
    const RbGeneralDeg4Bufs& b,
    uint8_t rep)
{
    float cH1 = kRbDeg4H1;
    float cH2 = kRbDeg4H2;
    float cH3 = kRbDeg4H3;
    float cH4 = kRbDeg4H4;
    float cG1 = kRbDeg4G1;
    float cG2 = kRbDeg4G2;
    float cG3 = kRbDeg4G3;
    float cG4 = kRbDeg4G4;
    float oneVal = 1.0f;
    float twoVal = 2.0f;

    vmul(b.envA, b.qBuf, b.qBuf, rep, 1, 1, 1, 8, 8, 8);
    vmul(b.s2Buf, b.sBuf, b.sBuf, rep, 1, 1, 1, 8, 8, 8);
    vmuls(b.tBuf, b.sBuf, cH1, rep, 1, 1, 8, 8);
    vmuls(b.u0, b.sBuf, cG1, rep, 1, 1, 8, 8);
    vmuls(b.hmBuf, b.sBuf, cH3, rep, 1, 1, 8, 8);
    vmuls(b.gmBuf, b.sBuf, cG3, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(b.envA, b.envA, b.envA, rep, 1, 1, 1, 8, 8, 8);
    vadds(b.tBuf, b.tBuf, twoVal, rep, 1, 1, 8, 8);
    vadds(b.u0, b.u0, oneVal, rep, 1, 1, 8, 8);
    vadds(b.hmBuf, b.hmBuf, cH2, rep, 1, 1, 8, 8);
    vadds(b.gmBuf, b.gmBuf, cG2, rep, 1, 1, 8, 8);
    vmuls(b.envB, b.s2Buf, cH4, rep, 1, 1, 8, 8);
    vmuls(b.rBuf, b.s2Buf, cG4, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void ComputeRbGeneralDeg4(
    const RbGeneralDeg4Bufs& b,
    float rMin,
    float rc,
    float invSpan,
    float cScale,
    int32_t envOrder,
    uint8_t rep)
{
    PrepRbGeneralNormalized(b, rMin, rc, invSpan, rep);
    EvalRbGeneralPolyStage(b, rep);

    float oneVal = 1.0f;
    float vCScale = cScale;
    float negTwoVal = -2.0f;
    if (envOrder == 5) {
        vmul(b.envA, b.envA, b.qBuf, rep, 1, 1, 1, 8, 8, 8);
    } else if (envOrder != 4) {
        vector_dup(b.envA, oneVal, rep, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
        for (int32_t k = 0; k < envOrder; ++k) {
            vmul(b.envA, b.envA, b.qBuf, rep, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
    }
    vadd(b.hmBuf, b.hmBuf, b.envB, rep, 1, 1, 1, 8, 8, 8);
    vadd(b.gmBuf, b.gmBuf, b.rBuf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmla(b.tBuf, b.hmBuf, b.s2Buf, rep, 1, 1, 1, 8, 8, 8);
    vmla(b.u0, b.gmBuf, b.s2Buf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmuls(b.envB, b.envA, vCScale, rep, 1, 1, 8, 8);
    vmul(b.u0, b.u0, b.tBuf, rep, 1, 1, 1, 8, 8, 8);
    vmul(b.tBuf, b.tBuf, b.tBuf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(b.u0, b.u0, b.envB, rep, 1, 1, 1, 8, 8, 8);
    vadds(b.tBuf, b.tBuf, negTwoVal, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vsel(b.u0, b.u0, b.maskBuf, rep, 1, 1, 1, 8, 8, 8, 1);
    pipe_barrier(PIPE_V);
}

#endif

}
