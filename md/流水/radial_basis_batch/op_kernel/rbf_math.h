/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RBF_MATH_H_
#define RBF_MATH_H_

#include "rbf_common.h"

namespace rbf_interleaved_v53e
{
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void ClampHiAndInvertMask(
    __ubuf__ float* e2, __ubuf__ uint8_t* eqMask, float rHi, uint8_t rep)
{
    vmins(e2, e2, KeepF(rHi), rep, 1, 1, 8, 8);
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(eqMask),
         reinterpret_cast<__ubuf__ uint16_t*>(eqMask), 1, 1, 1, 8, 8);
}

__aicore__ __attribute__((always_inline)) inline void EvalAffineAndSquares(
    __ubuf__ float* e1, __ubuf__ float* e2, __ubuf__ float* e3,
    __ubuf__ float* o0, __ubuf__ float* o3,
    __ubuf__ float* cYVec, __ubuf__ float* cQVec, uint8_t rep)
{
    vmadd(e1, e2, cYVec, rep, 1, 1, 0, 8, 8, 0);
    vmadd(e3, e2, cQVec, rep, 1, 1, 0, 8, 8, 0);
    AscendC::PipeBarrier<PIPE_V>();

    vmul(o3, e1, e1, rep, 1, 1, 1, 8, 8, 8);
    vmul(o0, e3, e3, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ __attribute__((always_inline)) inline void EvalEnvPowerP45(
    __ubuf__ float* e3, __ubuf__ float* e4, __ubuf__ float* o0, __ubuf__ float* tOsc,
    __ubuf__ uint8_t* eqMask, uint32_t order, uint8_t rep)
{
    if (__builtin_expect(order == 5U, 1)) {
        vmul(e4,   o0, o0,     rep, 1, 1, 1, 8, 8, 8);
        vsel(tOsc, o0, eqMask, rep, 1, 1, 1, 8, 8, 8, 1);
    } else {
        vmul(tOsc, o0, o0,     rep, 1, 1, 1, 8, 8, 8);
        vsel(e4,   e3, eqMask, rep, 1, 1, 1, 8, 8, 8, 1);
    }
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ float* EvalPowBinary(
    __ubuf__ float* baseIn, __ubuf__ float* accA, __ubuf__ float* accB,
    __ubuf__ float* basA, __ubuf__ float* basB, uint32_t expVal, uint8_t rep)
{
    const AscendC::BinaryRepeatParams bp{1, 1, 1, 8, 8, 8};
    AscendC::DuplicateIntrinsicsImpl(accA, 1.0f, rep, 1, 8);
    AscendC::MulsIntrinsicsImpl(basA, baseIn, 1.0f, rep, AscendC::UnaryRepeatParams{1, 1, 8, 8});
    AscendC::PipeBarrier<PIPE_V>();
    __ubuf__ float* accCur = accA;
    __ubuf__ float* accAlt = accB;
    __ubuf__ float* basCur = basA;
    __ubuf__ float* basAlt = basB;
    for (uint32_t remE = expVal; remE != 0U; remE >>= 1U) {
        const bool doMul = ((remE & 1U) != 0U);
        const bool doSq  = (remE > 1U);
        if (doMul) { AscendC::MulIntrinsicsImpl(accAlt, accCur, basCur, rep, bp); }
        if (doSq)  { AscendC::MulIntrinsicsImpl(basAlt, basCur, basCur, rep, bp); }
        if (doMul || doSq) { AscendC::PipeBarrier<PIPE_V>(); }
        if (doMul) { __ubuf__ float* t = accCur; accCur = accAlt; accAlt = t; }
        if (doSq)  { __ubuf__ float* t = basCur; basCur = basAlt; basAlt = t; }
    }
    return accCur;
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void InitS3G2Consts(
    __ubuf__ float* auxO, __ubuf__ float* cYVec, __ubuf__ float* cQVec,
    float rLo, float rHi, float yMul, float qMul, uint8_t rep)
{
    const float rMid = 0.5f * (rLo + rHi);
    vector_dup(Bank::GrpA(1U), KeepF(yMul),         rep, 1, 1, 8, 0);
    vector_dup(Bank::GrpA(3U), KeepF(qMul),         rep, 1, 1, 8, 0);
    vector_dup(Bank::GrpA(0U), KeepF(kG2NuTF),      rep, 1, 1, 8, 0);
    vector_dup(auxO,           KeepF(kS3QuadBF),    rep, 1, 1, 8, 0);
    vector_dup(cYVec,          KeepF(-rMid * yMul), 1,   1, 1, 8, 0);
    vector_dup(cQVec,          KeepF(-rHi  * qMul), 1,   1, 1, 8, 0);
}

__aicore__ __attribute__((always_inline)) inline void EvalFastS3G2P45(
    __ubuf__ float* distBuf, __ubuf__ uint8_t* eqMask,
    __ubuf__ float* e0, __ubuf__ float* e1, __ubuf__ float* e2, __ubuf__ float* e3, __ubuf__ float* e4,
    __ubuf__ float* o0, __ubuf__ float* o1, __ubuf__ float* o2, __ubuf__ float* o3,
    __ubuf__ float* tOsc, __ubuf__ float* auxO,
    __ubuf__ float* cYVec, __ubuf__ float* cQVec,
    float rLo, float rHi, uint32_t order, bool singleBasis, uint8_t rep)
{
    vmaxs(e2, distBuf, KeepF(rLo), rep, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    ClampHiAndInvertMask(e2, eqMask, rHi, rep);
    AscendC::PipeBarrier<PIPE_V>();

    EvalAffineAndSquares(e1, e2, e3, o0, o3, cYVec, cQVec, rep);

    vadds(o1, o3, KeepF(kG2MuTF), rep, 1, 1, 8, 8);
    if (!singleBasis) {
        vadds(o2, o3, KeepF(kS3R0F),    rep, 1, 1, 8, 8);
        vadds(e2, o3, KeepF(kS3QuadAF), rep, 1, 1, 8, 8);
    }
    EvalEnvPowerP45(e3, e4, o0, tOsc, eqMask, order, rep);
    AscendC::PipeBarrier<PIPE_V>();

    vmla(e0, o1, o1,   rep, 1, 1, 1, 8, 8, 8);
    vmul(o3, e4, tOsc, rep, 1, 1, 1, 8, 8, 8);
    if (!singleBasis) {
        vmla(auxO, e2, e2, rep, 1, 1, 1, 8, 8, 8);
        vmul(e3,   e1, o2, rep, 1, 1, 1, 8, 8, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();

    vmul(e0, e0, o3, rep, 1, 1, 1, 8, 8, 8);
    if (!singleBasis) {
        vmul(tOsc, e3, auxO, rep, 1, 1, 1, 8, 8, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ __attribute__((always_inline)) inline void EvalFastS4G2P45(
    __ubuf__ float* distBuf, __ubuf__ int32_t* nbrBuf, __ubuf__ uint8_t* eqMask,
    __ubuf__ float* e0, __ubuf__ float* e1, __ubuf__ float* e2, __ubuf__ float* e3,
    __ubuf__ float* e4, __ubuf__ float* e5,
    __ubuf__ float* o0, __ubuf__ float* o1, __ubuf__ float* o2, __ubuf__ float* o3,
    __ubuf__ float* tOsc, __ubuf__ float* aux1,
    __ubuf__ float* cYVec, __ubuf__ float* cQVec,
    float rLo, float rHi, uint32_t order, uint8_t rep)
{
    vmaxs(e2, distBuf, KeepF(rLo), rep, 1, 1, 8, 8);
    vcmpvs_eq(eqMask, nbrBuf, static_cast<int32_t>(-1), rep, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    ClampHiAndInvertMask(e2, eqMask, rHi, rep);
    AscendC::PipeBarrier<PIPE_V>();

    EvalAffineAndSquares(e1, e2, e3, o0, o3, cYVec, cQVec, rep);

    vadds(o1, o3, KeepF(kG2MuBF), rep, 1, 1, 8, 8);
    vadds(o2, o3, KeepF(kS4A1F),  rep, 1, 1, 8, 8);
    vadds(e2, o3, KeepF(kS4A2F),  rep, 1, 1, 8, 8);
    EvalEnvPowerP45(e3, e4, o0, tOsc, eqMask, order, rep);
    AscendC::PipeBarrier<PIPE_V>();

    vmla(e0,   o1, o1,   rep, 1, 1, 1, 8, 8, 8);
    vmla(e5,   o2, o2,   rep, 1, 1, 1, 8, 8, 8);
    vmla(aux1, e2, e2,   rep, 1, 1, 1, 8, 8, 8);
    vmul(o3,   e4, tOsc, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vmul(e0, e0, o3,   rep, 1, 1, 1, 8, 8, 8);
    vmul(o2, e5, aux1, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vmul(tOsc, e1, o2, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
}

template <bool EMIT_T8 = false>
__aicore__ __attribute__((always_inline)) inline void ExpandChebOctet(
    __ubuf__ float* e0, __ubuf__ float* e1, __ubuf__ float* e2, __ubuf__ float* e3, __ubuf__ float* e4,
    __ubuf__ float* o0, __ubuf__ float* o1, __ubuf__ float* o2, __ubuf__ float* o3,
    __ubuf__ float* tOsc, __ubuf__ float* auxO,
    __ubuf__ float* t4A, __ubuf__ float* t4SqA, uint8_t rep)
{
    vmul(e1, e0,   tOsc, rep, 1, 1, 1, 8, 8, 8);
    vmul(o1, tOsc, tOsc, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vadds(o0,   o1, -1.0f, rep, 1, 1, 8, 8);
    vadds(auxO, o1, -2.0f, rep, 1, 1, 8, 8);
    vadds(e4,   o1, -3.0f, rep, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vmul(e2, e0,   o0,   rep, 1, 1, 1, 8, 8, 8);
    vmul(e3, e1,   auxO, rep, 1, 1, 1, 8, 8, 8);
    vmul(o1, e4,   tOsc, rep, 1, 1, 1, 8, 8, 8);
    vmul(o0, auxO, auxO, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vadds(tOsc, o0, -2.0f, rep, 1, 1, 8, 8);
    if constexpr (EMIT_T8) {
        vadds(t4A, o0, -2.0f, rep, 1, 1, 8, 8);
    }
    vmul(o2, e2, auxO, rep, 1, 1, 1, 8, 8, 8);
    vmul(o3, e3, auxO, rep, 1, 1, 1, 8, 8, 8);
    vmul(e4, e3, o1,   rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vsub(o0, o2, e0,   rep, 1, 1, 1, 8, 8, 8);
    vsub(o1, o3, e1,   rep, 1, 1, 1, 8, 8, 8);
    vsub(o2, e4, e0,   rep, 1, 1, 1, 8, 8, 8);
    vmul(o3, e3, tOsc, rep, 1, 1, 1, 8, 8, 8);
    if constexpr (EMIT_T8) {
        vmul(t4SqA, t4A, tOsc, rep, 1, 1, 1, 8, 8, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void ExpandChebUpper8(
    __ubuf__ float* t4A, __ubuf__ float* t4SqA, __ubuf__ float* t8A, uint32_t nb, uint8_t rep)
{
    if (nb > 15U) { vadds(t8A,            t4SqA, -2.0f, rep, 1, 1, 8, 8); }
    if (nb > 12U) { vadds(Bank::GrpB(4U), t4SqA, -2.0f, rep, 1, 1, 8, 8); }
    if (nb > 13U) { vadds(Bank::GrpB(5U), t4SqA, -2.0f, rep, 1, 1, 8, 8); }
    if (nb > 14U) { vadds(Bank::GrpB(6U), t4SqA, -2.0f, rep, 1, 1, 8, 8); }
    #pragma unroll
    for (uint32_t k = 0U; k < 4U; ++k) {
        if (8U + k < nb) {
            vmul(Bank::GrpB(9U + k), t4A, Bank::GrpB(k), rep, 1, 1, 1, 8, 8, 8);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();

    #pragma unroll
    for (uint32_t k = 0U; k < 4U; ++k) {
        if (8U + k < nb) {
            vsub(Bank::GrpA(4U + k), Bank::GrpB(9U + k), Bank::GrpA(k), rep, 1, 1, 1, 8, 8, 8);
        }
    }
    if (nb > 12U) { vmadd(Bank::GrpB(4U), Bank::GrpB(0U), Bank::GrpA(2U), rep, 1, 1, 1, 8, 8, 8); }
    if (nb > 13U) { vmadd(Bank::GrpB(5U), Bank::GrpB(1U), Bank::GrpA(1U), rep, 1, 1, 1, 8, 8, 8); }
    if (nb > 14U) { vmadd(Bank::GrpB(6U), Bank::GrpB(2U), Bank::GrpA(0U), rep, 1, 1, 1, 8, 8, 8); }
    if (nb > 15U) { vmul(Bank::GrpB(7U),  t8A,            Bank::GrpB(3U), rep, 1, 1, 1, 8, 8, 8); }
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename Bank, bool REL_MTE2, event_t REL_EV>
__aicore__ __attribute__((always_inline)) inline void PrepareTile8Preamble(
    __ubuf__ float* distBuf, __ubuf__ int32_t* nbrBuf, __ubuf__ uint8_t* eqMask,
    float rLo, float rHi, float yMul, float qMul, uint8_t rep)
{
    const float rMid = 0.5f * (rLo + rHi);
    __ubuf__ float* e1 = Bank::GrpA(1U);
    __ubuf__ float* e2 = Bank::GrpA(2U);
    __ubuf__ float* e3 = Bank::GrpA(3U);
    __ubuf__ float* e4 = Bank::GrpA(4U);
    __ubuf__ float* o0 = Bank::GrpB(0U);
    __ubuf__ float* o3 = Bank::GrpB(3U);

    vmaxs(e1, distBuf, KeepF(rLo), rep, 1, 1, 8, 8);
    vcmpvs_eq(eqMask, nbrBuf, static_cast<int32_t>(-1), rep, 1, 1, 8, 8);
    if constexpr (REL_MTE2) { AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(REL_EV); }
    AscendC::PipeBarrier<PIPE_V>();

    vmins(e2, e1, KeepF(rHi), rep, 1, 1, 8, 8);
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(eqMask),
         reinterpret_cast<__ubuf__ uint16_t*>(eqMask), 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vadds(e1, e2, KeepF(-rMid), rep, 1, 1, 8, 8);
    vadds(e3, e2, KeepF(-rHi),  rep, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vmuls(e2, e1, KeepF(yMul), rep, 1, 1, 8, 8);
    vmuls(e4, e3, KeepF(qMul), rep, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vmul(o3, e2, e2, rep, 1, 1, 1, 8, 8, 8);
    vmul(o0, e4, e4, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void ExpandTile8Cheb(uint8_t rep) {
    __ubuf__ float* e0 = Bank::GrpA(0U);
    __ubuf__ float* e1 = Bank::GrpA(1U);
    __ubuf__ float* e2 = Bank::GrpA(2U);
    __ubuf__ float* e3 = Bank::GrpA(3U);
    __ubuf__ float* e4 = Bank::GrpA(4U);
    __ubuf__ float* o0 = Bank::GrpB(0U);
    __ubuf__ float* o1 = Bank::GrpB(1U);
    __ubuf__ float* o2 = Bank::GrpB(2U);
    __ubuf__ float* o3 = Bank::GrpB(3U);
    __ubuf__ float* tO = Bank::GrpB(4U);
    __ubuf__ float* aO = Bank::GrpB(5U);

    vmul(e1, e0, tO, rep, 1, 1, 1, 8, 8, 8);
    vmul(o1, tO, tO, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vadds(o0, o1, -1.0f, rep, 1, 1, 8, 8);
    vadds(tO, o1, -2.0f, rep, 1, 1, 8, 8);
    vadds(e4, o1, -2.0f, rep, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vmul(e2, e0, o0, rep, 1, 1, 1, 8, 8, 8);
    vmul(e3, e1, tO, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vmul(o2, e2, tO, rep, 1, 1, 1, 8, 8, 8);
    vmul(o3, e3, tO, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vsub(o0, o2, e0, rep, 1, 1, 1, 8, 8, 8);
    vsub(o1, o3, e1, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vmul(tO, e4, o0, rep, 1, 1, 1, 8, 8, 8);
    vmul(aO, e4, o1, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vsub(o2, tO, e2, rep, 1, 1, 1, 8, 8, 8);
    vsub(o3, aO, e3, rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename Bank, event_t REL_EV>
__aicore__ __attribute__((always_inline)) inline void ComputeTile8P5(
    __ubuf__ float* distBuf, __ubuf__ int32_t* nbrBuf, __ubuf__ uint8_t* eqMask,
    float rLo, float rHi, float yMul, float qMul, uint8_t rep)
{
    PrepareTile8Preamble<Bank, true, REL_EV>(distBuf, nbrBuf, eqMask, rLo, rHi, yMul, qMul, rep);

    vadds(Bank::GrpB(1U), Bank::GrpB(3U), KeepF(kG2MuTF),   rep, 1, 1, 8, 8);
    vmul(Bank::GrpA(3U),  Bank::GrpB(0U), Bank::GrpB(0U),   rep, 1, 1, 1, 8, 8, 8);
    vadds(Bank::GrpB(2U), Bank::GrpB(3U), KeepF(kS3R0F),    rep, 1, 1, 8, 8);
    vadds(Bank::GrpA(1U), Bank::GrpB(3U), KeepF(kS3QuadAF), rep, 1, 1, 8, 8);
    vsel(Bank::GrpB(4U),  Bank::GrpB(0U), eqMask,           rep, 1, 1, 1, 8, 8, 8, 1);
    AscendC::PipeBarrier<PIPE_V>();

    vmul(Bank::GrpA(0U), Bank::GrpB(1U), Bank::GrpB(1U), rep, 1, 1, 1, 8, 8, 8);
    vmul(Bank::GrpB(3U), Bank::GrpA(3U), Bank::GrpB(4U), rep, 1, 1, 1, 8, 8, 8);
    vmul(Bank::GrpB(5U), Bank::GrpA(1U), Bank::GrpA(1U), rep, 1, 1, 1, 8, 8, 8);
    vmul(Bank::GrpA(4U), Bank::GrpA(2U), Bank::GrpB(2U), rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vadds(Bank::GrpA(3U), Bank::GrpA(0U), KeepF(kG2NuTF),   rep, 1, 1, 8, 8);
    vadds(Bank::GrpB(2U), Bank::GrpB(5U), KeepF(kS3QuadBF), rep, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vmul(Bank::GrpA(0U), Bank::GrpA(3U), Bank::GrpB(3U), rep, 1, 1, 1, 8, 8, 8);
    vmul(Bank::GrpB(4U), Bank::GrpA(4U), Bank::GrpB(2U), rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    ExpandTile8Cheb<Bank>(rep);
}

template <typename Bank, bool REL_MTE2, event_t REL_EV>
__aicore__ __attribute__((always_inline)) inline void ComputeTile8General(
    __ubuf__ float* distBuf, __ubuf__ int32_t* nbrBuf, __ubuf__ uint8_t* eqMask,
    float rLo, float rHi, float yMul, float qMul, uint32_t order, bool singleBasis, uint8_t rep)
{
    PrepareTile8Preamble<Bank, REL_MTE2, REL_EV>(distBuf, nbrBuf, eqMask, rLo, rHi, yMul, qMul, rep);

    vadds(Bank::GrpB(1U), Bank::GrpB(3U), KeepF(kG2MuTF), rep, 1, 1, 8, 8);
    if (!singleBasis) {
        vadds(Bank::GrpB(2U), Bank::GrpB(3U), KeepF(kS3R0F),    rep, 1, 1, 8, 8);
        vadds(Bank::GrpA(1U), Bank::GrpB(3U), KeepF(kS3QuadAF), rep, 1, 1, 8, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();

    vmul(Bank::GrpA(0U), Bank::GrpB(1U), Bank::GrpB(1U), rep, 1, 1, 1, 8, 8, 8);
    if (!singleBasis) {
        vmul(Bank::GrpB(5U), Bank::GrpA(1U), Bank::GrpA(1U), rep, 1, 1, 1, 8, 8, 8);
        vmul(Bank::GrpA(3U), Bank::GrpA(2U), Bank::GrpB(2U), rep, 1, 1, 1, 8, 8, 8);
    }
    AscendC::PipeBarrier<PIPE_V>();

    if (!singleBasis) {
        vadds(Bank::GrpB(2U), Bank::GrpB(5U), KeepF(kS3QuadBF), rep, 1, 1, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
        vmul(Bank::GrpB(4U), Bank::GrpA(3U), Bank::GrpB(2U), rep, 1, 1, 1, 8, 8, 8);
        AscendC::PipeBarrier<PIPE_V>();
    }

    __ubuf__ float* accCur = EvalPowBinary(
        Bank::GrpA(4U), Bank::GrpB(3U), Bank::GrpB(1U), Bank::GrpA(3U), Bank::GrpB(5U), order + 1U, rep);
    vadds(Bank::GrpA(3U), Bank::GrpA(0U), KeepF(kG2NuTF), rep, 1, 1, 8, 8);
    vsel(Bank::GrpB(2U), accCur, eqMask, rep, 1, 1, 1, 8, 8, 8, 1);
    AscendC::PipeBarrier<PIPE_V>();
    vmul(Bank::GrpA(0U), Bank::GrpA(3U), Bank::GrpB(2U), rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    if (!singleBasis) {
        ExpandTile8Cheb<Bank>(rep);
    }
}

#endif  // __DAV_C220_VEC__
}  // namespace rbf_interleaved_v53e

#endif  // RBF_MATH_H_
