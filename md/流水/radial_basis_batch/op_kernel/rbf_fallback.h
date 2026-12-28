/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RBF_FALLBACK_H_
#define RBF_FALLBACK_H_

#include "rbf_math.h"

namespace rbf_interleaved_v53e
{
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void LoadFallbackTile(
    GM_ADDR dGm, GM_ADDR idxGm, __ubuf__ half* dHalf, __ubuf__ float* distBuf, __ubuf__ int32_t* nbrBuf,
    uint64_t gEdge, uint32_t curN, uint32_t isFp16, uint8_t rep)
{
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    if (isFp16 != 0U) {
        ReadF16(dHalf, reinterpret_cast<__gm__ half*>(dGm) + gEdge, curN);
    } else {
        ReadF32(distBuf, reinterpret_cast<__gm__ float*>(dGm) + gEdge, curN);
    }
    ReadI32(nbrBuf, reinterpret_cast<__gm__ int32_t*>(idxGm) + gEdge, curN);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if (isFp16 != 0U) {
        vconv_f162f32(distBuf, dHalf, rep, 1, 1, 8, 4);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void EvalFallbackS4Core(
    __ubuf__ float* distBuf, __ubuf__ int32_t* nbrBuf, __ubuf__ uint8_t* eqMask,
    __ubuf__ float* cYVec, __ubuf__ float* cQVec,
    float rLo, float rHi, float yMul4, float qMul4, uint32_t order, uint8_t rep)
{
    vmaxs(Bank::GrpA(2U), distBuf, KeepF(rLo), rep, 1, 1, 8, 8);
    vcmpvs_eq(eqMask, nbrBuf, static_cast<int32_t>(-1), rep, 1, 1, 8, 8);
    vector_dup(Bank::GrpA(1U), KeepF(yMul4), rep, 1, 1, 8, 0);
    vector_dup(Bank::GrpA(3U), KeepF(qMul4), rep, 1, 1, 8, 0);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::PipeBarrier<PIPE_V>();

    ClampHiAndInvertMask(Bank::GrpA(2U), eqMask, rHi, rep);
    vector_dup(Bank::GrpA(0U),  KeepF(kG2NuBF), rep, 1, 1, 8, 0);
    vector_dup(Bank::GrpA(10U), KeepF(kS4B1F),  rep, 1, 1, 8, 0);
    vector_dup(Bank::GrpB(10U), KeepF(kS4B2F),  rep, 1, 1, 8, 0);
    AscendC::PipeBarrier<PIPE_V>();

    EvalAffineAndSquares(
        Bank::GrpA(1U), Bank::GrpA(2U), Bank::GrpA(3U),
        Bank::GrpB(0U), Bank::GrpB(3U), cYVec, cQVec, rep);
    vadds(Bank::GrpB(1U), Bank::GrpB(3U), KeepF(kG2MuBF), rep, 1, 1, 8, 8);
    vadds(Bank::GrpB(2U), Bank::GrpB(3U), KeepF(kS4A1F),  rep, 1, 1, 8, 8);
    vadds(Bank::GrpA(2U), Bank::GrpB(3U), KeepF(kS4A2F),  rep, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vmla(Bank::GrpA(0U),  Bank::GrpB(1U), Bank::GrpB(1U), rep, 1, 1, 1, 8, 8, 8);
    vmla(Bank::GrpA(10U), Bank::GrpB(2U), Bank::GrpB(2U), rep, 1, 1, 1, 8, 8, 8);
    vmla(Bank::GrpB(10U), Bank::GrpA(2U), Bank::GrpA(2U), rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    vmul(Bank::GrpB(2U), Bank::GrpA(10U), Bank::GrpB(10U), rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    vmul(Bank::GrpB(8U), Bank::GrpA(1U), Bank::GrpB(2U), rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    __ubuf__ float* accCur = EvalPowBinary(
        Bank::GrpA(3U), Bank::GrpB(3U), Bank::GrpB(1U), Bank::GrpA(9U), Bank::GrpB(9U), order + 1U, rep);
    vsel(Bank::GrpB(10U), accCur, eqMask, rep, 1, 1, 1, 8, 8, 8, 1);
    AscendC::PipeBarrier<PIPE_V>();
    vmul(Bank::GrpA(0U), Bank::GrpA(0U), Bank::GrpB(10U), rep, 1, 1, 1, 8, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ __attribute__((always_inline)) inline void EmitFallbackNb1(
    GM_ADDR outGm, __ubuf__ float* e0, uint32_t kH16Off,
    uint64_t gEdge, uint32_t curN, uint32_t isFp16, uint8_t rep)
{
    if (isFp16 != 0U) {
        vconv_f322f16(UbAtByte<half>(kH16Off), e0, rep, 1, 1, 4, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        WriteF16(reinterpret_cast<__gm__ half*>(outGm) + gEdge, UbAtByte<half>(kH16Off), curN);
    } else {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        WriteF32(reinterpret_cast<__gm__ float*>(outGm) + gEdge, e0, curN);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void EmitFallbackNbLe16(
    GM_ADDR outGm, __ubuf__ float* aosF32, __ubuf__ half* aosF16,
    uint64_t dstF32[16], uint64_t srcF32[16], uint64_t dstF16[16], uint64_t srcF16[16],
    uint32_t kH16Off, uint64_t gEdge, uint32_t curN, uint32_t nb, uint32_t isFp16, uint8_t rep)
{
    ExpandChebOctet<true>(
        Bank::GrpA(0U), Bank::GrpA(1U), Bank::GrpA(2U), Bank::GrpA(3U), Bank::GrpA(9U),
        Bank::GrpB(0U), Bank::GrpB(1U), Bank::GrpB(2U), Bank::GrpB(3U),
        Bank::GrpB(8U), Bank::GrpB(9U), Bank::GrpA(12U), Bank::GrpA(8U), rep);
    if (nb > 8U) { ExpandChebUpper8<Bank>(Bank::GrpA(12U), Bank::GrpA(8U), Bank::GrpA(13U), nb, rep); }
    const uint64_t nbU64 = static_cast<uint64_t>(nb);
    if (isFp16 != 0U) {
        #pragma unroll
        for (uint32_t k = 0U; k < 16U; ++k) {
            if (k < nb) {
                vconv_f322f16(UbAtByte<half>(kH16Off + k * 512U), Bank::Channel(k), rep, 1, 1, 4, 8);
            }
        }
        AscendC::PipeBarrier<PIPE_V>();
        ExecTrans16F16(dstF16, srcF16, static_cast<uint8_t>((curN + 15U) >> 4));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        if (nb == 16U) {
            AscendC::DataCopyUB2GMImpl(reinterpret_cast<__gm__ half*>(outGm) + gEdge * 16ULL,
                                       aosF16, AscendC::DataCopyParams{1, static_cast<uint16_t>(curN), 0, 0});
        } else {
            WriteRowsFromAos<1U, half>(reinterpret_cast<__gm__ half*>(outGm) + gEdge * nbU64, aosF16, curN, nb);
        }
    } else {
        ExecTrans16F32(dstF32, srcF32, static_cast<uint8_t>((curN + 7U) >> 3));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        if (nb == 16U) {
            AscendC::DataCopyUB2GMImpl(reinterpret_cast<__gm__ float*>(outGm) + gEdge * 16ULL,
                                       aosF32, AscendC::DataCopyParams{1, static_cast<uint16_t>(curN * 2U), 0, 0});
        } else {
            WriteRowsFromAos<2U, float>(
                reinterpret_cast<__gm__ float*>(outGm) + gEdge * nbU64, aosF32, curN, nb);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void StepFallbackChunkStore(
    GM_ADDR outGm, __ubuf__ float* aosF32, __ubuf__ half* aosF16,
    uint64_t dstF32[16], uint64_t srcF32[16], uint64_t dstF16[16], uint64_t srcF16[16],
    uint64_t gEdge, uint32_t curN, uint32_t nb, uint32_t ch, uint32_t curC, uint32_t isFp16)
{
    const uint64_t nbU64 = static_cast<uint64_t>(nb);
    if (isFp16 != 0U) {
        ExecTrans16F16(dstF16, srcF16, static_cast<uint8_t>((curN + 15U) >> 4));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        const uint32_t blockB = curC * 2U;
        const uint32_t usedB  = (blockB + 31U) >> 5;
        const uint32_t srcGap = (1U > usedB) ? (1U - usedB) : 0U;
        AscendC::DataCopyPadUB2GMImpl(
            reinterpret_cast<__gm__ half*>(outGm) + gEdge * nbU64 + ch, aosF16,
            AscendC::DataCopyExtParams{static_cast<uint16_t>(curN), blockB, srcGap, (nb - curC) * 2U, 0U});
    } else {
        ExecTrans16F32(dstF32, srcF32, static_cast<uint8_t>((curN + 7U) >> 3));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        const uint32_t blockB = curC * 4U;
        const uint32_t usedB  = (blockB + 31U) >> 5;
        const uint32_t srcGap = (2U > usedB) ? (2U - usedB) : 0U;
        AscendC::DataCopyPadUB2GMImpl(
            reinterpret_cast<__gm__ float*>(outGm) + gEdge * nbU64 + ch, aosF32,
            AscendC::DataCopyExtParams{static_cast<uint16_t>(curN), blockB, srcGap, (nb - curC) * 4U, 0U});
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void EmitFallbackNbGt16(
    GM_ADDR outGm, __ubuf__ float* aosF32, __ubuf__ half* aosF16,
    uint64_t dstF32[16], uint64_t srcF32[16], uint64_t dstF16[16], uint64_t srcF16[16],
    uint32_t kH16Off, uint64_t gEdge, uint32_t curN, uint32_t nb, uint32_t isFp16, uint8_t rep)
{
    __ubuf__ float* bPrev = Bank::GrpA(11U);
    __ubuf__ float* bCur  = Bank::GrpA(12U);
    __ubuf__ float* tSave = Bank::GrpB(11U);
    __ubuf__ float* tmpV  = Bank::GrpB(12U);
    vector_dup(bPrev, 0.0f, rep, 1, 1, 8, 0);
    vadds(bCur,  Bank::GrpA(0U), 0.0f, rep, 1, 1, 8, 8);
    vadds(tSave, Bank::GrpB(8U), 0.0f, rep, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    for (uint32_t ch = 0U; ch < nb; ch += 16U) {
        const uint32_t curC = (ch + 16U <= nb) ? 16U : (nb - ch);
        for (uint32_t j = 0U; j < curC; ++j) {
            if (isFp16 != 0U) {
                vconv_f322f16(UbAtByte<half>(kH16Off + j * 512U), bCur, rep, 1, 1, 4, 8);
            } else {
                vadds(Bank::Channel(j), bCur, 0.0f, rep, 1, 1, 8, 8);
            }
            vmul(tmpV, tSave, bCur, rep, 1, 1, 1, 8, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
            vsub(Bank::GrpA(13U), tmpV, bPrev, rep, 1, 1, 1, 8, 8, 8);
            vadds(bPrev, bCur, 0.0f, rep, 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
            vadds(bCur, Bank::GrpA(13U), 0.0f, rep, 1, 1, 8, 8);
            AscendC::PipeBarrier<PIPE_V>();
        }
        StepFallbackChunkStore<Bank>(
            outGm, aosF32, aosF16, dstF32, srcF32, dstF16, srcF16, gEdge, curN, nb, ch, curC, isFp16);
    }
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void InitFallbackTransAndConsts(
    __ubuf__ float* zeroV, __ubuf__ float* cYVec, __ubuf__ float* cQVec,
    __ubuf__ float* aosF32, __ubuf__ half* aosF16,
    uint64_t dstF32[16], uint64_t srcF32[16], uint64_t dstF16[16], uint64_t srcF16[16],
    uint32_t kH16Off, uint32_t isFp16, float rLo, float rHi, float yMul4, float qMul4)
{
    InitVecMask();
    const float rMid = 0.5f * (rLo + rHi);
    vector_dup(zeroV, 0.0f,                 1, 1, 1, 8, 0);
    vector_dup(cYVec, KeepF(-rMid * yMul4), 1, 1, 1, 8, 0);
    vector_dup(cQVec, KeepF(-rHi  * qMul4), 1, 1, 1, 8, 0);
    AscendC::PipeBarrier<PIPE_V>();
    set_cmpmask(zeroV);
    SetupTrans16F32<Bank>(dstF32, srcF32, aosF32);
    if (isFp16 != 0U) {
        const uint64_t baseDst = reinterpret_cast<uint64_t>(aosF16);
        #pragma unroll
        for (uint32_t i = 0U; i < 16U; ++i) {
            dstF16[i] = baseDst + static_cast<uint64_t>(i) * 32ULL;
            srcF16[i] = static_cast<uint64_t>(kH16Off + i * 512U);
        }
    }
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void K_UniversalFallback(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint64_t totalN, uint64_t sliceN, uint32_t nb, uint32_t order, uint32_t isFp16,
    float rLo, float rHi, float yMul4, float qMul4)
{
#ifdef __DAV_C220_VEC__
    const uint64_t worker = static_cast<uint64_t>(get_block_idx()) * 2ULL + static_cast<uint64_t>(get_subblockid());
    const uint64_t startE = worker * sliceN;
    if (startE >= totalN) { return; }
    const uint64_t myN = (startE + sliceN <= totalN) ? sliceN : (totalN - startE);

    using Bank = InterleavedPlaneBank<1280U, 28U, false>;
    constexpr uint32_t kWs     = Bank::EndBytes();
    constexpr uint32_t kH16Off = kWs + 19456U;
    __ubuf__ float*   distBuf = UbAtByte<float>(kWs + 1024U);
    __ubuf__ int32_t* nbrBuf  = UbAtByte<int32_t>(kWs + 2048U);
    __ubuf__ float*   aosF32  = UbAtByte<float>(kWs + 3072U);
    __ubuf__ half*    aosF16  = UbAtByte<half>(kWs + 27648U);
    __ubuf__ float*   cYVec   = UbAtByte<float>(kWs + 36352U);
    __ubuf__ float*   cQVec   = UbAtByte<float>(kWs + 36608U);

    uint64_t dstF32[16], srcF32[16], dstF16[16], srcF16[16];
    InitFallbackTransAndConsts<Bank>(
        UbAtByte<float>(kWs + 36096U), cYVec, cQVec, aosF32, aosF16,
        dstF32, srcF32, dstF16, srcF16, kH16Off, isFp16, rLo, rHi, yMul4, qMul4);

    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    for (uint64_t off = 0ULL; off < myN; off += 256ULL) {
        const uint32_t curN  = (off + 256ULL <= myN) ? 256U : static_cast<uint32_t>(myN - off);
        const uint8_t  rep   = static_cast<uint8_t>((curN + 63U) >> 6);
        const uint64_t gEdge = startE + off;
        LoadFallbackTile(dGm, idxGm, UbAtByte<half>(kWs), distBuf, nbrBuf, gEdge, curN, isFp16, rep);
        EvalFallbackS4Core<Bank>(
            distBuf, nbrBuf, UbAtByte<uint8_t>(kWs + 35840U), cYVec, cQVec, rLo, rHi, yMul4, qMul4, order, rep);
        if (nb == 1U) {
            EmitFallbackNb1(outGm, Bank::GrpA(0U), kH16Off, gEdge, curN, isFp16, rep);
        } else if (nb <= 16U) {
            EmitFallbackNbLe16<Bank>(
                outGm, aosF32, aosF16, dstF32, srcF32, dstF16, srcF16, kH16Off, gEdge, curN, nb, isFp16, rep);
        } else {
            EmitFallbackNbGt16<Bank>(
                outGm, aosF32, aosF16, dstF32, srcF32, dstF16, srcF16, kH16Off, gEdge, curN, nb, isFp16, rep);
        }
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
#endif
}

}  // namespace rbf_interleaved_v53e

#endif  // RBF_FALLBACK_H_
