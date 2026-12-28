/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RBF_SINGLE_TILE_H_
#define RBF_SINGLE_TILE_H_

#include "rbf_math.h"

namespace rbf_interleaved_v53e
{
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void BuildRowProto8(__ubuf__ float* rowProto, float v0Bound) {
    vector_dup(rowProto, KeepF(v0Bound), 1, 1, 1, 8, 0);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
    vadds(rowProto, rowProto, KeepF(v0Bound), 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, 0xCCCCCCCCCCCCCCCCULL);
    vadds(rowProto, rowProto, KeepF(2.0f * v0Bound), 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(0ULL, 0xF0F0F0F0F0F0F0F0ULL);
    vadds(rowProto, rowProto, KeepF(4.0f * v0Bound), 1, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

__aicore__ __attribute__((always_inline)) inline void PrepareGuardTemplates(
    __ubuf__ float* pairBuf, __ubuf__ float* rowProto,
    uint32_t curN, uint32_t nb, uint32_t outElems, float v0Bound)
{
    if (nb == 2U) {
        const uint8_t zRep2 = static_cast<uint8_t>((outElems + 63U) >> 6);
        set_vector_mask(0ULL, 0x5555555555555555ULL);
        vector_dup(pairBuf, KeepF(v0Bound), zRep2, 1, 1, 8, 0);
        AscendC::PipeBarrier<PIPE_V>();
        set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
        vector_dup(pairBuf, KeepF(2.0f * v0Bound), zRep2, 1, 1, 8, 0);
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    } else if (curN > 16U) {
        BuildRowProto8(rowProto, v0Bound);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
}

__aicore__ __attribute__((always_inline)) inline void WriteClampedGuardOut(
    GM_ADDR outGm, __ubuf__ float* aosBuf, __ubuf__ float* pairBuf, __ubuf__ float* rowProto,
    uint32_t curN, uint32_t nb, uint32_t outElems, uint8_t nGrp,
    uint64_t active, uint64_t validMask, float v0Bound)
{
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    if (nb == 2U && active == validMask) {
        WriteF32(reinterpret_cast<__gm__ float*>(outGm), pairBuf, outElems);
        return;
    }
    if (nb == 2U) {
        for (uint32_t i = 0U; i < curN; ++i) {
            const bool on = (((active >> i) & 1ULL) != 0ULL);
            pairBuf[i * 2U]      = on ? v0Bound : 0.0f;
            pairBuf[i * 2U + 1U] = on ? (2.0f * v0Bound) : 0.0f;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        WriteF32(reinterpret_cast<__gm__ float*>(outGm), pairBuf, outElems);
        return;
    }
    if (curN <= 16U) {
        BuildRowProto8(rowProto, v0Bound);
    }
    if (active == validMask) {
        vadds(aosBuf, rowProto, 0.0f, nGrp, 1, 0, 8, 0);
    } else {
        for (uint32_t g = 0U; g < nGrp; ++g) {
            const uint64_t b8 = (active >> (g * 8U)) & 0xFFULL;
            if (b8 != 0ULL) {
                set_vector_mask(0ULL, BroadcastByteMask(b8));
                vadds(aosBuf + g * 64U, rowProto, 0.0f, 1, 1, 0, 8, 0);
            }
        }
        set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopyUB2GMImpl(reinterpret_cast<__gm__ float*>(outGm), aosBuf,
                               AscendC::DataCopyParams{1, static_cast<uint16_t>(curN), 0, 0});
}

__aicore__ __attribute__((always_inline)) inline bool TrySingleTileNarrowGuard(
    GM_ADDR outGm, __ubuf__ float* distBuf, __ubuf__ int32_t* nbrBuf,
    __ubuf__ float* aosBuf, __ubuf__ float* pairBuf, __ubuf__ float* rowProto,
    __ubuf__ uint8_t* mLt, __ubuf__ uint8_t* mGt, __ubuf__ uint8_t* mEq,
    uint32_t curN, uint32_t nb, uint32_t outElems, uint8_t nGrp,
    float rLo, float rHi, float qMul)
{
    const float span    = rHi - rLo;
    const float hiCut   = rHi - 1.0e-4f * span;
    const float loClamp = rLo + 1.0e-6f * span;
    const float base    = (rLo - rHi) * qMul;
    const float b2      = base * base;
    const float v0Bound = kG2InvPiF * (b2 * b2 * b2);

    PrepareGuardTemplates(pairBuf, rowProto, curN, nb, outElems, v0Bound);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vcmpvs_lt(mLt, distBuf, KeepF(hiCut),   1, 1, 1, 8, 8);
    vcmpvs_gt(mGt, distBuf, KeepF(loClamp), 1, 1, 1, 8, 8);
    vcmpvs_eq(mEq, nbrBuf, static_cast<int32_t>(-1), 1, 1, 1, 8, 8);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);

    const uint64_t validMask = (curN >= 64U) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << curN) - 1ULL);
    const uint64_t ltBits    = *reinterpret_cast<const __ubuf__ uint64_t*>(mLt);
    const uint64_t gtBits    = *reinterpret_cast<const __ubuf__ uint64_t*>(mGt);
    const uint64_t eqBits    = *reinterpret_cast<const __ubuf__ uint64_t*>(mEq);
    const uint64_t active    = ltBits & (~eqBits) & validMask;

    if (active == 0ULL) {
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
        WriteF32(reinterpret_cast<__gm__ float*>(outGm), aosBuf, outElems);
        return true;
    }
    if ((active & gtBits) == 0ULL) {
        WriteClampedGuardOut(outGm, aosBuf, pairBuf, rowProto, curN, nb, outElems, nGrp, active, validMask, v0Bound);
        return true;
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    return false;
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void EmitSingleTileNarrowOut(
    GM_ADDR outGm, __ubuf__ float* aosBuf, __ubuf__ float* pairBuf,
    uint64_t dstList[16], uint64_t srcList[16],
    uint64_t startE, uint32_t curN, uint32_t nb, uint32_t outElems, uint8_t rep)
{
    if (nb == 1U) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        WriteF32(reinterpret_cast<__gm__ float*>(outGm) + startE, Bank::GrpA(0U), curN);
        return;
    }
    if (nb == 2U) {
        vmul(Bank::GrpA(1U), Bank::GrpA(0U), Bank::GrpB(4U), rep, 1, 1, 1, 8, 8, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
        __ubuf__ float* b0P = Bank::GrpA(0U);
        __ubuf__ float* b1P = Bank::GrpA(1U);
        for (uint32_t i = 0U; i < curN; ++i) {
            pairBuf[i * 2U]      = b0P[i];
            pairBuf[i * 2U + 1U] = b1P[i];
        }
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        WriteF32(reinterpret_cast<__gm__ float*>(outGm) + startE * 2ULL, pairBuf, outElems);
        return;
    }
    ExpandChebOctet<false>(
        Bank::GrpA(0U), Bank::GrpA(1U), Bank::GrpA(2U), Bank::GrpA(3U), Bank::GrpA(4U),
        Bank::GrpB(0U), Bank::GrpB(1U), Bank::GrpB(2U), Bank::GrpB(3U),
        Bank::GrpB(4U), Bank::GrpB(5U), nullptr, nullptr, rep);
    ExecTrans8F32(dstList, srcList, static_cast<uint8_t>((curN + 15U) >> 4));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopyUB2GMImpl(reinterpret_cast<__gm__ float*>(outGm) + startE * 8ULL,
                               aosBuf, AscendC::DataCopyParams{1, static_cast<uint16_t>(curN), 0, 0});
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void InitS4G2WideConsts(
    __ubuf__ float* zeroV, __ubuf__ float* cYVec, __ubuf__ float* cQVec, __ubuf__ uint32_t* patBuf,
    float rLo, float rHi, float yMul4, float qMul4, uint32_t nb, uint8_t rep)
{
    InitVecMask();
    vector_dup(zeroV, 0.0f, 1, 1, 1, 8, 0);
    const float rMid = 0.5f * (rLo + rHi);
    vector_dup(Bank::GrpA(1U),  KeepF(yMul4),         rep, 1, 1, 8, 0);
    vector_dup(Bank::GrpA(3U),  KeepF(qMul4),         rep, 1, 1, 8, 0);
    vector_dup(Bank::GrpA(0U),  KeepF(kG2NuBF),       rep, 1, 1, 8, 0);
    vector_dup(Bank::GrpA(10U), KeepF(kS4B1F),        rep, 1, 1, 8, 0);
    vector_dup(Bank::GrpB(10U), KeepF(kS4B2F),        rep, 1, 1, 8, 0);
    vector_dup(cYVec,           KeepF(-rMid * yMul4), 1,   1, 1, 8, 0);
    vector_dup(cQVec,           KeepF(-rHi  * qMul4), 1,   1, 1, 8, 0);
    if (nb < 16U) {
        vector_dup(patBuf, BuildKeepWord32(nb, 16U), 1, 1, 1, 8, 0);
    }
    AscendC::PipeBarrier<PIPE_V>();
    set_cmpmask(zeroV);
}

__aicore__ __attribute__((always_inline)) inline void EmitSingleTileWideOut(
    GM_ADDR outGm, __ubuf__ float* aosBuf, __ubuf__ float* packBuf,
    uint64_t dstList[16], uint64_t srcList[16],
    uint64_t startE, uint32_t curN, uint32_t nb, uint32_t kWs)
{
    const uint8_t rep8 = static_cast<uint8_t>((curN + 7U) >> 3);
    ExecTrans16F32(dstList, srcList, rep8);
    if (nb == 16U) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyUB2GMImpl(reinterpret_cast<__gm__ float*>(outGm) + startE * 16ULL,
                                   aosBuf, AscendC::DataCopyParams{1, static_cast<uint16_t>(curN * 2U), 0, 0});
    } else {
        AscendC::PipeBarrier<PIPE_V>();
        CompactViaGatherMask<float, uint32_t>(
            kWs + 18432U, kWs + 2048U, kWs + 35840U, 4096U, static_cast<uint16_t>((curN + 3U) >> 2));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        WriteF32(reinterpret_cast<__gm__ float*>(outGm) + startE * static_cast<uint64_t>(nb), packBuf, curN * nb);
    }
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void ConvChanF32ToF16Split(
    uint32_t kH16A, uint32_t kH16B, uint32_t k, uint8_t rep)
{
    const uint32_t baseOff = (((k >> 2) & 1U) != 0U) ? kH16B : kH16A;
    const uint32_t sl      = ((k >> 3) << 2) | (k & 3U);
    vconv_f322f16(UbAtByte<half>(baseOff + sl * 512U), Bank::Channel(k), rep, 1, 1, 4, 8);
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void ConvertBankToF16Split(
    uint32_t kH16A, uint32_t kH16B, uint32_t nb, uint8_t rep)
{
    if (__builtin_expect(rep == 1U, 1)) {
        const uint8_t bRep = (nb > 8U) ? static_cast<uint8_t>(8U) : static_cast<uint8_t>(4U);
        vconv_f322f16(UbAtByte<half>(kH16A), Bank::GrpA(0U), bRep, 1, 1, 16, 80);
        vconv_f322f16(UbAtByte<half>(kH16B), Bank::GrpB(0U), bRep, 1, 1, 16, 80);
    } else if (nb == 16U) {
        #pragma unroll
        for (uint32_t k = 0U; k < 16U; ++k) {
            ConvChanF32ToF16Split<Bank>(kH16A, kH16B, k, rep);
        }
    } else {
        for (uint32_t k = 0U; k < nb; ++k) {
            ConvChanF32ToF16Split<Bank>(kH16A, kH16B, k, rep);
        }
    }
    AscendC::PipeBarrier<PIPE_V>();
}

__aicore__ __attribute__((always_inline)) inline void EmitSingleTileF16Out(
    GM_ADDR outGm, __ubuf__ half* aosBuf, __ubuf__ half* packBuf,
    uint64_t dstList[16], uint64_t srcList[16],
    uint64_t startE, uint32_t curN, uint32_t nb, uint32_t kWs)
{
    const uint8_t rep16 = static_cast<uint8_t>((curN + 15U) >> 4);
    ExecTrans16F16(dstList, srcList, rep16);
    if (nb == 16U) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::DataCopyUB2GMImpl(reinterpret_cast<__gm__ half*>(outGm) + startE * 16ULL,
                                   aosBuf, AscendC::DataCopyParams{1, static_cast<uint16_t>(curN), 0, 0});
    } else {
        AscendC::PipeBarrier<PIPE_V>();
        CompactViaGatherMask<half, uint16_t>(
            kWs + 19968U, kWs + 11776U, kWs + 29184U, 4096U, static_cast<uint16_t>((curN + 7U) >> 3));
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        WriteF16(reinterpret_cast<__gm__ half*>(outGm) + startE * static_cast<uint64_t>(nb), packBuf, curN * nb);
    }
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void EvalAndEmitSingleTileNarrow(
    GM_ADDR outGm, __ubuf__ float* distBuf, __ubuf__ int32_t* nbrBuf,
    __ubuf__ float* aosBuf, __ubuf__ float* pairBuf, __ubuf__ uint8_t* mEq,
    __ubuf__ float* cYVec, __ubuf__ float* cQVec,
    const SingleTileJob& job, uint32_t outElems, bool useGuard,
    float rLo, float rHi, float yMul, float qMul)
{
    uint64_t dstList[16], srcList[16];
    InitS3G2Consts<Bank>(Bank::GrpB(5U), cYVec, cQVec, rLo, rHi, yMul, qMul, job.rep);
    if (job.nb == 8U) { SetupTrans8F32<Bank>(dstList, srcList, aosBuf); }
    AscendC::PipeBarrier<PIPE_V>();
    set_cmpmask(aosBuf);
    if (!useGuard) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
        vcmpvs_eq(mEq, nbrBuf, static_cast<int32_t>(-1), job.rep, 1, 1, 8, 8);
    }
    EvalFastS3G2P45(
        distBuf, mEq,
        Bank::GrpA(0U), Bank::GrpA(1U), Bank::GrpA(2U), Bank::GrpA(3U), Bank::GrpA(4U),
        Bank::GrpB(0U), Bank::GrpB(1U), Bank::GrpB(2U), Bank::GrpB(3U),
        Bank::GrpB(4U), Bank::GrpB(5U), cYVec, cQVec,
        rLo, rHi, job.order, (job.nb == 1U), job.rep);
    EmitSingleTileNarrowOut<Bank>(
        outGm, aosBuf, pairBuf, dstList, srcList, job.startE, job.curN, job.nb, outElems, job.rep);
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void EvalAndEmitSingleTileF16(
    GM_ADDR outGm, __ubuf__ half* dHalf, __ubuf__ float* distBuf, __ubuf__ int32_t* nbrBuf,
    __ubuf__ half* aosBuf, __ubuf__ uint8_t* eqMask, __ubuf__ float* cYVec, __ubuf__ float* cQVec,
    uint64_t dstList[16], uint64_t srcList[16],
    const SingleTileJob& job, uint32_t kWs, uint32_t kH16A, uint32_t kH16B, float rLo, float rHi)
{
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vconv_f162f32(distBuf, dHalf, job.rep, 1, 1, 8, 4);
    vcmpvs_eq(eqMask, nbrBuf, static_cast<int32_t>(-1), job.rep, 1, 1, 8, 8);
    AscendC::PipeBarrier<PIPE_V>();

    EvalFastS3G2P45(
        distBuf, eqMask,
        Bank::GrpA(0U), Bank::GrpA(1U), Bank::GrpA(2U), Bank::GrpA(3U), Bank::GrpA(9U),
        Bank::GrpB(0U), Bank::GrpB(1U), Bank::GrpB(2U), Bank::GrpB(3U),
        Bank::GrpB(8U), Bank::GrpB(9U), cYVec, cQVec,
        rLo, rHi, job.order, (job.nb == 1U), job.rep);
    if (job.nb == 1U) {
        vconv_f322f16(UbAtByte<half>(kH16A), Bank::GrpA(0U), job.rep, 1, 1, 4, 8);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        WriteF16(reinterpret_cast<__gm__ half*>(outGm) + job.startE, UbAtByte<half>(kH16A), job.curN);
        return;
    }
    ExpandChebOctet<true>(
        Bank::GrpA(0U), Bank::GrpA(1U), Bank::GrpA(2U), Bank::GrpA(3U), Bank::GrpA(9U),
        Bank::GrpB(0U), Bank::GrpB(1U), Bank::GrpB(2U), Bank::GrpB(3U),
        Bank::GrpB(8U), Bank::GrpB(9U), Bank::GrpA(12U), Bank::GrpA(8U), job.rep);
    if (job.nb > 8U) { ExpandChebUpper8<Bank>(Bank::GrpA(12U), Bank::GrpA(8U), Bank::GrpA(13U), job.nb, job.rep); }
    ConvertBankToF16Split<Bank>(kH16A, kH16B, job.nb, job.rep);
    EmitSingleTileF16Out(
        outGm, aosBuf, UbAtByte<half>(kWs + 19968U), dstList, srcList, job.startE, job.curN, job.nb, kWs);
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void K_SingleTileF32Narrow(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint64_t jobDesc, float rLo, float rHi, float yMul, float qMul)
{
#ifdef __DAV_C220_VEC__
    const SingleTileJob job = DecodeSingleTileJob(jobDesc);
    if (!job.valid) { return; }

    using Bank = InterleavedPlaneBank<1280U, 11U, true>;
    constexpr uint32_t kWs = (Bank::EndBytes() + 511U) & ~511U;
    __ubuf__ float*   distBuf = UbAtByte<float>(kWs);
    __ubuf__ int32_t* nbrBuf  = UbAtByte<int32_t>(kWs + 1024U);
    __ubuf__ float*   aosBuf  = UbAtByte<float>(kWs + 2048U);
    __ubuf__ float*   pairBuf = UbAtByte<float>(kWs + 10240U);
    __ubuf__ uint8_t* mEq     = UbAtByte<uint8_t>(kWs + 19200U);

    ReadF32(distBuf, reinterpret_cast<__gm__ float*>(dGm) + job.startE, job.curN);
    ReadI32(nbrBuf,  reinterpret_cast<__gm__ int32_t*>(idxGm) + job.startE, job.curN);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    InitVecMask();
    const uint32_t outElems = job.curN * job.nb;
    const uint8_t  nGrp     = static_cast<uint8_t>((job.curN + 7U) >> 3);
    const bool     useGuard = (job.totalN <= 64U && job.nb > 1U && job.order == 5U);
    vector_dup(aosBuf, 0.0f, useGuard ? nGrp : static_cast<uint8_t>(1U), 1, 1, 8, 0);

    if (useGuard) {
        const bool done = TrySingleTileNarrowGuard(
            outGm, distBuf, nbrBuf, aosBuf, pairBuf, UbAtByte<float>(kWs + 18432U),
            UbAtByte<uint8_t>(kWs + 18688U), UbAtByte<uint8_t>(kWs + 18944U), mEq,
            job.curN, job.nb, outElems, nGrp, rLo, rHi, qMul);
        if (done) { return; }
    }
    EvalAndEmitSingleTileNarrow<Bank>(
        outGm, distBuf, nbrBuf, aosBuf, pairBuf, mEq,
        UbAtByte<float>(kWs + 19456U), UbAtByte<float>(kWs + 19712U),
        job, outElems, useGuard, rLo, rHi, yMul, qMul);
#endif
}

__aicore__ inline void K_SingleTileF32Wide(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint64_t jobDesc, float rLo, float rHi, float yMul4, float qMul4)
{
#ifdef __DAV_C220_VEC__
    const SingleTileJob job = DecodeSingleTileJob(jobDesc);
    if (!job.valid) { return; }

    using Bank = InterleavedPlaneBank<1280U, 28U, false>;
    constexpr uint32_t kWs = Bank::EndBytes();
    __ubuf__ float*    distBuf = UbAtByte<float>(kWs);
    __ubuf__ int32_t*  nbrBuf  = UbAtByte<int32_t>(kWs + 1024U);
    __ubuf__ float*    aosBuf  = UbAtByte<float>(kWs + 2048U);
    __ubuf__ float*    packBuf = UbAtByte<float>(kWs + 18432U);
    __ubuf__ uint8_t*  eqMask  = UbAtByte<uint8_t>(kWs + 34816U);
    __ubuf__ float*    zeroV   = UbAtByte<float>(kWs + 35072U);
    __ubuf__ float*    cYVec   = UbAtByte<float>(kWs + 35328U);
    __ubuf__ float*    cQVec   = UbAtByte<float>(kWs + 35584U);
    __ubuf__ uint32_t* patBuf  = UbAtByte<uint32_t>(kWs + 35840U);

    ReadF32(distBuf, reinterpret_cast<__gm__ float*>(dGm) + job.startE, job.curN);
    ReadI32(nbrBuf, reinterpret_cast<__gm__ int32_t*>(idxGm) + job.startE, job.curN);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    InitS4G2WideConsts<Bank>(zeroV, cYVec, cQVec, patBuf, rLo, rHi, yMul4, qMul4, job.nb, job.rep);
    uint64_t dstList[16], srcList[16];
    SetupTrans16F32<Bank>(dstList, srcList, aosBuf);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    EvalFastS4G2P45(
        distBuf, nbrBuf, eqMask,
        Bank::GrpA(0U), Bank::GrpA(1U), Bank::GrpA(2U), Bank::GrpA(3U),
        Bank::GrpA(9U), Bank::GrpA(10U),
        Bank::GrpB(0U), Bank::GrpB(1U), Bank::GrpB(2U), Bank::GrpB(3U),
        Bank::GrpB(8U), Bank::GrpB(10U),
        cYVec, cQVec, rLo, rHi, job.order, job.rep);
    ExpandChebOctet<true>(
        Bank::GrpA(0U), Bank::GrpA(1U), Bank::GrpA(2U), Bank::GrpA(3U), Bank::GrpA(9U),
        Bank::GrpB(0U), Bank::GrpB(1U), Bank::GrpB(2U), Bank::GrpB(3U),
        Bank::GrpB(8U), Bank::GrpB(9U),
        Bank::GrpA(12U), Bank::GrpA(8U), job.rep);
    if (job.nb > 8U) { ExpandChebUpper8<Bank>(Bank::GrpA(12U), Bank::GrpA(8U), Bank::GrpA(13U), job.nb, job.rep); }
    EmitSingleTileWideOut(outGm, aosBuf, packBuf, dstList, srcList, job.startE, job.curN, job.nb, kWs);
#endif
}

__aicore__ inline void K_SingleTileF16(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint64_t jobDesc, float rLo, float rHi, float yMul, float qMul)
{
#ifdef __DAV_C220_VEC__
    const SingleTileJob job = DecodeSingleTileJob(jobDesc);
    if (!job.valid) { return; }

    using Bank = InterleavedPlaneBank<1280U, 28U, false>;
    constexpr uint32_t kWs   = Bank::EndBytes();
    constexpr uint32_t kH16A = kWs + 3328U;
    constexpr uint32_t kH16B = kWs + 7680U;
    __ubuf__ half*    dHalf   = UbAtByte<half>(kWs);
    __ubuf__ float*   distBuf = UbAtByte<float>(kWs + 1024U);
    __ubuf__ int32_t* nbrBuf  = UbAtByte<int32_t>(kWs + 2048U);
    __ubuf__ half*    aosBuf  = UbAtByte<half>(kWs + 11776U);
    __ubuf__ float*   zeroV   = UbAtByte<float>(kWs + 28416U);
    __ubuf__ float*   cYVec   = UbAtByte<float>(kWs + 28672U);
    __ubuf__ float*   cQVec   = UbAtByte<float>(kWs + 28928U);

    ReadF16(dHalf, reinterpret_cast<__gm__ half*>(dGm) + job.startE, job.curN);
    ReadI32(nbrBuf, reinterpret_cast<__gm__ int32_t*>(idxGm) + job.startE, job.curN);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);

    InitVecMask();
    vector_dup(zeroV, 0.0f, 1, 1, 1, 8, 0);
    InitS3G2Consts<Bank>(Bank::GrpB(9U), cYVec, cQVec, rLo, rHi, yMul, qMul, job.rep);
    if (job.nb > 1U && job.nb < 16U) {
        vector_dup(UbAtByte<uint32_t>(kWs + 29184U), BuildKeepWord32(job.nb, 16U), 1, 1, 1, 8, 0);
    }
    AscendC::PipeBarrier<PIPE_V>();
    set_cmpmask(zeroV);
    uint64_t dstList[16], srcList[16];
    if (job.nb > 1U) { SetupTrans16F16Split(dstList, srcList, aosBuf, kH16A, kH16B); }

    EvalAndEmitSingleTileF16<Bank>(
        outGm, dHalf, distBuf, nbrBuf, aosBuf, UbAtByte<uint8_t>(kWs + 28160U),
        cYVec, cQVec, dstList, srcList, job, kWs, kH16A, kH16B, rLo, rHi);
#endif
}

}  // namespace rbf_interleaved_v53e

#endif  // RBF_SINGLE_TILE_H_
