/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef RBF_PIPE8_H_
#define RBF_PIPE8_H_

#include "rbf_math.h"

namespace rbf_interleaved_v53e
{
#ifdef __DAV_C220_VEC__

template <typename Bank, event_t EV_CUR, event_t EV_NXT>
__aicore__ __attribute__((always_inline)) inline void PipelineStep1536(
    __gm__ float* dBase, __gm__ int32_t* idxBase, __gm__ float* outBase,
    __ubuf__ float* dCur, __ubuf__ int32_t* idxCur, __ubuf__ float* outCur,
    __ubuf__ float* dNxt, __ubuf__ int32_t* idxNxt,
    __ubuf__ uint8_t* eqMask, uint64_t dstList[16], uint64_t srcList[16],
    uint64_t off, float rLo, float rHi, float yMul, float qMul)
{
    const uint64_t nxtOff = off + 1536ULL;
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EV_NXT);
    AscendC::DataCopyGM2UBImpl(dNxt,   dBase   + nxtOff, AscendC::DataCopyParams{1, 192, 0, 0});
    AscendC::DataCopyGM2UBImpl(idxNxt, idxBase + nxtOff, AscendC::DataCopyParams{1, 192, 0, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EV_NXT);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EV_CUR);
    ComputeTile8P5<Bank, EV_CUR>(dCur, idxCur, eqMask, rLo, rHi, yMul, qMul, 24);

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EV_CUR);
    ExecTrans8F32(dstList, srcList, 96);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV_CUR);

    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV_CUR);
    AscendC::DataCopyUB2GMImpl(outBase + off * 8ULL, outCur, AscendC::DataCopyParams{1, 1536, 0, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EV_CUR);
}

template <event_t EV_NXT>
__aicore__ __attribute__((always_inline)) inline void PrefetchPipe8Next(
    __gm__ float* dBase, __gm__ int32_t* idxBase,
    __ubuf__ float* dNxt, __ubuf__ int32_t* iNxt,
    uint64_t nxtOff, uint64_t myN)
{
    if (nxtOff >= myN) {
        return;
    }
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EV_NXT);
    const uint32_t nxtN = (nxtOff + 1536ULL <= myN) ? 1536U : static_cast<uint32_t>(myN - nxtOff);
    ReadF32(dNxt, dBase   + nxtOff, nxtN);
    ReadI32(iNxt, idxBase + nxtOff, nxtN);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EV_NXT);
}

template <typename Bank, event_t EV_CUR, event_t EV_NXT>
__aicore__ __attribute__((always_inline)) inline void StepPipe8P5Slot(
    __gm__ float* dBase, __gm__ int32_t* idxBase, __gm__ float* outBase,
    __ubuf__ float* dCur, __ubuf__ int32_t* iCur, __ubuf__ float* oCur,
    __ubuf__ float* dNxt, __ubuf__ int32_t* iNxt, __ubuf__ uint8_t* eqMask,
    uint64_t dstList[16], uint64_t srcList[16],
    uint64_t off, uint64_t myN, float rLo, float rHi, float yMul, float qMul)
{
    const uint32_t curN  = (off + 1536ULL <= myN) ? 1536U : static_cast<uint32_t>(myN - off);
    const uint8_t  rep   = static_cast<uint8_t>((curN + 63U) >> 6);
    const uint8_t  rep16 = static_cast<uint8_t>((curN + 15U) >> 4);
    PrefetchPipe8Next<EV_NXT>(dBase, idxBase, dNxt, iNxt, off + 1536ULL, myN);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EV_CUR);
    ComputeTile8P5<Bank, EV_CUR>(dCur, iCur, eqMask, rLo, rHi, yMul, qMul, rep);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EV_CUR);
    ExecTrans8F32(dstList, srcList, rep16);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV_CUR);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV_CUR);
    AscendC::DataCopyUB2GMImpl(
        outBase + off * 8ULL, oCur, AscendC::DataCopyParams{1, static_cast<uint16_t>(curN), 0, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EV_CUR);
}

template <typename Bank, event_t EV_CUR, event_t EV_NXT>
__aicore__ __attribute__((always_inline)) inline void StepPipe8GenSlot(
    __gm__ float* dBase, __gm__ int32_t* idxBase, __gm__ float* outBase,
    __ubuf__ float* dCur, __ubuf__ int32_t* iCur, __ubuf__ float* oCur,
    __ubuf__ float* dNxt, __ubuf__ int32_t* iNxt, __ubuf__ uint8_t* eqMask,
    uint64_t dstList[16], uint64_t srcList[16],
    uint64_t off, uint64_t myN, uint32_t nb, uint32_t order,
    float rLo, float rHi, float yMul, float qMul)
{
    const uint32_t curN  = (off + 1536ULL <= myN) ? 1536U : static_cast<uint32_t>(myN - off);
    const uint8_t  rep   = static_cast<uint8_t>((curN + 63U) >> 6);
    const uint8_t  rep16 = static_cast<uint8_t>((curN + 15U) >> 4);
    PrefetchPipe8Next<EV_NXT>(dBase, idxBase, dNxt, iNxt, off + 1536ULL, myN);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EV_CUR);
    ComputeTile8General<Bank, true, EV_CUR>(dCur, iCur, eqMask, rLo, rHi, yMul, qMul, order, (nb == 1U), rep);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EV_CUR);
    if (nb == 1U) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV_CUR);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV_CUR);
        WriteF32(outBase + off, Bank::GrpA(0U), curN);
    } else {
        ExecTrans8F32(dstList, srcList, rep16);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EV_CUR);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EV_CUR);
        if (nb == 8U) {
            AscendC::DataCopyUB2GMImpl(
                outBase + off * 8ULL, oCur, AscendC::DataCopyParams{1, static_cast<uint16_t>(curN), 0, 0});
        } else {
            WriteRowsFromAos<1U, float>(outBase + off * static_cast<uint64_t>(nb), oCur, curN, nb);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EV_CUR);
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void RunPipe8PrologueAndFast(
    __gm__ float* dBase, __gm__ int32_t* idxBase, __gm__ float* outBase,
    __ubuf__ float* d0, __ubuf__ float* d1, __ubuf__ int32_t* idx0, __ubuf__ int32_t* idx1,
    __ubuf__ float* out0, __ubuf__ float* out1, __ubuf__ uint8_t* eqMask,
    uint64_t dstList0[16], uint64_t dstList1[16], uint64_t srcList[16],
    uint64_t myN, float rLo, float rHi, float yMul, float qMul,
    uint64_t& off, uint32_t& slot)
{
    constexpr uint32_t kTile = 1536U;
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::DataCopyGM2UBImpl(d1,   dBase   + 256ULL, AscendC::DataCopyParams{1, 192, 0, 0});
    AscendC::DataCopyGM2UBImpl(idx1, idxBase + 256ULL, AscendC::DataCopyParams{1, 192, 0, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);

    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    ComputeTile8P5<Bank, EVENT_ID0>(d0, idx0, eqMask, rLo, rHi, yMul, qMul, 4);

    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    ExecTrans8F32(dstList0, srcList, 16);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::DataCopyUB2GMImpl(outBase, out0, AscendC::DataCopyParams{1, 256, 0, 0});
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    off  = 256ULL;
    slot = 1U;

    while (off + 3ULL * kTile <= myN) {
        PipelineStep1536<Bank, EVENT_ID1, EVENT_ID0>(
            dBase, idxBase, outBase, d1, idx1, out1, d0, idx0, eqMask, dstList1, srcList,
            off, rLo, rHi, yMul, qMul);
        off += kTile;
        PipelineStep1536<Bank, EVENT_ID0, EVENT_ID1>(
            dBase, idxBase, outBase, d0, idx0, out0, d1, idx1, eqMask, dstList0, srcList,
            off, rLo, rHi, yMul, qMul);
        off += kTile;
    }
    if (off + 2ULL * kTile <= myN) {
        PipelineStep1536<Bank, EVENT_ID1, EVENT_ID0>(
            dBase, idxBase, outBase, d1, idx1, out1, d0, idx0, eqMask, dstList1, srcList,
            off, rLo, rHi, yMul, qMul);
        off += kTile;
        slot = 0U;
    }
}

template <typename Bank>
__aicore__ __attribute__((always_inline)) inline void RunPipe8Loop(
    __gm__ float* dBase, __gm__ int32_t* idxBase, __gm__ float* outBase,
    __ubuf__ float* d0, __ubuf__ float* d1, __ubuf__ int32_t* idx0, __ubuf__ int32_t* idx1,
    __ubuf__ float* out0, __ubuf__ float* out1, __ubuf__ uint8_t* eqMask,
    uint64_t dstList0[16], uint64_t dstList1[16], uint64_t srcList[16],
    uint64_t myN, uint32_t nb, uint32_t order, bool usePrologue,
    float rLo, float rHi, float yMul, float qMul)
{
    uint64_t off  = 0ULL;
    uint32_t slot = 0U;
    if (__builtin_expect(nb == 8U && order == 5U, 1)) {
        if (usePrologue) {
            RunPipe8PrologueAndFast<Bank>(
                dBase, idxBase, outBase, d0, d1, idx0, idx1, out0, out1, eqMask,
                dstList0, dstList1, srcList, myN, rLo, rHi, yMul, qMul, off, slot);
        }
        while (off < myN) {
            if (slot == 0U) {
                StepPipe8P5Slot<Bank, EVENT_ID0, EVENT_ID1>(
                    dBase, idxBase, outBase, d0, idx0, out0, d1, idx1, eqMask, dstList0, srcList,
                    off, myN, rLo, rHi, yMul, qMul);
            } else {
                StepPipe8P5Slot<Bank, EVENT_ID1, EVENT_ID0>(
                    dBase, idxBase, outBase, d1, idx1, out1, d0, idx0, eqMask, dstList1, srcList,
                    off, myN, rLo, rHi, yMul, qMul);
            }
            off += 1536ULL;
            slot ^= 1U;
        }
        return;
    }
    while (off < myN) {
        if (slot == 0U) {
            StepPipe8GenSlot<Bank, EVENT_ID0, EVENT_ID1>(
                dBase, idxBase, outBase, d0, idx0, out0, d1, idx1, eqMask, dstList0, srcList,
                off, myN, nb, order, rLo, rHi, yMul, qMul);
        } else {
            StepPipe8GenSlot<Bank, EVENT_ID1, EVENT_ID0>(
                dBase, idxBase, outBase, d1, idx1, out1, d0, idx0, eqMask, dstList1, srcList,
                off, myN, nb, order, rLo, rHi, yMul, qMul);
        }
        off += 1536ULL;
        slot ^= 1U;
    }
}

__aicore__ __attribute__((always_inline)) inline void LoadPipe8Initial(
    __gm__ float* dBase, __gm__ int32_t* idxBase,
    __ubuf__ float* d0, __ubuf__ int32_t* idx0, uint64_t myN, bool usePrologue)
{
    if (usePrologue) {
        AscendC::DataCopyGM2UBImpl(d0,   dBase,   AscendC::DataCopyParams{1, 32, 0, 0});
        AscendC::DataCopyGM2UBImpl(idx0, idxBase, AscendC::DataCopyParams{1, 32, 0, 0});
    } else if (myN >= 1536ULL) {
        AscendC::DataCopyGM2UBImpl(d0,   dBase,   AscendC::DataCopyParams{1, 192, 0, 0});
        AscendC::DataCopyGM2UBImpl(idx0, idxBase, AscendC::DataCopyParams{1, 192, 0, 0});
    } else {
        const uint32_t n0 = static_cast<uint32_t>(myN);
        ReadF32(d0,   dBase,   n0);
        ReadI32(idx0, idxBase, n0);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
}

#endif  // __DAV_C220_VEC__

__aicore__ inline void K_Pipelined8F32(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm,
    uint64_t jobDesc, float rLo, float rHi, float yMul, float qMul)
{
#ifdef __DAV_C220_VEC__
    const uint64_t totalN = jobDesc & 0xFFFFFFFFFFFFULL;
    const uint32_t nb     = static_cast<uint32_t>((jobDesc >> 48) & 31ULL);
    const uint32_t order  = static_cast<uint32_t>(jobDesc >> 53);
    const uint64_t worker = static_cast<uint64_t>(get_block_idx()) * 2ULL + static_cast<uint64_t>(get_subblockid());
    const uint64_t nWork  = static_cast<uint64_t>(get_block_num()) * 2ULL;
    const WorkSlice ws    = PartitionAligned16(totalN, worker, nWork);
    if (ws.count == 0ULL) { return; }

    using Bank = InterleavedPlaneBank<6400U, 11U, true>;
    constexpr uint32_t kWs = Bank::EndBytes();
    __ubuf__ float*   d0     = UbAtByte<float>(kWs);
    __ubuf__ int32_t* idx0   = UbAtByte<int32_t>(kWs + 12288U);
    __ubuf__ float*   out0   = UbAtByte<float>(kWs + 24576U);
    __ubuf__ float*   out1   = UbAtByte<float>(kWs + 73728U);
    __ubuf__ float*   zeroV  = UbAtByte<float>(kWs + 123136U);

    __gm__ float*   dBase   = reinterpret_cast<__gm__ float*>(dGm) + ws.begin;
    __gm__ int32_t* idxBase = reinterpret_cast<__gm__ int32_t*>(idxGm) + ws.begin;
    __gm__ float*   outBase = reinterpret_cast<__gm__ float*>(outGm) + ws.begin * static_cast<uint64_t>(nb);

    const bool usePrologue = (nb == 8U && order == 5U && ws.count >= 2048ULL);
    LoadPipe8Initial(dBase, idxBase, d0, idx0, ws.count, usePrologue);

    uint64_t dstList0[16], dstList1[16], srcList[16];
    SetupTrans8F32<Bank>(dstList0, srcList, out0);
    SetupTrans8F32<Bank>(dstList1, srcList, out1);
    InitVecMask();
    vector_dup(zeroV, 0.0f, 1, 1, 1, 8, 0);
    AscendC::PipeBarrier<PIPE_V>();
    set_cmpmask(zeroV);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);

    RunPipe8Loop<Bank>(
        dBase, idxBase, outBase, d0, UbAtByte<float>(kWs + 6144U), idx0, UbAtByte<int32_t>(kWs + 18432U),
        out0, out1, UbAtByte<uint8_t>(kWs + 122880U),
        dstList0, dstList1, srcList, ws.count, nb, order, usePrologue, rLo, rHi, yMul, qMul);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID1);
#endif
}

}  // namespace rbf_interleaved_v53e

#endif  // RBF_PIPE8_H_
