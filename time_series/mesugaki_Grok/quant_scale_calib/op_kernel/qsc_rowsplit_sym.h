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

#include "qsc_rowsplit_cold.h"

#if !defined(__DAV_C220_CUBE__)
namespace QuantV4 {

struct RsSymUb {
    static constexpr uint32_t SLOT0 = 0x00000U;
    static constexpr uint32_t SLOT1 = 0x08000U;
    static constexpr uint32_t P2_W0 = 0x10000U;
    static constexpr uint32_t P2_W1 = 0x18000U;
    static constexpr uint32_t ACC = 0x20000U;
    static constexpr uint32_t P2_OUT0 = 0x28000U;
    static constexpr uint32_t P2_OUT1 = 0x2A000U;
    static constexpr uint32_t BM0 = 0x2C000U;
    static constexpr uint32_t BM1 = 0x2C400U;
    static constexpr uint32_t BT0 = 0x2C800U;
    static constexpr uint32_t BT1 = 0x2C900U;
    static constexpr uint32_t T0 = 0x2CA00U;
    static constexpr uint32_t T1 = 0x2CE00U;
    static constexpr uint32_t T2 = 0x2D200U;
    static constexpr uint32_t T3 = 0x2D600U;
    static constexpr uint32_t S15SC = 0x2DA00U;
    static constexpr uint32_t ZPI = 0x2DE00U;
    static constexpr uint32_t CMASK0 = 0x2E200U;
    static constexpr uint32_t CMASK1 = 0x2E600U;
    static constexpr uint32_t ONE = 0x2EA00U;
    static constexpr uint32_t CMP = 0x2EB00U;
    static constexpr uint32_t SAVED = 0x2ED00U;
    static constexpr uint32_t M7FFC = 0x2EF00U;
};

QUANT_NOINLINE void RowSplitSymPass1(
    __gm__ float* xPtr, uint32_t encStart, uint32_t encRows, uint32_t C, uint32_t rSlot, uint32_t nTiles)
{
    uint32_t nVecC = C >> 6;
    SetFullMask();
    bool accInit = false;
    uint32_t pre1 = (nTiles < 2U) ? nTiles : 2U;
    for (uint32_t s = 0U; s < pre1; ++s) {
        uint32_t r0 = s * rSlot; uint32_t nr = (encRows - r0 < rSlot) ? (encRows - r0) : rSlot;
        copy_gm_to_ubuf(UbF32Dyn(RsSymUb::SLOT0 + (s << 15)), xPtr + static_cast<uint64_t>(encStart + r0) * C, 0, 1, static_cast<uint16_t>((nr * C) >> 3), 0, 0);
        if (s == 0U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
    }
    vector_dup(UbF32<RsSymUb::ONE>(), 1.0f, 1, 1, 1, 8, 0);
    vector_dup(UbI32<RsSymUb::ZPI>(), 0, 4, 1, 1, 8, 0);
    for (uint32_t ti = 0U; ti < nTiles; ++ti) {
        uint32_t curS = ti & 1U;
        uint32_t inOff = RsSymUb::SLOT0 + (curS << 15);
        uint32_t r0 = ti * rSlot; uint32_t nr = (encRows - r0 < rSlot) ? (encRows - r0) : rSlot;
        if (curS == 0U) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        vabs(UbF32Dyn(inOff), UbF32Dyn(inOff), static_cast<uint8_t>(nr * nVecC), 1, 1, 8, 8); pipe_barrier(PIPE_V);
        FoldRowsContigToAcc(inOff, RsSymUb::ACC, nr, nVecC, accInit); pipe_barrier(PIPE_V);
        if (ti + 2U < nTiles) {
            if (curS == 0U) { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
            else { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); }
            uint32_t nR0 = (ti + 2U) * rSlot; uint32_t nNr = (encRows - nR0 < rSlot) ? (encRows - nR0) : rSlot;
            copy_gm_to_ubuf(UbF32Dyn(inOff), xPtr + static_cast<uint64_t>(encStart + nR0) * C, 0, 1, static_cast<uint16_t>((nNr * C) >> 3), 0, 0);
            if (curS == 0U) { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); } else { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1); }
        }
    }
}

QSC_INLINE void QscRsSymStep15ReduceChunks(
    __gm__ float* sPtr, __gm__ int32_t* zPtr, __gm__ int8_t* qRawPtr,
    uint32_t nVecC, uint32_t cid, uint32_t nCores, uint32_t mode, float qmaxF, float qHiF, float qLoDivF)
{
    const uint32_t safeCores = (nCores > 0U) ? nCores : 1U;
    uint32_t baseV = nVecC / safeCores; uint32_t remV = nVecC - baseV * safeCores;
    uint32_t vStart = cid * baseV + ((cid < remV) ? cid : remV);
    uint32_t vCount = baseV + ((cid < remV) ? 1U : 0U);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    for (uint32_t sv = 0U; sv < vCount; sv += 4U) {
        uint32_t cv = (vCount - sv < 4U) ? (vCount - sv) : 4U;
        uint32_t firstV = vStart + sv; uint8_t cv8 = static_cast<uint8_t>(cv);
        uint16_t bLen = static_cast<uint16_t>(cv << 3);
        copy_gm_to_ubuf(UbF32<RsSymUb::SLOT0>(), const_cast<__gm__ float*>(reinterpret_cast<const __gm__ float*>(qRawPtr + (firstV << 8))),
                        0, static_cast<uint16_t>(nCores), bLen, static_cast<uint16_t>((nVecC - cv) << 3), 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        vector_dup(UbU32<RsSymUb::T3>(), 0xFFFFF000U, cv8, 1, 1, 8, 0);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        for (uint32_t cur = nCores; cur > 1U;) {
            uint32_t h = cur >> 1; uint32_t st = cur - h;
            vmax(UbF32<RsSymUb::SLOT0>(), UbF32<RsSymUb::SLOT0>(), UbF32Dyn(RsSymUb::SLOT0 + st * (cv << 8)), static_cast<uint8_t>(h * cv), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V); cur = st;
        }
        ExactDivSym4B(RsSymUb::S15SC, RsSymUb::SLOT0, RsSymUb::T0, RsSymUb::T1, RsSymUb::T2, RsSymUb::T3, cv8, qHiF, qLoDivF);
        if (mode == 3U) {
            vector_dup(UbU32<RsSymUb::T3>(), 0x7F800000U, cv8, 1, 1, 8, 0); pipe_barrier(PIPE_V);
            vand(UbU16<RsSymUb::T1>(), UbU16<RsSymUb::S15SC>(), UbU16<RsSymUb::T3>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vmuls(UbF32<RsSymUb::T2>(), UbF32<RsSymUb::T1>(), qmaxF, cv8, 1, 1, 8, 8);
            vmuls(UbF32<RsSymUb::S15SC>(), UbF32<RsSymUb::T1>(), 2.0f, cv8, 1, 1, 8, 8);
            SetCmpMaskAddr(RsSymUb::CMP, RsSymUb::CMASK0); pipe_barrier(PIPE_V);
            vcmpv_lt(UbU8<RsSymUb::CMASK0>(), UbF32<RsSymUb::T2>(), UbF32<RsSymUb::SLOT0>(), cv8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
            vsel(UbF32<RsSymUb::S15SC>(), UbF32<RsSymUb::S15SC>(), UbF32<RsSymUb::T1>(), cv8, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
        }
        pipe_barrier(PIPE_V);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
        copy_ubuf_to_gm(sPtr + (firstV << 6), UbF32<RsSymUb::S15SC>(), 0, 1, bLen, 0, 0);
        copy_ubuf_to_gm(zPtr + (firstV << 6), UbI32<RsSymUb::ZPI>(), 0, 1, bLen, 0, 0);
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID2); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID2);
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    }
}

QUANT_NOINLINE bool RowSplitSymStep15(uint32_t cid, uint32_t nCores, uint32_t C, float qHiF, float qLoDivF)
{
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(RsSymUb::SAVED));
    __gm__ float* sPtr = reinterpret_cast<__gm__ float*>(svU[1]);
    __gm__ int32_t* zPtr = reinterpret_cast<__gm__ int32_t*>(svU[2]);
    __gm__ int8_t* qRawPtr = reinterpret_cast<__gm__ int8_t*>(svU[3]);
    uint64_t cfg = svU[5];
    uint32_t mode = static_cast<uint32_t>(cfg & 0xFFULL);
    float qmaxF = static_cast<float>(static_cast<int32_t>(static_cast<int8_t>((cfg >> 16) & 0xFFULL)));
    uint32_t nVecC = C >> 6;
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(qRawPtr + static_cast<uint64_t>(cid) * (static_cast<uint64_t>(C) << 2)),
                    UbF32<RsSymUb::ACC>(), 0, 1, static_cast<uint16_t>(C >> 3), 0, 0);
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, 0)); wait_flag_dev(0);
    QscRsSymStep15ReduceChunks(sPtr, zPtr, qRawPtr, nVecC, cid, nCores, mode, qmaxF, qHiF, qLoDivF);
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, 1)); wait_flag_dev(1);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    uint32_t scUb = (C <= 4096U) ? 0x24000U : RsSymUb::SLOT0;
    copy_gm_to_ubuf(UbF32Dyn(scUb), sPtr, 0, 1, static_cast<uint16_t>(C >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    uint8_t nVecC8 = static_cast<uint8_t>(nVecC);
    vcmpvs_gt(UbU8<RsSymUb::CMASK0>(), UbF32Dyn(scUb), static_cast<float>(TINY_THRESH) / qmaxF, nVecC8, 1, 1, 8, 8);
    vcmpvs_lt(UbU8<RsSymUb::CMASK1>(), UbF32Dyn(scUb), 1.0e35f, nVecC8, 1, 1, 8, 8);
    if (mode == 3U) {
        vector_dup(UbU32<RsSymUb::T0>(), 0x7F000000U, 1, 1, 1, 8, 0); pipe_barrier(PIPE_V);
        vsub(UbI32<RsSymUb::ACC>(), UbI32<RsSymUb::T0>(), UbI32Dyn(scUb), nVecC8, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
    } else {
        vdiv(UbF32<RsSymUb::ACC>(), UbF32<RsSymUb::ONE>(), UbF32Dyn(scUb), nVecC8, 1, 1, 1, 8, 0, 8); pipe_barrier(PIPE_V);
        for (uint32_t vc = 0U; vc < nVecC; vc += 4U) {
            uint8_t ch = static_cast<uint8_t>((nVecC - vc < 4U) ? (nVecC - vc) : 4U);
            vector_dup(UbU32<RsSymUb::T3>(), 0xFFFFF000U, ch, 1, 1, 8, 0); pipe_barrier(PIPE_V);
            RefineInvDekker(RsSymUb::ACC + (vc << 8), scUb + (vc << 8), RsSymUb::ONE,
                            RsSymUb::T0, RsSymUb::T1, RsSymUb::T2, RsSymUb::T3, RsSymUb::S15SC, ch);
            pipe_barrier(PIPE_V);
        }
    }
    uint32_t maskReps = ((nVecC << 2) + 127U) >> 7;
    vand(UbU16<RsSymUb::CMASK0>(), UbU16<RsSymUb::CMASK0>(), UbU16<RsSymUb::CMASK1>(), static_cast<uint8_t>(maskReps), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    const __ubuf__ uint64_t* cm = UbU64<RsSymUb::CMASK0>();
    uint64_t allOk = ~0ULL;
    for (uint32_t i = 0U; i < nVecC; ++i) { allOk &= cm[i]; }
    return (allOk == ~0ULL);
}

QSC_INLINE void QscRsSymPass2FinishTile(
    uint32_t outOff, uint32_t bmO, uint32_t btO, uint32_t p, uint32_t totV,
    float qminF, float qmaxF, bool needClamp, bool checkBound)
{
    pipe_barrier(PIPE_V);
    uint8_t reps = static_cast<uint8_t>(totV);
    uint8_t reps16 = static_cast<uint8_t>((totV + 1U) >> 1);
    if (__builtin_expect(needClamp, 0)) {
        vmaxs(UbF32<RsSymUb::P2_W0>(), UbF32<RsSymUb::P2_W0>(), qminF, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vmins(UbF32<RsSymUb::P2_W0>(), UbF32<RsSymUb::P2_W0>(), qmaxF, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    }
    if (checkBound) {
        vadds(UbF32<RsSymUb::P2_W1>(), UbF32<RsSymUb::P2_W0>(), 384.5f, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vand(UbU16<RsSymUb::P2_W1>(), UbU16<RsSymUb::P2_W1>(), UbU16<RsSymUb::M7FFC>(), reps, 1, 1, 1, 8, 8, 0); pipe_barrier(PIPE_V);
        vcmpvs_eq(UbU8Dyn(bmO), UbI32<RsSymUb::P2_W1>(), 0, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vconv_f322f16o(UbF16<RsSymUb::P2_W1>(), UbF32<RsSymUb::P2_W0>(), reps, 1, 1, 4, 8);
        vcmpvs_eq(UbU8Dyn(btO), UbI32Dyn(bmO), 0, static_cast<uint8_t>((totV + 31U) >> 5), 1, 1, 8, 8); pipe_barrier(PIPE_V);
        vconv_f162s8r(UbI8Dyn(outOff), UbF16<RsSymUb::P2_W1>(), reps16, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        if (p == 0U) { set_flag(PIPE_V, PIPE_S, EVENT_ID2); } else { set_flag(PIPE_V, PIPE_S, EVENT_ID3); }
    } else {
        vconv_f322f16o(UbF16<RsSymUb::P2_W1>(), UbF32<RsSymUb::P2_W0>(), reps, 1, 1, 4, 8); pipe_barrier(PIPE_V);
        vconv_f162s8r(UbI8Dyn(outOff), UbF16<RsSymUb::P2_W1>(), reps16, 1, 1, 4, 8); pipe_barrier(PIPE_V);
    }
}

QSC_INLINE void QscRsSymPass2Preload(
    __gm__ float* xPtr, uint32_t encStart, uint32_t encRows, uint32_t C, uint32_t rSlot, uint32_t nTiles)
{
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    for (uint32_t s = 0U; s < ((nTiles < 2U) ? nTiles : 2U); ++s) {
        uint32_t r0 = ((nTiles - 1U) - s) * rSlot; uint32_t nr = (encRows - r0 < rSlot) ? (encRows - r0) : rSlot;
        copy_gm_to_ubuf(UbF32Dyn(RsSymUb::SLOT0 + (s << 15)), xPtr + static_cast<uint64_t>(encStart + r0) * C, 0, 1, static_cast<uint16_t>((nr * C) >> 3), 0, 0);
        QscSetFlag2<PIPE_MTE2, PIPE_V>(s);
    }
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    vector_dup(UbU32<RsSymUb::M7FFC>(), 0x00007FFFU, 1, 1, 1, 8, 0);
}

QUANT_NOINLINE void RowSplitSymPass2(
    uint32_t encStart, uint32_t encRows, uint32_t C, uint32_t rSlot, uint32_t nTiles, uint32_t scratchEndRow)
{
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(RsSymUb::SAVED));
    __gm__ float* xPtr = reinterpret_cast<__gm__ float*>(svU[0]);
    __gm__ int8_t* qRawPtr = reinterpret_cast<__gm__ int8_t*>(svU[3]);
    uint64_t cfg = svU[5];
    uint32_t mode = static_cast<uint32_t>(cfg & 0xFFULL);
    int32_t qmin = static_cast<int32_t>(static_cast<int8_t>((cfg >> 8) & 0xFFULL));
    int32_t qmax = static_cast<int32_t>(static_cast<int8_t>((cfg >> 16) & 0xFFULL));
    uint32_t cMode = static_cast<uint32_t>((cfg >> 24) & 0xFFULL);
    bool needClamp = (qmin > -qmax); bool checkBound = (mode != 3U);
    uint32_t nVecC = C >> 6; uint8_t nVecC8 = static_cast<uint8_t>(nVecC);
    __gm__ int8_t* qOutPtr = (cMode >= 1U)
        ? AscendC::L2CacheAlter<int8_t, AscendC::CacheRwMode::WRITE>(qRawPtr, AscendC::CacheMode::CACHE_MODE_DISABLE) : qRawPtr;
    QscRsSymPass2Preload(xPtr, encStart, encRows, C, rSlot, nTiles);
    uint32_t pR0 = 0U; uint32_t pNr = 0U;
    for (uint32_t step = 0U; step < nTiles; ++step) {
        uint32_t p = step & 1U;
        uint32_t inOff = p ? RsSymUb::SLOT1 : RsSymUb::SLOT0;
        uint32_t r0 = ((nTiles - 1U) - step) * rSlot; uint32_t nr = (encRows - r0 < rSlot) ? (encRows - r0) : rSlot;
        QscWaitFlag2<PIPE_MTE2, PIPE_V>(p); QscWaitFlag2<PIPE_MTE3, PIPE_V>(p);
        for (uint32_t r = 0U; r < nr; ++r) {
            uint32_t ro = r * (C << 2);
            vmul(UbF32Dyn(RsSymUb::P2_W0 + ro), UbF32Dyn(inOff + ro), UbF32<RsSymUb::ACC>(), nVecC8, 1, 1, 1, 8, 8, 8);
        }
        if (step >= 1U) {
            QscRsDrainPrevTile<false>(xPtr, qRawPtr, qOutPtr, 1U - p, pR0, pNr, encStart, encRows,
                                      C, nVecC, rSlot, nTiles, scratchEndRow, checkBound, step + 1U < nTiles, step + 1U);
        }
        QscRsSymPass2FinishTile(p ? RsSymUb::P2_OUT1 : RsSymUb::P2_OUT0, p ? RsSymUb::BM1 : RsSymUb::BM0,
                                p ? RsSymUb::BT1 : RsSymUb::BT0, p, nr * nVecC, static_cast<float>(qmin),
                                static_cast<float>(qmax), needClamp, checkBound);
        QscSetFlag2<PIPE_V, PIPE_MTE2>(p); QscSetFlag2<PIPE_V, PIPE_MTE3>(p);
        pR0 = r0; pNr = nr;
    }
    if (nTiles > 0U) {
        QscRsDrainPrevTile<false>(xPtr, qRawPtr, qOutPtr, (nTiles - 1U) & 1U, pR0, pNr, encStart, encRows,
                                  C, nVecC, rSlot, nTiles, scratchEndRow, checkBound, false, 0U);
    }
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
}

QSC_INLINE void QuantRowSplitSymBody(
    GM_ADDR xGm, GM_ADDR sGm, GM_ADDR zGm, GM_ADDR qGm,
    uint64_t rcPacked, uint64_t cfgPacked, float qHiF, float qLoDivF)
{
    AscendC::ICachePreLoad(2);
    volatile __ubuf__ uint64_t* svU = reinterpret_cast<volatile __ubuf__ uint64_t*>(static_cast<uint64_t>(RsSymUb::SAVED));
    svU[0] = reinterpret_cast<uint64_t>(xGm); svU[1] = reinterpret_cast<uint64_t>(sGm);
    svU[2] = reinterpret_cast<uint64_t>(zGm); svU[3] = reinterpret_cast<uint64_t>(qGm);
    svU[4] = rcPacked; svU[5] = cfgPacked;
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t nCores = static_cast<uint32_t>(get_block_num());
    uint32_t R = static_cast<uint32_t>(rcPacked & 0xFFFFFFFFULL);
    uint32_t C = static_cast<uint32_t>(rcPacked >> 32);
    const uint32_t safeCores = (nCores > 0U) ? nCores : 1U;
    const uint32_t safeC = (C > 0U) ? C : 1U;
    uint32_t baseRows = R / safeCores; uint32_t remRows = R - baseRows * safeCores;
    uint32_t encStart = cid * baseRows + ((cid < remRows) ? cid : remRows);
    uint32_t encRows = baseRows + ((cid < remRows) ? 1U : 0U);
    uint32_t rSlotRaw = 8192U / safeC;
    uint32_t rSlot = (rSlotRaw > 0U) ? rSlotRaw : 1U;
    uint32_t nTiles = (encRows + rSlot - 1U) / rSlot;
    RowSplitSymPass1(reinterpret_cast<__gm__ float*>(xGm), encStart, encRows, C, rSlot, nTiles);
    if (__builtin_expect(!RowSplitSymStep15(cid, nCores, C, qHiF, qLoDivF), 0)) {
        RowSplitSymColdFromUb(cid, nCores);
        return;
    }
    RowSplitSymPass2(encStart, encRows, C, rSlot, nTiles, nCores << 2);
}

}  // namespace QuantV4
#endif
