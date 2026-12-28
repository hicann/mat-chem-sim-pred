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

#include "swg_vec_ops.h"

namespace sliding_v2 {

#if !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void ExpandTinyIdxWideW(
    uint32_t ubIdx, uint32_t P, uint32_t W, uint32_t S)
{
    __ubuf__ int32_t* idxI32 = UbPtr<int32_t>(ubIdx);
    for (uint32_t d = 8u; d < W; d <<= 1) {
        set_vector_mask(0ULL, (1ULL << d) - 1ULL);
        vadds(idxI32 + d, idxI32, static_cast<int32_t>(d), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    uint32_t curP = 1u;
    while (curP < P) {
        uint32_t addP = P - curP;
        if (addP > curP) {
            addP = curP;
        }
        uint32_t elems = addP * W;
        int32_t delta = static_cast<int32_t>(curP * S);
        if (elems < 64u) {
            set_vector_mask(0ULL, (1ULL << elems) - 1ULL);
            vadds(idxI32 + curP * W, idxI32, delta, 1, 1, 1, 8, 8);
        } else {
            set_vector_mask(0ULL, ~0ULL);
            vadds(idxI32 + curP * W, idxI32, delta, static_cast<uint8_t>((elems + 63u) >> 6), 1, 1, 8, 8);
        }
        if (curP + addP < P) {
            pipe_barrier(PIPE_V);
        }
        curP += addP;
    }
}

static __aicore__ __attribute__((always_inline)) inline void VcopyTinyMultiBlk(
    uint32_t ubOut, uint32_t ubX, uint32_t P, uint32_t winBlk, uint32_t strideBlk)
{
    uint32_t nFull = P >> 3;
    uint32_t rem = P & 7u;
    if (nFull > 0u) {
        uint8_t dBlk = static_cast<uint8_t>(winBlk);
        uint8_t sBlk = static_cast<uint8_t>(strideBlk);
        uint8_t dRep = static_cast<uint8_t>(winBlk << 3);
        uint8_t sRep = static_cast<uint8_t>(strideBlk << 3);
        for (uint32_t b = 0u; b < winBlk; ++b) {
            vcopy(UbPtr<uint32_t>(ubOut) + (b << 3), UbPtr<uint32_t>(ubX) + (b << 3),
                  static_cast<uint8_t>(nFull), dBlk, sBlk, dRep, sRep);
        }
    }
    if (rem > 0u) {
        uint32_t winU32 = winBlk << 3;
        uint32_t strideU32 = strideBlk << 3;
        SetMaskU32Blocks(winBlk);
        __ubuf__ uint32_t* oPtr = UbPtr<uint32_t>(ubOut) + (nFull << 3) * winU32;
        __ubuf__ uint32_t* iPtr = UbPtr<uint32_t>(ubX) + (nFull << 3) * strideU32;
        for (uint32_t k = 0u; k < rem; ++k) {
            vcopy(oPtr, iPtr, 1, 1, 1, 0, 0);
            oPtr += winU32;
            iPtr += strideU32;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunTinyVcopyW8(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    uint32_t P = static_cast<uint32_t>(cfg & 0xFFFULL);
    uint32_t S = static_cast<uint32_t>((cfg >> 12) & 0xFFFFULL);
    set_mask_norm();
    constexpr uint32_t UB_X   = 0u;
    constexpr uint32_t UB_OUT = 40960u;
    constexpr uint32_t UB_IDX = 57856u;

    uint32_t spanBytes = ((P - 1u) * S + 8u) << 2;
    uint32_t totalPts = P << 3;
    uint32_t strideBlk = S >> 3;

    copy_gm_to_ubuf(UbPtr<uint8_t>(UB_X), x, 0, 1, static_cast<uint16_t>(spanBytes >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    SeedTinyIdx8(UB_IDX);
    ExpandTinyIdxW8(UB_IDX, P, S);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, ~0ULL);
    vcopy(UbPtr<uint32_t>(UB_OUT), UbPtr<uint32_t>(UB_X),
          static_cast<uint8_t>((P + 7u) >> 3), 1, static_cast<uint8_t>(strideBlk),
          8, static_cast<uint8_t>(strideBlk << 3));
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);

    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(index, UbPtr<uint8_t>(UB_IDX), 0, 1, static_cast<uint16_t>(totalPts >> 3), 0, 0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(out, UbPtr<uint8_t>(UB_OUT), 0, 1, static_cast<uint16_t>(totalPts >> 3), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void RunTinyVcopy(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    uint32_t P = static_cast<uint32_t>(cfg & 0xFFFULL);
    uint32_t W = static_cast<uint32_t>((cfg >> 12) & 0xFFULL);
    uint32_t S = static_cast<uint32_t>((cfg >> 20) & 0xFFFFULL);
    uint32_t C = static_cast<uint32_t>((cfg >> 36) & 0xFFFULL);
    set_mask_norm();
    constexpr uint32_t UB_X   = 0u;
    constexpr uint32_t UB_OUT = 40960u;
    constexpr uint32_t UB_IDX = 57856u;

    uint32_t spanBytes = (((P - 1u) * S + W) * C) << 2;
    uint32_t totalPts = P * W;
    uint32_t outBytes = (totalPts * C) << 2;
    uint32_t idxBytes = totalPts << 2;

    copy_gm_to_ubuf(UbPtr<uint8_t>(UB_X), x, 0, 1, static_cast<uint16_t>(spanBytes >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    SeedTinyIdx8(UB_IDX);
    if (W == 8u) {
        ExpandTinyIdxW8(UB_IDX, P, S);
    } else {
        ExpandTinyIdxWideW(UB_IDX, P, W, S);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(index, UbPtr<uint8_t>(UB_IDX), 0, 1, static_cast<uint16_t>(idxBytes >> 5), 0, 0);

    uint32_t winBlk = (W * C) >> 3;
    uint32_t strideBlk = (S * C) >> 3;
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(0ULL, ~0ULL);
    if (winBlk == 1u) {
        vcopy(UbPtr<uint32_t>(UB_OUT), UbPtr<uint32_t>(UB_X),
              static_cast<uint8_t>((P + 7u) >> 3), 1, static_cast<uint8_t>(strideBlk),
              8, static_cast<uint8_t>(strideBlk << 3));
    } else {
        VcopyTinyMultiBlk(UB_OUT, UB_X, P, winBlk, strideBlk);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(out, UbPtr<uint8_t>(UB_OUT), 0, 1, static_cast<uint16_t>(outBytes >> 5), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void ExecContigAlignedOneShot(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t pStart, uint32_t myPts, uint32_t padPts, uint32_t C)
{
    constexpr uint32_t UB_X   = 0u;
    constexpr uint32_t UB_IDX = 82176u;

    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(out);
    __gm__ uint8_t* idxGm = reinterpret_cast<__gm__ uint8_t*>(index);
    uint64_t rowBytes = static_cast<uint64_t>(C) << 2;
    uint16_t outBlk = static_cast<uint16_t>((myPts * C) >> 3);
    uint64_t outByteOff = static_cast<uint64_t>(pStart) * rowBytes;
    uint64_t idxByteOff = static_cast<uint64_t>(pStart) << 2;

    copy_gm_to_ubuf(UbPtr<uint8_t>(UB_X), const_cast<__gm__ uint8_t*>(xGm + outByteOff),
                    0, 1, outBlk, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    BuildArangeI32(UB_IDX, pStart, 1u, padPts, false);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(idxGm + idxByteOff, UbPtr<uint8_t>(UB_IDX),
                    0, 1, static_cast<uint16_t>(myPts >> 3), 0, 0);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(outGm + outByteOff, UbPtr<uint8_t>(UB_X), 0, 1, outBlk, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void RunContigUniform(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t corePts, uint32_t C)
{
    set_mask_norm();
    uint32_t pStart = static_cast<uint32_t>(get_block_idx()) * corePts;
    ExecContigAlignedOneShot(x, out, index, pStart, corePts, Align64(corePts), C);
}

static __aicore__ __attribute__((always_inline)) inline void RunContigOneshotA32(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    uint32_t C     = static_cast<uint32_t>(cfg & 0x3FFULL);
    uint32_t uBase = static_cast<uint32_t>((cfg >> 10) & 0x3FFFFULL);
    uint32_t uRem  = static_cast<uint32_t>((cfg >> 28) & 0x3FFULL);
    set_mask_norm();
    SwgCoreRange u = ComputeCorePartition(uBase, uRem);
    if (u.count == 0u) {
        return;
    }
    uint32_t pStart = u.start << 7;
    uint32_t myPts  = u.count << 7;
    ExecContigAlignedOneShot(x, out, index, pStart, myPts, myPts, C);
}

static __aicore__ __attribute__((always_inline)) inline void RunContigOneshot(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t totalPts, uint32_t C, uint32_t unitPts, uint32_t uBase, uint32_t uRem, uint32_t aligned32)
{
    set_mask_norm();
    SwgCoreRange range = ComputeClampedUnitRange(totalPts, unitPts, uBase, uRem);
    if (range.count == 0u) {
        return;
    }

    constexpr uint32_t UB_X   = 0u;
    constexpr uint32_t UB_IDX = 82176u;

    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(out);
    __gm__ uint8_t* idxGm = reinterpret_cast<__gm__ uint8_t*>(index);
    uint64_t rowBytes = static_cast<uint64_t>(C) << 2;
    uint32_t myOutBytes = range.count * static_cast<uint32_t>(rowBytes);
    uint32_t myIdxBytes = range.count << 2;
    uint64_t outByteOff = static_cast<uint64_t>(range.start) * rowBytes;
    uint64_t idxByteOff = static_cast<uint64_t>(range.start) << 2;

    if (aligned32 != 0u) {
        copy_gm_to_ubuf(UbPtr<uint8_t>(UB_X), const_cast<__gm__ uint8_t*>(xGm + outByteOff),
                        0, 1, static_cast<uint16_t>(myOutBytes >> 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(outGm + outByteOff, UbPtr<uint8_t>(UB_X),
                        0, 1, static_cast<uint16_t>(myOutBytes >> 5), 0, 0);
    } else {
        LoadContigB32(UbPtr<uint8_t>(UB_X), xGm + outByteOff, myOutBytes);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        StoreContigB32(outGm + outByteOff, UbPtr<uint8_t>(UB_X), myOutBytes);
    }

    BuildArangeI32(UB_IDX, range.start, 1u, Align64(range.count), false);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    StoreIdxAlignedOrContig(idxGm + idxByteOff, UbPtr<uint8_t>(UB_IDX), myIdxBytes, aligned32 != 0u);
    pipe_barrier(PIPE_MTE3);
}

struct SwgContigStreamLayout {
    uint32_t ubX[2];
    uint32_t ubIdx[2];
    uint32_t tilePts;
};

template <uint32_t Slot>
static __aicore__ __attribute__((always_inline)) inline void StepContigStreamSlot(
    __gm__ const uint8_t* xGm, __gm__ uint8_t* outGm, __gm__ uint8_t* idxGm,
    const SwgContigStreamLayout& lay, uint32_t ubPat, uint32_t patLen,
    uint64_t rowBytes, uint32_t pos, uint32_t cur, uint32_t remNext, uint32_t& busy)
{
    constexpr uint32_t CUR_BIT = (Slot == 0u) ? 1u : 2u;
    constexpr uint32_t NXT_BIT = (Slot == 0u) ? 2u : 1u;
    constexpr event_t EV_X_CUR = (Slot == 0u) ? EVENT_ID0 : EVENT_ID1;
    constexpr event_t EV_X_NXT = (Slot == 0u) ? EVENT_ID1 : EVENT_ID0;
    constexpr event_t EV_IDX   = (Slot == 0u) ? EVENT_ID2 : EVENT_ID3;

    if ((busy & CUR_BIT) != 0u) {
        wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_IDX));
        busy &= ~CUR_BIT;
    }
    FillArangeFromPat(lay.ubIdx[Slot], ubPat, patLen, pos, cur);
    set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_IDX));

    if (remNext > 0u) {
        uint32_t nxt = (remNext > lay.tilePts) ? lay.tilePts : remNext;
        if ((busy & NXT_BIT) != 0u) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(EV_X_NXT));
        }
        LoadContigB32(UbPtr<uint8_t>(lay.ubX[Slot ^ 1u]),
                      xGm + static_cast<uint64_t>(pos + cur) * rowBytes,
                      nxt * static_cast<uint32_t>(rowBytes));
        set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(EV_X_NXT));
    }

    wait_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(EV_IDX));
    StoreContigB32(idxGm + (static_cast<uint64_t>(pos) << 2), UbPtr<uint8_t>(lay.ubIdx[Slot]), cur << 2);
    if (remNext > lay.tilePts) {
        set_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(EV_IDX));
        busy |= CUR_BIT;
    }

    wait_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(EV_X_CUR));
    StoreContigB32(outGm + static_cast<uint64_t>(pos) * rowBytes,
                   UbPtr<uint8_t>(lay.ubX[Slot]), cur * static_cast<uint32_t>(rowBytes));
    if (remNext > lay.tilePts) {
        set_flag(PIPE_MTE3, PIPE_MTE2, static_cast<event_t>(EV_X_CUR));
    }
}

static __aicore__ __attribute__((always_inline)) inline SwgContigStreamLayout SelectContigStreamLayout(uint32_t C)
{
    SwgContigStreamLayout lay;
    if (C <= 2u) {
        lay.ubX[0]   = 17408u;
        lay.ubX[1]   = 62464u;
        lay.ubIdx[0] = 107520u;
        lay.ubIdx[1] = 146432u;
        lay.tilePts  = (C == 1u) ? 9600u : 5504u;
        return lay;
    }
    lay.ubX[0]   = 17408u;
    lay.ubX[1]   = 82944u;
    lay.ubIdx[0] = 148480u;
    lay.ubIdx[1] = 164864u;
    lay.tilePts  = 16128u / C;
    if (lay.tilePts > 4032u) {
        lay.tilePts = 4032u;
    }
    if (lay.tilePts < 1u) {
        lay.tilePts = 1u;
    }
    return lay;
}

static __aicore__ __attribute__((always_inline)) inline void PrimeContigStream(
    __gm__ const uint8_t* xGm, const SwgContigStreamLayout& lay,
    uint32_t ubPat, uint32_t patLen, uint64_t rowBytes, const SwgCoreRange& range)
{
    uint32_t cur0 = (range.count > lay.tilePts) ? lay.tilePts : range.count;
    LoadContigB32(UbPtr<uint8_t>(lay.ubX[0]),
                  xGm + static_cast<uint64_t>(range.start) * rowBytes,
                  cur0 * static_cast<uint32_t>(rowBytes));
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    uint32_t patNeed = (range.count < patLen) ? Align64(range.count) : patLen;
    if (patNeed < 64u) {
        patNeed = 64u;
    }
    BuildArangeI32(ubPat, 0u, 1u, patNeed);
}

static __aicore__ __attribute__((always_inline)) inline void RunContigStream(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t totalPts, uint32_t C, uint32_t unitPts, uint32_t uBase, uint32_t uRem, uint32_t cacheMode)
{
    set_mask_norm();
    SwgCoreRange range = ComputeClampedUnitRange(totalPts, unitPts, uBase, uRem);
    if (range.count == 0u) {
        return;
    }
    constexpr uint32_t PAT_LEN = 4096u;
    constexpr uint32_t UB_PAT  = 768u;
    ApplyL2CacheHint(x, out, index, cacheMode);
    SwgContigStreamLayout lay = SelectContigStreamLayout(C);

    __gm__ const uint8_t* xGm = reinterpret_cast<__gm__ const uint8_t*>(x);
    __gm__ uint8_t* outGm = reinterpret_cast<__gm__ uint8_t*>(out);
    __gm__ uint8_t* idxGm = reinterpret_cast<__gm__ uint8_t*>(index);
    uint64_t rowBytes = static_cast<uint64_t>(C) << 2;
    PrimeContigStream(xGm, lay, UB_PAT, PAT_LEN, rowBytes, range);

    uint32_t done = 0u;
    uint32_t slot = 0u;
    uint32_t busy = 0u;
    while (done < range.count) {
        uint32_t cur = range.count - done;
        if (cur > lay.tilePts) {
            cur = lay.tilePts;
        }
        uint32_t remNext = range.count - done - cur;
        uint32_t pos = range.start + done;
        if (slot == 0u) {
            StepContigStreamSlot<0u>(xGm, outGm, idxGm, lay, UB_PAT, PAT_LEN, rowBytes, pos, cur, remNext, busy);
        } else {
            StepContigStreamSlot<1u>(xGm, outGm, idxGm, lay, UB_PAT, PAT_LEN, rowBytes, pos, cur, remNext, busy);
        }
        done += cur;
        slot ^= 1u;
    }
    pipe_barrier(PIPE_MTE3);
}

#endif

}  // namespace sliding_v2
