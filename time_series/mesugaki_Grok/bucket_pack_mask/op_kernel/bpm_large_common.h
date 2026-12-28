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

#include "bpm_common.h"

#if !defined(__DAV_C220_CUBE__)
namespace bucket_v4 {

template <uint32_t UB_BUF, uint32_t SLAB_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitMaskSlab(
    __gm__ uint8_t* maskGm, uint32_t off, uint32_t rem) {
    while (rem > 0u) {
        uint32_t n = (rem > SLAB_BYTES) ? SLAB_BYTES : rem;
        BpmCopyUbToGmB8(maskGm + off, BpmUb<uint8_t, UB_BUF>(), n);
        off += n;
        rem -= n;
    }
}

template <uint32_t UB_M1, uint32_t UB_M0, uint32_t UB_PAD, uint32_t M_SLAB, uint32_t P_SLAB>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitBucketMaskAndPad(
    __gm__ uint8_t* maskGm, __gm__ uint8_t* packedGm,
    uint32_t baseRow, uint32_t used, uint32_t cap, uint32_t rowBytes, uint32_t elemBytes) {
    BpmEmitMaskSlab<UB_M1, M_SLAB>(maskGm, baseRow, used);
    if (used >= cap) {
        return;
    }
    uint32_t padRows = cap - used;
    BpmEmitMaskSlab<UB_M0, M_SLAB>(maskGm, baseRow + used, padRows);
    if (rowBytes == 0u) {
        return;
    }
    uint32_t pRem = padRows * rowBytes;
    uint32_t pOff = (baseRow + used) * rowBytes;
    while (pRem > 0u) {
        uint32_t n = (pRem > P_SLAB) ? P_SLAB : pRem;
        BpmCopyUbToGm1D(packedGm + pOff, BpmUb<uint8_t, UB_PAD>(), n, elemBytes);
        pOff += n;
        pRem -= n;
    }
}

template <uint32_t UB_BUF, uint32_t SLAB_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmWriteMaskSegment(
    __gm__ uint8_t* maskGm, uint64_t segStart, uint64_t segLen,
    uint64_t myStart, uint64_t myEnd) {
    uint64_t segEnd = segStart + segLen;
    if (segEnd <= myStart || segStart >= myEnd) {
        return;
    }
    uint64_t lo = (myStart > segStart) ? myStart : segStart;
    uint64_t hi = (myEnd < segEnd) ? myEnd : segEnd;
    uint64_t rem = hi - lo;
    uint64_t off = lo;
    while (rem > 0ULL) {
        uint32_t n = (rem > SLAB_BYTES) ? SLAB_BYTES : static_cast<uint32_t>(rem);
        BpmCopyUbToGmB8(maskGm + off, BpmUb<uint8_t, UB_BUF>(), n);
        off += n;
        rem -= n;
    }
}

template <uint32_t UB_PAD, uint32_t PAD_SLAB, uint32_t STATIC_EB = 0u>
static __aicore__ __attribute__((always_inline)) inline void BpmWritePadSegment(
    __gm__ uint8_t* packedGm, uint64_t dstBaseBytes, uint64_t segBytes,
    uint64_t pStart, uint64_t pEnd, uint64_t& curPad, uint32_t elemBytes) {
    uint64_t segEnd = curPad + segBytes;
    if (segEnd > pStart && curPad < pEnd) {
        uint64_t lo = (pStart > curPad) ? (pStart - curPad) : 0ULL;
        uint64_t hi = (pEnd < segEnd) ? (pEnd - curPad) : segBytes;
        uint64_t dstOff = dstBaseBytes + lo;
        uint64_t rem = hi - lo;
        while (rem > 0ULL) {
            uint32_t n = (rem > PAD_SLAB) ? PAD_SLAB : static_cast<uint32_t>(rem);
            if constexpr (STATIC_EB != 0u) {
                BpmCopyUbToGmFast<STATIC_EB>(packedGm + dstOff, BpmUb<uint8_t, UB_PAD>(), n);
            } else {
                BpmCopyUbToGm1D(packedGm + dstOff, BpmUb<uint8_t, UB_PAD>(), n, elemBytes);
            }
            dstOff += n;
            rem -= n;
        }
    }
    curPad = segEnd;
}

template <uint32_t UB_OFF, uint32_t UB_MASK1, uint32_t UB_MASK0, uint32_t UB_PAD, uint8_t PAD_REPS>
static __aicore__ __attribute__((always_inline)) inline void BpmLargePrep(
    GM_ADDR offsets, uint32_t batch, uint32_t padWord) {
    BpmCopyGmToUbB32(BpmUb<uint8_t, UB_OFF>(), offsets, (batch + 1u) << 2);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(BpmUb<int32_t, UB_MASK1>(), 0x01010101, 16, 1, 1, 8, 8);
    vector_dup(BpmUb<int32_t, UB_MASK0>(), 0, 16, 1, 1, 8, 8);
    vector_dup(BpmUb<int32_t, UB_PAD>(), static_cast<int32_t>(padWord), PAD_REPS, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
}

template <uint32_t UB_MASK1, uint32_t UB_MASK0>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitLargeMask(
    GM_ADDR mask, __ubuf__ const int32_t* capSrc, uint32_t numBuckets, uint32_t uCap,
    uint32_t id, uint32_t cores, uint64_t invCores) {
    uint64_t totalMask = static_cast<uint64_t>(numBuckets) * uCap;
    uint64_t mStart = 0ULL;
    uint64_t mEnd = 0ULL;
    if (totalMask <= 1024ULL) {
        if (id == 0u) {
            mEnd = totalMask;
        }
    } else {
        BpmSlice512(totalMask, id, cores, invCores, mStart, mEnd);
    }
    if (mStart >= mEnd) {
        return;
    }
    __gm__ uint8_t* maskGm = reinterpret_cast<__gm__ uint8_t*>(mask);
    #pragma unroll 1
    for (uint32_t g = 0u; g < numBuckets; ++g) {
        uint64_t used = static_cast<uint64_t>(static_cast<uint32_t>(capSrc[g]));
        uint64_t gb = static_cast<uint64_t>(g) * uCap;
        BpmWriteMaskSegment<UB_MASK1, 4096u>(maskGm, gb, used, mStart, mEnd);
        if (used < uCap) {
            BpmWriteMaskSegment<UB_MASK0, 4096u>(maskGm, gb + used, uCap - used, mStart, mEnd);
        }
    }
}

template <uint32_t UB_PAD, uint32_t PAD_SLOT, uint32_t STATIC_EB = 0u>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitLargePad(
    GM_ADDR packed, __ubuf__ const int32_t* capSrc, uint32_t numBuckets, uint32_t uCap,
    uint64_t totalValidRows, uint64_t rowBytes, uint32_t id, uint32_t cores, uint64_t invCores,
    uint32_t elemBytes) {
    uint64_t totalPadRows = static_cast<uint64_t>(numBuckets) * uCap - totalValidRows;
    if (totalPadRows == 0ULL || rowBytes == 0ULL) {
        return;
    }
    uint64_t pStart = 0ULL;
    uint64_t pEnd = 0ULL;
    BpmSlice512(totalPadRows * rowBytes, id, cores, invCores, pStart, pEnd);
    if (pStart >= pEnd) {
        return;
    }
    __gm__ uint8_t* dstGm = reinterpret_cast<__gm__ uint8_t*>(packed);
    uint64_t curPad = 0ULL;
    #pragma unroll 1
    for (uint32_t g = 0u; g < numBuckets; ++g) {
        uint32_t used = static_cast<uint32_t>(capSrc[g]);
        if (used >= uCap) {
            continue;
        }
        uint64_t dstBase = (static_cast<uint64_t>(g) * uCap + used) * rowBytes;
        uint64_t segBytes = static_cast<uint64_t>(uCap - used) * rowBytes;
        BpmWritePadSegment<UB_PAD, PAD_SLOT, STATIC_EB>(
            dstGm, dstBase, segBytes, pStart, pEnd, curPad, elemBytes);
        if (curPad >= pEnd) {
            break;
        }
    }
}

template <uint32_t UB_S0, uint32_t UB_S1, uint32_t SLOT_BYTES, uint32_t STATIC_EB = 0u>
struct BpmPingPongCopier {
    uint32_t cur;
    bool hasPending;
    bool mte3Busy0;
    bool mte3Busy1;
    uint64_t pendDstOff;
    uint32_t pendLen;
    uint32_t elemBytes;

    __aicore__ __attribute__((always_inline)) inline void Init(uint32_t eb) {
        cur = 0u;
        hasPending = false;
        mte3Busy0 = false;
        mte3Busy1 = false;
        pendDstOff = 0ULL;
        pendLen = 0u;
        elemBytes = eb;
    }

    __aicore__ __attribute__((always_inline)) inline void LoadUb(
        __ubuf__ void* dst, __gm__ const void* src, uint32_t len) const {
        if constexpr (STATIC_EB != 0u) {
            BpmCopyGmToUbFast<STATIC_EB>(dst, src, len);
        } else {
            BpmCopyGmToUb1D(dst, src, len, elemBytes);
        }
    }

    __aicore__ __attribute__((always_inline)) inline void StoreUb(
        __gm__ void* dst, __ubuf__ const void* src, uint32_t len) const {
        if constexpr (STATIC_EB != 0u) {
            BpmCopyUbToGmFast<STATIC_EB>(dst, src, len);
        } else {
            BpmCopyUbToGm1D(dst, src, len, elemBytes);
        }
    }

    template <uint32_t CUR_UB, uint32_t PREV_UB, event_t CUR_EV, event_t PREV_EV>
    __aicore__ __attribute__((always_inline)) inline void StepSlot(
        __gm__ const uint8_t* srcGm, __gm__ uint8_t* dstGm,
        uint64_t srcOff, uint32_t len, bool& curBusy, bool& prevBusy) {
        if (curBusy) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, CUR_EV);
            curBusy = false;
        }
        LoadUb(BpmUb<uint8_t, CUR_UB>(), srcGm + srcOff, len);
        set_flag(PIPE_MTE2, PIPE_MTE3, CUR_EV);
        if (hasPending) {
            wait_flag(PIPE_MTE2, PIPE_MTE3, PREV_EV);
            StoreUb(dstGm + pendDstOff, BpmUb<uint8_t, PREV_UB>(), pendLen);
            set_flag(PIPE_MTE3, PIPE_MTE2, PREV_EV);
            prevBusy = true;
        }
    }

    __aicore__ __attribute__((always_inline)) inline void SubmitChunk(
        __gm__ const uint8_t* srcGm, __gm__ uint8_t* dstGm,
        uint64_t srcOff, uint64_t dstOff, uint32_t len) {
        if (cur == 0u) {
            StepSlot<UB_S0, UB_S1, EVENT_ID0, EVENT_ID1>(srcGm, dstGm, srcOff, len, mte3Busy0, mte3Busy1);
        } else {
            StepSlot<UB_S1, UB_S0, EVENT_ID1, EVENT_ID0>(srcGm, dstGm, srcOff, len, mte3Busy1, mte3Busy0);
        }
        pendDstOff = dstOff;
        pendLen = len;
        hasPending = true;
        cur ^= 1u;
    }

    __aicore__ __attribute__((always_inline)) inline void SubmitSpan(
        __gm__ const uint8_t* srcGm, __gm__ uint8_t* dstGm,
        uint64_t sOff, uint64_t dOff, uint64_t rem) {
        while (rem > 0ULL) {
            uint32_t chunk = (rem > SLOT_BYTES) ? SLOT_BYTES : static_cast<uint32_t>(rem);
            SubmitChunk(srcGm, dstGm, sOff, dOff, chunk);
            sOff += chunk;
            dOff += chunk;
            rem -= chunk;
        }
    }

    __aicore__ __attribute__((always_inline)) inline void EmitRun(
        __gm__ const uint8_t* srcGm, __gm__ uint8_t* dstGm,
        uint64_t sRow, uint64_t dRow, uint64_t nRows, uint64_t rowBytes,
        uint64_t myStart, uint64_t myEnd, uint64_t& curStream) {
        uint64_t rBytes = nRows * rowBytes;
        uint64_t rEnd = curStream + rBytes;
        if (rEnd > myStart && curStream < myEnd) {
            uint64_t lo = (myStart > curStream) ? (myStart - curStream) : 0ULL;
            uint64_t hi = (myEnd < rEnd) ? (myEnd - curStream) : rBytes;
            SubmitSpan(srcGm, dstGm, sRow * rowBytes + lo, dRow * rowBytes + lo, hi - lo);
        }
        curStream = rEnd;
    }

    template <uint32_t UB_OFF, event_t EV>
    __aicore__ __attribute__((always_inline)) inline void FlushOne(__gm__ uint8_t* dstGm, bool& busy) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EV);
        StoreUb(dstGm + pendDstOff, BpmUb<uint8_t, UB_OFF>(), pendLen);
        set_flag(PIPE_MTE3, PIPE_MTE2, EV);
        busy = true;
    }

    __aicore__ __attribute__((always_inline)) inline void FlushPending(__gm__ uint8_t* dstGm) {
        if (!hasPending) {
            return;
        }
        if (cur == 1u) {
            FlushOne<UB_S0, EVENT_ID0>(dstGm, mte3Busy0);
        } else {
            FlushOne<UB_S1, EVENT_ID1>(dstGm, mte3Busy1);
        }
        hasPending = false;
    }

    __aicore__ __attribute__((always_inline)) inline void DrainFlags() {
        if (mte3Busy0) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            mte3Busy0 = false;
        }
        if (mte3Busy1) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            mte3Busy1 = false;
        }
    }
};

template <uint32_t UB_S0, uint32_t UB_S1, uint32_t DATA_SLOT>
struct BpmRowRunCopier {
    BpmPingPongCopier<UB_S0, UB_S1, DATA_SLOT, 0u> copier;
    __gm__ const uint8_t* srcGm;
    __gm__ uint8_t* dstGm;
    uint64_t rowBytes;
    uint64_t myStart;
    uint64_t myEnd;
    uint64_t curStream;
    uint64_t runSrc;
    uint64_t runDst;
    uint64_t runLen;
    bool hasRun;
    bool needCopy;

    __aicore__ __attribute__((always_inline)) inline void Init(
        GM_ADDR seqs, GM_ADDR packed, uint64_t rb, uint64_t s, uint64_t e, uint32_t eb) {
        copier.Init(eb);
        srcGm = reinterpret_cast<__gm__ const uint8_t*>(seqs);
        dstGm = reinterpret_cast<__gm__ uint8_t*>(packed);
        rowBytes = rb;
        myStart = s;
        myEnd = e;
        curStream = 0ULL;
        runSrc = 0ULL;
        runDst = 0ULL;
        runLen = 0ULL;
        hasRun = false;
        needCopy = (s < e);
    }

    __aicore__ __attribute__((always_inline)) inline void PushRow(uint32_t s0, int32_t dstRow, int32_t len) {
        uint64_t d = static_cast<uint64_t>(static_cast<uint32_t>(dstRow));
        uint64_t ulen = static_cast<uint64_t>(static_cast<uint32_t>(len));
        if (hasRun && static_cast<uint64_t>(s0) == runSrc + runLen && d == runDst + runLen) {
            runLen += ulen;
            return;
        }
        if (hasRun) {
            copier.EmitRun(srcGm, dstGm, runSrc, runDst, runLen, rowBytes, myStart, myEnd, curStream);
            if (curStream >= myEnd) {
                hasRun = false;
                needCopy = false;
                copier.FlushPending(dstGm);
                return;
            }
        }
        runSrc = s0;
        runDst = d;
        runLen = ulen;
        hasRun = true;
    }

    __aicore__ __attribute__((always_inline)) inline void EmitTail() {
        if (hasRun && curStream < myEnd) {
            copier.EmitRun(srcGm, dstGm, runSrc, runDst, runLen, rowBytes, myStart, myEnd, curStream);
        }
    }

    __aicore__ __attribute__((always_inline)) inline void FlushAndDrain() {
        copier.FlushPending(dstGm);
        copier.DrainFlags();
    }
};

struct BpmOff64Cursor {
    __ubuf__ const uint64_t* off64;
    uint64_t pw;
    int32_t cur;

    __aicore__ __attribute__((always_inline)) inline void Init(__ubuf__ const uint64_t* ptr) {
        off64 = ptr;
        pw = ptr[0];
        cur = static_cast<int32_t>(pw & 0xFFFFFFFFULL);
    }

    __aicore__ __attribute__((always_inline)) inline int32_t Next(uint32_t b, uint32_t& s0) {
        int32_t nxt = BpmReadNextOff64(off64, b, pw);
        int32_t len = nxt - cur;
        s0 = static_cast<uint32_t>(cur);
        cur = nxt;
        return len;
    }
};

template <uint32_t UB_INV>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitEmptyInvFull(
    GM_ADDR inverse, uint32_t batch, uint32_t id) {
    if (id == 0u) {
        BpmFillUbWords(BpmUb<int32_t, UB_INV>(), (batch + 63u) & ~63u, -1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        BpmCopyUbToGmB32(inverse, BpmUb<uint8_t, UB_INV>(), batch << 2);
    }
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t UB_CAPS, uint32_t UB_MASK1, uint32_t UB_MASK0,
          uint32_t UB_PAD, uint32_t PAD_SLOT, uint32_t STATIC_EB = 0u>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitLargeCapsMaskPad(
    GM_ADDR caps, GM_ADDR mask, GM_ADDR packed, __ubuf__ const int32_t* capSrc,
    uint32_t numBuckets, uint32_t uCap, uint64_t totalValidRows, uint64_t rowBytes,
    uint32_t id, uint32_t cores, uint64_t invCores, uint32_t elemBytes) {
    if (id == 0u) {
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
        BpmCopyUbToGmB32(caps, BpmUb<uint8_t, UB_CAPS>(), numBuckets << 2);
    }
    BpmEmitLargeMask<UB_MASK1, UB_MASK0>(mask, capSrc, numBuckets, uCap, id, cores, invCores);
    BpmEmitLargePad<UB_PAD, PAD_SLOT, STATIC_EB>(
        packed, capSrc, numBuckets, uCap, totalValidRows, rowBytes, id, cores, invCores, elemBytes);
}

template <uint32_t STATIC_EB>
static __aicore__ __attribute__((always_inline)) inline void BpmTinyDirectLoadOne(
    __gm__ const uint8_t* srcGm, uint32_t sRow, int32_t len, uint32_t rowBytes,
    uint32_t elemBytes, uint32_t& ubCur) {
    if (rowBytes == 0u) {
        return;
    }
    uint32_t nbytes = static_cast<uint32_t>(len) * rowBytes;
    if constexpr (STATIC_EB != 0u) {
        BpmTinyElemDma<STATIC_EB>::GmToUb(
            BpmUbAt<uint8_t>(ubCur), srcGm + static_cast<uint64_t>(sRow) * rowBytes, nbytes);
    } else {
        BpmCopyGmToUb1D(
            BpmUbAt<uint8_t>(ubCur), srcGm + static_cast<uint64_t>(sRow) * rowBytes, nbytes, elemBytes);
    }
    ubCur += BpmAlign32(nbytes);
}

template <uint32_t STATIC_EB, uint32_t UB_DATA>
static __aicore__ __attribute__((always_inline)) inline void BpmTinyDirectEmitData(
    __ubuf__ const int32_t* off, __ubuf__ const int32_t* inv, __gm__ uint8_t* dstGm,
    uint32_t B, uint32_t rowBytes, uint32_t elemBytes) {
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    uint32_t outCur = UB_DATA;
    int32_t cur = off[0];
    #pragma unroll 1
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t nxt = off[b + 1u];
        uint32_t len = static_cast<uint32_t>(nxt - cur);
        cur = nxt;
        int32_t dstRow = inv[b];
        if (dstRow >= 0 && len > 0u) {
            uint32_t nbytes = len * rowBytes;
            uint64_t dOff = static_cast<uint64_t>(static_cast<uint32_t>(dstRow)) * rowBytes;
            if constexpr (STATIC_EB != 0u) {
                BpmTinyElemDma<STATIC_EB>::UbToGm(dstGm + dOff, BpmUbAt<const uint8_t>(outCur), nbytes);
            } else {
                BpmCopyUbToGm1D(dstGm + dOff, BpmUbAt<const uint8_t>(outCur), nbytes, elemBytes);
            }
            outCur += BpmAlign32(nbytes);
        }
    }
}

}  // namespace bucket_v4
#endif
