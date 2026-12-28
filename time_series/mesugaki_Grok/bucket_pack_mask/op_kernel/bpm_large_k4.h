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

#include "bpm_large_common.h"

#if !defined(__DAV_C220_CUBE__)
namespace bucket_v4 {

struct BpmK4Meta {
    uint32_t numBuckets;
    int32_t cap;
    int32_t base[4];
    uint64_t totalValidRows;
};

struct BpmK4Snap {
    bool foundStart;
    int32_t myRowStart;
    uint32_t myFirstB;
    int32_t myW0;
    int32_t myW1;
    int32_t myW2;
    int32_t myW3;
};

static __aicore__ __attribute__((always_inline)) inline BpmK4Meta BpmBuildK4Meta(
    int32_t c0, int32_t c1, int32_t c2, int32_t c3, __ubuf__ int32_t* capsUb) {
    BpmK4Meta m{};
    int32_t cs[4] = {c0, c1, c2, c3};
    int32_t remap[4] = {0, 0, 0, 0};
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (cs[k] > 0) {
            remap[k] = static_cast<int32_t>(m.numBuckets);
            capsUb[m.numBuckets] = cs[k];
            ++m.numBuckets;
            if (cs[k] > m.cap) {
                m.cap = cs[k];
            }
        }
    }
    for (uint32_t k = 0u; k < 4u; ++k) {
        m.base[k] = remap[k] * m.cap;
    }
    m.totalValidRows = static_cast<uint64_t>(c0) + static_cast<uint64_t>(c1) +
                       static_cast<uint64_t>(c2) + static_cast<uint64_t>(c3);
    return m;
}

static __aicore__ __attribute__((always_inline)) inline void BpmStepK4Snap(
    uint32_t b, int32_t cur, int32_t nxt, const LargeK4Plan& p,
    BpmK4Snap& snap, int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3) {
    if (!snap.foundStart && nxt > snap.myRowStart) {
        snap.foundStart = true;
        snap.myFirstB = b;
        snap.myW0 = c0;
        snap.myW1 = c1;
        snap.myW2 = c2;
        snap.myW3 = c3;
    }
    BpmAccumK4Cap(nxt - cur, p.b0, p.b1, p.b2, p.b3, c0, c1, c2, c3);
}

static __aicore__ __attribute__((always_inline)) inline BpmK4Meta BpmScanK4B1K(
    __ubuf__ const uint64_t* off64, uint32_t B, const LargeK4Plan& p,
    BpmK4Snap& snap, __ubuf__ int32_t* capsUb) {
    int32_t c0 = 0;
    int32_t c1 = 0;
    int32_t c2 = 0;
    int32_t c3 = 0;
    uint64_t pw = off64[0];
    uint32_t totalWords = (B + 2u) >> 1;
    uint64_t pwNxt = (totalWords > 1u) ? off64[1] : 0ULL;
    int32_t cur = static_cast<int32_t>(pw & 0xFFFFFFFFULL);
    int32_t nxt = static_cast<int32_t>(pw >> 32);
    BpmStepK4Snap(0u, cur, nxt, p, snap, c0, c1, c2, c3);
    cur = nxt;
    uint32_t b = 1u;
    #pragma unroll 1
    for (uint32_t wi = 1u; b < B; ++wi) {
        pw = pwNxt;
        if (wi + 1u < totalWords) {
            pwNxt = off64[wi + 1u];
        }
        int32_t n0 = static_cast<int32_t>(pw & 0xFFFFFFFFULL);
        BpmStepK4Snap(b, cur, n0, p, snap, c0, c1, c2, c3);
        cur = n0;
        ++b;
        if (b < B) {
            int32_t n1 = static_cast<int32_t>(pw >> 32);
            BpmStepK4Snap(b, cur, n1, p, snap, c0, c1, c2, c3);
            cur = n1;
            ++b;
        }
    }
    return BpmBuildK4Meta(c0, c1, c2, c3, capsUb);
}

static __aicore__ __attribute__((always_inline)) inline BpmK4Meta BpmScanK4Counts(
    __ubuf__ const uint64_t* off64, uint32_t B, const LargeK4Plan& p, __ubuf__ int32_t* capsUb) {
    int32_t c0 = 0;
    int32_t c1 = 0;
    int32_t c2 = 0;
    int32_t c3 = 0;
    uint64_t pw0 = off64[0];
    int32_t cur = static_cast<int32_t>(pw0 & 0xFFFFFFFFULL);
    int32_t nxt = static_cast<int32_t>(pw0 >> 32);
    BpmAccumK4Cap(nxt - cur, p.b0, p.b1, p.b2, p.b3, c0, c1, c2, c3);
    cur = nxt;
    uint32_t b = 1u;
    for (uint32_t wi = 1u; b < B; ++wi) {
        uint64_t pw = off64[wi];
        int32_t n0 = static_cast<int32_t>(pw & 0xFFFFFFFFULL);
        BpmAccumK4Cap(n0 - cur, p.b0, p.b1, p.b2, p.b3, c0, c1, c2, c3);
        cur = n0;
        ++b;
        if (b < B) {
            int32_t n1 = static_cast<int32_t>(pw >> 32);
            BpmAccumK4Cap(n1 - cur, p.b0, p.b1, p.b2, p.b3, c0, c1, c2, c3);
            cur = n1;
            ++b;
        }
    }
    return BpmBuildK4Meta(c0, c1, c2, c3, capsUb);
}

struct BpmByteRunState {
    bool hasRun;
    uint64_t src;
    uint64_t dst;
    uint64_t bytes;
};

template <uint32_t UB_S0, uint32_t UB_S1, uint32_t DATA_SLOT, uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmAppendByteRun(
    BpmPingPongCopier<UB_S0, UB_S1, DATA_SLOT, ELEM_BYTES>& copier,
    __gm__ const uint8_t* srcGm, __gm__ uint8_t* dstGm,
    uint64_t sOff, uint64_t dOff, uint64_t segLen, BpmByteRunState& run) {
    if (run.hasRun && sOff == run.src + run.bytes && dOff == run.dst + run.bytes) {
        run.bytes += segLen;
        return;
    }
    if (run.hasRun) {
        copier.SubmitSpan(srcGm, dstGm, run.src, run.dst, run.bytes);
    }
    run.src = sOff;
    run.dst = dOff;
    run.bytes = segLen;
    run.hasRun = true;
}

template <uint32_t UB_S0, uint32_t UB_S1, uint32_t DATA_SLOT, uint32_t ELEM_BYTES, uint32_t UB_OFF>
static __aicore__ __attribute__((always_inline)) inline void BpmRunLargeK4B1KCopy(
    BpmPingPongCopier<UB_S0, UB_S1, DATA_SLOT, ELEM_BYTES>& copier,
    GM_ADDR seqs, GM_ADDR packed, const LargeK4Plan& p, const BpmK4Meta& m,
    const BpmK4Snap& snap, uint64_t myByteStart, uint64_t myByteEnd) {
    if (snap.myFirstB >= p.batch || myByteStart >= myByteEnd) {
        return;
    }
    __gm__ const uint8_t* srcGm = reinterpret_cast<__gm__ const uint8_t*>(seqs);
    __gm__ uint8_t* dstGm = reinterpret_cast<__gm__ uint8_t*>(packed);
    uint64_t rowBytes = static_cast<uint64_t>(p.rowBytes);
    int32_t w0 = m.base[0] + snap.myW0;
    int32_t w1 = m.base[1] + snap.myW1;
    int32_t w2 = m.base[2] + snap.myW2;
    int32_t w3 = m.base[3] + snap.myW3;
    __ubuf__ const int32_t* off32 = BpmUb<int32_t, UB_OFF>();
    int32_t cur = off32[snap.myFirstB];
    BpmByteRunState run{false, 0ULL, 0ULL, 0ULL};
    #pragma unroll 1
    for (uint32_t b = snap.myFirstB; b < p.batch; ++b) {
        uint64_t sByteStart = static_cast<uint64_t>(static_cast<uint32_t>(cur)) * rowBytes;
        if (sByteStart >= myByteEnd) {
            break;
        }
        int32_t nxt = off32[b + 1u];
        int32_t len = nxt - cur;
        cur = nxt;
        int32_t dstRow = BpmSelectK4Row(len, p.b0, p.b1, p.b2, p.b3, w0, w1, w2, w3);
        uint64_t rBytes = static_cast<uint64_t>(static_cast<uint32_t>(len)) * rowBytes;
        uint64_t sByteEnd = sByteStart + rBytes;
        if (dstRow < 0 || sByteEnd <= myByteStart) {
            continue;
        }
        uint64_t lo = (myByteStart > sByteStart) ? (myByteStart - sByteStart) : 0ULL;
        uint64_t hi = (myByteEnd < sByteEnd) ? (myByteEnd - sByteStart) : rBytes;
        uint64_t dOff = static_cast<uint64_t>(static_cast<uint32_t>(dstRow)) * rowBytes + lo;
        BpmAppendByteRun(copier, srcGm, dstGm, sByteStart + lo, dOff, hi - lo, run);
    }
    if (run.hasRun) {
        copier.SubmitSpan(srcGm, dstGm, run.src, run.dst, run.bytes);
    }
    copier.FlushPending(dstGm);
}

template <uint32_t UB_OFF, uint32_t UB_INV>
static __aicore__ __attribute__((always_inline)) inline void BpmRunLargeK4B1KInv(
    GM_ADDR inverse, const LargeK4Plan& p, const BpmK4Meta& m) {
    __ubuf__ const int32_t* off32 = BpmUb<int32_t, UB_OFF>();
    __ubuf__ int32_t* invUb = BpmUb<int32_t, UB_INV>();
    int32_t w0 = m.base[0];
    int32_t w1 = m.base[1];
    int32_t w2 = m.base[2];
    int32_t w3 = m.base[3];
    int32_t cur = off32[0];
    #pragma unroll 1
    for (uint32_t b = 0u; b < p.batch; ++b) {
        int32_t nxt = off32[b + 1u];
        int32_t len = nxt - cur;
        cur = nxt;
        invUb[b] = BpmSelectK4Row(len, p.b0, p.b1, p.b2, p.b3, w0, w1, w2, w3);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
    BpmCopyUbToGmB32(inverse, BpmUb<uint8_t, UB_INV>(), p.batch << 2);
}

static __aicore__ __attribute__((always_inline)) inline void BpmInitK4B1KSnap(
    const LargeK4Plan& p, uint32_t id, uint64_t rowBytes,
    uint64_t& myByteStart, uint64_t& myByteEnd, BpmK4Snap& snap) {
    uint64_t totalSeqBytes = static_cast<uint64_t>(p.sumLen) * rowBytes;
    if (totalSeqBytes == 0ULL) {
        return;
    }
    BpmSlice512(totalSeqBytes, id, p.cores, p.invCores, myByteStart, myByteEnd);
    if (myByteStart < myByteEnd) {
        uint32_t rowShift = p.elemShift >> 8;
        snap.myRowStart = (rowShift < 32u)
            ? static_cast<int32_t>(myByteStart >> rowShift)
            : static_cast<int32_t>(myByteStart / rowBytes);
        snap.foundStart = false;
    }
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmRunLargeK4B1K(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, const LargeK4Plan& p) {
    constexpr uint32_t DATA_SLOT = 65536u;
    constexpr uint32_t PAD_SLOT  = 32768u;
    constexpr uint32_t UB_S0     = 0u;
    constexpr uint32_t UB_S1     = 65792u;
    constexpr uint32_t UB_PAD    = 131584u;
    constexpr uint32_t UB_MASK1  = 164608u;
    constexpr uint32_t UB_MASK0  = 168960u;
    constexpr uint32_t UB_CAPS   = 173312u;
    constexpr uint32_t UB_OFF    = 173568u;
    constexpr uint32_t UB_INV    = 178176u;

    uint32_t id = static_cast<uint32_t>(get_block_idx());
    uint64_t rowBytes = static_cast<uint64_t>(p.rowBytes);
    BpmLargePrep<UB_OFF, UB_MASK1, UB_MASK0, UB_PAD, 128>(offsets, p.batch, p.padWord);

    uint64_t myByteStart = 0ULL;
    uint64_t myByteEnd = 0ULL;
    BpmK4Snap snap{true, 0x7FFFFFFF, p.batch, 0, 0, 0, 0};
    BpmInitK4B1KSnap(p, id, rowBytes, myByteStart, myByteEnd, snap);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    BpmK4Meta m = BpmScanK4B1K(BpmUb<uint64_t, UB_OFF>(), p.batch, p, snap, BpmUb<int32_t, UB_CAPS>());
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    if (m.numBuckets == 0u || m.cap == 0) {
        BpmEmitEmptyInvFull<UB_INV>(inverse, p.batch, id);
        return;
    }

    BpmEmitLargeCapsMaskPad<UB_CAPS, UB_MASK1, UB_MASK0, UB_PAD, PAD_SLOT, ELEM_BYTES>(
        caps, mask, packed, BpmUb<int32_t, UB_CAPS>(), m.numBuckets, static_cast<uint32_t>(m.cap),
        m.totalValidRows, rowBytes, id, p.cores, p.invCores, ELEM_BYTES);

    BpmPingPongCopier<UB_S0, UB_S1, DATA_SLOT, ELEM_BYTES> copier;
    copier.Init(ELEM_BYTES);
    BpmRunLargeK4B1KCopy<UB_S0, UB_S1, DATA_SLOT, ELEM_BYTES, UB_OFF>(
        copier, seqs, packed, p, m, snap, myByteStart, myByteEnd);
    if (id + 1u == p.cores) {
        BpmRunLargeK4B1KInv<UB_OFF, UB_INV>(inverse, p, m);
    }
    copier.DrainFlags();
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t UB_INV0, uint32_t UB_INV1>
struct BpmInvDoubleBuf {
    uint32_t slot;
    uint32_t cnt;
    uint32_t base;
    bool busy0;
    bool busy1;
    __ubuf__ int32_t* cur;

    __aicore__ __attribute__((always_inline)) inline void Init() {
        slot = 0u;
        cnt = 0u;
        base = 0u;
        busy0 = false;
        busy1 = false;
        cur = BpmUb<int32_t, UB_INV0>();
    }

    template <uint32_t MY_UB, uint32_t NXT_UB, event_t MY_EV, event_t NXT_EV>
    __aicore__ __attribute__((always_inline)) inline void FlushChunk(
        __gm__ uint8_t* invGm, bool& myBusy, bool& nxtBusy, uint32_t nxtSlot) {
        set_flag(PIPE_S, PIPE_MTE3, MY_EV);
        wait_flag(PIPE_S, PIPE_MTE3, MY_EV);
        BpmCopyUbToGmB32(invGm, BpmUb<uint8_t, MY_UB>(), 2048u);
        set_flag(PIPE_MTE3, PIPE_S, MY_EV);
        myBusy = true;
        if (nxtBusy) {
            wait_flag(PIPE_MTE3, PIPE_S, NXT_EV);
            nxtBusy = false;
        }
        slot = nxtSlot;
        cur = BpmUb<int32_t, NXT_UB>();
    }

    __aicore__ __attribute__((always_inline)) inline void Push(GM_ADDR inverse, int32_t dstRow) {
        cur[cnt++] = dstRow;
        if (cnt < 512u) {
            return;
        }
        __gm__ uint8_t* invGm = reinterpret_cast<__gm__ uint8_t*>(inverse) + (static_cast<uint64_t>(base) << 2);
        if (slot == 0u) {
            FlushChunk<UB_INV0, UB_INV1, EVENT_ID6, EVENT_ID3>(invGm, busy0, busy1, 1u);
        } else {
            FlushChunk<UB_INV1, UB_INV0, EVENT_ID3, EVENT_ID6>(invGm, busy1, busy0, 0u);
        }
        base += 512u;
        cnt = 0u;
    }

    __aicore__ __attribute__((always_inline)) inline void Finish(GM_ADDR inverse) {
        if (cnt > 0u) {
            __gm__ uint8_t* invGm = reinterpret_cast<__gm__ uint8_t*>(inverse) + (static_cast<uint64_t>(base) << 2);
            event_t ev = (slot == 0u) ? EVENT_ID6 : EVENT_ID3;
            __ubuf__ uint8_t* src = (slot == 0u) ? BpmUb<uint8_t, UB_INV0>() : BpmUb<uint8_t, UB_INV1>();
            set_flag(PIPE_S, PIPE_MTE3, ev);
            wait_flag(PIPE_S, PIPE_MTE3, ev);
            BpmCopyUbToGmB32(invGm, src, cnt << 2);
        }
        if (busy0) {
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID6);
        }
        if (busy1) {
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID3);
        }
    }
};

template <uint32_t UB_S0, uint32_t UB_S1, uint32_t DATA_SLOT, uint32_t UB_INV0, uint32_t UB_INV1, uint32_t UB_OFF>
static __aicore__ __attribute__((always_inline)) inline void BpmRunLargeK4CopyPass(
    GM_ADDR seqs, GM_ADDR packed, GM_ADDR inverse, const LargeK4Plan& p, const BpmK4Meta& m,
    uint32_t id, uint32_t elemBytes, uint64_t myStart, uint64_t myEnd) {
    BpmRowRunCopier<UB_S0, UB_S1, DATA_SLOT> runner;
    runner.Init(seqs, packed, static_cast<uint64_t>(p.rowBytes), myStart, myEnd, elemBytes);
    BpmInvDoubleBuf<UB_INV0, UB_INV1> invBuf;
    invBuf.Init();

    int32_t w0 = m.base[0];
    int32_t w1 = m.base[1];
    int32_t w2 = m.base[2];
    int32_t w3 = m.base[3];
    BpmOff64Cursor cursor;
    cursor.Init(BpmUb<uint64_t, UB_OFF>());
    for (uint32_t b = 0u; b < p.batch; ++b) {
        if (!runner.needCopy && id != 0u) {
            break;
        }
        uint32_t s0 = 0u;
        int32_t len = cursor.Next(b, s0);
        int32_t dstRow = BpmSelectK4Row(len, p.b0, p.b1, p.b2, p.b3, w0, w1, w2, w3);
        if (id == 0u) {
            invBuf.Push(inverse, dstRow);
        }
        if (dstRow >= 0 && runner.needCopy) {
            runner.PushRow(s0, dstRow, len);
        }
    }
    runner.EmitTail();
    if (id == 0u) {
        invBuf.Finish(inverse);
    }
    runner.FlushAndDrain();
}

template <uint32_t UB_INV0>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitEmptyInvChunked(
    GM_ADDR inverse, uint32_t batch, uint32_t id) {
    if (id == 0u) {
        BpmFillUbWords(BpmUb<int32_t, UB_INV0>(), 512u, -1);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        __gm__ uint8_t* invGm = reinterpret_cast<__gm__ uint8_t*>(inverse);
        uint32_t off = 0u;
        while (off < batch) {
            uint32_t n = (batch - off > 512u) ? 512u : (batch - off);
            BpmCopyUbToGmB32(invGm + (static_cast<uint64_t>(off) << 2), BpmUb<uint8_t, UB_INV0>(), n << 2);
            off += n;
        }
    }
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline void BpmRunLargeK4(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, const LargeK4Plan& p) {
    constexpr uint32_t DATA_SLOT = 65536u;
    constexpr uint32_t PAD_SLOT  = 16384u;
    constexpr uint32_t UB_S0     = 0u;
    constexpr uint32_t UB_S1     = 65792u;
    constexpr uint32_t UB_PAD    = 131584u;
    constexpr uint32_t UB_MASK1  = 148224u;
    constexpr uint32_t UB_MASK0  = 152576u;
    constexpr uint32_t UB_CAPS   = 156928u;
    constexpr uint32_t UB_INV0   = 157184u;
    constexpr uint32_t UB_INV1   = 159488u;
    constexpr uint32_t UB_OFF    = 161792u;

    AscendC::ICachePreLoad(5);
    uint32_t id = static_cast<uint32_t>(get_block_idx());
    uint32_t elemBytes = p.elemShift & 0xFFu;
    uint64_t rowBytes = static_cast<uint64_t>(p.rowBytes);

    BpmLargePrep<UB_OFF, UB_MASK1, UB_MASK0, UB_PAD, 64>(offsets, p.batch, p.padWord);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    BpmK4Meta m = BpmScanK4Counts(BpmUb<uint64_t, UB_OFF>(), p.batch, p, BpmUb<int32_t, UB_CAPS>());
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    if (m.numBuckets == 0u || m.cap == 0) {
        BpmEmitEmptyInvChunked<UB_INV0>(inverse, p.batch, id);
        return;
    }

    BpmEmitLargeCapsMaskPad<UB_CAPS, UB_MASK1, UB_MASK0, UB_PAD, PAD_SLOT, 0u>(
        caps, mask, packed, BpmUb<int32_t, UB_CAPS>(), m.numBuckets, static_cast<uint32_t>(m.cap),
        m.totalValidRows, rowBytes, id, p.cores, p.invCores, elemBytes);

    uint64_t myStart = 0ULL;
    uint64_t myEnd = 0ULL;
    uint64_t totalValidBytes = m.totalValidRows * rowBytes;
    if (totalValidBytes > 0ULL) {
        BpmSlice512(totalValidBytes, id, p.cores, p.invCores, myStart, myEnd);
    }
    BpmRunLargeK4CopyPass<UB_S0, UB_S1, DATA_SLOT, UB_INV0, UB_INV1, UB_OFF>(
        seqs, packed, inverse, p, m, id, elemBytes, myStart, myEnd);
    pipe_barrier(PIPE_MTE3);
}

}  // namespace bucket_v4
#endif
