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

template <uint32_t UB_SEQS_DATA>
static __aicore__ __attribute__((always_inline)) inline void BpmVgStartLoad(
    GM_ADDR seqs, GM_ADDR offsets, uint32_t seqsBytes) {
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(offsets), 0);
    if (seqsBytes > 0u) {
        BpmLoad32B(BpmUb<uint8_t, UB_SEQS_DATA>(), seqs, seqsBytes);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
}

template <uint32_t ELEM_BYTES, uint32_t UB_SEQS_BASE, uint32_t UB_IOTA, uint32_t UB_GATHER_OFF>
static __aicore__ __attribute__((always_inline)) inline void BpmVgInitIotaBase(
    uint8_t zeroReps, uint32_t padWord, bool expandIota32) {
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(BpmUb<int32_t, UB_GATHER_OFF>(), 0, zeroReps, 1, 1, 8, 8);
    BpmUb<uint32_t, UB_SEQS_BASE>()[0] = padWord;
    if constexpr (ELEM_BYTES == 4u) {
        BpmWriteIota32F32(BpmUb<uint64_t, UB_IOTA>());
    } else {
        BpmWriteIota32F16(BpmUb<uint64_t, UB_IOTA>());
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    if (expandIota32) {
        __ubuf__ int32_t* iota = BpmUb<int32_t, UB_IOTA>();
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vadds(iota + 32u, iota, static_cast<int32_t>(32u * ELEM_BYTES), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmVgExpandIotaTree(
    __ubuf__ int32_t* iota, uint32_t iotaNeed) {
    if (iotaNeed > 64u) {
        set_vector_mask(0ULL, ~0ULL);
        vadds(iota + 64u, iota, static_cast<int32_t>(64u * ELEM_BYTES), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (iotaNeed > 128u) {
        vadds(iota + 128u, iota, static_cast<int32_t>(128u * ELEM_BYTES), 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (iotaNeed > 256u) {
        vadds(iota + 256u, iota, static_cast<int32_t>(256u * ELEM_BYTES), 4, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (iotaNeed > 512u) {
        vadds(iota + 512u, iota, static_cast<int32_t>(512u * ELEM_BYTES), 8, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (iotaNeed > 1024u) {
        vadds(iota + 1024u, iota, static_cast<int32_t>(1024u * ELEM_BYTES), 16, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (iotaNeed > 2048u) {
        set_vector_mask(0ULL, 0xFFULL);
        vadds(iota + 2048u, iota, static_cast<int32_t>(2048u * ELEM_BYTES), 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) inline void BpmVgVaddsRange64(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* iota, uint32_t start, uint32_t count, int32_t delta) {
    uint64_t vm = ((count == 64u) ? ~0ULL : ((1ULL << count) - 1ULL)) << start;
    set_vector_mask(0ULL, vm);
    vadds(dst, iota, delta, 1, 1, 1, 8, 8);
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmVgEmitRowWindow(
    __ubuf__ int32_t* gOff, __ubuf__ int32_t* iota,
    int32_t sRow, int32_t dstRow, int32_t len, uint32_t C, int32_t rowBytes) {
    if (C == 0u) {
        return;
    }
    uint32_t lo = static_cast<uint32_t>(dstRow) * C;
    uint32_t cnt = static_cast<uint32_t>(len) * C;
    int32_t delta = (sRow - dstRow) * rowBytes + 256;
    if constexpr (ELEM_BYTES == 4u) {
        BpmVgVaddsRange64(gOff, iota, lo, cnt, delta);
    } else {
        uint32_t hi = lo + cnt;
        if (lo < 64u) {
            uint32_t e0 = (hi < 64u) ? hi : 64u;
            BpmVgVaddsRange64(gOff, iota, lo, e0 - lo, delta);
        }
        if (hi > 64u) {
            uint32_t s1 = (lo > 64u) ? (lo - 64u) : 0u;
            BpmVgVaddsRange64(gOff + 64u, iota, s1, (hi - 64u) - s1, delta + 128);
        }
    }
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmVgEmitCountSpan(
    __ubuf__ int32_t* gOff, __ubuf__ int32_t* iota,
    int32_t sRow, int32_t dstRow, int32_t len, uint32_t C, uint32_t rowBytes) {
    uint32_t lo = static_cast<uint32_t>(dstRow) * C;
    uint32_t cnt = static_cast<uint32_t>(len) * C;
    uint32_t loBase = lo & ~7u;
    uint32_t skip = lo & 7u;
    int32_t baseByte = sRow * static_cast<int32_t>(rowBytes) -
                       static_cast<int32_t>(skip * ELEM_BYTES) + 256;
    if (skip == 0u) {
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
        vadds(gOff + loBase, iota, baseByte, 1, 1, 1, 8, 8);
    } else if (skip + cnt <= 64u) {
        set_mask_norm();
        BpmVgVaddsRange64(gOff + loBase, iota, skip, cnt, baseByte);
    } else {
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL << skip);
        vadds(gOff + loBase, iota, baseByte, 1, 1, 1, 8, 8);
        uint32_t rem = cnt - (64u - skip);
        set_mask_count();
        set_vector_mask(0ULL, static_cast<uint64_t>(rem));
        vadds(gOff + loBase + 64u, iota, baseByte + static_cast<int32_t>(64u * ELEM_BYTES), 1, 1, 1, 8, 8);
    }
}

template <uint32_t ELEM_BYTES, uint32_t UB_PACKED, uint32_t UB_GATHER_OFF, bool RESTORE_NORM>
static __aicore__ __attribute__((always_inline)) inline void BpmVgFinishGather(
    uint32_t seqsBytes, uint32_t packedBytes, uint8_t gatherReps) {
    if (packedBytes == 0u) {
        if (seqsBytes > 0u) {
            wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        }
        return;
    }
    if (seqsBytes > 0u) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    pipe_barrier(PIPE_V);
    if constexpr (RESTORE_NORM) {
        set_mask_norm();
    }
    if constexpr (ELEM_BYTES == 4u) {
        set_vector_mask(0ULL, ~0ULL);
        vgather(BpmUb<uint32_t, UB_PACKED>(), BpmUb<uint32_t, UB_GATHER_OFF>(), 0u, 8, gatherReps);
    } else {
        set_vector_mask(~0ULL, ~0ULL);
        vgather(BpmUb<uint16_t, UB_PACKED>(), BpmUb<uint32_t, UB_GATHER_OFF>(), 0u, 8, gatherReps);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
}

template <uint32_t ELEM_BYTES, uint32_t UB_PACKED, uint32_t UB_INV, uint32_t UB_CAPS, uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void BpmVgFlushInvFirst(
    GM_ADDR packed, GM_ADDR mask, GM_ADDR inverse, GM_ADDR caps,
    uint32_t B, uint32_t G, uint32_t maskBytes, uint32_t packedBytes) {
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm_align_b32(inverse, BpmUb<uint8_t, UB_INV>(), 0, 1, B << 2, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(caps, BpmUb<uint8_t, UB_CAPS>(), 0, 1, G << 2, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8(mask, BpmUb<uint8_t, UB_MASK>(), 0, 1, maskBytes, 0, 0, 0, 0);
    if (packedBytes > 0u) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        BpmTinyElemDma<ELEM_BYTES>::UbToGm(packed, BpmUb<uint8_t, UB_PACKED>(), packedBytes);
    }
}

template <uint32_t ELEM_BYTES, uint32_t UB_IOTA, uint32_t UB_GATHER_OFF, uint32_t UB_INV>
static __aicore__ __attribute__((always_inline)) inline void BpmRunTinyG1Loop(
    GM_ADDR offsets, uint32_t B, uint32_t C, int32_t rowBytes, int32_t bMax) {
    __gm__ const int32_t* off = reinterpret_cast<__gm__ const int32_t*>(offsets);
    __ubuf__ int32_t* inv = BpmUb<int32_t, UB_INV>();
    __ubuf__ int32_t* iota = BpmUb<int32_t, UB_IOTA>();
    __ubuf__ int32_t* gOff = BpmUb<int32_t, UB_GATHER_OFF>();
    int32_t w = 0;
    int32_t cur = off[0];
    #pragma unroll 1
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t nxt = off[b + 1u];
        int32_t len = nxt - cur;
        int32_t sRow = cur;
        cur = nxt;
        if (len > 0 && len <= bMax) {
            int32_t dstRow = w;
            w += len;
            inv[b] = dstRow;
            BpmVgEmitRowWindow<ELEM_BYTES>(gOff, iota, sRow, dstRow, len, C, rowBytes);
        } else {
            inv[b] = -1;
        }
    }
}

template <uint32_t ELEM_BYTES, uint32_t UB_PACKED, uint32_t UB_INV, uint32_t UB_CAPS, uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void BpmFlushTinyG1(
    GM_ADDR packed, GM_ADDR mask, GM_ADDR inverse, GM_ADDR caps,
    uint32_t B, uint32_t cap, uint32_t packedBytes) {
    BpmUb<uint32_t, UB_CAPS>()[0] = cap;
    __ubuf__ uint64_t* m64 = BpmUb<uint64_t, UB_MASK>();
    uint32_t wCnt = (cap + 7u) >> 3;
    #pragma unroll 1
    for (uint32_t wi = 0u; wi < wCnt; ++wi) {
        m64[wi] = 0x0101010101010101ULL;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm_align_b32(caps, BpmUb<uint8_t, UB_CAPS>(), 0, 1, 4u, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8(mask, BpmUb<uint8_t, UB_MASK>(), 0, 1, cap, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(inverse, BpmUb<uint8_t, UB_INV>(), 0, 1, B << 2, 0, 0, 0, 0);
    if (packedBytes > 0u) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
        BpmTinyElemDma<ELEM_BYTES>::UbToGm(packed, BpmUb<uint8_t, UB_PACKED>(), packedBytes);
    }
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmDispatchTinyG1(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1) {
    if (get_block_idx() != 0) {
        return;
    }
    uint32_t B = static_cast<uint32_t>(a0 & 0xFFu);
    uint32_t C = static_cast<uint32_t>((a0 >> 8) & 0xFFu);
    uint32_t cap = static_cast<uint32_t>((a0 >> 16) & 0xFFFFu);
    uint32_t seqsBytes = static_cast<uint32_t>((a0 >> 32) & 0xFFFFu);
    uint32_t packedElems = static_cast<uint32_t>((a0 >> 48) & 0xFFFFu);
    int32_t bMax = static_cast<int32_t>(static_cast<uint32_t>(a1 & 0xFFFFFFFFULL));

    constexpr uint32_t UB_SEQS_BASE  = 0u;
    constexpr uint32_t UB_SEQS_DATA  = 256u;
    constexpr uint32_t UB_PACKED     = 33280u;
    constexpr uint32_t UB_IOTA       = 34048u;
    constexpr uint32_t UB_GATHER_OFF = 34816u;
    constexpr uint32_t UB_INV        = 35584u;
    constexpr uint32_t UB_CAPS       = 36096u;
    constexpr uint32_t UB_MASK       = 36352u;

    uint32_t packedBytes = packedElems * ELEM_BYTES;
    BpmVgStartLoad<UB_SEQS_DATA>(seqs, offsets, seqsBytes);
    if (packedBytes > 0u) {
        BpmVgInitIotaBase<ELEM_BYTES, UB_SEQS_BASE, UB_IOTA, UB_GATHER_OFF>(
            (ELEM_BYTES == 2u) ? 2 : 1, 0u, packedElems > 32u);
    }
    BpmRunTinyG1Loop<ELEM_BYTES, UB_IOTA, UB_GATHER_OFF, UB_INV>(
        offsets, B, C, static_cast<int32_t>(C * ELEM_BYTES), bMax);
    BpmVgFinishGather<ELEM_BYTES, UB_PACKED, UB_GATHER_OFF, false>(seqsBytes, packedBytes, 1);
    BpmFlushTinyG1<ELEM_BYTES, UB_PACKED, UB_INV, UB_CAPS, UB_MASK>(
        packed, mask, inverse, caps, B, cap, packedBytes);
}

template <uint32_t ELEM_BYTES, uint32_t UB_CAPS, uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void BpmVgK2WriteMeta(
    uint32_t cap, int32_t w0, int32_t w1) {
    uint32_t c0 = static_cast<uint32_t>(w0);
    uint32_t c1 = static_cast<uint32_t>(w1 - static_cast<int32_t>(cap));
    __ubuf__ uint32_t* capsUb = BpmUb<uint32_t, UB_CAPS>();
    capsUb[0] = c0;
    capsUb[1] = c1;

    __ubuf__ uint64_t* m64 = BpmUb<uint64_t, UB_MASK>();
    uint32_t nWords = (cap + 3u) >> 2;
    if constexpr (ELEM_BYTES == 4u) {
        uint64_t bm = ((1ULL << c0) - 1ULL) | (((1ULL << c1) - 1ULL) << cap);
        BpmWriteMaskSwarLoop(m64, bm, nWords);
    } else {
        uint64_t bm0 = (c0 == 64u) ? ~0ULL : ((1ULL << c0) - 1ULL);
        uint64_t bm1 = (c1 == 64u) ? ~0ULL : ((1ULL << c1) - 1ULL);
        uint64_t bmLo = bm0 | ((cap < 64u) ? (bm1 << cap) : 0ULL);
        uint64_t bmHi = (cap < 64u) ? (bm1 >> (64u - cap)) : bm1;
        uint32_t loW = (nWords < 8u) ? nWords : 8u;
        BpmWriteMaskSwarLoop(m64, bmLo, loW);
        if (nWords > 8u) {
            BpmWriteMaskSwarLoop(m64 + 8u, bmHi, nWords - 8u);
        }
    }
}

template <uint32_t ELEM_BYTES, uint32_t UB_GATHER_OFF, uint32_t UB_INV, uint32_t UB_CAPS, uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void BpmRunTinyVgK2(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps,
    uint32_t B, uint32_t C, uint32_t cap, uint32_t seqsBytes, uint32_t packedBytes,
    uint32_t padWord, int32_t b0, int32_t b1) {
    if (get_block_idx() != 0) {
        return;
    }
    constexpr uint32_t UB_SEQS_BASE = 0u;
    constexpr uint32_t UB_SEQS_DATA = 256u;
    constexpr uint32_t UB_PACKED    = 33280u;
    constexpr uint32_t UB_IOTA      = 34048u;

    BpmVgStartLoad<UB_SEQS_DATA>(seqs, offsets, seqsBytes);
    BpmVgInitIotaBase<ELEM_BYTES, UB_SEQS_BASE, UB_IOTA, UB_GATHER_OFF>(
        (ELEM_BYTES == 2u) ? 2 : 1, padWord, packedBytes > (32u * ELEM_BYTES));

    __gm__ const int32_t* off = reinterpret_cast<__gm__ const int32_t*>(offsets);
    __ubuf__ int32_t* inv = BpmUb<int32_t, UB_INV>();
    __ubuf__ int32_t* iota = BpmUb<int32_t, UB_IOTA>();
    __ubuf__ int32_t* gOff = BpmUb<int32_t, UB_GATHER_OFF>();

    int32_t w0 = 0;
    int32_t w1 = static_cast<int32_t>(cap);
    int32_t rowBytes = static_cast<int32_t>(C * ELEM_BYTES);
    int32_t cur = off[0];
    #pragma unroll 1
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t nxt = off[b + 1u];
        int32_t len = nxt - cur;
        int32_t sRow = cur;
        cur = nxt;
        if (len > 0 && len <= b1) {
            int32_t dstRow = (len <= b0) ? w0 : w1;
            if (len <= b0) { w0 += len; } else { w1 += len; }
            inv[b] = dstRow;
            BpmVgEmitRowWindow<ELEM_BYTES>(gOff, iota, sRow, dstRow, len, C, rowBytes);
        } else {
            inv[b] = -1;
        }
    }

    BpmVgFinishGather<ELEM_BYTES, UB_PACKED, UB_GATHER_OFF, false>(seqsBytes, packedBytes, 1);
    BpmVgK2WriteMeta<ELEM_BYTES, UB_CAPS, UB_MASK>(cap, w0, w1);
    BpmVgFlushInvFirst<ELEM_BYTES, UB_PACKED, UB_INV, UB_CAPS, UB_MASK>(
        packed, mask, inverse, caps, B, 2u, cap << 1, packedBytes);
}

static __aicore__ __attribute__((always_inline)) inline void BpmDispatchTinyVg64K2F32(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1) {
    uint32_t B = static_cast<uint32_t>(a0 & 0x7Fu);
    uint32_t C = static_cast<uint32_t>((a0 >> 7) & 0x7Fu);
    uint32_t cap = static_cast<uint32_t>((a0 >> 14) & 0x3Fu);
    uint32_t seqsBytes = static_cast<uint32_t>((a0 >> 20) & 0xFFFFu);
    uint32_t packedBytes = static_cast<uint32_t>((a0 >> 36) & 0x1FFu);
    int32_t b0 = static_cast<int32_t>(static_cast<uint32_t>((a0 >> 45) & 0xFFFFu));
    uint32_t padWord = static_cast<uint32_t>(a1 & 0xFFFFFFFFULL);
    int32_t b1 = static_cast<int32_t>(static_cast<uint32_t>((a1 >> 32) & 0xFFFFu));
    BpmRunTinyVgK2<4u, 34816u, 35584u, 36096u, 36352u>(
        seqs, offsets, packed, mask, inverse, caps, B, C, cap, seqsBytes, packedBytes, padWord, b0, b1);
}

static __aicore__ __attribute__((always_inline)) inline void BpmDispatchTinyVg128K2F16(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1) {
    uint32_t B = static_cast<uint32_t>(a0 & 0x7Fu);
    uint32_t C = static_cast<uint32_t>((a0 >> 7) & 0xFFu);
    uint32_t cap = static_cast<uint32_t>((a0 >> 15) & 0x7Fu);
    uint32_t seqsBytes = static_cast<uint32_t>((a0 >> 22) & 0xFFFFu);
    uint32_t packedBytes = static_cast<uint32_t>((a0 >> 38) & 0x1FFu);
    int32_t b0 = static_cast<int32_t>(static_cast<uint32_t>((a0 >> 47) & 0xFFFFu));
    uint32_t padWord = static_cast<uint32_t>(a1 & 0xFFFFFFFFULL);
    int32_t b1 = static_cast<int32_t>(static_cast<uint32_t>((a1 >> 32) & 0xFFFFu));
    BpmRunTinyVgK2<2u, 34560u, 35328u, 35840u, 36096u>(
        seqs, offsets, packed, mask, inverse, caps, B, C, cap, seqsBytes, packedBytes, padWord, b0, b1);
}

template <uint32_t UB_CAPS, uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void BpmVgGkWriteMeta(
    uint32_t G, uint32_t cap, int32_t w0, int32_t w1, int32_t w2, int32_t w3) {
    int32_t iCap = static_cast<int32_t>(cap);
    uint32_t c0 = static_cast<uint32_t>(w0);
    uint32_t c1 = static_cast<uint32_t>(w1 - iCap);
    uint32_t c2 = static_cast<uint32_t>(w2 - (iCap << 1));
    uint32_t c3 = static_cast<uint32_t>(w3 - (iCap + (iCap << 1)));
    __ubuf__ int32_t* capsUb = BpmUb<int32_t, UB_CAPS>();
    capsUb[0] = static_cast<int32_t>(c0);
    if (G > 1u) { capsUb[1] = static_cast<int32_t>(c1); }
    if (G > 2u) { capsUb[2] = static_cast<int32_t>(c2); }
    if (G > 3u) { capsUb[3] = static_cast<int32_t>(c3); }

    uint64_t bm = (c0 == 64u) ? ~0ULL : ((1ULL << c0) - 1ULL);
    if (G > 1u) { bm |= ((1ULL << c1) - 1ULL) << cap; }
    if (G > 2u) { bm |= ((1ULL << c2) - 1ULL) << (cap << 1); }
    if (G > 3u) { bm |= ((1ULL << c3) - 1ULL) << (cap + (cap << 1)); }
    BpmWriteMaskSwarLoop(BpmUb<uint64_t, UB_MASK>(), bm, (G * cap + 7u) >> 3);
}

template <uint32_t ELEM_BYTES, uint32_t UB_IOTA, uint32_t UB_GATHER_OFF, uint32_t UB_INV>
static __aicore__ __attribute__((always_inline)) inline void BpmVgGkClassifyLoop(
    GM_ADDR offsets, uint32_t B, uint32_t C, uint32_t rowBytes,
    int32_t b0, int32_t b1, int32_t b2, int32_t b3,
    int32_t& w0, int32_t& w1, int32_t& w2, int32_t& w3) {
    __gm__ const int32_t* off = reinterpret_cast<__gm__ const int32_t*>(offsets);
    __ubuf__ int32_t* inv = BpmUb<int32_t, UB_INV>();
    __ubuf__ int32_t* iota = BpmUb<int32_t, UB_IOTA>();
    __ubuf__ int32_t* gOff = BpmUb<int32_t, UB_GATHER_OFF>();
    int32_t cur = off[0];
    #pragma unroll 1
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t nxt = off[b + 1u];
        int32_t len = nxt - cur;
        int32_t sRow = cur;
        cur = nxt;
        int32_t dstRow = BpmSelectK4Row(len, b0, b1, b2, b3, w0, w1, w2, w3);
        inv[b] = dstRow;
        if (dstRow >= 0 && C > 0u) {
            BpmVgEmitCountSpan<ELEM_BYTES>(gOff, iota, sRow, dstRow, len, C, rowBytes);
        }
    }
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmRunTinyVgGk(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps,
    uint32_t B, uint32_t C, uint32_t G, uint32_t cap,
    uint32_t seqsBytes, uint32_t padWord,
    int32_t b0, int32_t b1, int32_t b2, int32_t b3) {
    constexpr uint32_t UB_SEQS_BASE  = 0u;
    constexpr uint32_t UB_SEQS_DATA  = 256u;
    constexpr uint32_t UB_PACKED     = 33280u;
    constexpr uint32_t UB_IOTA       = 41472u;
    constexpr uint32_t UB_GATHER_OFF = 49920u;
    constexpr uint32_t UB_INV        = 58368u;
    constexpr uint32_t UB_CAPS       = 58880u;
    constexpr uint32_t UB_MASK       = 59136u;

    uint32_t maskBytes = G * cap;
    uint32_t packedElems = maskBytes * C;
    uint32_t packedBytes = packedElems * ELEM_BYTES;
    uint32_t iotaNeed = cap * C + 7u;

    BpmVgStartLoad<UB_SEQS_DATA>(seqs, offsets, seqsBytes);
    uint32_t reps64 = (packedElems + 63u) >> 6;
    uint32_t zeroReps = (ELEM_BYTES == 2u) ? ((reps64 + 1u) & ~1u) : reps64;
    if (zeroReps > 0u) {
        BpmVgInitIotaBase<ELEM_BYTES, UB_SEQS_BASE, UB_IOTA, UB_GATHER_OFF>(
            static_cast<uint8_t>(zeroReps), padWord, iotaNeed > 32u || packedElems > 32u);
        BpmVgExpandIotaTree<ELEM_BYTES>(BpmUb<int32_t, UB_IOTA>(), iotaNeed);
    }

    int32_t iCap = static_cast<int32_t>(cap);
    int32_t w0 = 0;
    int32_t w1 = iCap;
    int32_t w2 = iCap << 1;
    int32_t w3 = iCap + (iCap << 1);
    BpmVgGkClassifyLoop<ELEM_BYTES, UB_IOTA, UB_GATHER_OFF, UB_INV>(
        offsets, B, C, C * ELEM_BYTES, b0, b1, b2, b3, w0, w1, w2, w3);

    uint8_t gatherReps = (ELEM_BYTES == 4u) ? static_cast<uint8_t>(reps64)
                                            : static_cast<uint8_t>(zeroReps >> 1);
    BpmVgFinishGather<ELEM_BYTES, UB_PACKED, UB_GATHER_OFF, true>(seqsBytes, packedBytes, gatherReps);
    BpmVgGkWriteMeta<UB_CAPS, UB_MASK>(G, cap, w0, w1, w2, w3);
    BpmVgFlushInvFirst<ELEM_BYTES, UB_PACKED, UB_INV, UB_CAPS, UB_MASK>(
        packed, mask, inverse, caps, B, G, maskBytes, packedBytes);
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmDispatchTinyVgGk(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1) {
    if (get_block_idx() != 0) {
        return;
    }
    uint32_t B = static_cast<uint32_t>(a0 & 0x7Fu);
    uint32_t C = static_cast<uint32_t>((a0 >> 7) & 0xFFFu);
    uint32_t G = static_cast<uint32_t>((a0 >> 19) & 0x3u) + 1u;
    uint32_t cap = static_cast<uint32_t>((a0 >> 21) & 0x7Fu);
    uint32_t seqsBytes = static_cast<uint32_t>((a0 >> 28) & 0xFFFFu);
    int32_t b0 = static_cast<int32_t>((a0 >> 44) & 0x3FFu);
    int32_t b1 = static_cast<int32_t>((a0 >> 54) & 0x3FFu);
    uint32_t padWord = static_cast<uint32_t>(a1 & 0xFFFFFFFFULL);
    int32_t b2 = static_cast<int32_t>((a1 >> 32) & 0xFFFFu);
    int32_t b3 = static_cast<int32_t>((a1 >> 48) & 0xFFFFu);
    BpmRunTinyVgGk<ELEM_BYTES>(seqs, offsets, packed, mask, inverse, caps,
                               B, C, G, cap, seqsBytes, padWord, b0, b1, b2, b3);
}

}  // namespace bucket_v4
#endif
