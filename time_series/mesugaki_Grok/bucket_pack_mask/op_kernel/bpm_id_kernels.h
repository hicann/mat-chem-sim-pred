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

static __aicore__ __attribute__((always_inline)) inline void BpmRunEmptyTiny(
    GM_ADDR inverse, uint32_t bytes) {
    if (get_block_idx() != 0) {
        return;
    }
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(BpmUb<int32_t, 0u>(), -1, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(inverse, BpmUb<uint8_t, 0u>(), 0, 1, bytes, 0, 0, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void BpmRunEmptyWide(
    GM_ADDR inverse, uint32_t batch) {
    constexpr uint32_t CHUNK_WORDS = 16384u;
    uint32_t fillWords = (batch < CHUNK_WORDS) ? ((batch + 63u) & ~63u) : CHUNK_WORDS;
    BpmFillUbWords(BpmUb<int32_t, 0u>(), fillWords, -1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    uint32_t off = 0u;
    __gm__ uint8_t* dst = reinterpret_cast<__gm__ uint8_t*>(inverse);
    while (off < batch) {
        uint32_t n = (batch - off > CHUNK_WORDS) ? CHUNK_WORDS : (batch - off);
        BpmCopyUbToGmB32(dst + (static_cast<uint64_t>(off) << 2), BpmUb<uint8_t, 0u>(), n << 2);
        off += n;
    }
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmRunIdTiny64(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t meta) {
    uint32_t B = static_cast<uint32_t>(meta & 0xFFFFu);
    uint32_t cap = static_cast<uint32_t>((meta >> 16) & 0xFFFFu);
    uint32_t dataBytes = static_cast<uint32_t>(meta >> 32);
    if (get_block_idx() != 0) {
        return;
    }
    constexpr uint32_t UB_INV  = 0u;
    constexpr uint32_t UB_CAPS = 512u;
    constexpr uint32_t UB_MASK = 768u;
    constexpr uint32_t UB_DATA = 1024u;

    dc_preload(reinterpret_cast<__gm__ uint64_t*>(offsets), 0);
    if (dataBytes > 0u) {
        BpmLoad32B(BpmUb<uint8_t, UB_DATA>(), seqs, dataBytes);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }

    BpmUb<uint32_t, UB_CAPS>()[0] = cap;
    __ubuf__ uint64_t* m64 = BpmUb<uint64_t, UB_MASK>();
    uint32_t wCnt = (cap + 7u) >> 3;
    #pragma unroll 1
    for (uint32_t w = 0u; w < wCnt; ++w) {
        m64[w] = 0x0101010101010101ULL;
    }

    __gm__ const int32_t* off = reinterpret_cast<__gm__ const int32_t*>(offsets);
    __ubuf__ int32_t* inv = BpmUb<int32_t, UB_INV>();
    int32_t cur = off[0];
    #pragma unroll 1
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t nxt = off[b + 1u];
        inv[b] = (nxt > cur) ? cur : -1;
        cur = nxt;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm_align_b32(caps, BpmUb<uint8_t, UB_CAPS>(), 0, 1, 4u, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8(mask, BpmUb<uint8_t, UB_MASK>(), 0, 1, cap, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(inverse, BpmUb<uint8_t, UB_INV>(), 0, 1, B << 2, 0, 0, 0, 0);
    if (dataBytes > 0u) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        BpmTinyElemDma<ELEM_BYTES>::UbToGm(packed, BpmUb<uint8_t, UB_DATA>(), dataBytes);
    }
}

static __aicore__ __attribute__((always_inline)) inline void BpmSliceIdRange(
    uint64_t total, uint32_t shift, uint32_t cid, uint32_t cores,
    uint64_t& outStart, uint64_t& outEnd) {
    uint64_t mask = (1ULL << shift) - 1ULL;
    uint64_t chunks = (total + mask) >> shift;
    const uint32_t safeCores = (cores > 0u) ? cores : 1u;
    uint64_t base = chunks / safeCores;
    uint64_t rem = chunks % safeCores;
    uint64_t cStart = static_cast<uint64_t>(cid) * base + (cid < rem ? cid : rem);
    uint64_t cCnt = base + (cid < rem ? 1ULL : 0ULL);
    outStart = cStart << shift;
    outEnd = (cStart + cCnt) << shift;
    if (outEnd > total) {
        outEnd = total;
    }
}

template <uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitIdLargeMask(
    GM_ADDR mask, uint32_t cap, uint32_t cid, uint32_t cores) {
    uint64_t mStart64 = 0ULL;
    uint64_t mEnd64 = 0ULL;
    BpmSliceIdRange(cap, 9u, cid, cores, mStart64, mEnd64);
    uint32_t mStart = static_cast<uint32_t>(mStart64);
    uint32_t mEnd = static_cast<uint32_t>(mEnd64);
    if (mStart >= mEnd) {
        return;
    }
    uint32_t mLen = mEnd - mStart;
    uint32_t fillBytes = (mLen > 4096u) ? 4096u : mLen;
    uint32_t reps = (fillBytes + 255u) >> 8;
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(BpmUb<int32_t, UB_MASK>(), 0x01010101, static_cast<uint8_t>(reps), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    __gm__ uint8_t* mGm = reinterpret_cast<__gm__ uint8_t*>(mask);
    uint32_t pos = mStart;
    while (pos < mEnd) {
        uint32_t chunk = (mEnd - pos > 4096u) ? 4096u : (mEnd - pos);
        BpmCopyUbToGmB8(mGm + pos, BpmUb<uint8_t, UB_MASK>(), chunk);
        pos += chunk;
    }
}

template <uint32_t UB_INV>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitIdLargeInv(
    GM_ADDR offsets, GM_ADDR inverse, uint32_t bStart, uint32_t bEnd) {
    if (bStart >= bEnd) {
        return;
    }
    __gm__ const int32_t* offGm = reinterpret_cast<__gm__ const int32_t*>(offsets);
    __gm__ uint8_t* invGm = reinterpret_cast<__gm__ uint8_t*>(inverse);
    __ubuf__ int32_t* inv = BpmUb<int32_t, UB_INV>();
    uint32_t pos = bStart;
    while (pos < bEnd) {
        uint32_t cnt = (bEnd - pos > 1024u) ? 1024u : (bEnd - pos);
        if (pos > bStart) {
            dc_preload(reinterpret_cast<__gm__ uint64_t*>(offsets + (static_cast<uint64_t>(pos) << 2)), 0);
        }
        int32_t cur = offGm[pos];
        #pragma unroll 1
        for (uint32_t i = 0u; i < cnt; ++i) {
            int32_t nxt = offGm[pos + i + 1u];
            inv[i] = (nxt > cur) ? cur : -1;
            cur = nxt;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        BpmCopyUbToGmB32(invGm + (static_cast<uint64_t>(pos) << 2), BpmUb<uint8_t, UB_INV>(), cnt << 2);
        pos += cnt;
        if (pos < bEnd) {
            set_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
            wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID7);
        }
    }
}

template <uint32_t UB_MASK, uint32_t UB_INV, uint32_t UB_CAPS>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitIdLargeMetaOverlap(
    GM_ADDR offsets, GM_ADDR mask, GM_ADDR inverse, GM_ADDR caps,
    uint32_t batch, uint32_t cap, uint32_t cid, uint32_t cores) {
    uint64_t bStart64 = 0ULL;
    uint64_t bEnd64 = 0ULL;
    BpmSliceIdRange(batch, 7u, cid, cores, bStart64, bEnd64);
    uint32_t bStart = static_cast<uint32_t>(bStart64);
    uint32_t bEnd = static_cast<uint32_t>(bEnd64);
    if (bStart < bEnd) {
        dc_preload(reinterpret_cast<__gm__ uint64_t*>(offsets + (static_cast<uint64_t>(bStart) << 2)), 0);
    }
    if (cid == 0u) {
        BpmUb<uint32_t, UB_CAPS>()[0] = cap;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID4);
        BpmCopyUbToGmB32(caps, BpmUb<uint8_t, UB_CAPS>(), 4u);
    }
    BpmEmitIdLargeMask<UB_MASK>(mask, cap, cid, cores);
    BpmEmitIdLargeInv<UB_INV>(offsets, inverse, bStart, bEnd);
}

template <uint32_t STRIDE, uint32_t BURST_BLK, uint32_t TILE_N>
static __aicore__ __attribute__((always_inline)) inline void BpmDrainIdStripedRing(
    __gm__ uint8_t* srcGm, __gm__ uint8_t* dstGm,
    uint32_t (&cnt)[3], uint64_t (&ppos)[3],
    uint64_t& pos, uint64_t& rem, uint64_t step, uint16_t gmStride) {
    uint32_t slot = 0u;
    while (cnt[slot] > 0u) {
        event_t ev = static_cast<event_t>(slot);
        __ubuf__ uint8_t* ub = BpmUbAt<uint8_t>(slot * STRIDE);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        copy_ubuf_to_gm(dstGm + ppos[slot], ub, 0, static_cast<uint16_t>(cnt[slot]), BURST_BLK, 0, gmStride);
        if (rem > 0ULL) {
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            cnt[slot] = (rem > TILE_N) ? TILE_N : static_cast<uint32_t>(rem);
            ppos[slot] = pos;
            copy_gm_to_ubuf(ub, srcGm + pos, 0, static_cast<uint16_t>(cnt[slot]), BURST_BLK, gmStride, 0);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            pos += static_cast<uint64_t>(cnt[slot]) * step;
            rem -= cnt[slot];
        } else {
            cnt[slot] = 0u;
        }
        slot = (slot == 2u) ? 0u : (slot + 1u);
    }
}

template <uint32_t ELEM_BYTES, uint32_t STRIDE, uint32_t UB_MASK, uint32_t UB_INV, uint32_t UB_CAPS, uint32_t UB_TAIL>
static __aicore__ __attribute__((always_inline)) inline void BpmRunIdLargeStriped(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t dataBytes, uint32_t batch, uint32_t cap,
    uint32_t cid, uint32_t cores) {
    constexpr uint32_t BURST_BLK = 256u;
    constexpr uint32_t TILE_N = 4u;
    const uint32_t safeCores = (cores > 0u) ? cores : 1u;
    uint64_t full = dataBytes >> 13;
    uint32_t tailBytes = static_cast<uint32_t>(dataBytes & 8191ULL);
    uint64_t rem = (full > cid) ? (1ULL + (full - 1ULL - cid) / safeCores) : 0ULL;
    uint64_t step = static_cast<uint64_t>(cores) << 13;
    uint16_t gmStride = static_cast<uint16_t>((cores - 1u) * BURST_BLK);
    uint64_t pos = static_cast<uint64_t>(cid) << 13;
    __gm__ uint8_t* srcGm = (dataBytes > (128ULL << 20))
        ? AscendC::L2CacheAlter<uint8_t>(
            reinterpret_cast<__gm__ uint8_t*>(seqs), AscendC::CacheMode::CACHE_MODE_DISABLE)
        : reinterpret_cast<__gm__ uint8_t*>(seqs);
    __gm__ uint8_t* dstGm = reinterpret_cast<__gm__ uint8_t*>(packed);

    uint32_t cnt[3] = {0u, 0u, 0u};
    uint64_t ppos[3] = {0ULL, 0ULL, 0ULL};
    for (uint32_t i = 0u; i < 3u && rem > 0ULL; ++i) {
        cnt[i] = (rem > TILE_N) ? TILE_N : static_cast<uint32_t>(rem);
        ppos[i] = pos;
        copy_gm_to_ubuf(BpmUbAt<uint8_t>(i * STRIDE), srcGm + pos, 0,
                        static_cast<uint16_t>(cnt[i]), BURST_BLK, gmStride, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(i));
        pos += static_cast<uint64_t>(cnt[i]) * step;
        rem -= cnt[i];
    }

    BpmEmitIdLargeMetaOverlap<UB_MASK, UB_INV, UB_CAPS>(
        offsets, mask, inverse, caps, batch, cap, cid, cores);

    if (tailBytes > 0u && cid == 0u) {
        uint64_t tailOff = full << 13;
        BpmCopyGmToUbFast<ELEM_BYTES>(
            BpmUb<uint8_t, UB_TAIL>(), reinterpret_cast<__gm__ const uint8_t*>(seqs) + tailOff, tailBytes);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
        BpmCopyUbToGmFast<ELEM_BYTES>(dstGm + tailOff, BpmUb<uint8_t, UB_TAIL>(), tailBytes);
    }

    BpmDrainIdStripedRing<STRIDE, BURST_BLK, TILE_N>(srcGm, dstGm, cnt, ppos, pos, rem, step, gmStride);
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t ELEM_BYTES, uint32_t TILE_B, uint32_t STRIDE>
static __aicore__ __attribute__((always_inline)) inline void BpmDrainIdContigRing(
    __gm__ const uint8_t* srcGm, __gm__ uint8_t* dstGm,
    uint32_t (&pLen)[3], uint64_t (&pOff)[3], uint64_t& pos, uint64_t dEnd) {
    uint32_t slot = 0u;
    while (pLen[slot] > 0u) {
        event_t ev = static_cast<event_t>(slot);
        __ubuf__ uint8_t* ub = BpmUbAt<uint8_t>(slot * STRIDE);
        wait_flag(PIPE_MTE2, PIPE_MTE3, ev);
        BpmCopyUbToGmFast<ELEM_BYTES>(dstGm + pOff[slot], ub, pLen[slot]);
        if (pos < dEnd) {
            set_flag(PIPE_MTE3, PIPE_MTE2, ev);
            wait_flag(PIPE_MTE3, PIPE_MTE2, ev);
            uint64_t remB = dEnd - pos;
            pLen[slot] = (remB > TILE_B) ? TILE_B : static_cast<uint32_t>(remB);
            pOff[slot] = pos;
            BpmCopyGmToUbFast<ELEM_BYTES>(ub, srcGm + pos, pLen[slot]);
            set_flag(PIPE_MTE2, PIPE_MTE3, ev);
            pos += pLen[slot];
        } else {
            pLen[slot] = 0u;
        }
        slot = (slot == 2u) ? 0u : (slot + 1u);
    }
}

template <uint32_t ELEM_BYTES, uint32_t TILE_B, uint32_t STRIDE,
          uint32_t UB_MASK, uint32_t UB_INV, uint32_t UB_CAPS>
static __aicore__ __attribute__((always_inline)) inline void BpmRunIdLargeContig(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t dataBytes, uint32_t batch, uint32_t cap,
    uint32_t cid, uint32_t cores) {
    uint64_t dStart = 0ULL;
    uint64_t dEnd = 0ULL;
    BpmSliceIdRange(dataBytes, 9u, cid, cores, dStart, dEnd);
    __gm__ const uint8_t* srcGm = reinterpret_cast<__gm__ const uint8_t*>(seqs);
    __gm__ uint8_t* dstGm = reinterpret_cast<__gm__ uint8_t*>(packed);

    uint64_t pos = dStart;
    uint32_t pLen[3] = {0u, 0u, 0u};
    uint64_t pOff[3] = {0ULL, 0ULL, 0ULL};
    for (uint32_t i = 0u; i < 3u && pos < dEnd; ++i) {
        uint64_t remB = dEnd - pos;
        pLen[i] = (remB > TILE_B) ? TILE_B : static_cast<uint32_t>(remB);
        pOff[i] = pos;
        BpmCopyGmToUbFast<ELEM_BYTES>(BpmUbAt<uint8_t>(i * STRIDE), srcGm + pos, pLen[i]);
        set_flag(PIPE_MTE2, PIPE_MTE3, static_cast<event_t>(i));
        pos += pLen[i];
    }

    BpmEmitIdLargeMetaOverlap<UB_MASK, UB_INV, UB_CAPS>(
        offsets, mask, inverse, caps, batch, cap, cid, cores);
    BpmDrainIdContigRing<ELEM_BYTES, TILE_B, STRIDE>(srcGm, dstGm, pLen, pOff, pos, dEnd);
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmDispatchIdLarge(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t dataBytes, uint64_t bcPack) {
    uint32_t batch = static_cast<uint32_t>(bcPack & 0xFFFFFFFFULL);
    uint32_t cap = static_cast<uint32_t>(bcPack >> 32);
    AscendC::ICachePreLoad(2);
    constexpr uint32_t TILE_B  = 32768u;
    constexpr uint32_t STRIDE  = 33024u;
    constexpr uint32_t UB_MASK = 3u * STRIDE;
    constexpr uint32_t UB_INV  = UB_MASK + 4352u;
    constexpr uint32_t UB_CAPS = UB_INV  + 4352u;
    constexpr uint32_t UB_TAIL = UB_CAPS + 256u;

    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t cores = static_cast<uint32_t>(get_block_num());
    bool aligned32 = (((reinterpret_cast<uint64_t>(seqs) | reinterpret_cast<uint64_t>(packed)) & 31ULL) == 0ULL);

    if (aligned32 && cores > 1u && cores <= 256u && dataBytes >= 65536ULL) {
        BpmRunIdLargeStriped<ELEM_BYTES, STRIDE, UB_MASK, UB_INV, UB_CAPS, UB_TAIL>(
            seqs, offsets, packed, mask, inverse, caps, dataBytes, batch, cap, cid, cores);
        return;
    }
    BpmRunIdLargeContig<ELEM_BYTES, TILE_B, STRIDE, UB_MASK, UB_INV, UB_CAPS>(
        seqs, offsets, packed, mask, inverse, caps, dataBytes, batch, cap, cid, cores);
}

}  // namespace bucket_v4
#endif
