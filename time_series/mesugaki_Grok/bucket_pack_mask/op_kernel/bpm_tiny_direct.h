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

struct BpmTinyDirectUb {
    static constexpr uint32_t UB_OFF  = 0u;
    static constexpr uint32_t UB_INV  = 512u;
    static constexpr uint32_t UB_CAPS = 1024u;
    static constexpr uint32_t UB_MASK = 1280u;
    static constexpr uint32_t UB_PAD  = 5632u;
    static constexpr uint32_t UB_DATA = 38656u;
};

struct BpmK4Bounds {
    uint32_t padWord;
    int32_t b0;
    int32_t b1;
    int32_t b2;
    int32_t b3;
};

static __aicore__ __attribute__((always_inline)) inline BpmK4Bounds BpmUnpackK4Bounds(
    uint64_t a1, uint64_t a2, uint64_t a3) {
    BpmK4Bounds kb{};
    kb.padWord = static_cast<uint32_t>(a1 & 0xFFFFFFFFULL);
    kb.b0 = static_cast<int32_t>(static_cast<uint32_t>(a1 >> 32));
    kb.b1 = static_cast<int32_t>(static_cast<uint32_t>(a2 & 0xFFFFFFFFULL));
    kb.b2 = static_cast<int32_t>(static_cast<uint32_t>(a2 >> 32));
    kb.b3 = static_cast<int32_t>(static_cast<uint32_t>(a3 & 0xFFFFFFFFULL));
    return kb;
}

template <uint32_t UB_OFF, uint32_t UB_MASK, uint32_t UB_PAD>
static __aicore__ __attribute__((always_inline)) inline void BpmTinyDirectPrep(
    GM_ADDR offsets, uint32_t B, uint32_t maskBytes, uint32_t padReps, uint32_t padWord) {
    copy_gm_to_ubuf_align_b32(BpmUb<uint8_t, UB_OFF>(), offsets, 0, 1, (B + 1u) << 2, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    if (padReps > 0u) {
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vector_dup(BpmUb<int32_t, UB_PAD>(), static_cast<int32_t>(padWord),
                   static_cast<uint8_t>(padReps), 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    }
    __ubuf__ uint64_t* m64 = BpmUb<uint64_t, UB_MASK>();
    uint32_t mn64 = (maskBytes + 7u) >> 3;
    #pragma unroll 1
    for (uint32_t w = 0u; w < mn64; ++w) {
        m64[w] = 0ULL;
    }
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

template <uint32_t UB_MASK>
static __aicore__ __attribute__((always_inline)) inline void BpmFillTinyDirectMask(
    uint32_t G, uint32_t cap, uint64_t cpack) {
    __ubuf__ uint8_t* m8 = BpmUb<uint8_t, UB_MASK>();
    uint32_t gBase = 0u;
    #pragma unroll 1
    for (uint32_t g = 0u; g < G; ++g) {
        uint32_t cg = static_cast<uint32_t>((cpack >> (g << 4)) & 0xFFFFu);
        uint32_t i = 0u;
        while (i + 8u <= cg && ((gBase + i) & 7u) == 0u) {
            *reinterpret_cast<__ubuf__ uint64_t*>(m8 + gBase + i) = 0x0101010101010101ULL;
            i += 8u;
        }
        #pragma unroll 1
        for (; i < cg; ++i) {
            m8[gBase + i] = 1u;
        }
        gBase += cap;
    }
}

template <uint32_t ELEM_BYTES, uint32_t UB_PAD>
static __aicore__ __attribute__((always_inline)) inline void BpmEmitTinyDirectPad(
    __gm__ uint8_t* dstGm, uint32_t G, uint32_t cap, uint32_t rowBytes, uint64_t cpack) {
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    uint32_t gBase = 0u;
    #pragma unroll 1
    for (uint32_t g = 0u; g < G; ++g) {
        uint32_t cg = static_cast<uint32_t>((cpack >> (g << 4)) & 0xFFFFu);
        if (cg < cap) {
            BpmTinyElemDma<ELEM_BYTES>::UbToGm(
                dstGm + (gBase + cg) * rowBytes, BpmUb<uint8_t, UB_PAD>(), (cap - cg) * rowBytes);
        }
        gBase += cap;
    }
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline uint32_t BpmTinyDirectGkLoad(
    GM_ADDR seqs, uint32_t B, uint32_t rowBytes, const BpmK4Bounds& kb,
    int32_t& w0, int32_t& w1, int32_t& w2, int32_t& w3) {
    __ubuf__ const int32_t* off = BpmUb<int32_t, BpmTinyDirectUb::UB_OFF>();
    __ubuf__ int32_t* inv = BpmUb<int32_t, BpmTinyDirectUb::UB_INV>();
    __gm__ const uint8_t* srcGm = reinterpret_cast<__gm__ const uint8_t*>(seqs);
    uint32_t ubCur = BpmTinyDirectUb::UB_DATA;
    int32_t cur = off[0];
    #pragma unroll 1
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t nxt = off[b + 1u];
        int32_t len = nxt - cur;
        uint32_t sRow = static_cast<uint32_t>(cur);
        cur = nxt;
        int32_t dstRow = BpmSelectK4Row(len, kb.b0, kb.b1, kb.b2, kb.b3, w0, w1, w2, w3);
        inv[b] = dstRow;
        if (dstRow >= 0) {
            BpmTinyDirectLoadOne<ELEM_BYTES>(srcGm, sRow, len, rowBytes, ELEM_BYTES, ubCur);
        }
    }
    if (ubCur > BpmTinyDirectUb::UB_DATA) {
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }
    return ubCur;
}

static __aicore__ __attribute__((always_inline)) inline uint64_t BpmTinyDirectGkWriteMeta(
    uint32_t G, uint32_t cap, int32_t w0, int32_t w1, int32_t w2, int32_t w3) {
    int32_t iCap = static_cast<int32_t>(cap);
    int32_t c0 = w0;
    int32_t c1 = w1 - iCap;
    int32_t c2 = w2 - (iCap << 1);
    int32_t c3 = w3 - (iCap + (iCap << 1));
    __ubuf__ int32_t* capsUb = BpmUb<int32_t, BpmTinyDirectUb::UB_CAPS>();
    capsUb[0] = c0;
    if (G > 1u) { capsUb[1] = c1; }
    if (G > 2u) { capsUb[2] = c2; }
    if (G > 3u) { capsUb[3] = c3; }
    uint64_t cpack = static_cast<uint64_t>(static_cast<uint32_t>(c0)) |
                     (static_cast<uint64_t>(static_cast<uint32_t>(c1)) << 16) |
                     (static_cast<uint64_t>(static_cast<uint32_t>(c2)) << 32) |
                     (static_cast<uint64_t>(static_cast<uint32_t>(c3)) << 48);
    BpmFillTinyDirectMask<BpmTinyDirectUb::UB_MASK>(G, cap, cpack);
    return cpack;
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmDispatchTinyDirectGk(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    using Ub = BpmTinyDirectUb;
    uint32_t B = static_cast<uint32_t>(a0 & 0xFFu);
    uint32_t G = static_cast<uint32_t>((a0 >> 8) & 0xFu);
    uint32_t padReps = static_cast<uint32_t>((a0 >> 12) & 0xFFu);
    uint32_t cap = static_cast<uint32_t>((a0 >> 20) & 0xFFFu);
    uint32_t rowBytes = static_cast<uint32_t>(a0 >> 32);
    BpmK4Bounds kb = BpmUnpackK4Bounds(a1, a2, a3);

    uint32_t maskBytes = G * cap;
    BpmTinyDirectPrep<Ub::UB_OFF, Ub::UB_MASK, Ub::UB_PAD>(offsets, B, maskBytes, padReps, kb.padWord);

    int32_t iCap = static_cast<int32_t>(cap);
    int32_t w0 = 0;
    int32_t w1 = iCap;
    int32_t w2 = iCap << 1;
    int32_t w3 = iCap + (iCap << 1);
    uint32_t ubCur = BpmTinyDirectGkLoad<ELEM_BYTES>(seqs, B, rowBytes, kb, w0, w1, w2, w3);
    uint64_t cpack = BpmTinyDirectGkWriteMeta(G, cap, w0, w1, w2, w3);

    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm_align_b32(inverse, BpmUb<uint8_t, Ub::UB_INV>(), 0, 1, B << 2, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(caps, BpmUb<uint8_t, Ub::UB_CAPS>(), 0, 1, G << 2, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8(mask, BpmUb<uint8_t, Ub::UB_MASK>(), 0, 1, maskBytes, 0, 0, 0, 0);
    __gm__ uint8_t* dstGm = reinterpret_cast<__gm__ uint8_t*>(packed);
    if (padReps > 0u) {
        BpmEmitTinyDirectPad<ELEM_BYTES, Ub::UB_PAD>(dstGm, G, cap, rowBytes, cpack);
    }
    if (ubCur > Ub::UB_DATA) {
        BpmTinyDirectEmitData<ELEM_BYTES, Ub::UB_DATA>(
            BpmUb<int32_t, Ub::UB_OFF>(), BpmUb<int32_t, Ub::UB_INV>(), dstGm, B, rowBytes, ELEM_BYTES);
    }
    pipe_barrier(PIPE_MTE3);
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline uint32_t BpmTinyDirectK4Load(
    GM_ADDR seqs, uint32_t B, uint32_t rowBytes, const BpmK4Bounds& kb,
    int32_t& c0, int32_t& c1, int32_t& c2, int32_t& c3) {
    __ubuf__ const int32_t* off = BpmUb<int32_t, BpmTinyDirectUb::UB_OFF>();
    __gm__ const uint8_t* srcGm = reinterpret_cast<__gm__ const uint8_t*>(seqs);
    uint32_t ubCur = BpmTinyDirectUb::UB_DATA;
    int32_t cur = off[0];
    #pragma unroll 1
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t nxt = off[b + 1u];
        int32_t len = nxt - cur;
        uint32_t sRow = static_cast<uint32_t>(cur);
        cur = nxt;
        if (BpmAccumK4Cap(len, kb.b0, kb.b1, kb.b2, kb.b3, c0, c1, c2, c3)) {
            BpmTinyDirectLoadOne<ELEM_BYTES>(srcGm, sRow, len, rowBytes, ELEM_BYTES, ubCur);
        }
    }
    if (ubCur > BpmTinyDirectUb::UB_DATA) {
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }
    return ubCur;
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmTinyDirectK4EmitPass2(
    GM_ADDR packed, GM_ADDR inverse, uint32_t B, uint32_t rowBytes, const BpmK4Bounds& kb,
    int32_t w0, int32_t w1, int32_t w2, int32_t w3) {
    using Ub = BpmTinyDirectUb;
    __ubuf__ const int32_t* off = BpmUb<int32_t, Ub::UB_OFF>();
    __ubuf__ int32_t* inv = BpmUb<int32_t, Ub::UB_INV>();
    __gm__ uint8_t* dstGm = reinterpret_cast<__gm__ uint8_t*>(packed);
    uint32_t outCur = Ub::UB_DATA;
    int32_t cur = off[0];
    #pragma unroll 1
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t nxt = off[b + 1u];
        int32_t len = nxt - cur;
        cur = nxt;
        int32_t dstRow = BpmSelectK4Row(len, kb.b0, kb.b1, kb.b2, kb.b3, w0, w1, w2, w3);
        inv[b] = dstRow;
        if (dstRow >= 0 && rowBytes > 0u) {
            uint32_t nbytes = static_cast<uint32_t>(len) * rowBytes;
            BpmTinyElemDma<ELEM_BYTES>::UbToGm(
                dstGm + static_cast<uint32_t>(dstRow) * rowBytes,
                BpmUbAt<const uint8_t>(outCur), nbytes);
            outCur += BpmAlign32(nbytes);
        }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm_align_b32(inverse, BpmUb<uint8_t, Ub::UB_INV>(), 0, 1, B << 2, 0, 0, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void BpmPackK4Meta(
    int32_t c0, int32_t c1, int32_t c2, int32_t c3, __ubuf__ int32_t* capsUb,
    uint32_t& G, int32_t& cap, uint64_t& cpack, int32_t (&remap)[4]) {
    int32_t vals[4] = {c0, c1, c2, c3};
    G = 0u;
    cap = 0;
    cpack = 0ULL;
    for (uint32_t k = 0u; k < 4u; ++k) {
        remap[k] = 0;
        if (vals[k] > 0) {
            remap[k] = static_cast<int32_t>(G);
            capsUb[G] = vals[k];
            cpack |= static_cast<uint64_t>(static_cast<uint32_t>(vals[k])) << (G << 4);
            ++G;
            if (vals[k] > cap) {
                cap = vals[k];
            }
        }
    }
}

template <uint32_t ELEM_BYTES>
static __aicore__ __attribute__((always_inline)) inline void BpmDispatchTinyDirectK4(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, uint64_t a0, uint64_t a1, uint64_t a2, uint64_t a3) {
    using Ub = BpmTinyDirectUb;
    uint32_t B = static_cast<uint32_t>(a0 & 0xFFu);
    uint32_t padReps = static_cast<uint32_t>((a0 >> 8) & 0xFFu);
    uint32_t maskBytes = static_cast<uint32_t>((a0 >> 16) & 0xFFFFu);
    uint32_t rowBytes = static_cast<uint32_t>(a0 >> 32);
    BpmK4Bounds kb = BpmUnpackK4Bounds(a1, a2, a3);

    BpmTinyDirectPrep<Ub::UB_OFF, Ub::UB_MASK, Ub::UB_PAD>(offsets, B, maskBytes, padReps, kb.padWord);

    int32_t c0 = 0;
    int32_t c1 = 0;
    int32_t c2 = 0;
    int32_t c3 = 0;
    uint32_t ubCur = BpmTinyDirectK4Load<ELEM_BYTES>(seqs, B, rowBytes, kb, c0, c1, c2, c3);

    uint32_t G = 0u;
    int32_t cap = 0;
    uint64_t cpack = 0ULL;
    int32_t remap[4];
    BpmPackK4Meta(c0, c1, c2, c3, BpmUb<int32_t, Ub::UB_CAPS>(), G, cap, cpack, remap);

    uint32_t uCap = static_cast<uint32_t>(cap);
    BpmFillTinyDirectMask<Ub::UB_MASK>(G, uCap, cpack);

    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm_align_b32(caps, BpmUb<uint8_t, Ub::UB_CAPS>(), 0, 1, G << 2, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b8(mask, BpmUb<uint8_t, Ub::UB_MASK>(), 0, 1, maskBytes, 0, 0, 0, 0);
    if (padReps > 0u) {
        BpmEmitTinyDirectPad<ELEM_BYTES, Ub::UB_PAD>(
            reinterpret_cast<__gm__ uint8_t*>(packed), G, uCap, rowBytes, cpack);
    }
    if (ubCur > Ub::UB_DATA) {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }
    BpmTinyDirectK4EmitPass2<ELEM_BYTES>(
        packed, inverse, B, rowBytes, kb,
        remap[0] * cap, remap[1] * cap, remap[2] * cap, remap[3] * cap);
    pipe_barrier(PIPE_MTE3);
}

}  // namespace bucket_v4
#endif
