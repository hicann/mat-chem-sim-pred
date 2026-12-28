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

static __aicore__ __attribute__((always_inline)) inline void BpmAddQuadK16(
    int32_t len, int32_t bLo, int32_t bMid, int32_t bHi, uint64_t u,
    uint64_t& cpLo, uint64_t& cpHi) {
    if (len <= bMid) {
        cpLo += (len <= bLo) ? u : (u << 32);
    } else {
        cpHi += (len <= bHi) ? u : (u << 32);
    }
}

static __aicore__ __attribute__((always_inline)) inline void BpmAddBucketCapK16(
    int32_t len, const PlanK16& p,
    uint64_t& cp0, uint64_t& cp1, uint64_t& cp2, uint64_t& cp3,
    uint64_t& cp4, uint64_t& cp5, uint64_t& cp6, uint64_t& cp7) {
    uint64_t u = static_cast<uint64_t>(static_cast<uint32_t>(len));
    if (len <= p.b7) {
        if (len <= p.b3) {
            BpmAddQuadK16(len, p.b0, p.b1, p.b2, u, cp0, cp1);
        } else {
            BpmAddQuadK16(len, p.b4, p.b5, p.b6, u, cp2, cp3);
        }
    } else if (len <= p.b11) {
        BpmAddQuadK16(len, p.b8, p.b9, p.b10, u, cp4, cp5);
    } else {
        BpmAddQuadK16(len, p.b12, p.b13, p.b14, u, cp6, cp7);
    }
}

static __aicore__ __attribute__((always_inline)) inline int32_t BpmAllocPairK16(
    int32_t len, int32_t bound, uint64_t u, uint64_t& wp) {
    uint64_t prev;
    if (len <= bound) {
        prev = wp & 0xFFFFFFFFULL;
        wp += u;
    } else {
        prev = wp >> 32;
        wp += (u << 32);
    }
    return static_cast<int32_t>(static_cast<uint32_t>(prev));
}

static __aicore__ __attribute__((always_inline)) inline int32_t BpmAllocQuadK16(
    int32_t len, int32_t bLo, int32_t bMid, int32_t bHi, uint64_t u,
    uint64_t& wpLo, uint64_t& wpHi) {
    if (len <= bMid) {
        return BpmAllocPairK16(len, bLo, u, wpLo);
    }
    return BpmAllocPairK16(len, bHi, u, wpHi);
}

static __aicore__ __attribute__((always_inline)) inline int32_t BpmAllocBucketRowK16(
    int32_t len, const PlanK16& p,
    uint64_t& wp0, uint64_t& wp1, uint64_t& wp2, uint64_t& wp3,
    uint64_t& wp4, uint64_t& wp5, uint64_t& wp6, uint64_t& wp7) {
    uint64_t u = static_cast<uint64_t>(static_cast<uint32_t>(len));
    if (len <= p.b7) {
        if (len <= p.b3) {
            return BpmAllocQuadK16(len, p.b0, p.b1, p.b2, u, wp0, wp1);
        }
        return BpmAllocQuadK16(len, p.b4, p.b5, p.b6, u, wp2, wp3);
    }
    if (len <= p.b11) {
        return BpmAllocQuadK16(len, p.b8, p.b9, p.b10, u, wp4, wp5);
    }
    return BpmAllocQuadK16(len, p.b12, p.b13, p.b14, u, wp6, wp7);
}

static __aicore__ __attribute__((always_inline)) inline void BpmScanK16Caps(
    __ubuf__ const uint64_t* off64, uint32_t B, const PlanK16& p, __ubuf__ uint64_t* capTbl64) {
    uint64_t cp0 = 0ULL;
    uint64_t cp1 = 0ULL;
    uint64_t cp2 = 0ULL;
    uint64_t cp3 = 0ULL;
    uint64_t cp4 = 0ULL;
    uint64_t cp5 = 0ULL;
    uint64_t cp6 = 0ULL;
    uint64_t cp7 = 0ULL;
    int32_t bMax = p.bMax;
    uint64_t w0 = off64[0];
    int32_t cur = static_cast<int32_t>(w0 & 0xFFFFFFFFULL);
    int32_t nxt = static_cast<int32_t>(w0 >> 32);
    int32_t len = nxt - cur;
    if (len > 0 && len <= bMax) {
        BpmAddBucketCapK16(len, p, cp0, cp1, cp2, cp3, cp4, cp5, cp6, cp7);
    }
    cur = nxt;
    uint32_t b = 1u;
    for (uint32_t wi = 1u; b < B; ++wi) {
        uint64_t pw = off64[wi];
        int32_t n0 = static_cast<int32_t>(pw & 0xFFFFFFFFULL);
        int32_t l0 = n0 - cur;
        if (l0 > 0 && l0 <= bMax) {
            BpmAddBucketCapK16(l0, p, cp0, cp1, cp2, cp3, cp4, cp5, cp6, cp7);
        }
        cur = n0;
        ++b;
        if (b < B) {
            int32_t n1 = static_cast<int32_t>(pw >> 32);
            int32_t l1 = n1 - cur;
            if (l1 > 0 && l1 <= bMax) {
                BpmAddBucketCapK16(l1, p, cp0, cp1, cp2, cp3, cp4, cp5, cp6, cp7);
            }
            cur = n1;
            ++b;
        }
    }
    capTbl64[0] = cp0; capTbl64[1] = cp1; capTbl64[2] = cp2; capTbl64[3] = cp3;
    capTbl64[4] = cp4; capTbl64[5] = cp5; capTbl64[6] = cp6; capTbl64[7] = cp7;
}

static __aicore__ __attribute__((always_inline)) inline void BpmBuildK16Meta(
    uint32_t K, __ubuf__ const int32_t* capTbl, __ubuf__ int32_t* baseTbl,
    __ubuf__ int32_t* capsUb, __ubuf__ int32_t* gCapTbl,
    uint32_t& G, uint32_t& cap, uint64_t& totalValidRows) {
    G = 0u;
    cap = 0u;
    totalValidRows = 0ULL;
    for (uint32_t k = 0u; k < K; ++k) {
        int32_t ck = capTbl[k];
        if (ck > 0) {
            baseTbl[k] = static_cast<int32_t>(G);
            capsUb[G] = ck;
            gCapTbl[G] = ck;
            totalValidRows += static_cast<uint64_t>(ck);
            if (static_cast<uint32_t>(ck) > cap) {
                cap = static_cast<uint32_t>(ck);
            }
            ++G;
        } else {
            baseTbl[k] = -1;
        }
    }
    for (uint32_t k = 0u; k < 16u; ++k) {
        int32_t r = (k < K) ? baseTbl[k] : -1;
        baseTbl[k] = (r >= 0) ? (r * static_cast<int32_t>(cap)) : 0;
    }
}

template <uint32_t UB_S0, uint32_t UB_S1, uint32_t DATA_SLOT, uint32_t UB_WORK, uint32_t UB_OFF, uint32_t UB_INV>
static __aicore__ __attribute__((always_inline)) inline void BpmRunLargeK16CopyPass(
    GM_ADDR seqs, GM_ADDR packed, GM_ADDR inverse, const PlanK16& p,
    uint32_t id, uint32_t elemBytes, uint64_t myStart, uint64_t myEnd) {
    __ubuf__ const uint64_t* baseTbl64 = BpmUb<uint64_t, UB_WORK>() + 8u;
    uint64_t wp0 = baseTbl64[0];
    uint64_t wp1 = baseTbl64[1];
    uint64_t wp2 = baseTbl64[2];
    uint64_t wp3 = baseTbl64[3];
    uint64_t wp4 = baseTbl64[4];
    uint64_t wp5 = baseTbl64[5];
    uint64_t wp6 = baseTbl64[6];
    uint64_t wp7 = baseTbl64[7];

    BpmRowRunCopier<UB_S0, UB_S1, DATA_SLOT> runner;
    runner.Init(seqs, packed, static_cast<uint64_t>(p.rowBytes), myStart, myEnd, elemBytes);
    __ubuf__ int32_t* inv = BpmUb<int32_t, UB_INV>();
    BpmOff64Cursor cursor;
    cursor.Init(BpmUb<uint64_t, UB_OFF>());
    for (uint32_t b = 0u; b < p.batch; ++b) {
        if (!runner.needCopy && id != 0u) {
            break;
        }
        uint32_t s0 = 0u;
        int32_t len = cursor.Next(b, s0);
        if (len <= 0 || len > p.bMax) {
            if (id == 0u) { inv[b] = -1; }
            continue;
        }
        int32_t dstRow = BpmAllocBucketRowK16(len, p, wp0, wp1, wp2, wp3, wp4, wp5, wp6, wp7);
        if (id == 0u) { inv[b] = dstRow; }
        if (runner.needCopy) {
            runner.PushRow(s0, dstRow, len);
        }
    }
    runner.EmitTail();
    if (id == 0u) {
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID6);
        BpmCopyUbToGmB32(inverse, BpmUb<uint8_t, UB_INV>(), p.batch << 2);
    }
    runner.FlushAndDrain();
}

template <uint32_t MAX_B, uint32_t DATA_SLOT, uint32_t PAD_SLOT>
struct BpmK16UbMap {
    static constexpr uint32_t UB_S0    = 0u;
    static constexpr uint32_t UB_S1    = DATA_SLOT + 256u;
    static constexpr uint32_t UB_PAD   = UB_S1 + DATA_SLOT + 256u;
    static constexpr uint32_t UB_MASK1 = UB_PAD + PAD_SLOT + 256u;
    static constexpr uint32_t UB_MASK0 = UB_MASK1 + 4352u;
    static constexpr uint32_t UB_CAPS  = UB_MASK0 + 4352u;
    static constexpr uint32_t UB_WORK  = UB_CAPS + 256u;
    static constexpr uint32_t UB_OFF   = UB_WORK + 512u;
    static constexpr uint32_t OFF_RES  = (((MAX_B + 1u) * 4u + 255u) & ~255u) + 256u;
    static constexpr uint32_t UB_INV   = UB_OFF + OFF_RES;
};

template <uint32_t MAX_B, uint32_t DATA_SLOT, uint32_t PAD_SLOT>
static __aicore__ __attribute__((always_inline)) inline void BpmRunLargeK16(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, const PlanK16& p) {
    using Ub = BpmK16UbMap<MAX_B, DATA_SLOT, PAD_SLOT>;
    AscendC::ICachePreLoad(5);
    uint32_t id = static_cast<uint32_t>(get_block_idx());
    uint32_t elemBytes = (p.flags & 1u) ? 2u : 4u;
    uint32_t K = p.flags >> 1;
    uint64_t rowBytes = static_cast<uint64_t>(p.rowBytes);

    BpmLargePrep<Ub::UB_OFF, Ub::UB_MASK1, Ub::UB_MASK0, Ub::UB_PAD, static_cast<uint8_t>(PAD_SLOT >> 8)>(
        offsets, p.batch, p.padWord);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);

    __ubuf__ int32_t* capTbl = BpmUb<int32_t, Ub::UB_WORK>();
    BpmScanK16Caps(BpmUb<uint64_t, Ub::UB_OFF>(), p.batch, p, BpmUb<uint64_t, Ub::UB_WORK>());

    uint32_t G = 0u;
    uint32_t cap = 0u;
    uint64_t totalValidRows = 0ULL;
    BpmBuildK16Meta(K, capTbl, capTbl + 16u, BpmUb<int32_t, Ub::UB_CAPS>(), capTbl + 32u, G, cap, totalValidRows);

    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID5);
    if (G == 0u || cap == 0u) {
        BpmEmitEmptyInvFull<Ub::UB_INV>(inverse, p.batch, id);
        return;
    }

    BpmEmitLargeCapsMaskPad<Ub::UB_CAPS, Ub::UB_MASK1, Ub::UB_MASK0, Ub::UB_PAD, PAD_SLOT, 0u>(
        caps, mask, packed, capTbl + 32u, G, cap, totalValidRows, rowBytes, id, p.cores, p.invCores, elemBytes);

    uint64_t myStart = 0ULL;
    uint64_t myEnd = 0ULL;
    uint64_t totalValidBytes = totalValidRows * rowBytes;
    if (totalValidBytes > 0ULL) {
        BpmSlice512(totalValidBytes, id, p.cores, p.invCores, myStart, myEnd);
    }
    BpmRunLargeK16CopyPass<Ub::UB_S0, Ub::UB_S1, DATA_SLOT, Ub::UB_WORK, Ub::UB_OFF, Ub::UB_INV>(
        seqs, packed, inverse, p, id, elemBytes, myStart, myEnd);
    pipe_barrier(PIPE_MTE3);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t BpmFindQuadK16(
    int32_t len, int32_t bLo, int32_t bMid, int32_t bHi, uint32_t base) {
    if (len <= bMid) {
        return (len <= bLo) ? base : (base + 1u);
    }
    return (len <= bHi) ? (base + 2u) : (base + 3u);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t BpmFindBucketK16(
    int32_t len, const PlanK16& p) {
    if (len <= p.b7) {
        if (len <= p.b3) {
            return BpmFindQuadK16(len, p.b0, p.b1, p.b2, 0u);
        }
        return BpmFindQuadK16(len, p.b4, p.b5, p.b6, 4u);
    }
    if (len <= p.b11) {
        return BpmFindQuadK16(len, p.b8, p.b9, p.b10, 8u);
    }
    return BpmFindQuadK16(len, p.b12, p.b13, p.b14, 12u);
}

template <uint32_t UB_OFF, uint32_t UB_WORK, uint32_t UB_CAPS>
static __aicore__ __attribute__((always_inline)) inline void BpmTinyK16CountRemap(
    const PlanK16& p, uint32_t B, uint32_t K, uint32_t& G, uint32_t& cap) {
    __ubuf__ int32_t* capTbl = BpmUb<int32_t, UB_WORK>();
    __ubuf__ int32_t* baseTbl = capTbl + 16u;
    __ubuf__ int32_t* gCapTbl = capTbl + 32u;
    __ubuf__ const int32_t* off = BpmUb<int32_t, UB_OFF>();
    __ubuf__ int32_t* capsUb = BpmUb<int32_t, UB_CAPS>();

    int32_t cur = off[0];
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t nxt = off[b + 1u];
        int32_t len = nxt - cur;
        cur = nxt;
        if (len > 0 && len <= p.bMax) {
            capTbl[BpmFindBucketK16(len, p)] += len;
        }
    }
    uint64_t unusedTotal = 0ULL;
    BpmBuildK16Meta(K, capTbl, baseTbl, capsUb, gCapTbl, G, cap, unusedTotal);
}

template <uint32_t UB_OFF, uint32_t UB_INV, uint32_t UB_WORK, uint32_t UB_DATA>
static __aicore__ __attribute__((always_inline)) inline uint32_t BpmTinyK16LoadSeqs(
    GM_ADDR seqs, const PlanK16& p, uint32_t B, uint32_t rowBytes, uint32_t elemBytes) {
    __ubuf__ const int32_t* off = BpmUb<int32_t, UB_OFF>();
    __ubuf__ int32_t* inv = BpmUb<int32_t, UB_INV>();
    __ubuf__ int32_t* baseTbl = BpmUb<int32_t, UB_WORK>() + 16u;
    __gm__ const uint8_t* srcGm = reinterpret_cast<__gm__ const uint8_t*>(seqs);
    uint32_t ubCur = UB_DATA;
    int32_t cur = off[0];
    for (uint32_t b = 0u; b < B; ++b) {
        int32_t nxt = off[b + 1u];
        int32_t len = nxt - cur;
        uint32_t sRow = static_cast<uint32_t>(cur);
        cur = nxt;
        if (len <= 0 || len > p.bMax) {
            inv[b] = -1;
            continue;
        }
        uint32_t bk = BpmFindBucketK16(len, p);
        int32_t dstRow = baseTbl[bk];
        baseTbl[bk] = dstRow + len;
        inv[b] = dstRow;
        BpmTinyDirectLoadOne<0u>(srcGm, sRow, len, rowBytes, elemBytes, ubCur);
    }
    if (ubCur > UB_DATA) {
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    }
    return ubCur;
}

template <uint32_t UB_OFF, uint32_t UB_WORK, uint32_t UB_MASK1, uint32_t UB_MASK0, uint32_t UB_PAD>
static __aicore__ __attribute__((always_inline)) inline void BpmTinyK16Prep(
    GM_ADDR offsets, uint32_t B, uint32_t padWord) {
    BpmCopyGmToUbB32(BpmUb<uint8_t, UB_OFF>(), offsets, (B + 1u) << 2);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    vector_dup(BpmUb<int32_t, UB_MASK1>(), 0x01010101, 4, 1, 1, 8, 8);
    vector_dup(BpmUb<int32_t, UB_MASK0>(), 0, 4, 1, 1, 8, 8);
    vector_dup(BpmUb<int32_t, UB_PAD>(), static_cast<int32_t>(padWord), 32, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    __ubuf__ uint64_t* capTbl64 = BpmUb<uint64_t, UB_WORK>();
    for (uint32_t i = 0u; i < 8u; ++i) {
        capTbl64[i] = 0ULL;
    }
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void BpmRunTinyK16Direct(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, const PlanK16& p) {
    constexpr uint32_t UB_OFF   = 0u;
    constexpr uint32_t UB_INV   = 512u;
    constexpr uint32_t UB_CAPS  = 1024u;
    constexpr uint32_t UB_WORK  = 1280u;
    constexpr uint32_t UB_MASK1 = 1792u;
    constexpr uint32_t UB_MASK0 = 3072u;
    constexpr uint32_t UB_PAD   = 4352u;
    constexpr uint32_t UB_DATA  = 12800u;

    uint32_t B = p.batch;
    uint32_t rowBytes = p.rowBytes;
    uint32_t elemBytes = (p.flags & 1u) ? 2u : 4u;
    uint32_t K = p.flags >> 1;
    BpmTinyK16Prep<UB_OFF, UB_WORK, UB_MASK1, UB_MASK0, UB_PAD>(offsets, B, p.padWord);

    uint32_t G = 0u;
    uint32_t cap = 0u;
    BpmTinyK16CountRemap<UB_OFF, UB_WORK, UB_CAPS>(p, B, K, G, cap);
    uint32_t ubCur = BpmTinyK16LoadSeqs<UB_OFF, UB_INV, UB_WORK, UB_DATA>(seqs, p, B, rowBytes, elemBytes);

    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
    BpmCopyUbToGmB32(inverse, BpmUb<uint8_t, UB_INV>(), B << 2);
    if (G > 0u) {
        BpmCopyUbToGmB32(caps, BpmUb<uint8_t, UB_CAPS>(), G << 2);
    }

    __gm__ uint8_t* dstGm = reinterpret_cast<__gm__ uint8_t*>(packed);
    __gm__ uint8_t* maskGm = reinterpret_cast<__gm__ uint8_t*>(mask);
    __ubuf__ const int32_t* gCapTbl = BpmUb<int32_t, UB_WORK>() + 32u;
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    for (uint32_t g = 0u; g < G; ++g) {
        BpmEmitBucketMaskAndPad<UB_MASK1, UB_MASK0, UB_PAD, 1024u, 8192u>(
            maskGm, dstGm, g * cap, static_cast<uint32_t>(gCapTbl[g]), cap, rowBytes, elemBytes);
    }
    if (ubCur > UB_DATA) {
        BpmTinyDirectEmitData<0u, UB_DATA>(
            BpmUb<int32_t, UB_OFF>(), BpmUb<int32_t, UB_INV>(), dstGm, B, rowBytes, elemBytes);
    }
    pipe_barrier(PIPE_MTE3);
}

}  // namespace bucket_v4
#endif
