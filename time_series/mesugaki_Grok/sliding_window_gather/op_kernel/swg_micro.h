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

static __aicore__ __attribute__((always_inline)) inline void RunMicroContig(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t totalPts, uint32_t outBytes)
{
    constexpr uint32_t UB_X = 0u;
    constexpr uint32_t UB_IDX = 8448u;

    copy_gm_to_ubuf_align_b32(UbPtr<uint8_t>(UB_X), x, 0, 1, outBytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);

    __ubuf__ uint64_t* idx64 = UbPtr<uint64_t>(UB_IDX);
    uint32_t pairs = (totalPts + 1u) >> 1;
    for (uint32_t i = 0u; i < pairs; ++i) {
        uint64_t v = static_cast<uint64_t>(i << 1);
        idx64[i] = v | ((v + 1ULL) << 32);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(index, idx64, 0, 1, totalPts << 2, 0, 0, 0, 0);

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(out, UbPtr<uint8_t>(UB_X), 0, 1, outBytes, 0, 0, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void SyncScalarIdxAndStore(
    GM_ADDR index, __ubuf__ int32_t* idxUb, uint32_t totalPts)
{
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(index, idxUb, 0, 1, totalPts << 2, 0, 0, 0, 0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void FillMicroIdxC1W3(
    uint32_t ubIdx, uint32_t P, uint32_t S, uint32_t D)
{
    __ubuf__ int32_t* idxUb = UbPtr<int32_t>(ubIdx);
    __ubuf__ uint64_t* idx64 = UbPtr<uint64_t>(ubIdx);
    uint32_t d2 = D << 1;
    uint32_t s2 = S << 1;
    uint32_t p = 0u;
    uint32_t b = 0u;
    uint32_t w64 = 0u;
    for (; p + 1u < P; p += 2u) {
        uint32_t b1 = b + S;
        idx64[w64]      = static_cast<uint64_t>(b)      | (static_cast<uint64_t>(b + D)   << 32);
        idx64[w64 + 1u] = static_cast<uint64_t>(b + d2) | (static_cast<uint64_t>(b1)      << 32);
        idx64[w64 + 2u] = static_cast<uint64_t>(b1 + D) | (static_cast<uint64_t>(b1 + d2) << 32);
        w64 += 3u;
        b += s2;
    }
    if (p < P) {
        uint32_t q = p * 3u;
        idxUb[q]      = static_cast<int32_t>(b);
        idxUb[q + 1u] = static_cast<int32_t>(b + D);
        idxUb[q + 2u] = static_cast<int32_t>(b + d2);
    }
}

static __aicore__ __attribute__((always_inline)) inline void FillMicroIdxC1W4(
    uint32_t ubIdx, uint32_t P, uint32_t S, uint32_t D)
{
    __ubuf__ uint64_t* idx64 = UbPtr<uint64_t>(ubIdx);
    uint32_t d2 = D << 1;
    uint32_t d3 = d2 + D;
    uint32_t b = 0u;
    for (uint32_t p = 0u; p < P; ++p) {
        idx64[p << 1]        = static_cast<uint64_t>(b)      | (static_cast<uint64_t>(b + D)  << 32);
        idx64[(p << 1) + 1u] = static_cast<uint64_t>(b + d2) | (static_cast<uint64_t>(b + d3) << 32);
        b += S;
    }
}

static __aicore__ __attribute__((always_inline)) inline void FillMicroIdxScalar(
    __ubuf__ int32_t* idxUb, uint32_t P, uint32_t W, uint32_t S, uint32_t D)
{
    uint32_t q = 0u;
    uint32_t pBase = 0u;
    for (uint32_t p = 0u; p < P; ++p) {
        uint32_t t = pBase;
        for (uint32_t i = 0u; i < W; ++i) {
            idxUb[q++] = static_cast<int32_t>(t);
            t += D;
        }
        pBase += S;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunMicroGatherC1(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    uint32_t P = static_cast<uint32_t>(cfg & 0xFFULL);
    uint32_t W = static_cast<uint32_t>((cfg >> 8) & 0xFFULL);
    uint32_t S = static_cast<uint32_t>((cfg >> 16) & 0xFFFFULL);
    uint32_t D = static_cast<uint32_t>((cfg >> 32) & 0xFFFFULL);
    set_mask_norm();
    constexpr uint32_t UB_X   = 0u;
    constexpr uint32_t UB_IDX = 16640u;
    constexpr uint32_t UB_MAP = 17152u;
    constexpr uint32_t UB_OUT = 17664u;

    uint32_t span = (P - 1u) * S + (W - 1u) * D + 1u;
    uint32_t totalPts = P * W;

    copy_gm_to_ubuf_align_b32(UbPtr<uint8_t>(UB_X), x, 0, 1, span << 2, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    __ubuf__ int32_t* idxUb = UbPtr<int32_t>(UB_IDX);
    if (W == 3u) {
        FillMicroIdxC1W3(UB_IDX, P, S, D);
    } else if (W == 4u) {
        FillMicroIdxC1W4(UB_IDX, P, S, D);
    } else {
        FillMicroIdxScalar(idxUb, P, W, S, D);
    }
    SyncScalarIdxAndStore(index, idxUb, totalPts);

    uint64_t mask = (totalPts == 64u) ? ~0ULL : ((1ULL << totalPts) - 1ULL);
    set_vector_mask(0ULL, mask);
    vshl(UbPtr<uint32_t>(UB_MAP), UbPtr<uint32_t>(UB_IDX), 2u, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vgather(UbPtr<uint32_t>(UB_OUT), UbPtr<uint32_t>(UB_MAP), UB_X, 8u, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm_align_b32(out, UbPtr<uint8_t>(UB_OUT), 0, 1, totalPts << 2, 0, 0, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void SeedMicroC2W4IdxMap(
    uint32_t ubIdx, uint32_t ubMap, uint32_t S, uint32_t D)
{
    uint32_t d2 = D << 1;
    uint32_t d3 = d2 + D;
    uint32_t s2 = S << 1;
    uint32_t s3 = s2 + S;
    __ubuf__ uint64_t* idx64 = UbPtr<uint64_t>(ubIdx);
    idx64[0] = static_cast<uint64_t>(0u)      | (static_cast<uint64_t>(D)      << 32);
    idx64[1] = static_cast<uint64_t>(d2)      | (static_cast<uint64_t>(d3)     << 32);
    idx64[2] = static_cast<uint64_t>(S)       | (static_cast<uint64_t>(S + D)  << 32);
    idx64[3] = static_cast<uint64_t>(S + d2)  | (static_cast<uint64_t>(S + d3) << 32);
    idx64[4] = static_cast<uint64_t>(s2)      | (static_cast<uint64_t>(s2 + D) << 32);
    idx64[5] = static_cast<uint64_t>(s2 + d2) | (static_cast<uint64_t>(s2 + d3) << 32);
    idx64[6] = static_cast<uint64_t>(s3)      | (static_cast<uint64_t>(s3 + D) << 32);
    idx64[7] = static_cast<uint64_t>(s3 + d2) | (static_cast<uint64_t>(s3 + d3) << 32);

    uint64_t m1 = static_cast<uint64_t>(D << 3);
    uint64_t m2 = static_cast<uint64_t>(d2 << 3);
    uint64_t m3 = static_cast<uint64_t>(d3 << 3);
    uint64_t sb = static_cast<uint64_t>(S << 3);
    __ubuf__ uint64_t* map64 = UbPtr<uint64_t>(ubMap);
    map64[0] = 0ULL      | (4ULL             << 32);
    map64[1] = m1        | ((m1 + 4ULL)      << 32);
    map64[2] = m2        | ((m2 + 4ULL)      << 32);
    map64[3] = m3        | ((m3 + 4ULL)      << 32);
    map64[4] = sb        | ((sb + 4ULL)      << 32);
    map64[5] = (m1 + sb) | ((m1 + sb + 4ULL) << 32);
    map64[6] = (m2 + sb) | ((m2 + sb + 4ULL) << 32);
    map64[7] = (m3 + sb) | ((m3 + sb + 4ULL) << 32);
    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
}

static __aicore__ __attribute__((always_inline)) inline void ExpandMicroC2W4IdxMap(
    GM_ADDR index, uint32_t ubIdx, uint32_t ubMap, uint32_t P, uint32_t S)
{
    __ubuf__ int32_t* idxUb = UbPtr<int32_t>(ubIdx);
    __ubuf__ int32_t* mapI32 = UbPtr<int32_t>(ubMap);
    set_vector_mask(0ULL, 0xFFFFULL);
    int32_t s4 = static_cast<int32_t>(S << 2);
    int32_t dIdx = s4;
    for (uint32_t k = 4u; k < P; k += 4u) {
        vadds(idxUb + (k << 2), idxUb, dIdx, 1, 1, 1, 8, 8);
        dIdx += s4;
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    int32_t s2Bytes = static_cast<int32_t>(S << 4);
    int32_t dMap = s2Bytes;
    for (uint32_t k = 2u; k < P && k < 8u; k += 2u) {
        vadds(mapI32 + (k << 3), mapI32, dMap, 1, 1, 1, 8, 8);
        dMap += s2Bytes;
    }
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(index, idxUb, 0, 1, (P << 2) << 2, 0, 0, 0, 0);

    if (P > 8u) {
        set_vector_mask(0ULL, ~0ULL);
        int32_t s8Bytes = static_cast<int32_t>(S << 6);
        int32_t dMap8 = s8Bytes;
        for (uint32_t k = 8u; k < P; k += 8u) {
            vadds(mapI32 + (k << 3), mapI32, dMap8, 1, 1, 1, 8, 8);
            dMap8 += s8Bytes;
        }
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunMicroGatherC2W4(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t cfg)
{
    uint32_t P = static_cast<uint32_t>(cfg & 0xFFULL);
    uint32_t S = static_cast<uint32_t>((cfg >> 8) & 0xFFFFULL);
    uint32_t D = static_cast<uint32_t>((cfg >> 24) & 0xFFFFULL);
    set_mask_norm();
    constexpr uint32_t UB_X   = 0u;
    constexpr uint32_t UB_IDX = 16640u;
    constexpr uint32_t UB_MAP = 17920u;
    constexpr uint32_t UB_OUT = 20480u;

    uint32_t span = (P - 1u) * S + (D << 1) + D + 1u;
    copy_gm_to_ubuf_align_b32(UbPtr<uint8_t>(UB_X), x, 0, 1, span << 3, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    SeedMicroC2W4IdxMap(UB_IDX, UB_MAP, S, D);
    ExpandMicroC2W4IdxMap(index, UB_IDX, UB_MAP, P, S);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    VgatherChunksAndSync(UB_OUT, UB_MAP, UB_X, P << 3);
    if ((cfg & (1ULL << 40)) != 0ULL) {
        copy_ubuf_to_gm(out, UbPtr<uint8_t>(UB_OUT), 0, 1, static_cast<uint16_t>(P), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(out, UbPtr<uint8_t>(UB_OUT), 0, 1, P << 5, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void BuildMicroGenC1(
    GM_ADDR index, uint32_t ubIdx, uint32_t ubMap,
    uint32_t P, uint32_t W, uint32_t S, uint32_t D, uint32_t totalPts)
{
    __ubuf__ int32_t* idxUb = UbPtr<int32_t>(ubIdx);
    FillMicroIdxScalar(idxUb, P, W, S, D);
    SyncScalarIdxAndStore(index, idxUb, totalPts);
    uint32_t full64 = totalPts >> 6;
    uint32_t rem64 = totalPts & 63u;
    if (full64 > 0u) {
        set_vector_mask(0ULL, ~0ULL);
        vshl(UbPtr<uint32_t>(ubMap), UbPtr<uint32_t>(ubIdx), 2u, static_cast<uint8_t>(full64), 1, 1, 8, 8);
    }
    if (rem64 > 0u) {
        set_vector_mask(0ULL, (1ULL << rem64) - 1ULL);
        vshl(UbPtr<uint32_t>(ubMap) + (full64 << 6), UbPtr<uint32_t>(ubIdx) + (full64 << 6), 2u, 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void BuildMicroGenC2(
    GM_ADDR index, uint32_t ubIdx, uint32_t ubMap,
    uint32_t P, uint32_t W, uint32_t S, uint32_t D, uint32_t totalPts)
{
    __ubuf__ int32_t* idxUb = UbPtr<int32_t>(ubIdx);
    __ubuf__ uint64_t* map64 = UbPtr<uint64_t>(ubMap);
    uint32_t q = 0u;
    uint32_t pBase = 0u;
    for (uint32_t p = 0u; p < P; ++p) {
        uint32_t t = pBase;
        for (uint32_t i = 0u; i < W; ++i) {
            idxUb[q] = static_cast<int32_t>(t);
            uint64_t off = static_cast<uint64_t>(t << 3);
            map64[q] = off | ((off + 4ULL) << 32);
            ++q;
            t += D;
        }
        pBase += S;
    }
    SyncScalarIdxAndStore(index, idxUb, totalPts);
}

static __aicore__ __attribute__((always_inline)) inline void BuildMicroGenMultiC(
    GM_ADDR index, uint32_t ubIdx, uint32_t ubMap,
    uint32_t P, uint32_t W, uint32_t S, uint32_t D, uint32_t C, uint32_t totalPts)
{
    __ubuf__ int32_t* idxUb = UbPtr<int32_t>(ubIdx);
    __ubuf__ uint32_t* mapUb = UbPtr<uint32_t>(ubMap);
    uint32_t q = 0u;
    uint32_t m = 0u;
    uint32_t pBase = 0u;
    for (uint32_t p = 0u; p < P; ++p) {
        uint32_t t = pBase;
        for (uint32_t i = 0u; i < W; ++i) {
            idxUb[q++] = static_cast<int32_t>(t);
            uint32_t b = (t * C) << 2;
            for (uint32_t c = 0u; c < C; ++c) {
                mapUb[m++] = b;
                b += 4u;
            }
            t += D;
        }
        pBase += S;
    }
    SyncScalarIdxAndStore(index, idxUb, totalPts);
}

static __aicore__ __attribute__((always_inline)) inline void RunMicroGatherGen(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t P, uint32_t W, uint32_t S, uint32_t D, uint32_t C)
{
    set_mask_norm();
    constexpr uint32_t UB_X   = 0u;
    constexpr uint32_t UB_IDX = 16640u;
    constexpr uint32_t UB_MAP = 17920u;
    constexpr uint32_t UB_OUT = 20480u;

    uint32_t span = (P - 1u) * S + (W - 1u) * D + 1u;
    uint32_t totalPts = P * W;
    uint32_t totalOut = totalPts * C;

    copy_gm_to_ubuf_align_b32(UbPtr<uint8_t>(UB_X), x, 0, 1, (span * C) << 2, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if (C == 1u) {
        BuildMicroGenC1(index, UB_IDX, UB_MAP, P, W, S, D, totalPts);
    } else if (C == 2u) {
        BuildMicroGenC2(index, UB_IDX, UB_MAP, P, W, S, D, totalPts);
    } else {
        BuildMicroGenMultiC(index, UB_IDX, UB_MAP, P, W, S, D, C, totalPts);
    }

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    VgatherChunksAndSync(UB_OUT, UB_MAP, UB_X, totalOut);
    copy_ubuf_to_gm_align_b32(out, UbPtr<uint8_t>(UB_OUT), 0, 1, totalOut << 2, 0, 0, 0, 0);
}

#endif

}  // namespace sliding_v2
