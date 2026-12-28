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

#include <cstdint>
#include "kernel_operator.h"
#include "ylm_common.h"
#include "ylm_waves_l123.h"
#include "ylm_waves_l4.h"

#ifdef __DAV_C220_VEC__

namespace ylm_v14 {

template <typename P, bool CHK>
static __aicore__ __attribute__((always_inline)) inline void ComputeWaves(uint8_t reps)
{
    if constexpr (P::LMAX == 1u) {
        ComputeWavesL1<P, CHK>(reps);
    } else if constexpr (P::LMAX == 2u) {
        ComputeWavesL2<P, CHK>(reps);
    } else if constexpr (P::LMAX == 3u) {
        ComputeWavesL3<P, CHK>(reps);
    } else {
        ComputeWavesL4<P, CHK>(reps);
    }
}

template <typename P>
__attribute__((noinline))
__aicore__ void FixExtremeAmax(uint8_t reps)
{
    AmaxNormalize<P>(reps);
    ComputeWaves<P, false>(reps);
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void InitPackMask()
{
    if constexpr (P::PMASK_FULL_REPS > 0u) {
        vector_dup(UbU32<65536u>(), P::PMASK_VAL, static_cast<uint8_t>(P::PMASK_FULL_REPS), 1, 1, 8, 8);
    }
    if constexpr (P::PMASK_TAIL_OFF > 0u) {
        set_vector_mask(0ULL, 0xFFFFFFFFULL);
        vector_dup(UbU32<P::PMASK_TAIL_OFF>(), P::PMASK_VAL, 1, 1, 1, 8, 8);
        ResetMask();
    }
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void DeinterleaveVreduce(uint32_t curRows, bool signalMte2)
{
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(curRows * 3u));
    vreducev2(UbU32<P::IN_X>(), UbU32<P::UB_IN>(), UbU32<P::MASK_OFF>(), 1, 1, 0, 8, 0);
    vreducev2(UbU32<P::IN_Y>(), UbU32<P::UB_IN>(), UbU32<P::MASK_OFF + 64u>(), 1, 1, 0, 8, 0);
    vreducev2(UbU32<P::IN_Z>(), UbU32<P::UB_IN>(), UbU32<P::MASK_OFF + 32u>(), 1, 1, 0, 8, 0);
    set_mask_norm();
    ResetMask();
    if (signalMte2) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
    }
    pipe_barrier(PIPE_V);
}

template <uint32_t CMP_AND>
static __aicore__ __attribute__((always_inline)) inline bool HasExtreme64(uint32_t myRows)
{
    uint64_t want = (myRows == 64u) ? ~0ULL : ((1ULL << myRows) - 1ULL);
    return (UbU64<CMP_AND>()[0] & want) != want;
}

template <uint32_t CMP_AND>
static __aicore__ __attribute__((always_inline)) inline bool HasExtremePartial(uint32_t curRows)
{
    __ubuf__ uint64_t* cmpP = UbU64<CMP_AND>();
    uint64_t acc = ~0ULL;
    uint32_t fullW = curRows >> 6;
    uint32_t remB = curRows & 63u;
    for (uint32_t w = 0u; w < fullW; ++w) {
        acc &= cmpP[w];
    }
    if (remB != 0u) {
        acc &= (cmpP[fullW] | ~((1ULL << remB) - 1ULL));
    }
    return acc != ~0ULL;
}

template <uint32_t CMP_AND, uint32_t TILE_ROWS>
static __aicore__ __attribute__((always_inline)) inline bool HasExtremeStream(uint32_t curRows)
{
    if (__builtin_expect(curRows == TILE_ROWS, 1)) {
        __ubuf__ uint64_t* cmpP = UbU64<CMP_AND>();
        uint64_t acc = ~0ULL;
        constexpr uint32_t TILE_WORDS = TILE_ROWS >> 6;
        for (uint32_t w = 0u; w < TILE_WORDS; ++w) {
            acc &= cmpP[w];
        }
        return acc != ~0ULL;
    }
    return HasExtremePartial<CMP_AND>(curRows);
}

static __aicore__ __attribute__((always_inline)) inline bool ResolveUnitRange(
    uint32_t cid, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem,
    uint32_t rows, uint32_t& startRow, uint32_t& myRows)
{
    if (cid >= activeBlocks) {
        return false;
    }
    uint32_t startUnit = cid * uPer + (cid < uRem ? cid : uRem);
    uint32_t myUnits = uPer + (cid < uRem ? 1u : 0u);
    startRow = startUnit << 3;
    if (startRow >= rows || myUnits == 0u) {
        return false;
    }
    uint32_t endRow = (startUnit + myUnits) << 3;
    if (endRow > rows) {
        endRow = rows;
    }
    myRows = endRow - startRow;
    return true;
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void PrepareSmallPrologue(
    __gm__ float* xPtr, uint32_t myRows, uint8_t reps)
{
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(P::UB_IN)),
                    reinterpret_cast<__gm__ void*>(xPtr),
                    0, 1, static_cast<uint16_t>((myRows * 12u + 31u) >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    ResetMask();
    if constexpr (P::TILE_ROWS == 64u) {
        if (myRows <= 21u) {
            BuildDeinterleaveMask21<P::MASK_OFF>();
        } else {
            BuildDeinterleaveMask64<P::MASK_OFF>();
        }
    } else {
        BuildDeinterleaveMaskMed<P::MASK_OFF, P::TILE_ROWS>();
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);

    vector_dup(UbF32<P::N1_BUF>(), NormAt<P::LMAX>(1u), 1, 1, 1, 8, 8);
    vector_dup(UbF32<P::Y0>(), NormAt<P::LMAX>(0u), reps, 1, 1, 8, 8);
    InitPackMask<P>();
    LoadSrcVA<P>(0u);
    LoadDstVA<P>();
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DeinterleaveVreduce<P>(myRows, false);
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void FinalizeSmallStore(
    __gm__ float* yPtr, uint32_t myRows, uint8_t reps)
{
    if constexpr (P::LMAX == 3u) {
        TransposeOnly<3u>(myRows);
    }
    wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
    bool extreme = (P::TILE_ROWS == 64u) ? HasExtreme64<P::CMP_AND>(myRows) : HasExtremePartial<P::CMP_AND>(myRows);
    if (__builtin_expect(extreme, 0)) {
        FixExtremeAmax<P>(reps);
        if constexpr (P::LMAX == 3u) {
            TransposeOnly<3u>(myRows);
        }
    }
    if constexpr (P::LMAX != 3u) {
        TransposeOnly<P::LMAX>(myRows);
        PackOnly<P::LMAX, P::PAD_OUT, 65536u>(131072u, myRows);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if constexpr (P::LMAX == 3u) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yPtr), reinterpret_cast<__ubuf__ void*>(0ULL),
                        0, 1, static_cast<uint16_t>(myRows << 1), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(yPtr, UbF32<131072u>(), 0, 1, myRows * (P::F * 4u),
                                  static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
    }
}

template <typename P, uint32_t CAP, bool MULTI_CORE>
static __aicore__ __attribute__((always_inline)) inline void RunSmall(
    GM_ADDR direction, GM_ADDR ylm, uint32_t rows, uint32_t pk = 0u)
{
    // ZERO-GM-PARAM-READ compile-time early return for ALL idle tinyWave cores!
    if constexpr (!MULTI_CORE) {
        if (get_block_idx() != 0) {
            return;
        }
    } else if constexpr (CAP > 0u) {
        if (get_block_idx() >= static_cast<int64_t>(CAP)) {
            return;
        }
    }
    uint32_t startRow = 0u;
    uint32_t myRows = rows;
    if constexpr (MULTI_CORE) {
        uint32_t cid = static_cast<uint32_t>(get_block_idx());
        if (!ResolveUnitRange(cid, pk >> 24, pk & 0xFFFFu, (pk >> 16) & 0xFFu, rows, startRow, myRows)) {
            return;
        }
    }
    __gm__ float* xPtr = reinterpret_cast<__gm__ float*>(direction) + static_cast<uint64_t>(startRow) * 3ULL;
    __gm__ float* yPtr = reinterpret_cast<__gm__ float*>(ylm) + static_cast<uint64_t>(startRow) * P::F;
    uint8_t reps = (P::TILE_ROWS == 64u) ? 1u : static_cast<uint8_t>((myRows + 63u) >> 6);
    PrepareSmallPrologue<P>(xPtr, myRows, reps);
    ComputeWaves<P, true>(reps);
    FinalizeSmallStore<P>(yPtr, myRows, reps);
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void PrepareStreamPrologue(__gm__ float* xPtr, uint32_t myRows)
{
    uint32_t len0 = (myRows < P::TILE_ROWS) ? myRows : P::TILE_ROWS;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(P::UB_IN)),
                    reinterpret_cast<__gm__ void*>(xPtr),
                    0, 1, static_cast<uint16_t>((len0 * 12u + 31u) >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    ResetMask();
    if constexpr (P::USE_2PASS == 0u) {
        BuildDeinterleaveMaskMed<P::MASK_OFF, P::TILE_ROWS>();
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }
    vector_dup(UbF32<P::N1_BUF>(), NormAt<P::LMAX>(1u), 1, 1, 1, 8, 8);
    vector_dup(UbF32<P::Y0>(), NormAt<P::LMAX>(0u), static_cast<uint8_t>(P::Y0_DUP_REPS), 1, 1, 8, 8);
    InitPackMask<P>();
    if constexpr (P::USE_2PASS == 0u) {
        LoadDstVA<P>();
        LoadSrcVA<P>(0u);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }
    pipe_barrier(PIPE_V);
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void DeinterleaveAndPrefetchStream(
    __gm__ float* xPtr, uint32_t curRows, uint32_t remAfter)
{
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if constexpr (P::USE_2PASS != 0u) {
        Deinterleave2Pass<P::UB_IN, P::D_TX, P::D_TY, P::D_TZ, P::IN_X, P::IN_Y, P::IN_Z>(curRows, remAfter > 0u);
    } else {
        DeinterleaveVreduce<P>(curRows, remAfter > 0u);
    }
    if (remAfter > 0u) {
        uint32_t nxtRows = (remAfter < P::TILE_ROWS) ? remAfter : P::TILE_ROWS;
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uint64_t>(P::UB_IN)),
                        reinterpret_cast<__gm__ void*>(xPtr + static_cast<uint64_t>(curRows) * 3ULL),
                        0, 1, static_cast<uint16_t>((nxtRows * 12u + 31u) >> 5), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    }
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void PackStreamSecondHalf(
    uint32_t curRows, uint32_t remAfter)
{
    uint32_t r1 = curRows - P::HALF_ROWS;
    LoadSrcVA<P>(P::HALF_VA_OFF);
    TransposeOnly<P::LMAX>(r1);
    PackOnly<P::LMAX, P::PAD_OUT, 65536u>(P::HALF_OUT_OFF, r1);
    if constexpr (P::USE_2PASS == 0u) {
        if (remAfter > 0u) {
            LoadSrcVA<P>(0u);
        }
    }
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void PackStreamOut(
    uint32_t curRows, uint32_t remAfter, bool firstTile)
{
    if constexpr (P::LMAX == 3u) {
        if (!firstTile) {
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
        }
        TransposeOnly<3u>(curRows);
        return;
    }
    uint32_t r0 = (curRows < P::HALF_ROWS) ? curRows : P::HALF_ROWS;
    TransposeOnly<P::LMAX>(r0);
    if (!firstTile) {
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    }
    PackOnly<P::LMAX, P::PAD_OUT, 65536u>(0u, r0);
    if (curRows > P::HALF_ROWS) {
        PackStreamSecondHalf<P>(curRows, remAfter);
    }
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void StoreStreamTile(
    __gm__ float* yPtr, uint32_t curRows, uint32_t remAfter)
{
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
    if constexpr (P::LMAX == 3u) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yPtr), reinterpret_cast<__ubuf__ void*>(0ULL),
                        0, 1, static_cast<uint16_t>(curRows << 1), 0, 0);
    } else if (__builtin_expect(curRows == P::TILE_ROWS, 1)) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yPtr), reinterpret_cast<__ubuf__ void*>(0ULL),
                        0, 1, static_cast<uint16_t>(P::FULL_STORE_BLKS), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(yPtr, UbF32<0u>(), 0, 1, curRows * (P::F * 4u),
                                  static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
    }
    if (remAfter > 0u) {
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
    }
}

template <typename P>
static __aicore__ __attribute__((always_inline)) inline void RunStream(
    GM_ADDR direction, GM_ADDR ylm, uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    if (cid >= activeBlocks) {
        return;
    }
    AscendC::ICachePreLoad(2);
    uint32_t startRow = 0u;
    uint32_t myRows = 0u;
    if (!ResolveUnitRange(cid, activeBlocks, uPer, uRem, rows, startRow, myRows)) {
        return;
    }
    __gm__ float* xPtr = reinterpret_cast<__gm__ float*>(direction) + static_cast<uint64_t>(startRow) * 3ULL;
    __gm__ float* yPtr = reinterpret_cast<__gm__ float*>(ylm) + static_cast<uint64_t>(startRow) * P::F;
    PrepareStreamPrologue<P>(xPtr, myRows);

    uint32_t rem = myRows;
    bool firstTile = true;
    while (rem > 0u) {
        uint32_t curRows = (rem < P::TILE_ROWS) ? rem : P::TILE_ROWS;
        uint32_t remAfter = rem - curRows;
        uint8_t reps = static_cast<uint8_t>((curRows + 63u) >> 6);
        DeinterleaveAndPrefetchStream<P>(xPtr, curRows, remAfter);
        ComputeWaves<P, true>(reps);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
        if (__builtin_expect((HasExtremeStream<P::CMP_AND, P::TILE_ROWS>(curRows)), 0)) {
            FixExtremeAmax<P>(reps);
        }
        PackStreamOut<P>(curRows, remAfter, firstTile);
        StoreStreamTile<P>(yPtr, curRows, remAfter);
        xPtr += static_cast<uint64_t>(curRows) * 3ULL;
        yPtr += static_cast<uint64_t>(curRows) * P::F;
        rem = remAfter;
        firstTile = false;
    }
}

}  // namespace ylm_v14

#endif  // __DAV_C220_VEC__
