/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

namespace NsDirectSym {

using namespace NsDirectMath;

constexpr uint32_t UB_TOTAL_BYTES = 184320U; // Strictly < 187,424 B hardware bound
constexpr uint32_t MBOX_STRIDE_U32 = 8U;     // 32 B per core

struct BoxMeta {
    float B[9];
    float inv32[9];
    float maxB;
    float rc2h;
    float rc2l;
    float r_hi2;
    float r_lo2;
    float tie_eps;
    uint8_t gMask;
    bool isOrtho;
    bool isLowerTri;
    bool pwlAllZero;
    bool noWrap;
    bool batchForceDS;
};

struct TileRun {
    uint8_t ti;
    uint8_t tj0;
    uint8_t len;
    uint8_t dstTileOff;
};

// Shared Header UB Offsets [0 .. 8,192 B]
constexpr uint32_t H_BOX = 0U;
constexpr uint32_t H_POS_RAW = 64U;
constexpr uint32_t H_DEINT_MASK = 1600U;
constexpr uint32_t H_SPLIT_MASK = 1856U;
constexpr uint32_t H_PWH = 2112U;
constexpr uint32_t H_PWL = 3648U;
constexpr uint32_t H_MASK0 = 5184U;
constexpr uint32_t H_MASK1 = 5696U;
constexpr uint32_t H_MASK2 = 6208U;
constexpr uint32_t H_RED_TMP = 6720U;
constexpr uint32_t H_TILE_BASE = 6720U;
constexpr uint32_t H_OUT_NUM = 7232U;
constexpr uint32_t H_IDX_RAMP = 7488U;
constexpr uint32_t H_CONST_NINF = 8000U;
constexpr uint32_t H_CONST_M1 = 8032U;
constexpr uint32_t H_CONST_ZERO = 8064U;
constexpr uint32_t H_CONST_SENT = 8096U;

// 8x8 Symmetry Phase 1 Arena [8,192 .. 180,512 B]
constexpr uint32_t SYM_ARENA_OFF = 8192U;
constexpr uint32_t SYM_GRP_STRIDE = 24576U;
constexpr uint32_t SYM_E0_OFF = SYM_ARENA_OFF + 6U * SYM_GRP_STRIDE;
constexpr uint32_t SYM_E1_OFF = SYM_E0_OFF + 8192U;
constexpr uint32_t SYM_E2_OFF = SYM_E1_OFF + 8192U;
constexpr uint32_t MBOX_TX_OFF = 180224U;
constexpr uint32_t MBOX_RX_OFF = 180256U;

// 8x8 Symmetry Phase 2 Disjoint UB Map [8,192 .. 178,688 B]
constexpr uint32_t P2_VALS = 8192U;
constexpr uint32_t P2_MASK = 26624U;
constexpr uint32_t P2_MASK_OFF = 27648U;
constexpr uint32_t P2_MASK32 = 29184U;
constexpr uint32_t P2_CVAL = 30720U;
constexpr uint32_t P2_CIDX = 40192U;
constexpr uint32_t P2_SORTED32 = 49664U;
constexpr uint32_t P2_MERGED = 86528U;
constexpr uint32_t P2_ALLVAL = 123392U;
constexpr uint32_t P2_ALLIDX = 141824U;
constexpr uint32_t P2_OUTVAL = 160256U;
constexpr uint32_t P2_OUTIDX = 169472U;

__aicore__ inline void VecMatMul3(
    __ubuf__ float* outBase, __ubuf__ float* inBase, __ubuf__ float* uBase,
    uint32_t strF, float* M, bool isOrtho, bool isLowerTri, uint8_t rep)
{
    __ubuf__ float* outA[3] = {outBase, outBase + strF, outBase + 2U * strF};
    __ubuf__ float* inA[3] = {inBase, inBase + strF, inBase + 2U * strF};
    VecMatMul3Ptrs(outA, inA, uBase, uBase + strF, uBase + 2U * strF, M, isOrtho, isLowerTri, rep);
}

__aicore__ inline void ExpandTileBrcAndRep(
    __ubuf__ float* pBrc[3], __ubuf__ float* pRep[3], __ubuf__ float* pSrc[3], uint32_t T)
{
    const uint8_t repT = static_cast<uint8_t>(T);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pBrc[0]), reinterpret_cast<__ubuf__ uint32_t*>(pSrc[0]), 1U, 8U, repT);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pBrc[1]), reinterpret_cast<__ubuf__ uint32_t*>(pSrc[1]), 1U, 8U, repT);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(pBrc[2]), reinterpret_cast<__ubuf__ uint32_t*>(pSrc[2]), 1U, 8U, repT);
    set_vector_mask(0ULL, 0xFFFFULL);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        __ubuf__ uint16_t* rep16 = reinterpret_cast<__ubuf__ uint16_t*>(pRep[c]);
        __ubuf__ uint16_t* vec16 = reinterpret_cast<__ubuf__ uint16_t*>(pSrc[c]);
        #pragma unroll
        for (uint32_t y = 0U; y < 8U; ++y) {
            vor(rep16 + y * 16U, vec16, vec16, repT, 1U, 1U, 1U, 8U, 1U, 1U);
        }
    }
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void Transpose8x8TilesF32(__ubuf__ float* dst, __ubuf__ float* src, uint32_t numTiles)
{
    const uint32_t pairs = (numTiles + 1U) / 2U;
    uint64_t srcVa[16];
    uint64_t dstVa[16];
    const uint64_t srcAddr = reinterpret_cast<uint64_t>(src);
    const uint64_t dstAddr = reinterpret_cast<uint64_t>(dst);
    #pragma unroll
    for (uint32_t r = 0U; r < 16U; ++r) {
        srcVa[r] = srcAddr + static_cast<uint64_t>(r * 32U);
    }
    #pragma unroll
    for (uint32_t c = 0U; c < 8U; ++c) {
        dstVa[2U * c] = dstAddr + static_cast<uint64_t>(c * 32U);
        dstVa[2U * c + 1U] = dstAddr + static_cast<uint64_t>(256U + c * 32U);
    }
    set_va_reg_sb(VA0, dstVa);
    set_va_reg_sb(VA1, dstVa + 8U);
    set_va_reg_sb(VA2, srcVa);
    set_va_reg_sb(VA3, srcVa + 8U);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    scatter_vnchwconv_b32(VA0, VA2, static_cast<uint8_t>(pairs), 16U, 16U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void VerticalPrefix8I32(__ubuf__ int32_t* buf, uint8_t reps)
{
    set_mask_norm();
    set_vector_mask(0ULL, 0x00FF00FF00FF00FFULL);
    vadd(buf + 8, buf + 8, buf, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0x000000FF000000FFULL);
    vadd(buf + 16, buf + 16, buf + 8, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadd(buf + 24, buf + 24, buf + 8, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
    vadd(buf + 32, buf + 32, buf + 24, reps, 1U, 1U, 0U, 8U, 8U, 8U);
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
}

} // namespace NsDirectSym
