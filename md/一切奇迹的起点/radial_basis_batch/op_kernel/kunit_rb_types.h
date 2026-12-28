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

#ifndef GM_ADDR
#define GM_ADDR __gm__ uint8_t*
#endif

namespace qiji_rb_eval {

enum RbDispatchMode : uint32_t {
    kRbModeLeafF32Nb1 = 1U,
    kRbModeLeafF32Nb2 = 2U,
    kRbModeTinyF32Nb8 = 3U,
    kRbModeMedF32Nb8 = 4U,
    kRbModeLeafF32Nb9To16 = 5U,
    kRbModeLeafF16Nb16 = 6U,
    kRbModeStreamF32Nb8 = 7U,
    kRbModeGeneralStrided = 8U
};

static constexpr float kRbDeg3H1 = -2.467319250e+00f;
static constexpr float kRbDeg3H2 = 5.064797401e-01f;
static constexpr float kRbDeg3H3 = -3.938283026e-02f;

static constexpr float kRbDeg2G1 = -4.108452499e-01f;
static constexpr float kRbDeg2G2 = 4.832571745e-02f;

static constexpr float kRbDeg4H1 = -2.467398405e+00f;
static constexpr float kRbDeg4H2 = 5.073102117e-01f;
static constexpr float kRbDeg4H3 = -4.163540527e-02f;
static constexpr float kRbDeg4H4 = 1.723703579e-03f;

static constexpr float kRbDeg4G1 = -4.112333953e-01f;
static constexpr float kRbDeg4G2 = 5.073258281e-02f;
static constexpr float kRbDeg4G3 = -2.976310207e-03f;
static constexpr float kRbDeg4G4 = 9.689752187e-05f;

struct RbPoly3Coeff {
    float h1;
    float h2;
    float h3;
    float g0;
    float g1;
    float g2;
};

struct RbPoly4Coeff {
    float h1;
    float h2;
    float h3;
    float h4;
    float g0;
    float g1;
    float g2;
    float g3;
    float g4;
};

struct RbKernelArgs {
    uint32_t dispatchMode;
    uint64_t totalEdges;
    uint64_t metaWord;
    float rMin;
    float rCut;
    float scaleParam;
    float cScaleParam;
};

__aicore__ __attribute__((always_inline)) inline RbPoly3Coeff BuildRbPoly3Coeff(float invS2, float cScaleQ)
{
    const float invS4 = invS2 * invS2;
    const float invS6 = invS4 * invS2;
    RbPoly3Coeff coeff;
    coeff.h1 = kRbDeg3H1 * invS2;
    coeff.h2 = kRbDeg3H2 * invS4;
    coeff.h3 = kRbDeg3H3 * invS6;
    coeff.g0 = cScaleQ;
    coeff.g1 = cScaleQ * (kRbDeg2G1 * invS2);
    coeff.g2 = cScaleQ * (kRbDeg2G2 * invS4);
    return coeff;
}

__aicore__ __attribute__((always_inline)) inline RbPoly4Coeff BuildRbPoly4Coeff(float invS2, float cScaleQ)
{
    const float invS4 = invS2 * invS2;
    const float invS6 = invS4 * invS2;
    const float invS8 = invS4 * invS4;
    RbPoly4Coeff coeff;
    coeff.h1 = kRbDeg4H1 * invS2;
    coeff.h2 = kRbDeg4H2 * invS4;
    coeff.h3 = kRbDeg4H3 * invS6;
    coeff.h4 = kRbDeg4H4 * invS8;
    coeff.g0 = cScaleQ;
    coeff.g1 = cScaleQ * (kRbDeg4G1 * invS2);
    coeff.g2 = cScaleQ * (kRbDeg4G2 * invS4);
    coeff.g3 = cScaleQ * (kRbDeg4G3 * invS6);
    coeff.g4 = cScaleQ * (kRbDeg4G4 * invS8);
    return coeff;
}

#ifdef __DAV_C220_VEC__
__aicore__ __attribute__((always_inline)) inline uint32_t ComputeRbCoreChunkSpan(
    uint64_t totalEdges,
    uint64_t chunkPerCore,
    uint64_t& startEdge)
{
    const uint64_t bid = static_cast<uint64_t>(get_block_idx());
    startEdge = bid * chunkPerCore;
    if (startEdge >= totalEdges) {
        return 0U;
    }
    const uint64_t remain = totalEdges - startEdge;
    return static_cast<uint32_t>((chunkPerCore <= remain) ? chunkPerCore : remain);
}

struct RbCoreSlice {
    uint64_t startEdge;
    uint32_t curEdges;
    int32_t envOrder;
};

__aicore__ __attribute__((always_inline)) inline RbCoreSlice DecodeRbChunkMeta48(uint64_t metaWord)
{
    const uint64_t totalEdges = metaWord & 0xFFFFFFFFULL;
    const uint64_t chunkPerCore = (metaWord >> 32) & 0xFFFFULL;
    RbCoreSlice slice;
    slice.startEdge = 0ULL;
    slice.envOrder = static_cast<int32_t>(metaWord >> 48);
    slice.curEdges = ComputeRbCoreChunkSpan(totalEdges, chunkPerCore, slice.startEdge);
    return slice;
}

__aicore__ __attribute__((always_inline)) inline uint64_t ComputeRbStreamEdgeRange(
    uint64_t totalEdges,
    uint64_t baseChunks,
    uint64_t remCores,
    uint64_t& startEdge)
{
    const uint64_t bid = static_cast<uint64_t>(get_block_idx());
    const uint64_t myChunks = baseChunks + ((bid < remCores) ? 1ULL : 0ULL);
    const uint64_t startChunk = bid * baseChunks + ((bid < remCores) ? bid : remCores);
    startEdge = startChunk * 16ULL;
    if (myChunks == 0ULL || startEdge >= totalEdges) {
        return 0ULL;
    }
    const uint64_t span = myChunks * 16ULL;
    const uint64_t remain = totalEdges - startEdge;
    return (span < remain) ? span : remain;
}

__aicore__ __attribute__((always_inline)) inline void LoadRbF32EdgeSlice(
    __ubuf__ float* dBuf,
    __ubuf__ int32_t* idxBuf,
    GM_ADDR dGm,
    GM_ADDR idxGm,
    uint64_t startEdge,
    uint32_t curEdges)
{
    const uint32_t inBytes = curEdges * 4U;
    copy_gm_to_ubuf_align_b32(
        dBuf, reinterpret_cast<__gm__ float*>(dGm) + startEdge, 0, 1, inBytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(
        idxBuf, reinterpret_cast<__gm__ int32_t*>(idxGm) + startEdge, 0, 1, inBytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ __attribute__((always_inline)) inline void InitRbF32InterleavedU8(
    __ubuf__ float* u[8],
    __ubuf__ float*& tBuf,
    __ubuf__ float*& tmpB,
    __ubuf__ float*& tmpB2,
    uint32_t kS,
    uint32_t u0Slot)
{
    tBuf = reinterpret_cast<__ubuf__ float*>(kS * 3U);
    u[0] = reinterpret_cast<__ubuf__ float*>(kS * u0Slot);
    u[1] = reinterpret_cast<__ubuf__ float*>(kS * (u0Slot + 2U));
    u[2] = reinterpret_cast<__ubuf__ float*>(kS * (u0Slot + 4U));
    u[3] = reinterpret_cast<__ubuf__ float*>(kS * (u0Slot + 6U));
    u[4] = reinterpret_cast<__ubuf__ float*>(kS * 5U);
    u[5] = reinterpret_cast<__ubuf__ float*>(kS * 7U);
    u[6] = reinterpret_cast<__ubuf__ float*>(kS * 9U);
    u[7] = reinterpret_cast<__ubuf__ float*>(kS * 11U);
    tmpB = reinterpret_cast<__ubuf__ float*>(kS * 13U);
    tmpB2 = reinterpret_cast<__ubuf__ float*>(kS * 15U);
}

__aicore__ __attribute__((always_inline)) inline void InitRbHighU8AndHalf16(
    __ubuf__ float* u[16],
    __ubuf__ half* u16[16],
    uint32_t kS)
{
    for (int32_t k = 8; k < 16; ++k) {
        u[k] = reinterpret_cast<__ubuf__ float*>(kS * static_cast<uint32_t>(8 + k));
    }
    const uint32_t kU16Base = kS * 24U;
    for (int32_t k = 0; k < 16; ++k) {
        u16[k] = reinterpret_cast<__ubuf__ half*>(kU16Base + static_cast<uint32_t>(k) * 512U);
    }
}
#endif

}
