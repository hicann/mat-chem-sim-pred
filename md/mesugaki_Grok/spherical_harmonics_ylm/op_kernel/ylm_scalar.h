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

#ifdef __DAV_C220_VEC__

namespace ylm_v14 {

// ============================================================================
// TIER 0: LMAX == 0 (tinyWave Line-1 compile-time early return!)
// ============================================================================
static __aicore__ __attribute__((always_inline)) inline void RunL0One(GM_ADDR ylm)
{
    if (get_block_idx() != 0) {
        return;
    }
    UbF32<0u>()[0] = NormAt<0u>(0u);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(ylm), UbF32<0u>(),
                              0, 1, 4u, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void RunL0Tiny(GM_ADDR ylm, uint32_t rows)
{
    if (get_block_idx() != 0) {
        return;
    }
    constexpr float N0 = NormAt<0u>(0u);
    __ubuf__ float* ub = UbF32<0u>();
    for (uint32_t i = 0u; i < rows; ++i) {
        ub[i] = N0;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(ylm), ub,
                              0, 1, rows << 2, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void StoreL0Chunks(__gm__ float* yPtr, uint32_t myRows)
{
    constexpr uint32_t CHUNK = 16384u;
    uint32_t rem = myRows;
    while (rem > 0u) {
        uint32_t cur = (rem < CHUNK) ? rem : CHUNK;
        uint32_t bytes = cur << 2;
        if (((bytes | static_cast<uint32_t>(reinterpret_cast<uint64_t>(yPtr))) & 31u) == 0u) {
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(yPtr), reinterpret_cast<__ubuf__ void*>(0ULL),
                            0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(yPtr, UbF32<0u>(), 0, 1, bytes,
                                      static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
        }
        yPtr += cur;
        rem -= cur;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RunL0Stream(
    GM_ADDR ylm, uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem)
{
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    if (cid >= activeBlocks) {
        return;
    }
    ResetMask();
    uint32_t startUnit = cid * uPer + (cid < uRem ? cid : uRem);
    uint32_t myUnits = uPer + (cid < uRem ? 1u : 0u);
    uint32_t startRow = startUnit << 7;
    if (startRow >= rows || myUnits == 0u) {
        return;
    }
    uint32_t endRow = (startUnit + myUnits) << 7;
    if (endRow > rows) {
        endRow = rows;
    }
    uint32_t myRows = endRow - startRow;
    constexpr uint32_t CHUNK = 16384u;
    uint32_t initRows = (myRows < CHUNK) ? myRows : CHUNK;
    uint8_t initReps = static_cast<uint8_t>((initRows + 63u) >> 6);
    vector_dup(UbF32<0u>(), NormAt<0u>(0u), initReps, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    StoreL0Chunks(reinterpret_cast<__gm__ float*>(ylm) + startRow, myRows);
}

// ============================================================================
// TIER 1: ZERO-STACK SCALAR ENGINE (polar fast-path + invAm=1/am + tinyWave!)
// ============================================================================
template <uint32_t LMAX>
static __aicore__ __attribute__((always_inline)) inline void WriteScalarPolar(float z, __ubuf__ float* o)
{
    float sz = (z >= 0.0f) ? 1.0f : -1.0f;
    o[1] = 0.0f;
    o[2] = NormAt<LMAX>(1u) * sz;
    o[3] = 0.0f;
    if constexpr (LMAX >= 2u) {
        o[4] = 0.0f;
        o[5] = 0.0f;
        o[6] = NormAt<LMAX>(3u);
        o[7] = 0.0f;
        o[8] = 0.0f;
    }
    if constexpr (LMAX >= 3u) {
        o[9] = 0.0f;
        o[10] = 0.0f;
        o[11] = 0.0f;
        o[12] = NormAt<LMAX>(6u) * sz;
        o[13] = 0.0f;
        o[14] = 0.0f;
        o[15] = 0.0f;
    }
    if constexpr (LMAX == 4u) {
        o[16] = 0.0f;
        o[17] = 0.0f;
        o[18] = 0.0f;
        o[19] = 0.0f;
        o[20] = NormAt<4u>(10u);
        o[21] = 0.0f;
        o[22] = 0.0f;
        o[23] = 0.0f;
        o[24] = 0.0f;
    }
}

struct ScalarState {
    float x, y, z;
    float x2, y2, z2;
    float rho2, invR2;
    float y1, y2o, y3;
    float dx2, p20;
    float y4, y8;
    float p30n, p31;
    float y9, y15;
};

static __aicore__ __attribute__((always_inline)) inline float RescaleScalarIfExtreme(ScalarState& s)
{
    float r2 = s.rho2 + s.z2;
    if (__builtin_expect(!(r2 >= R2_MIN_FAST && r2 <= R2_MAX_FAST), 0)) {
        float ax = (s.x < 0.0f) ? -s.x : s.x;
        float ay = (s.y < 0.0f) ? -s.y : s.y;
        float az = (s.z < 0.0f) ? -s.z : s.z;
        float am = (ax > ay) ? ax : ay;
        if (az > am) {
            am = az;
        }
        float invAm = 1.0f / am;
        s.x *= invAm;
        s.y *= invAm;
        s.z *= invAm;
        s.x2 = s.x * s.x;
        s.y2 = s.y * s.y;
        s.z2 = s.z * s.z;
        s.rho2 = s.x2 + s.y2;
        r2 = s.rho2 + s.z2;
    }
    return r2;
}

template <uint32_t LMAX>
static __aicore__ __attribute__((always_inline)) inline void ComputeScalarL2(ScalarState& s, __ubuf__ float* o)
{
    constexpr float N1 = NormAt<LMAX>(1u);
    constexpr float C21 = 6.0f * NormAt<LMAX>(5u);
    constexpr float C22 = 3.0f * NormAt<LMAX>(5u);
    constexpr float K21 = (3.0f * NormAt<LMAX>(4u)) / (N1 * N1);
    constexpr float N3 = NormAt<LMAX>(3u);
    s.dx2 = s.x2 - s.y2;
    s.p20 = s.z2 - 0.5f * s.rho2;
    s.y4 = (s.invR2 * C21) * (s.x * s.y);
    s.y8 = (s.invR2 * C22) * s.dx2;
    float s21 = K21 * s.y2o;
    o[4] = s.y4;
    o[5] = s21 * s.y1;
    o[6] = N3 * (s.invR2 * s.p20);
    o[7] = s21 * s.y3;
    o[8] = s.y8;
}

template <uint32_t LMAX>
static __aicore__ __attribute__((always_inline)) inline void ComputeScalarL3(ScalarState& s, __ubuf__ float* o)
{
    constexpr float N1 = NormAt<LMAX>(1u);
    constexpr float C22 = 3.0f * NormAt<LMAX>(5u);
    constexpr float K30 = NormAt<LMAX>(6u) / N1;
    constexpr float K31 = (1.5f * NormAt<LMAX>(7u)) / N1;
    constexpr float K32 = (15.0f * NormAt<LMAX>(8u)) / (C22 * N1);
    constexpr float K33P = (30.0f * NormAt<LMAX>(9u)) / N1;
    float c3a = s.x2 + 0.5f * s.dx2;
    float c3b = c3a - s.rho2;
    float p30 = s.p20 - s.rho2;
    s.p31 = s.rho2 + 4.0f * s.p20;
    float a33 = s.invR2 * K33P;
    s.y9 = (a33 * c3a) * s.y1;
    s.y15 = (a33 * c3b) * s.y3;
    float a31 = (s.invR2 * K31) * s.p31;
    s.p30n = s.invR2 * p30;
    float s32 = K32 * s.y2o;
    o[9] = s.y9;
    o[10] = s32 * s.y4;
    o[11] = a31 * s.y1;
    o[12] = (K30 * s.p30n) * s.y2o;
    o[13] = a31 * s.y3;
    o[14] = s32 * s.y8;
    o[15] = s.y15;
}

static __aicore__ __attribute__((always_inline)) inline void ComputeScalarL4(const ScalarState& s, __ubuf__ float* o)
{
    constexpr float N1 = NormAt<4u>(1u);
    constexpr float C22 = 3.0f * NormAt<4u>(5u);
    constexpr float N10 = NormAt<4u>(10u);
    constexpr float K41_2 = (10.0f * NormAt<4u>(11u)) / (N1 * N1);
    constexpr float K42_2 = (15.0f * NormAt<4u>(12u)) / C22;
    constexpr float C33 = 15.0f * NormAt<4u>(9u);
    constexpr float K43 = (105.0f * NormAt<4u>(13u)) / (C33 * N1);
    constexpr float C44 = 105.0f * NormAt<4u>(14u);
    constexpr float K44 = C44 / (C22 * C22);
    float rho2n = s.invR2 * s.rho2;
    float a42 = (s.invR2 * K42_2) * (s.p31 - s.p20);
    float a41 = (s.p30n + 0.75f * rho2n) * (K41_2 * s.y2o);
    float s43 = K43 * s.y2o;
    o[16] = (2.0f * K44) * (s.y4 * s.y8);
    o[17] = s43 * s.y9;
    o[18] = a42 * s.y4;
    o[19] = a41 * s.y1;
    o[20] = N10 * (s.p30n * s.p30n - 1.875f * (rho2n * rho2n));
    o[21] = a41 * s.y3;
    o[22] = a42 * s.y8;
    o[23] = s43 * s.y15;
    o[24] = K44 * (s.y8 * s.y8 - s.y4 * s.y4);
}

static __aicore__ __attribute__((always_inline)) inline bool IsScalarPolar(
    float x, float y, float z, float rho2, float z2)
{
    bool nearAxis = (rho2 <= z2 * 1e-11f) && (z2 > 0.0f);
    bool exactAxis = (x == 0.0f) && (y == 0.0f) && ((z > 0.0f) || (z < 0.0f));
    return nearAxis || exactAxis;
}

template <uint32_t LMAX>
static __aicore__ __attribute__((always_inline)) inline void ComputeScalarRowHomog(
    float x, float y, float z, __ubuf__ float* o)
{
    ScalarState s{};
    s.x = x;
    s.y = y;
    s.z = z;
    s.x2 = x * x;
    s.y2 = y * y;
    s.z2 = z * z;
    s.rho2 = s.x2 + s.y2;
    o[0] = NormAt<LMAX>(0u);
    if (IsScalarPolar(x, y, z, s.rho2, s.z2)) {
        WriteScalarPolar<LMAX>(z, o);
        return;
    }
    float r2 = RescaleScalarIfExtreme(s);
    float invR = FastRsqrt3S(r2);
    s.invR2 = invR * invR;
    float k1 = NormAt<LMAX>(1u) * invR;
    s.y1 = k1 * s.y;
    s.y2o = k1 * s.z;
    s.y3 = k1 * s.x;
    o[1] = s.y1;
    o[2] = s.y2o;
    o[3] = s.y3;
    if constexpr (LMAX >= 2u) {
        ComputeScalarL2<LMAX>(s, o);
    }
    if constexpr (LMAX >= 3u) {
        ComputeScalarL3<LMAX>(s, o);
    }
    if constexpr (LMAX == 4u) {
        ComputeScalarL4(s, o);
    }
}

template <uint32_t LMAX>
static __aicore__ __attribute__((always_inline)) inline void RunOneRowLeaf(GM_ADDR direction, GM_ADDR ylm)
{
    if (get_block_idx() != 0) {
        return;
    }
    constexpr uint32_t F = (LMAX + 1u) * (LMAX + 1u);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0ULL),
                    reinterpret_cast<__gm__ void*>(direction), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    ComputeScalarRowHomog<LMAX>(UbF32<0u>()[0], UbF32<0u>()[1], UbF32<0u>()[2], UbF32<64u>());
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    if constexpr (LMAX == 3u) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(ylm),
                        reinterpret_cast<__ubuf__ void*>(64ULL), 0, 1, 2, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(ylm), UbF32<64u>(),
                                  0, 1, F * 4u, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
    }
}

template <uint32_t LMAX>
static __aicore__ __attribute__((always_inline)) inline void RunUltraTinyScalar(
    GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    if (get_block_idx() != 0) {
        return;
    }
    constexpr uint32_t F = (LMAX + 1u) * (LMAX + 1u);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0ULL),
                    reinterpret_cast<__gm__ void*>(direction), 0, 1,
                    static_cast<uint16_t>((rows * 12u + 31u) >> 5), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ float* inP = UbF32<0u>();
    __ubuf__ float* outP = UbF32<256u>();
    for (uint32_t r = 0u; r < rows; ++r) {
        ComputeScalarRowHomog<LMAX>(inP[r * 3u], inP[r * 3u + 1u], inP[r * 3u + 2u], outP + r * F);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    if constexpr (LMAX == 3u) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(ylm),
                        reinterpret_cast<__ubuf__ void*>(256ULL), 0, 1,
                        static_cast<uint16_t>(rows << 1), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(ylm), outP,
                                  0, 1, rows * F * 4u, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
    }
}

template <uint32_t LMAX>
static __aicore__ __attribute__((always_inline)) inline void RunSafeUnaligned(
    GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    if (get_block_idx() != 0) {
        return;
    }
    constexpr uint32_t F = (LMAX + 1u) * (LMAX + 1u);
    constexpr uint32_t CHUNK = 64u;
    __gm__ float* xPtr = reinterpret_cast<__gm__ float*>(direction);
    __gm__ float* yPtr = reinterpret_cast<__gm__ float*>(ylm);
    uint32_t rem = rows;
    while (rem > 0u) {
        uint32_t cur = (rem < CHUNK) ? rem : CHUNK;
        copy_gm_to_ubuf_align_b32(UbF32<0u>(), xPtr, 0, 1, cur * 12u, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        __ubuf__ float* inP = UbF32<0u>();
        __ubuf__ float* outP = UbF32<1024u>();
        for (uint32_t r = 0u; r < cur; ++r) {
            ComputeScalarRowHomog<LMAX>(inP[r * 3u], inP[r * 3u + 1u], inP[r * 3u + 2u], outP + r * F);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(yPtr, outP, 0, 1, cur * F * 4u,
                                  static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        xPtr += cur * 3u;
        yPtr += cur * F;
        rem -= cur;
    }
}

}  // namespace ylm_v14

#endif  // __DAV_C220_VEC__
