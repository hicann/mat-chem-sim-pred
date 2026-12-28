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

#include "body_slice_extract_dma.h"

namespace body_v6 {

#if !defined(BODY_CPU_MODE) && !defined(__DAV_C220_CUBE__)

static __aicore__ __attribute__((always_inline)) inline void LoadTiny1MetaAndX(
    uint32_t ubSt, uint32_t ubStep, uint32_t ubX,
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, uint32_t xBytesFlag)
{
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(ubSt),
                    reinterpret_cast<__gm__ int32_t*>(starts), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(ubStep),
                    reinterpret_cast<__gm__ int32_t*>(steps), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    uint32_t xBytes = xBytesFlag & 0x7FFFFFFFu;
    if (__builtin_expect((xBytesFlag & 0x80000000u) != 0u, 1)) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(ubX),
                        const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(x)),
                        0, 1, static_cast<uint16_t>(xBytes >> 5), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint8_t*>(ubX),
                                  const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(x)),
                                  0, 1, xBytes, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void Tiny1SmallXCropScalarLoop(
    __ubuf__ const uint32_t* x32, __ubuf__ uint32_t* o32,
    uint32_t s0, uint32_t s1, uint32_t s2,
    int32_t ox, int32_t stepX, int32_t stepY, int32_t tz)
{
    if (__builtin_expect(s1 == 1u && s2 == 1u, 1)) {
        for (uint32_t x0 = 0u; x0 < s0; ++x0) {
            o32[x0] = x32[ox];
            ox += stepX;
        }
        return;
    }
    if (__builtin_expect(s2 == 2u && tz == 1, 1)) {
        uint32_t outIdx = 0u;
        for (uint32_t x0 = 0u; x0 < s0; ++x0) {
            int32_t oy = ox;
            for (uint32_t y0 = 0u; y0 < s1; ++y0) {
                uint32_t v0 = x32[oy];
                uint32_t v1 = x32[oy + 1];
                o32[outIdx] = v0;
                o32[outIdx + 1u] = v1;
                outIdx += 2u;
                oy += stepY;
            }
            ox += stepX;
        }
        return;
    }
    uint32_t outIdx = 0u;
    for (uint32_t x0 = 0u; x0 < s0; ++x0) {
        int32_t oy = ox;
        for (uint32_t y0 = 0u; y0 < s1; ++y0) {
            int32_t oz = oy;
            for (uint32_t z0 = 0u; z0 < s2; ++z0) {
                o32[outIdx++] = x32[oz];
                oz += tz;
            }
            oy += stepY;
        }
        ox += stepX;
    }
}

static __aicore__ __attribute__((always_inline)) inline void Tiny1SmallXCropF32Impl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012, uint32_t xBytesFlag, uint32_t outBytes)
{
    PackedDims d = UnpackD012(d012);
    PackedSlice s = UnpackS012(s012);
    constexpr uint32_t UB_OUT = 0u, UB_ST = 256u, UB_STEP = 288u, UB_X = 512u;
    LoadTiny1MetaAndX(UB_ST, UB_STEP, UB_X, x, starts, steps, xBytesFlag);

    uint32_t xStride = d.d1 * d.d2;
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    int32_t tx = stepUb[0u], ty = stepUb[1u], tz = stepUb[2u];
    int32_t sx = 0, sy = 0, sz = 0;
    CropStart3(stUb[0u], stUb[1u], stUb[2u], tx, ty, tz, d.d0, d.d1, d.d2, sx, sy, sz);
    int32_t stepX = tx * static_cast<int32_t>(xStride);
    int32_t stepY = ty * static_cast<int32_t>(d.d2);
    int32_t ox = sx * static_cast<int32_t>(xStride) + sy * static_cast<int32_t>(d.d2) + sz;

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    Tiny1SmallXCropScalarLoop(reinterpret_cast<__ubuf__ const uint32_t*>(UB_X),
                              reinterpret_cast<__ubuf__ uint32_t*>(UB_OUT),
                              s.s0, s.s1, s.s2, ox, stepX, stepY, tz);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    CopyUbToGm1DF32(reinterpret_cast<__gm__ uint8_t*>(y), UB_OUT, outBytes);
}

static __aicore__ __attribute__((always_inline)) inline void BuildTiny1VgatherMap(
    __ubuf__ int32_t* map32, uint32_t s0, uint32_t s1, uint32_t s2,
    int32_t base0, int32_t stepXB, int32_t stepYB, int32_t stepZB)
{
    uint32_t planeElems = s1 * s2;
    uint32_t idx = 0u;
    int32_t oy = base0;
    for (uint32_t y0 = 0u; y0 < s1; ++y0) {
        int32_t oz = oy;
        for (uint32_t z0 = 0u; z0 < s2; ++z0) {
            map32[idx++] = oz;
            oz += stepZB;
        }
        oy += stepYB;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_mask_norm();
    uint64_t pm = (planeElems == 64u) ? ~0ULL : ((1ULL << planeElems) - 1ULL);
    set_vector_mask(0ULL, pm);
    int32_t dx = stepXB;
    for (uint32_t x0 = 1u; x0 < s0; ++x0) {
        vadds(map32 + x0 * planeElems, map32, dx, 1, 1, 1, 8, 8);
        dx += stepXB;
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Tiny1SmallXVgatherF32Impl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012, uint32_t xBlks, uint32_t yBlks)
{
    PackedDims d = UnpackD012(d012);
    PackedSlice s = UnpackS012(s012);
    constexpr uint32_t UB_OUT = 0u, UB_ST = 256u, UB_STEP = 288u, UB_MAP = 512u, UB_X = 1024u;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(UB_ST),
                    reinterpret_cast<__gm__ int32_t*>(starts), 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ int32_t*>(UB_STEP),
                    reinterpret_cast<__gm__ int32_t*>(steps), 0, 1, 1, 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ uint8_t*>(UB_X),
                    const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(x)),
                    0, 1, static_cast<uint16_t>(xBlks), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint32_t xStride = d.d1 * d.d2;
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    int32_t tx = stepUb[0u], ty = stepUb[1u], tz = stepUb[2u];
    int32_t sx = 0, sy = 0, sz = 0;
    CropStart3(stUb[0u], stUb[1u], stUb[2u], tx, ty, tz, d.d0, d.d1, d.d2, sx, sy, sz);
    int32_t base0 = (sx * static_cast<int32_t>(xStride) + sy * static_cast<int32_t>(d.d2) + sz) * 4;
    BuildTiny1VgatherMap(reinterpret_cast<__ubuf__ int32_t*>(UB_MAP), s.s0, s.s1, s.s2,
                         base0, tx * static_cast<int32_t>(xStride * 4u),
                         ty * static_cast<int32_t>(d.d2 * 4u), tz * 4);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    uint32_t totalElems = s.s0 * s.s1 * s.s2;
    uint64_t gm = (totalElems == 64u) ? ~0ULL : ((1ULL << totalElems) - 1ULL);
    set_vector_mask(0ULL, gm);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(UB_OUT),
            reinterpret_cast<__ubuf__ uint32_t*>(UB_MAP), UB_X, 8, 1);
    set_vector_mask(~0ULL, ~0ULL);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint8_t*>(y),
                    reinterpret_cast<__ubuf__ uint8_t*>(UB_OUT),
                    0, 1, static_cast<uint16_t>(yBlks), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void Tiny1SmallXPadF32Impl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint32_t s0, uint32_t xBytesFlag, uint32_t padWord)
{
    PackedDims d = UnpackD012(d012);
    constexpr uint32_t UB_OUT = 0u, UB_ST = 256u, UB_STEP = 288u, UB_X = 512u;
    LoadTiny1MetaAndX(UB_ST, UB_STEP, UB_X, x, starts, steps, xBytesFlag);

    uint32_t xStride = d.d1 * d.d2;
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    int32_t sx = stUb[0u];
    if (sx < 0) sx += static_cast<int32_t>(d.d0);
    int32_t sy = stUb[1u];
    if (sy < 0) sy += static_cast<int32_t>(d.d1);
    int32_t sz = stUb[2u];
    if (sz < 0) sz += static_cast<int32_t>(d.d2);
    int32_t tx = stepUb[0u];
    bool vyz = (static_cast<uint32_t>(sy) < d.d1) && (static_cast<uint32_t>(sz) < d.d2);
    uint32_t baseYZ = static_cast<uint32_t>(sy) * d.d2 + static_cast<uint32_t>(sz);

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
    __ubuf__ const uint32_t* x32 = reinterpret_cast<__ubuf__ const uint32_t*>(UB_X);
    __ubuf__ uint32_t* o32 = reinterpret_cast<__ubuf__ uint32_t*>(UB_OUT);
    int64_t ix = static_cast<int64_t>(sx);
    int64_t tx64 = static_cast<int64_t>(tx);
    for (uint32_t x0 = 0u; x0 < s0; ++x0) {
        o32[x0] = (vyz && ix >= 0 && ix < static_cast<int64_t>(d.d0))
            ? x32[static_cast<uint32_t>(ix) * xStride + baseYZ] : padWord;
        ix += tx64;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    CopyUbToGm1DF32(reinterpret_cast<__gm__ uint8_t*>(y), UB_OUT, s0 * 4u);
}

static __aicore__ __attribute__((always_inline)) inline void CopyTinySmallXPadRow(
    uint32_t ubOut, uint32_t ubX, uint32_t baseXY, uint32_t D2, uint32_t S2,
    int32_t sz, int64_t tz, bool vxy, uint32_t elemBytes, uint32_t padWord, uint32_t& outIdx)
{
    uint16_t pad16 = static_cast<uint16_t>(padWord & 0xFFFFu);
    int64_t iz = static_cast<int64_t>(sz);
    for (uint32_t z0 = 0u; z0 < S2; ++z0) {
        bool v = vxy && (iz >= 0 && iz < static_cast<int64_t>(D2));
        if (elemBytes == 4u) {
            reinterpret_cast<__ubuf__ uint32_t*>(ubOut)[outIdx++] = v
                ? reinterpret_cast<__ubuf__ const uint32_t*>(ubX)[baseXY + static_cast<uint32_t>(iz)] : padWord;
        } else {
            reinterpret_cast<__ubuf__ uint16_t*>(ubOut)[outIdx++] = v
                ? reinterpret_cast<__ubuf__ const uint16_t*>(ubX)[baseXY + static_cast<uint32_t>(iz)] : pad16;
        }
        iz += tz;
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyTinySmallXPadBatch(
    uint32_t ubOut, uint32_t ubX, uint32_t baseB, const PackedDims& d, const PackedSliceBF& s,
    __ubuf__ const int32_t* stUb, __ubuf__ const int32_t* stepUb,
    uint32_t b, uint32_t elemBytes, uint32_t padWord, uint32_t& outIdx)
{
    int32_t sx = 0, sy = 0, sz = 0;
    int64_t tx = 0, ty = 0, tz = 0;
    LoadNormBatchStartsSteps(stUb, stepUb, b, d, sx, sy, sz, tx, ty, tz);
    int64_t ix = static_cast<int64_t>(sx);
    for (uint32_t x0 = 0u; x0 < s.s0; ++x0) {
        bool vx = (ix >= 0 && ix < static_cast<int64_t>(d.d0));
        uint32_t baseX = baseB + static_cast<uint32_t>(ix) * (d.d1 * d.d2);
        int64_t iy = static_cast<int64_t>(sy);
        for (uint32_t y0 = 0u; y0 < s.s1; ++y0) {
            bool vxy = vx && (iy >= 0 && iy < static_cast<int64_t>(d.d1));
            uint32_t baseXY = baseX + static_cast<uint32_t>(iy) * d.d2;
            CopyTinySmallXPadRow(ubOut, ubX, baseXY, d.d2, s.s2, sz, tz, vxy, elemBytes, padWord, outIdx);
            iy += ty;
        }
        ix += tx;
    }
}

static __aicore__ __attribute__((always_inline)) inline void TinySmallXPadGenImpl(
    GM_ADDR x, GM_ADDR starts, GM_ADDR steps, GM_ADDR y,
    uint64_t d012, uint64_t s012bf, uint32_t padWord)
{
    PackedDims d = UnpackD012(d012);
    PackedSliceBF s = UnpackS012BF(s012bf);
    uint32_t elemBytes = (s.flags & 2u) ? 2u : 4u;
    uint32_t xStrideB = d.d0 * d.d1 * d.d2;
    uint32_t xBytes = s.b * xStrideB * elemBytes;

    constexpr uint32_t UB_OUT = 0u, UB_ST = 2304u, UB_STEP = 2560u, UB_X = 4096u;
    LoadMetaNat32(UB_ST, UB_STEP, starts, steps, s.b);
    CopyGmToUb1D(UB_X, reinterpret_cast<__gm__ const uint8_t*>(x), xBytes, elemBytes);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    __ubuf__ const int32_t* stUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_ST);
    __ubuf__ const int32_t* stepUb = reinterpret_cast<__ubuf__ const int32_t*>(UB_STEP);
    uint32_t outIdx = 0u;
    for (uint32_t b = 0u; b < s.b; ++b) {
        CopyTinySmallXPadBatch(UB_OUT, UB_X, b * xStrideB, d, s, stUb, stepUb, b, elemBytes, padWord, outIdx);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    CopyUbToGm1D(reinterpret_cast<__gm__ uint8_t*>(y), UB_OUT, s.b * s.s0 * s.s1 * s.s2 * elemBytes, elemBytes);
}

#endif // !BODY_CPU_MODE && !__DAV_C220_CUBE__

} // namespace body_v6
