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

#include "sgemm_fp16_cube_types.h"

namespace sgemm_v10 {

__aicore__ __attribute__((always_inline)) inline void VecDupZeroF32(__ubuf__ float* dst, uint32_t elemsPad64)
{
    uint32_t off = 0u;
    uint32_t rem = elemsPad64 >> 6;
    while (rem > 0u) {
        uint8_t r = static_cast<uint8_t>((rem > 255u) ? 255u : rem);
        vector_dup(dst + off, 0.0f, r, 1, 1, 8, 0);
        off += static_cast<uint32_t>(r) << 6;
        rem -= r;
    }
}

__aicore__ __attribute__((always_inline)) inline void VecMulsF32Chunked(
    __ubuf__ float* dst, __ubuf__ float* src, float scale, uint32_t elemsPad64)
{
    uint32_t off = 0u;
    uint32_t rem = elemsPad64 >> 6;
    while (rem > 0u) {
        uint8_t r = static_cast<uint8_t>((rem > 255u) ? 255u : rem);
        vmuls(dst + off, src + off, scale, r, 1, 1, 8, 8);
        off += static_cast<uint32_t>(r) << 6;
        rem -= r;
    }
}

__aicore__ __attribute__((always_inline)) inline void VecConvF322F16Chunked(
    __ubuf__ half* dst, __ubuf__ float* src, uint32_t elemsPad64)
{
    uint32_t off = 0u;
    uint32_t rem = elemsPad64 >> 6;
    while (rem > 0u) {
        uint8_t r = static_cast<uint8_t>((rem > 255u) ? 255u : rem);
        vconv_f322f16(dst + off, src + off, r, 1, 1, 4, 8);
        off += static_cast<uint32_t>(r) << 6;
        rem -= r;
    }
}

__aicore__ __attribute__((always_inline)) inline void Load1DContigToUb(
    __ubuf__ float* dstUb, __gm__ const float* srcGm, uint32_t elems)
{
    if (((elems & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(srcGm) & 31u) == 0u)) {
        copy_gm_to_ubuf(dstUb, const_cast<__gm__ float*>(srcGm), 0, 1, static_cast<uint16_t>(elems >> 3), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(dstUb, const_cast<__gm__ float*>(srcGm), 0, 1, elems * 4u, 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void Store1DContigFromUb(
    __gm__ float* dstGm, __ubuf__ float* srcUb, uint32_t elems)
{
    if (((elems & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(dstGm) & 31u) == 0u)) {
        copy_ubuf_to_gm(dstGm, srcUb, 0, 1, static_cast<uint16_t>(elems >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dstGm, srcUb, 0, 1, elems * 4u, 0, 0, 0, 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyRectGmToUb(
    __ubuf__ float* dstUb, const __gm__ float* srcGm, uint32_t rows, uint32_t cols, uint32_t ld)
{
    if (cols == ld) {
        copy_gm_to_ubuf(dstUb, const_cast<__gm__ float*>(srcGm), 0, 1, static_cast<uint16_t>((rows * cols) >> 3), 0, 0);
    } else {
        copy_gm_to_ubuf(
            dstUb, const_cast<__gm__ float*>(srcGm), 0, static_cast<uint16_t>(rows),
            static_cast<uint16_t>(cols >> 3), static_cast<uint16_t>((ld - cols) >> 3), 0);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CopyRectUbToGm(
    __gm__ float* dstGm, __ubuf__ float* srcUb, uint32_t rows, uint32_t cols, uint32_t ld)
{
    if (cols == ld) {
        copy_ubuf_to_gm(dstGm, srcUb, 0, 1, static_cast<uint16_t>((rows * cols) >> 3), 0, 0);
    } else {
        copy_ubuf_to_gm(
            dstGm, srcUb, 0, static_cast<uint16_t>(rows),
            static_cast<uint16_t>(cols >> 3), 0, static_cast<uint16_t>((ld - cols) >> 3));
    }
}

__aicore__ __attribute__((always_inline)) inline void Load2DPaddedToUb(
    __ubuf__ float* dstUb, __gm__ const float* srcGm,
    uint32_t rows, uint32_t cols, uint32_t ldGm, uint32_t rowsPad, uint32_t colsPad)
{
    if (rows < rowsPad || cols < colsPad) {
        VecDupZeroF32(dstUb, Align64(rowsPad * colsPad));
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID6);
    }
    if (rows == 0u || cols == 0u) {
        return;
    }
    bool fastAligned = ((reinterpret_cast<uintptr_t>(srcGm) & 31u) == 0u) &&
        ((cols & 7u) == 0u) && ((ldGm & 7u) == 0u);
    if (fastAligned) {
        if (cols == ldGm && cols == colsPad) {
            copy_gm_to_ubuf(
                dstUb, const_cast<__gm__ float*>(srcGm), 0, 1, static_cast<uint16_t>((rows * cols) >> 3), 0, 0);
        } else {
            copy_gm_to_ubuf(
                dstUb, const_cast<__gm__ float*>(srcGm), 0, static_cast<uint16_t>(rows),
                static_cast<uint16_t>(cols >> 3), static_cast<uint16_t>((ldGm - cols) >> 3),
                static_cast<uint16_t>((colsPad - cols) >> 3));
        }
        return;
    }
    uint32_t colsA8 = Align8(cols);
    uint8_t rightPad = static_cast<uint8_t>(colsA8 - cols);
    if (rightPad != 0u) {
        set_mov_pad_val(0u);
    }
    copy_gm_to_ubuf_align_b32(
        dstUb, const_cast<__gm__ float*>(srcGm), 0, static_cast<uint16_t>(rows),
        cols * 4u, 0, rightPad, (ldGm - cols) * 4u, (colsPad - colsA8) >> 3);
}

__aicore__ __attribute__((always_inline)) inline void Store2DFromUb(
    __gm__ float* dstGm, __ubuf__ float* srcUb,
    uint32_t rows, uint32_t cols, uint32_t ldGm, uint32_t colsUb)
{
    bool fastAligned = ((reinterpret_cast<uintptr_t>(dstGm) & 31u) == 0u) &&
        ((cols & 7u) == 0u) && ((ldGm & 7u) == 0u);
    if (fastAligned) {
        if (cols == ldGm && cols == colsUb) {
            copy_ubuf_to_gm(dstGm, srcUb, 0, 1, static_cast<uint16_t>((rows * cols) >> 3), 0, 0);
        } else {
            copy_ubuf_to_gm(
                dstGm, srcUb, 0, static_cast<uint16_t>(rows), static_cast<uint16_t>(cols >> 3),
                static_cast<uint16_t>((colsUb - cols) >> 3), static_cast<uint16_t>((ldGm - cols) >> 3));
        }
        return;
    }
    uint32_t colsA8 = Align8(cols);
    copy_ubuf_to_gm_align_b32(
        dstGm, srcUb, 0, static_cast<uint16_t>(rows), cols * 4u, 0, 0,
        (colsUb - colsA8) >> 3, (ldGm - cols) * 4u);
}

__aicore__ __attribute__((always_inline)) inline void LoadPartialRows(
    __ubuf__ float* dstUb, __gm__ const float* srcGm, uint32_t rc, uint32_t curTn, uint32_t tn)
{
    CopyRectGmToUb(dstUb, srcGm, rc, curTn, tn);
}

__aicore__ __attribute__((always_inline)) inline void LoadCRowsForRescale(
    __ubuf__ float* dstUb, __gm__ float* cTileGm, uint32_t rOff, uint32_t rc, uint32_t nr, uint32_t N)
{
    __gm__ float* ptr = cTileGm + static_cast<uint64_t>(rOff) * N;
    bool aligned = ((reinterpret_cast<uintptr_t>(ptr) & 31u) == 0u) && ((nr & 7u) == 0u) && ((N & 7u) == 0u);
    if (aligned) {
        CopyRectGmToUb(dstUb, ptr, rc, nr, N);
    } else {
        copy_gm_to_ubuf_align_b32(dstUb, ptr, 0, static_cast<uint16_t>(rc), nr * 4u, 0, 0, (N - nr) * 4u, 0);
    }
}

static __aicore__ __attribute__((noinline)) void BuildPad16GatherTable(
    __ubuf__ float* ubZero, __ubuf__ uint32_t* ubOff, __ubuf__ int32_t* ubStep,
    uint32_t cols, uint32_t rawByteOffset, uint32_t maxRows = 128u)
{
    if ASCEND_IS_AIV {
        ResetMaskNormFull();
        vector_dup(ubZero, 0.0f, 1, 1, 1, 8, 0);
        int32_t baseStep = static_cast<int32_t>(4u * cols * 4u);
        for (uint32_t idx = 0u; idx < 64u; ++idx) {
            uint32_t r = idx >> 4;
            uint32_t c = idx & 15u;
            ubOff[idx] = (c < cols) ? (rawByteOffset + (r * cols + c) * 4u) : 0u;
            ubStep[idx] = (c < cols) ? baseStep : 0;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        uint32_t targetSpan = maxRows >> 2;
        for (uint32_t span = 1u; span < targetSpan; span <<= 1) {
            vadd(
                reinterpret_cast<__ubuf__ int32_t*>(ubOff + span * 64u),
                reinterpret_cast<__ubuf__ int32_t*>(ubOff),
                ubStep, static_cast<uint8_t>(span), 1, 1, 1, 8, 8, 0);
            pipe_barrier(PIPE_V);
            if ((span << 1) < targetSpan) {
                vadd(ubStep, ubStep, ubStep, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void ZeroGatherTailInUb(
    __ubuf__ float* ubX, uint32_t padStart, uint32_t totElems)
{
    uint32_t alignedTail = Align64(padStart);
    if (padStart < alignedTail && padStart < totElems) {
        set_flag(PIPE_V, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
        uint32_t scEnd = (alignedTail < totElems) ? alignedTail : totElems;
        for (uint32_t i = padStart; i < scEnd; ++i) {
            ubX[i] = 0.0f;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }
    if (alignedTail < totElems) {
        uint8_t zReps = static_cast<uint8_t>(Align64(totElems - alignedTail) >> 6);
        vector_dup(ubX + alignedTail, 0.0f, zReps, 1, 1, 8, 0);
        pipe_barrier(PIPE_V);
    }
}

template <bool OUT_F32>
static __aicore__ __attribute__((always_inline)) inline void DekkerSplitUbChunk(
    __ubuf__ float* dstHF32, __ubuf__ float* dstLF32,
    __ubuf__ half* dstHF16, __ubuf__ half* dstLF16,
    __ubuf__ float* srcX, __ubuf__ float* tmpY, __ubuf__ half* tmpH,
    uint8_t r, float scale, bool needScale)
{
    if (needScale) {
        vmuls(srcX, srcX, scale, r, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    __ubuf__ half* hBuf = OUT_F32 ? tmpH : dstHF16;
    __ubuf__ float* hF32 = OUT_F32 ? dstHF32 : tmpY;
    __ubuf__ float* lF32 = OUT_F32 ? dstLF32 : tmpY;
    vconv_f322f16(hBuf, srcX, r, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162f32(hF32, hBuf, r, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vsub(lF32, srcX, hF32, r, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f16(OUT_F32 ? tmpH : dstLF16, lF32, r, 1, 1, 4, 8);
    if constexpr (OUT_F32) {
        pipe_barrier(PIPE_V);
        vconv_f162f32(dstLF32, tmpH, r, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ __attribute__((always_inline)) inline void DekkerSplitF32InUb(
    __ubuf__ float* dstH, __ubuf__ float* dstL, __ubuf__ float* srcX, __ubuf__ half* tmpH,
    uint32_t elemsPad64, float scale, bool needScale)
{
    uint32_t off = 0u;
    uint32_t rem = elemsPad64 >> 6;
    while (rem > 0u) {
        uint8_t r = static_cast<uint8_t>((rem > 255u) ? 255u : rem);
        DekkerSplitUbChunk<true>(
            dstH + off, dstL + off, nullptr, nullptr, srcX + off, nullptr, tmpH + off, r, scale, needScale);
        off += static_cast<uint32_t>(r) << 6;
        rem -= r;
    }
}

__aicore__ __attribute__((always_inline)) inline void DekkerSplitF16InUb(
    __ubuf__ half* dstH, __ubuf__ half* dstL, __ubuf__ float* srcX, __ubuf__ float* tmpY,
    uint32_t elemsPad64, float scale, bool needScale)
{
    uint32_t off = 0u;
    uint32_t rem = elemsPad64 >> 6;
    while (rem > 0u) {
        uint8_t r = static_cast<uint8_t>((rem > 255u) ? 255u : rem);
        DekkerSplitUbChunk<false>(
            nullptr, nullptr, dstH + off, dstL + off, srcX + off, tmpY + off, nullptr, r, scale, needScale);
        off += static_cast<uint32_t>(r) << 6;
        rem -= r;
    }
}

static __aicore__ __attribute__((always_inline)) inline void DekkerSplitDualF32InUb(
    __ubuf__ float* ubAsrc, __ubuf__ float* ubAH, __ubuf__ float* ubAL, __ubuf__ half* ubTmpHA,
    __ubuf__ float* ubBsrc, __ubuf__ float* ubBH, __ubuf__ float* ubBL, __ubuf__ half* ubTmpHB,
    __ubuf__ float* ubASum, uint8_t aReps, uint8_t bReps,
    float saVal, float sbVal, bool needSA, bool needSB)
{
    if (needSA) {
        vmuls(ubAsrc, ubAsrc, saVal, aReps, 1, 1, 8, 8);
    }
    if (needSB) {
        vmuls(ubBsrc, ubBsrc, sbVal, bReps, 1, 1, 8, 8);
    }
    if (needSA || needSB) {
        pipe_barrier(PIPE_V);
    }
    vconv_f322f16(ubTmpHA, ubAsrc, aReps, 1, 1, 4, 8);
    vconv_f322f16(ubTmpHB, ubBsrc, bReps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162f32(ubAH, ubTmpHA, aReps, 1, 1, 8, 4);
    vconv_f162f32(ubBH, ubTmpHB, bReps, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vsub(ubAL, ubAsrc, ubAH, aReps, 1, 1, 1, 8, 8, 8);
    vsub(ubBL, ubBsrc, ubBH, bReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322f16(ubTmpHA, ubAL, aReps, 1, 1, 4, 8);
    vconv_f322f16(ubTmpHB, ubBL, bReps, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    vconv_f162f32(ubAL, ubTmpHA, aReps, 1, 1, 8, 4);
    vconv_f162f32(ubBL, ubTmpHB, bReps, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vadd(ubASum, ubAH, ubAL, aReps, 1, 1, 1, 8, 8, 8);
}

static __aicore__ __attribute__((always_inline)) inline void DekkerEmitLoChunkedInUb(
    __ubuf__ half* dstL, __ubuf__ float* srcX, __ubuf__ half* srcH, __ubuf__ float* tmpY,
    uint32_t elems, uint32_t step, bool barrierLast)
{
    for (uint32_t off = 0u; off < elems; off += step) {
        uint32_t cnt = (elems - off < step) ? (elems - off) : step;
        uint8_t reps = static_cast<uint8_t>(Align64(cnt) >> 6);
        vconv_f162f32(tmpY, srcH + off, reps, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
        vsub(tmpY, srcX + off, tmpY, reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322f16(dstL + off, tmpY, reps, 1, 1, 4, 8);
        if (barrierLast || off + step < elems) {
            pipe_barrier(PIPE_V);
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void DekkerEmitDbSlotToGm(
    __ubuf__ float* ubX, __ubuf__ float* ubY, __ubuf__ half* ubH, __ubuf__ half* ubL,
    __gm__ half* dstHi, __gm__ half* dstLo,
    uint8_t reps, uint16_t outBlks, float scale, bool needScale,
    event_t evCur, event_t evH, bool signalNext)
{
    if (needScale) {
        vmuls(ubX, ubX, scale, reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f322f16(ubH, ubX, reps, 1, 1, 4, 8);
    set_flag(PIPE_V, PIPE_MTE3, evH);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_V, PIPE_MTE3, evH);
    copy_ubuf_to_gm(dstHi, ubH, 0, 1, outBlks, 0, 0);
    vconv_f162f32(ubY, ubH, reps, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);
    vsub(ubY, ubX, ubY, reps, 1, 1, 1, 8, 8, 8);
    if (signalNext) {
        set_flag(PIPE_V, PIPE_MTE2, evCur);
    }
    pipe_barrier(PIPE_V);
    vconv_f322f16(ubL, ubY, reps, 1, 1, 4, 8);
    SyncVToMte3(evCur);
    copy_ubuf_to_gm(dstLo, ubL, 0, 1, outBlks, 0, 0);
    if (signalNext) {
        set_flag(PIPE_MTE3, PIPE_V, evCur);
    }
}

__aicore__ __attribute__((always_inline)) inline void Transpose64InUb(
    __ubuf__ float* dst, __ubuf__ float* src, uint32_t rows, uint32_t cols)
{
    uint32_t rowGroups = (rows + 15u) >> 4;
    uint8_t colReps = static_cast<uint8_t>((cols + 7u) >> 3);
    uint64_t va[8];
    for (uint32_t rg = 0u; rg < rowGroups; ++rg) {
        uint32_t r0 = rg << 4;
        for (uint32_t i = 0u; i < 8u; ++i) {
            va[i] = reinterpret_cast<uint64_t>(src + (r0 + i) * 64u);
        }
        set_va_reg_sb(VA2, va);
        for (uint32_t i = 0u; i < 8u; ++i) {
            va[i] = reinterpret_cast<uint64_t>(src + (r0 + 8u + i) * 64u);
        }
        set_va_reg_sb(VA3, va);
        for (uint32_t c = 0u; c < 4u; ++c) {
            va[2u * c] = reinterpret_cast<uint64_t>(dst + c * 64u + r0);
            va[2u * c + 1u] = reinterpret_cast<uint64_t>(dst + c * 64u + r0 + 8u);
        }
        set_va_reg_sb(VA0, va);
        for (uint32_t c = 0u; c < 4u; ++c) {
            va[2u * c] = reinterpret_cast<uint64_t>(dst + (c + 4u) * 64u + r0);
            va[2u * c + 1u] = reinterpret_cast<uint64_t>(dst + (c + 4u) * 64u + r0 + 8u);
        }
        set_va_reg_sb(VA1, va);
        if (colReps == 1u) {
            scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
        } else {
            scatter_vnchwconv_b32(VA0, VA2, colReps, 64, 1);
        }
    }
    pipe_barrier(PIPE_V);
}

}  // namespace sgemm_v10
