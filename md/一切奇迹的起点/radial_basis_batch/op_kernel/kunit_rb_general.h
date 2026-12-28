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

#include "kunit_rb_cheb_xpose.h"
#include "kunit_rb_vec_math.h"

namespace qiji_rb_eval {

#ifdef __DAV_C220_VEC__

struct RbGeneralUbLayout {
    __ubuf__ half* dHalf;
    __ubuf__ float* dBuf;
    __ubuf__ int32_t* idxBuf;
    __ubuf__ float* u[16];
    __ubuf__ float* tBuf;
    __ubuf__ float* tmpB;
    __ubuf__ float* tmpB2;
    __ubuf__ half* u16[16];
    __ubuf__ float* outAosF32;
    __ubuf__ half* outAosF16;
    __ubuf__ uint8_t* maskB;
    __ubuf__ float* zero32B;
};

__aicore__ __attribute__((always_inline)) inline void InitRbGeneralUbLayout(RbGeneralUbLayout& lay)
{
    constexpr uint32_t kS = 1024U + 256U;
    lay.dHalf = reinterpret_cast<__ubuf__ half*>(0);
    lay.dBuf = reinterpret_cast<__ubuf__ float*>(kS * 1U);
    lay.idxBuf = reinterpret_cast<__ubuf__ int32_t*>(kS * 2U);
    InitRbF32InterleavedU8(lay.u, lay.tBuf, lay.tmpB, lay.tmpB2, kS, 4U);
    InitRbHighU8AndHalf16(lay.u, lay.u16, kS);
    constexpr uint32_t kAosBase = kS * 24U + 16U * 512U;
    lay.outAosF32 = reinterpret_cast<__ubuf__ float*>(kAosBase);
    lay.outAosF16 = reinterpret_cast<__ubuf__ half*>(kAosBase);
    lay.maskB = reinterpret_cast<__ubuf__ uint8_t*>(kAosBase + 16384U);
    lay.zero32B = reinterpret_cast<__ubuf__ float*>(kAosBase + 16384U + 256U);
}

__aicore__ __attribute__((always_inline)) inline void LoadRbGeneralTile(
    const RbGeneralUbLayout& lay,
    GM_ADDR dGm,
    GM_ADDR idxGm,
    uint64_t gEdge,
    uint32_t curN,
    int32_t isFp16,
    uint8_t rep)
{
    if (isFp16 == 0) {
        copy_gm_to_ubuf_align_b32(lay.dBuf, reinterpret_cast<__gm__ float*>(dGm) + gEdge, 0, 1, curN * 4U, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b16(lay.dHalf, reinterpret_cast<__gm__ half*>(dGm) + gEdge, 0, 1, curN * 2U, 0, 0, 0, 0);
    }
    copy_gm_to_ubuf_align_b32(
        lay.idxBuf, reinterpret_cast<__gm__ int32_t*>(idxGm) + gEdge, 0, 1, curN * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    SetRbMaskFull();
    if (isFp16 != 0) {
        vconv_f162f32(lay.dBuf, lay.dHalf, rep, 1, 1, 8, 4);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ __attribute__((always_inline)) inline void StoreRbGeneralF32Tile(
    RbGeneralUbLayout& lay,
    GM_ADDR outGm,
    uint64_t gEdge,
    uint32_t curN,
    uint32_t nb,
    uint8_t rep8,
    uint8_t rep16)
{
    const uint64_t nbU64 = static_cast<uint64_t>(nb);
    if (nb == 1U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ float*>(outGm) + gEdge, lay.u[0], 0, 1, curN * 4U, 0, 0, 0, 0);
        return;
    }
    if (nb <= 8U) {
        TransposeRbSoaToAosF32Nb8(lay.outAosF32, lay.u, rep16);
    } else {
        TransposeRbSoaToAosF32Nb16(lay.outAosF32, lay.u, rep8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (nb == 8U || nb == 16U) {
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ float*>(outGm) + gEdge * nbU64,
            lay.outAosF32, 0, 1, curN * nb * 4U, 0, 0, 0, 0);
        return;
    }
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ float*>(outGm) + gEdge * nbU64,
        lay.outAosF32, 0, static_cast<uint16_t>(curN), nb * 4U, 0, 0, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void StoreRbGeneralF16Tile(
    RbGeneralUbLayout& lay,
    GM_ADDR outGm,
    uint64_t gEdge,
    uint32_t curN,
    uint32_t nb,
    uint8_t rep,
    uint8_t rep16)
{
    const uint64_t nbU64 = static_cast<uint64_t>(nb);
    for (uint32_t k = 0U; k < nb; ++k) {
        vconv_f322f16(lay.u16[k], lay.u[k], rep, 1, 1, 4, 8);
    }
    pipe_barrier(PIPE_V);
    if (nb == 1U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b16(
            reinterpret_cast<__gm__ half*>(outGm) + gEdge, lay.u16[0], 0, 1, curN * 2U, 0, 0, 0, 0);
        return;
    }
    TransposeRbSoaToAosF16Nb16(lay.outAosF16, lay.u16, rep16);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    if (nb == 16U) {
        copy_ubuf_to_gm_align_b16(
            reinterpret_cast<__gm__ half*>(outGm) + gEdge * 16ULL,
            lay.outAosF16, 0, 1, curN * 32U, 0, 0, 0, 0);
        return;
    }
    copy_ubuf_to_gm_align_b16(
        reinterpret_cast<__gm__ half*>(outGm) + gEdge * nbU64,
        lay.outAosF16, 0, static_cast<uint16_t>(curN), nb * 2U, 0, 0, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void ProcessRbGeneralTile(
    RbGeneralUbLayout& lay,
    const RbGeneralDeg4Bufs& gBufs,
    GM_ADDR dGm,
    GM_ADDR idxGm,
    GM_ADDR outGm,
    uint64_t gEdge,
    uint32_t curN,
    uint32_t nb,
    int32_t envOrder,
    int32_t isFp16,
    const RbKernelArgs& args)
{
    const uint8_t rep = static_cast<uint8_t>((curN + 63U) >> 6);
    const uint8_t rep8 = static_cast<uint8_t>((curN + 7U) >> 3);
    const uint8_t rep16 = static_cast<uint8_t>((curN + 15U) >> 4);

    LoadRbGeneralTile(lay, dGm, idxGm, gEdge, curN, isFp16, rep);
    ComputeRbGeneralDeg4(gBufs, args.rMin, args.rCut, args.scaleParam, args.cScaleParam, envOrder, rep);
    if (nb > 8U) {
        ExpandRbCheb8ZeroConflict<true>(lay.u, lay.tBuf, lay.tmpB, lay.tmpB2, rep);
        ExpandRbCheb8To16Fast(lay.u, lay.tBuf, rep);
    } else if (nb > 1U) {
        ExpandRbCheb8ZeroConflict<false>(lay.u, lay.tBuf, lay.tmpB, lay.tmpB2, rep);
    }
    if (isFp16 == 0) {
        StoreRbGeneralF32Tile(lay, outGm, gEdge, curN, nb, rep8, rep16);
    } else {
        StoreRbGeneralF16Tile(lay, outGm, gEdge, curN, nb, rep, rep16);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}

__aicore__ __attribute__((always_inline)) inline void ExecRbfGeneralStrided(
    GM_ADDR dGm,
    GM_ADDR idxGm,
    GM_ADDR outGm,
    const RbKernelArgs& args)
{
    const uint64_t baseChunks = (args.metaWord >> 32) & 0xFFFFFFFFULL;
    const uint64_t remCores = (args.metaWord >> 20) & 0xFFFULL;
    const uint32_t nb = static_cast<uint32_t>(args.metaWord & 0xFFULL);
    const int32_t envOrder = static_cast<int32_t>((args.metaWord >> 8) & 0xFFULL);
    const int32_t isFp16 = static_cast<int32_t>((args.metaWord >> 16) & 0xFULL);
    uint64_t startEdge = 0ULL;
    const uint64_t myEdges = ComputeRbStreamEdgeRange(args.totalEdges, baseChunks, remCores, startEdge);
    if (myEdges == 0ULL || nb == 0U || nb > 16U) {
        return;
    }

    RbGeneralUbLayout lay;
    InitRbGeneralUbLayout(lay);
    InitRbZeroCmpMask(lay.zero32B);

    const RbGeneralDeg4Bufs gBufs = {
        lay.u[0], lay.tBuf, lay.dBuf, lay.idxBuf, lay.maskB,
        lay.u[1], lay.u[4], lay.u[5], lay.u[2], lay.u[6], lay.u[7], lay.u[3], lay.tmpB
    };
    constexpr uint32_t kTile = 256U;
    for (uint64_t off = 0ULL; off < myEdges; off += kTile) {
        const uint32_t curN = (off + kTile <= myEdges) ? kTile : static_cast<uint32_t>(myEdges - off);
        ProcessRbGeneralTile(lay, gBufs, dGm, idxGm, outGm, startEdge + off, curN, nb, envOrder, isFp16, args);
    }
}

#endif

}
