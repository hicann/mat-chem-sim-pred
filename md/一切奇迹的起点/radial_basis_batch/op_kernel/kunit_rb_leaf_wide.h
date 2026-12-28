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

struct RbWideF32Layout {
    __ubuf__ float* dBuf;
    __ubuf__ int32_t* idxBuf;
    __ubuf__ float* u[16];
    __ubuf__ float* h4Buf;
    __ubuf__ float* tBuf;
    __ubuf__ float* tmpB;
    __ubuf__ float* tmpB2;
    __ubuf__ float* outAos;
    __ubuf__ float* outPack;
    __ubuf__ uint64_t* patBuf;
    __ubuf__ uint8_t* maskB;
    __ubuf__ float* zero32B;
};

struct RbWideF16Layout {
    __ubuf__ half* dHalf;
    __ubuf__ float* dBuf;
    __ubuf__ int32_t* idxBuf;
    __ubuf__ float* u[16];
    __ubuf__ float* h4Buf;
    __ubuf__ float* tBuf;
    __ubuf__ float* tmpB;
    __ubuf__ float* tmpB2;
    __ubuf__ half* u16[16];
    __ubuf__ half* outAos;
    __ubuf__ uint8_t* maskB;
    __ubuf__ float* zero32B;
};

__aicore__ __attribute__((always_inline)) inline void InitRbWideF32Layout(RbWideF32Layout& lay)
{
    constexpr uint32_t kS = 1024U + 256U;
    lay.dBuf = reinterpret_cast<__ubuf__ float*>(0);
    lay.idxBuf = reinterpret_cast<__ubuf__ int32_t*>(kS * 1U);
    InitRbF32InterleavedU8(lay.u, lay.tBuf, lay.tmpB, lay.tmpB2, kS, 2U);
    lay.h4Buf = reinterpret_cast<__ubuf__ float*>(kS * 10U);
    for (int32_t k = 8; k < 16; ++k) {
        lay.u[k] = reinterpret_cast<__ubuf__ float*>(kS * static_cast<uint32_t>(8 + k));
    }
    lay.outAos = reinterpret_cast<__ubuf__ float*>(kS * 24U);
    lay.outPack = reinterpret_cast<__ubuf__ float*>(kS * 24U + 16384U);
    lay.patBuf = reinterpret_cast<__ubuf__ uint64_t*>(kS * 24U + 32768U);
    lay.maskB = reinterpret_cast<__ubuf__ uint8_t*>(kS * 24U + 33024U);
    lay.zero32B = reinterpret_cast<__ubuf__ float*>(kS * 24U + 33280U);
}

__aicore__ __attribute__((always_inline)) inline void InitRbWideF16Layout(RbWideF16Layout& lay)
{
    constexpr uint32_t kS = 1024U + 256U;
    lay.dHalf = reinterpret_cast<__ubuf__ half*>(0);
    lay.dBuf = reinterpret_cast<__ubuf__ float*>(kS * 1U);
    lay.idxBuf = reinterpret_cast<__ubuf__ int32_t*>(kS * 2U);
    InitRbF32InterleavedU8(lay.u, lay.tBuf, lay.tmpB, lay.tmpB2, kS, 4U);
    lay.h4Buf = reinterpret_cast<__ubuf__ float*>(kS * 12U);
    InitRbHighU8AndHalf16(lay.u, lay.u16, kS);
    constexpr uint32_t kAosBase = kS * 24U + 16U * 512U;
    lay.outAos = reinterpret_cast<__ubuf__ half*>(kAosBase);
    lay.maskB = reinterpret_cast<__ubuf__ uint8_t*>(kAosBase + 8192U);
    lay.zero32B = reinterpret_cast<__ubuf__ float*>(kAosBase + 8192U + 256U);
}

template <typename LayoutT>
__aicore__ __attribute__((always_inline)) inline RbEstrinLeaf4Bufs MakeRbWideEstrin4Bufs(const LayoutT& lay)
{
    RbEstrinLeaf4Bufs b;
    b.u0 = lay.u[0];
    b.tBuf = lay.tBuf;
    b.dBuf = lay.dBuf;
    b.idxBuf = lay.idxBuf;
    b.maskBuf = lay.maskB;
    b.rBuf = lay.u[1];
    b.qBuf = lay.u[2];
    b.s2Buf = lay.u[3];
    b.h4Buf = lay.h4Buf;
    b.sBuf = lay.u[4];
    b.hmBuf = lay.u[5];
    b.gmBuf = lay.u[6];
    b.gBuf = lay.u[7];
    b.envB = lay.tmpB;
    b.g4Buf = lay.tmpB2;
    return b;
}

__aicore__ __attribute__((always_inline)) inline void StoreRbWideF32Out(
    GM_ADDR outGm,
    const RbWideF32Layout& lay,
    uint64_t startEdge,
    uint32_t curEdges,
    uint32_t nb)
{
    if (nb == 16U) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(
            reinterpret_cast<__gm__ float*>(outGm) + startEdge * 16ULL,
            lay.outAos, 0, 1, curEdges * 64U, 0, 0, 0, 0);
        return;
    }
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    const uint8_t rep4 = static_cast<uint8_t>((curEdges + 3U) >> 2);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(lay.outPack),
              reinterpret_cast<__ubuf__ uint32_t*>(lay.outAos),
              reinterpret_cast<__ubuf__ uint32_t*>(lay.patBuf),
              rep4, 1, 0, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ float*>(outGm) + startEdge * static_cast<uint64_t>(nb),
        lay.outPack, 0, 1, curEdges * nb * 4U, 0, 0, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void ExecRbfLeafF32Nb9To16(
    GM_ADDR dGm,
    GM_ADDR idxGm,
    GM_ADDR outGm,
    const RbKernelArgs& args)
{
    const uint64_t totalEdges = args.metaWord & 0xFFFFFFFFULL;
    const uint64_t chunkPerCore = (args.metaWord >> 32) & 0xFFFFULL;
    const uint32_t nb = static_cast<uint32_t>((args.metaWord >> 48) & 0xFFULL);
    const int32_t envOrder = static_cast<int32_t>((args.metaWord >> 56) & 0xFFULL);
    uint64_t startEdge = 0ULL;
    const uint32_t curEdges = ComputeRbCoreChunkSpan(totalEdges, chunkPerCore, startEdge);
    if (curEdges == 0U) {
        return;
    }

    RbWideF32Layout lay;
    InitRbWideF32Layout(lay);
    LoadRbF32EdgeSlice(lay.dBuf, lay.idxBuf, dGm, idxGm, startEdge, curEdges);

    const RbPoly4Coeff coeff = BuildRbPoly4Coeff(args.scaleParam, args.cScaleParam);
    if (nb < 16U) {
        const uint64_t m16 = (1ULL << nb) - 1ULL;
        const uint64_t pat64 = m16 | (m16 << 16) | (m16 << 32) | (m16 << 48);
        for (int32_t i = 0; i < 4; ++i) {
            lay.patBuf[i] = pat64;
        }
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    }

    InitRbZeroCmpMask(lay.zero32B);
    const uint8_t rep = static_cast<uint8_t>((curEdges + 63U) >> 6);
    const uint8_t rep8 = static_cast<uint8_t>((curEdges + 7U) >> 3);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const RbEstrinLeaf4Bufs b = MakeRbWideEstrin4Bufs(lay);
    ComputeRbEstrinLeaf4(b, args.rMin, args.rCut, coeff, envOrder, rep);
    ExpandRbCheb8ZeroConflict<true>(lay.u, lay.tBuf, lay.tmpB, lay.tmpB2, rep);
    ExpandRbCheb8To16Fast(lay.u, lay.tBuf, rep);
    TransposeRbSoaToAosF32Nb16(lay.outAos, lay.u, rep8);
    StoreRbWideF32Out(outGm, lay, startEdge, curEdges, nb);
}

__aicore__ __attribute__((always_inline)) inline void ExecRbfLeafF16Nb16(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm, const RbKernelArgs& args)
{
    const RbCoreSlice slice = DecodeRbChunkMeta48(args.metaWord);
    if (slice.curEdges == 0U) {
        return;
    }

    RbWideF16Layout lay;
    InitRbWideF16Layout(lay);

    copy_gm_to_ubuf_align_b16(
        lay.dHalf, reinterpret_cast<__gm__ half*>(dGm) + slice.startEdge, 0, 1, slice.curEdges * 2U, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(
        lay.idxBuf, reinterpret_cast<__gm__ int32_t*>(idxGm) + slice.startEdge, 0, 1, slice.curEdges * 4U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const RbPoly4Coeff coeff = BuildRbPoly4Coeff(args.scaleParam, args.cScaleParam);
    InitRbZeroCmpMask(lay.zero32B);
    const uint8_t rep = static_cast<uint8_t>((slice.curEdges + 63U) >> 6);
    const uint8_t rep16 = static_cast<uint8_t>((slice.curEdges + 15U) >> 4);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vconv_f162f32(lay.dBuf, lay.dHalf, rep, 1, 1, 8, 4);
    pipe_barrier(PIPE_V);

    const RbEstrinLeaf4Bufs b = MakeRbWideEstrin4Bufs(lay);
    ComputeRbEstrinLeaf4(b, args.rMin, args.rCut, coeff, slice.envOrder, rep);
    ExpandRbCheb8ZeroConflict<true>(lay.u, lay.tBuf, lay.tmpB, lay.tmpB2, rep);
    ExpandRbCheb8To16Fast(lay.u, lay.tBuf, rep);

    for (int32_t k = 0; k < 16; ++k) {
        vconv_f322f16(lay.u16[k], lay.u[k], rep, 1, 1, 4, 8);
    }
    pipe_barrier(PIPE_V);
    TransposeRbSoaToAosF16Nb16(lay.outAos, lay.u16, rep16);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b16(
        reinterpret_cast<__gm__ half*>(outGm) + slice.startEdge * 16ULL,
        lay.outAos, 0, 1, slice.curEdges * 32U, 0, 0, 0, 0);
}

#endif

}
