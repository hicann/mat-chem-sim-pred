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

struct RbNb8SlotLayout {
    __ubuf__ float* dBuf;
    __ubuf__ int32_t* idxBuf;
    __ubuf__ float* u[8];
    __ubuf__ float* tBuf;
    __ubuf__ float* tmpB;
    __ubuf__ float* tmpB2;
    __ubuf__ float* outAos;
};

__aicore__ __attribute__((always_inline)) inline void InitRbNb8SlotLayout(
    RbNb8SlotLayout& lay,
    uint32_t kS)
{
    lay.dBuf = reinterpret_cast<__ubuf__ float*>(0);
    lay.idxBuf = reinterpret_cast<__ubuf__ int32_t*>(kS * 1U);
    InitRbF32InterleavedU8(lay.u, lay.tBuf, lay.tmpB, lay.tmpB2, kS, 2U);
    lay.outAos = reinterpret_cast<__ubuf__ float*>(kS * 16U);
}

__aicore__ __attribute__((always_inline)) inline RbEstrinLeaf3Bufs MakeRbNb8EstrinBufs(
    const RbNb8SlotLayout& lay,
    __ubuf__ uint8_t* maskB)
{
    RbEstrinLeaf3Bufs b;
    b.u0 = lay.u[0];
    b.tBuf = lay.tBuf;
    b.dBuf = lay.dBuf;
    b.idxBuf = lay.idxBuf;
    b.maskBuf = maskB;
    b.rBuf = lay.u[1];
    b.qBuf = lay.u[2];
    b.s2Buf = lay.u[3];
    b.sBuf = lay.u[4];
    b.hmBuf = lay.u[5];
    b.gBuf = lay.u[6];
    b.envB = lay.u[7];
    b.q2Buf = lay.tmpB;
    return b;
}

__aicore__ __attribute__((always_inline)) inline void ExecRbfLeafF32Nb1(
    GM_ADDR dGm,
    GM_ADDR idxGm,
    GM_ADDR outGm,
    const RbKernelArgs& args)
{
    const uint32_t totalEdges = static_cast<uint32_t>(args.metaWord & 0xFFFFFFFFULL);
    const int32_t envOrder = static_cast<int32_t>(args.metaWord >> 32);
    constexpr uint32_t kS = 2048U + 256U;

    RbEstrinLeaf3Bufs b;
    b.dBuf = reinterpret_cast<__ubuf__ float*>(0);
    b.idxBuf = reinterpret_cast<__ubuf__ int32_t*>(kS * 1U);
    b.u0 = reinterpret_cast<__ubuf__ float*>(kS * 2U);
    b.tBuf = reinterpret_cast<__ubuf__ float*>(kS * 3U);
    b.rBuf = reinterpret_cast<__ubuf__ float*>(kS * 4U);
    b.sBuf = reinterpret_cast<__ubuf__ float*>(kS * 5U);
    b.qBuf = reinterpret_cast<__ubuf__ float*>(kS * 6U);
    b.hmBuf = reinterpret_cast<__ubuf__ float*>(kS * 7U);
    b.s2Buf = reinterpret_cast<__ubuf__ float*>(kS * 8U);
    b.gBuf = reinterpret_cast<__ubuf__ float*>(kS * 9U);
    b.envB = reinterpret_cast<__ubuf__ float*>(kS * 11U);
    b.q2Buf = reinterpret_cast<__ubuf__ float*>(kS * 13U);
    b.maskBuf = reinterpret_cast<__ubuf__ uint8_t*>(kS * 14U);
    __ubuf__ float* zero32B = reinterpret_cast<__ubuf__ float*>(kS * 14U + 256U);

    const uint32_t bytes = totalEdges * 4U;
    copy_gm_to_ubuf_align_b32(b.dBuf, reinterpret_cast<__gm__ float*>(dGm), 0, 1, bytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(b.idxBuf, reinterpret_cast<__gm__ int32_t*>(idxGm), 0, 1, bytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const RbPoly3Coeff coeff = BuildRbPoly3Coeff(args.scaleParam, args.cScaleParam);
    InitRbZeroCmpMask(zero32B);
    const uint8_t rep = static_cast<uint8_t>((totalEdges + 63U) >> 6);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    ComputeRbEstrinLeaf3<false, false>(b, args.rMin, args.rCut, coeff, envOrder, rep);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(outGm), b.u0, 0, 1, bytes, 0, 0, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline bool TryRbLeafNb2ConstFastPath(
    GM_ADDR outGm,
    __ubuf__ float* dBuf,
    __ubuf__ int32_t* idxBuf,
    __ubuf__ float* outAos,
    __ubuf__ uint8_t* leMask,
    __ubuf__ uint8_t* eqMask,
    uint32_t totalEdges,
    int32_t envOrder,
    const RbKernelArgs& args)
{
    SetRbMaskFull();
    const uint64_t validBits = (totalEdges >= 64U) ? static_cast<uint64_t>(-1) : ((1ULL << totalEdges) - 1ULL);
    float rMinTol = args.rMin + 1.0e-6f;
    int32_t emptySlot = -1;
    vcmpvs_le(leMask, dBuf, rMinTol, 1, 1, 1, 8, 8);
    vcmpvs_eq(eqMask, idxBuf, emptySlot, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    const uint64_t leBits = *reinterpret_cast<__ubuf__ uint64_t*>(leMask);
    const uint64_t eqBits = *reinterpret_cast<__ubuf__ uint64_t*>(eqMask);
    if (((leBits & (~eqBits)) & validBits) != validBits) {
        return false;
    }
    const float q0 = args.rMin - args.rCut;
    const float q0Sq = q0 * q0;
    const float q0Pow = (envOrder == 5) ? (q0Sq * q0Sq * q0) : (q0Sq * q0Sq);
    union {
        float f;
        uint32_t u;
    } b0, b1;
    b0.f = 2.0f * q0Pow * args.cScaleParam;
    b1.f = 2.0f * b0.f;
    const uint64_t pair64 = static_cast<uint64_t>(b0.u) | (static_cast<uint64_t>(b1.u) << 32);
    __ubuf__ uint64_t* out64 = reinterpret_cast<__ubuf__ uint64_t*>(outAos);
    for (uint32_t i = 0U; i < totalEdges; ++i) {
        out64[i] = pair64;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ float*>(outGm), outAos, 0, 1, totalEdges * 8U, 0, 0, 0, 0);
    return true;
}

__aicore__ __attribute__((always_inline)) inline void GatherRbLeafNb2AndStore(
    GM_ADDR outGm,
    __ubuf__ float* u0,
    __ubuf__ float* outAos,
    __ubuf__ uint64_t* gOff64,
    uint32_t totalEdges)
{
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    const uint32_t outElems = totalEdges * 2U;
    const uint32_t baseAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(u0));
    __ubuf__ uint32_t* gOff = reinterpret_cast<__ubuf__ uint32_t*>(gOff64);
    if (outElems <= 64U) {
        SetRbMaskLowN(outElems);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(outAos), gOff, baseAddr, 8, 1);
    } else {
        SetRbMaskFull();
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(outAos), gOff, baseAddr, 8, 1);
        SetRbMaskLowN(outElems - 64U);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(outAos + 64), gOff + 64, baseAddr, 8, 1);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ float*>(outGm), outAos, 0, 1, outElems * 4U, 0, 0, 0, 0);
}

struct RbLeafNb2Layout {
    RbEstrinLeaf3Bufs b;
    __ubuf__ float* u1;
    __ubuf__ float* outAos;
    __ubuf__ uint64_t* gOff64;
    __ubuf__ uint8_t* leMask;
    __ubuf__ float* zero32B;
};

__aicore__ __attribute__((always_inline)) inline void InitRbLeafNb2Layout(RbLeafNb2Layout& lay)
{
    constexpr uint32_t kS = 256U;
    lay.b.dBuf = reinterpret_cast<__ubuf__ float*>(0);
    lay.b.idxBuf = reinterpret_cast<__ubuf__ int32_t*>(kS * 1U);
    lay.b.u0 = reinterpret_cast<__ubuf__ float*>(kS * 2U);
    lay.u1 = reinterpret_cast<__ubuf__ float*>(kS * 3U);
    lay.b.rBuf = reinterpret_cast<__ubuf__ float*>(kS * 4U);
    lay.b.tBuf = reinterpret_cast<__ubuf__ float*>(kS * 5U);
    lay.b.qBuf = reinterpret_cast<__ubuf__ float*>(kS * 6U);
    lay.b.sBuf = reinterpret_cast<__ubuf__ float*>(kS * 7U);
    lay.b.s2Buf = reinterpret_cast<__ubuf__ float*>(kS * 8U);
    lay.b.hmBuf = reinterpret_cast<__ubuf__ float*>(kS * 9U);
    lay.b.gBuf = reinterpret_cast<__ubuf__ float*>(kS * 11U);
    lay.b.envB = reinterpret_cast<__ubuf__ float*>(kS * 13U);
    lay.b.q2Buf = reinterpret_cast<__ubuf__ float*>(kS * 15U);
    lay.outAos = reinterpret_cast<__ubuf__ float*>(kS * 16U);
    lay.gOff64 = reinterpret_cast<__ubuf__ uint64_t*>(kS * 18U);
    lay.leMask = reinterpret_cast<__ubuf__ uint8_t*>(kS * 20U);
    lay.b.maskBuf = reinterpret_cast<__ubuf__ uint8_t*>(kS * 21U);
    lay.zero32B = reinterpret_cast<__ubuf__ float*>(kS * 22U);
}

__aicore__ __attribute__((always_inline)) inline void ExecRbfLeafF32Nb2(
    GM_ADDR dGm,
    GM_ADDR idxGm,
    GM_ADDR outGm,
    const RbKernelArgs& args)
{
    const uint32_t totalEdges = static_cast<uint32_t>(args.metaWord & 0xFFFFFFFFULL);
    const int32_t envOrder = static_cast<int32_t>(args.metaWord >> 32);
    constexpr uint32_t kS = 256U;

    RbLeafNb2Layout lay;
    InitRbLeafNb2Layout(lay);
    LoadRbF32EdgeSlice(lay.b.dBuf, lay.b.idxBuf, dGm, idxGm, 0ULL, totalEdges);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    if (TryRbLeafNb2ConstFastPath(
            outGm, lay.b.dBuf, lay.b.idxBuf, lay.outAos, lay.leMask, lay.b.maskBuf, totalEdges, envOrder, args)) {
        return;
    }
    for (uint32_t i = 0U; i < totalEdges; ++i) {
        lay.gOff64[i] = static_cast<uint64_t>(i * 4U) | (static_cast<uint64_t>(kS + i * 4U) << 32);
    }
    for (uint32_t i = totalEdges; i < 64U; ++i) {
        lay.gOff64[i] = 0ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);

    const RbPoly3Coeff coeff = BuildRbPoly3Coeff(args.scaleParam, args.cScaleParam);
    InitRbZeroCmpMask(lay.zero32B);
    ComputeRbEstrinLeaf3<true, true>(lay.b, args.rMin, args.rCut, coeff, envOrder, 1);
    vmul(lay.u1, lay.b.tBuf, lay.b.u0, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    GatherRbLeafNb2AndStore(outGm, lay.b.u0, lay.outAos, lay.gOff64, totalEdges);
}

__aicore__ __attribute__((always_inline)) inline bool TryRbTinyNb8ZeroFastPath(
    GM_ADDR outGm,
    const RbNb8SlotLayout& lay,
    __ubuf__ uint8_t* ltMask,
    __ubuf__ uint8_t* eqMask,
    uint32_t totalEdges,
    float rCut)
{
    float vRc = rCut;
    int32_t emptySlot = -1;
    vcmpvs_lt(ltMask, lay.dBuf, vRc, 1, 1, 1, 8, 8);
    vcmpvs_eq(eqMask, lay.idxBuf, emptySlot, 1, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);

    const uint64_t validBits = (totalEdges >= 64U) ? static_cast<uint64_t>(-1) : ((1ULL << totalEdges) - 1ULL);
    const uint64_t ltBits = *reinterpret_cast<__ubuf__ uint64_t*>(ltMask);
    const uint64_t eqBits = *reinterpret_cast<__ubuf__ uint64_t*>(eqMask);
    if ((ltBits & (~eqBits) & validBits) != 0ULL) {
        return false;
    }
    float zeroVal = 0.0f;
    const uint8_t zRep = static_cast<uint8_t>((totalEdges * 8U + 63U) >> 6);
    vector_dup(lay.outAos, zeroVal, zRep, 1, 1, 8, 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ float*>(outGm), lay.outAos, 0, 1, totalEdges * 32U, 0, 0, 0, 0);
    return true;
}

__aicore__ __attribute__((always_inline)) inline void ExecRbfTinyF32Nb8(
    GM_ADDR dGm,
    GM_ADDR idxGm,
    GM_ADDR outGm,
    const RbKernelArgs& args)
{
    const uint32_t totalEdges = static_cast<uint32_t>(args.metaWord & 0xFFFFFFFFULL);
    const int32_t envOrder = static_cast<int32_t>(args.metaWord >> 32);
    constexpr uint32_t kS = 256U;

    RbNb8SlotLayout lay;
    InitRbNb8SlotLayout(lay, kS);
    __ubuf__ uint8_t* ltMask = reinterpret_cast<__ubuf__ uint8_t*>(kS * 24U);
    __ubuf__ uint8_t* eqMask = reinterpret_cast<__ubuf__ uint8_t*>(kS * 25U);
    __ubuf__ float* zero32B = reinterpret_cast<__ubuf__ float*>(kS * 26U);

    const uint32_t inBytes = totalEdges * 4U;
    copy_gm_to_ubuf_align_b32(lay.dBuf, reinterpret_cast<__gm__ float*>(dGm), 0, 1, inBytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(lay.idxBuf, reinterpret_cast<__gm__ int32_t*>(idxGm), 0, 1, inBytes, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const RbPoly3Coeff coeff = BuildRbPoly3Coeff(args.scaleParam, args.cScaleParam);
    InitRbZeroCmpMask(zero32B);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    const RbEstrinLeaf3Bufs b = MakeRbNb8EstrinBufs(lay, eqMask);
    if (totalEdges >= 32U) {
        if (TryRbTinyNb8ZeroFastPath(outGm, lay, ltMask, eqMask, totalEdges, args.rCut)) {
            return;
        }
        ComputeRbEstrinLeaf3<true, true>(b, args.rMin, args.rCut, coeff, envOrder, 1);
    } else {
        ComputeRbEstrinLeaf3<true, false>(b, args.rMin, args.rCut, coeff, envOrder, 1);
    }

    ExpandRbCheb8ZeroConflict<false>(lay.u, lay.tBuf, lay.tmpB, lay.tmpB2, 1);
    const uint8_t rep16 = static_cast<uint8_t>((totalEdges + 15U) >> 4);
    TransposeRbSoaToAosF32Nb8(lay.outAos, lay.u, rep16);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ float*>(outGm), lay.outAos, 0, 1, totalEdges * 32U, 0, 0, 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void ExecRbfMedF32Nb8(
    GM_ADDR dGm, GM_ADDR idxGm, GM_ADDR outGm, const RbKernelArgs& args)
{
    const RbCoreSlice slice = DecodeRbChunkMeta48(args.metaWord);
    if (slice.curEdges == 0U) {
        return;
    }

    constexpr uint32_t kS = 1024U + 256U;
    RbNb8SlotLayout lay;
    InitRbNb8SlotLayout(lay, kS);
    __ubuf__ uint8_t* maskB = reinterpret_cast<__ubuf__ uint8_t*>(kS * 16U + 8192U);
    __ubuf__ float* zero32B = reinterpret_cast<__ubuf__ float*>(kS * 16U + 8192U + 256U);

    LoadRbF32EdgeSlice(lay.dBuf, lay.idxBuf, dGm, idxGm, slice.startEdge, slice.curEdges);

    const RbPoly3Coeff coeff = BuildRbPoly3Coeff(args.scaleParam, args.cScaleParam);
    InitRbZeroCmpMask(zero32B);
    const uint8_t rep = static_cast<uint8_t>((slice.curEdges + 63U) >> 6);
    const uint8_t rep16 = static_cast<uint8_t>((slice.curEdges + 15U) >> 4);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    const RbEstrinLeaf3Bufs b = MakeRbNb8EstrinBufs(lay, maskB);
    ComputeRbEstrinLeaf3<true, false>(b, args.rMin, args.rCut, coeff, slice.envOrder, rep);
    ExpandRbCheb8ZeroConflict<false>(lay.u, lay.tBuf, lay.tmpB, lay.tmpB2, rep);
    TransposeRbSoaToAosF32Nb8(lay.outAos, lay.u, rep16);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(
        reinterpret_cast<__gm__ float*>(outGm) + slice.startEdge * 8ULL,
        lay.outAos, 0, 1, slice.curEdges * 32U, 0, 0, 0, 0);
}

#endif

}
