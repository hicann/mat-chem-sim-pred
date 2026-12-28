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

struct RbStreamNb8Ctx {
    __ubuf__ float* dBuf[2];
    __ubuf__ int32_t* idxBuf[2];
    __ubuf__ float* outBuf[2];
    __ubuf__ float* u[8];
    __ubuf__ float* tBuf;
    __ubuf__ float* tmpB;
    __ubuf__ float* tmpB2;
    __ubuf__ uint8_t* maskB;
    __ubuf__ float* zero32B;
    __gm__ float* dBase;
    __gm__ int32_t* idxBase;
    __gm__ float* outBase;
    RbPoly3Coeff coeff;
    float rMin;
    float rCut;
    int32_t envOrder;
};

__aicore__ __attribute__((always_inline)) inline void InitRbStreamNb8Ctx(
    RbStreamNb8Ctx& ctx,
    GM_ADDR dGm,
    GM_ADDR idxGm,
    GM_ADDR outGm,
    uint64_t startEdge,
    int32_t envOrder,
    const RbKernelArgs& args)
{
    constexpr uint32_t kTile = 1536U;
    constexpr uint32_t kInSz = kTile * 4U;
    constexpr uint32_t kOutSz = kTile * 32U;
    constexpr uint32_t kOutBase = kInSz * 4U;
    constexpr uint32_t kGrpA = kOutBase + kOutSz * 2U;
    constexpr uint32_t kGrpB = kGrpA + kInSz * 4U + 256U;

    ctx.dBuf[0] = reinterpret_cast<__ubuf__ float*>(0);
    ctx.dBuf[1] = reinterpret_cast<__ubuf__ float*>(kInSz);
    ctx.idxBuf[0] = reinterpret_cast<__ubuf__ int32_t*>(kInSz * 2U);
    ctx.idxBuf[1] = reinterpret_cast<__ubuf__ int32_t*>(kInSz * 3U);
    ctx.outBuf[0] = reinterpret_cast<__ubuf__ float*>(kOutBase);
    ctx.outBuf[1] = reinterpret_cast<__ubuf__ float*>(kOutBase + kOutSz);

    for (uint32_t k = 0U; k < 4U; ++k) {
        ctx.u[k] = reinterpret_cast<__ubuf__ float*>(kGrpA + kInSz * k);
    }
    ctx.tBuf = reinterpret_cast<__ubuf__ float*>(kGrpB + kInSz * 0U);
    ctx.u[4] = reinterpret_cast<__ubuf__ float*>(kGrpB + kInSz * 1U);
    ctx.u[5] = reinterpret_cast<__ubuf__ float*>(kGrpB + kInSz * 2U);
    ctx.u[6] = reinterpret_cast<__ubuf__ float*>(kGrpB + kInSz * 3U);
    ctx.u[7] = reinterpret_cast<__ubuf__ float*>(kGrpB + kInSz * 4U);
    ctx.tmpB = reinterpret_cast<__ubuf__ float*>(kGrpB + kInSz * 5U);
    ctx.tmpB2 = reinterpret_cast<__ubuf__ float*>(kGrpB + kInSz * 6U);
    ctx.maskB = reinterpret_cast<__ubuf__ uint8_t*>(kGrpB + kInSz * 7U);
    ctx.zero32B = reinterpret_cast<__ubuf__ float*>(kGrpB + kInSz * 7U + 256U);

    ctx.dBase = reinterpret_cast<__gm__ float*>(dGm) + startEdge;
    ctx.idxBase = reinterpret_cast<__gm__ int32_t*>(idxGm) + startEdge;
    ctx.outBase = reinterpret_cast<__gm__ float*>(outGm) + startEdge * 8ULL;
    ctx.coeff = BuildRbPoly3Coeff(args.scaleParam, args.cScaleParam);
    ctx.rMin = args.rMin;
    ctx.rCut = args.rCut;
    ctx.envOrder = envOrder;
}

__aicore__ __attribute__((always_inline)) inline void IssueRbStreamNb8Load(
    const RbStreamNb8Ctx& ctx,
    uint32_t slot,
    uint64_t edgeOff,
    uint32_t count)
{
    if ((count & 7U) == 0U) {
        const uint16_t blocks = static_cast<uint16_t>(count >> 3);
        copy_gm_to_ubuf(ctx.dBuf[slot], ctx.dBase + edgeOff, 0, 1, blocks, 0, 0);
        copy_gm_to_ubuf(ctx.idxBuf[slot], ctx.idxBase + edgeOff, 0, 1, blocks, 0, 0);
    } else {
        const uint32_t bytes = count * 4U;
        copy_gm_to_ubuf_align_b32(ctx.dBuf[slot], ctx.dBase + edgeOff, 0, 1, bytes, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(ctx.idxBuf[slot], ctx.idxBase + edgeOff, 0, 1, bytes, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, (slot == 0U) ? EVENT_ID0 : EVENT_ID1);
}

__aicore__ __attribute__((always_inline)) inline void EvalRbStreamNb8HornerPre(
    const RbStreamNb8Ctx& ctx,
    uint32_t curBuf,
    uint8_t rep)
{
    float vRMin = ctx.rMin;
    float vRc = ctx.rCut;
    float negRc = -ctx.rCut;
    float negRMin = -ctx.rMin;
    int32_t emptySlot = -1;

    vmaxs(ctx.u[1], ctx.dBuf[curBuf], vRMin, rep, 1, 1, 8, 8);
    vcmpvs_eq(ctx.maskB, ctx.idxBuf[curBuf], emptySlot, rep, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_MTE2, (curBuf == 0U) ? EVENT_ID0 : EVENT_ID1);
    pipe_barrier(PIPE_V);

    vmins(ctx.u[1], ctx.u[1], vRc, rep, 1, 1, 8, 8);
    vnot(reinterpret_cast<__ubuf__ uint16_t*>(ctx.maskB),
         reinterpret_cast<__ubuf__ uint16_t*>(ctx.maskB), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(ctx.u[2], ctx.u[1], negRc, rep, 1, 1, 8, 8);
    vadds(ctx.u[1], ctx.u[1], negRMin, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(ctx.u[5], ctx.u[1], ctx.u[1], rep, 1, 1, 1, 8, 8, 8);
    vmul(ctx.u[4], ctx.u[2], ctx.u[2], rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void EvalRbStreamNb8HornerBody(
    const RbStreamNb8Ctx& ctx,
    uint8_t rep)
{
    float cH1 = ctx.coeff.h1;
    float cH2 = ctx.coeff.h2;
    float cH3 = ctx.coeff.h3;
    float cG0 = ctx.coeff.g0;
    float cG1 = ctx.coeff.g1;
    float cG2 = ctx.coeff.g2;
    float twoVal = 2.0f;
    float negTwoVal = -2.0f;

    vmul(ctx.u[6], ctx.u[4], ctx.u[4], rep, 1, 1, 1, 8, 8, 8);
    vmuls(ctx.u[1], ctx.u[5], cH3, rep, 1, 1, 8, 8);
    vmuls(ctx.u[3], ctx.u[5], cG2, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    if (ctx.envOrder == 5) {
        vmul(ctx.u[6], ctx.u[6], ctx.u[2], rep, 1, 1, 1, 8, 8, 8);
    }
    vadds(ctx.u[1], ctx.u[1], cH2, rep, 1, 1, 8, 8);
    vadds(ctx.u[3], ctx.u[3], cG1, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vsel(ctx.u[6], ctx.u[6], ctx.maskB, rep, 1, 1, 1, 8, 8, 8, 1);
    vmul(ctx.u[1], ctx.u[1], ctx.u[5], rep, 1, 1, 1, 8, 8, 8);
    vmul(ctx.u[3], ctx.u[3], ctx.u[5], rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(ctx.u[1], ctx.u[1], cH1, rep, 1, 1, 8, 8);
    vadds(ctx.u[3], ctx.u[3], cG0, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(ctx.u[1], ctx.u[1], ctx.u[5], rep, 1, 1, 1, 8, 8, 8);
    vmul(ctx.u[0], ctx.u[6], ctx.u[3], rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(ctx.tBuf, ctx.u[1], twoVal, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    vmul(ctx.u[0], ctx.u[0], ctx.tBuf, rep, 1, 1, 1, 8, 8, 8);
    vmul(ctx.tBuf, ctx.tBuf, ctx.tBuf, rep, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(ctx.tBuf, ctx.tBuf, negTwoVal, rep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void RunRbStreamNb8Tile(
    RbStreamNb8Ctx& ctx,
    uint64_t tileIdx,
    uint64_t numTiles,
    uint64_t myEdges)
{
    constexpr uint32_t kTile = 1536U;
    const uint32_t curBuf = static_cast<uint32_t>(tileIdx & 1ULL);
    const uint32_t nxtBuf = curBuf ^ 1U;
    const uint64_t curOff = tileIdx * kTile;
    const uint32_t curN = (curOff + kTile <= myEdges) ? kTile : static_cast<uint32_t>(myEdges - curOff);
    const uint8_t rep = static_cast<uint8_t>((curN + 63U) >> 6);
    const uint8_t rep16 = static_cast<uint8_t>((curN + 15U) >> 4);
    const event_t curEv = (curBuf == 0U) ? EVENT_ID0 : EVENT_ID1;
    const event_t nxtEv = (nxtBuf == 0U) ? EVENT_ID0 : EVENT_ID1;

    if (tileIdx + 1ULL < numTiles) {
        const uint64_t nxtOff = (tileIdx + 1ULL) * kTile;
        const uint32_t nxtN = (nxtOff + kTile <= myEdges) ? kTile : static_cast<uint32_t>(myEdges - nxtOff);
        wait_flag(PIPE_V, PIPE_MTE2, nxtEv);
        IssueRbStreamNb8Load(ctx, nxtBuf, nxtOff, nxtN);
    }

    wait_flag(PIPE_MTE2, PIPE_V, curEv);
    EvalRbStreamNb8HornerPre(ctx, curBuf, rep);
    EvalRbStreamNb8HornerBody(ctx, rep);
    ExpandRbCheb8ZeroConflict<false>(ctx.u, ctx.tBuf, ctx.tmpB, ctx.tmpB2, rep);

    wait_flag(PIPE_MTE3, PIPE_V, curEv);
    SetRbDstVaNb8(ctx.outBuf[curBuf]);
    const uint16_t dSt = (rep16 == 1) ? 0 : 16;
    const uint16_t sSt = (rep16 == 1) ? 0 : 2;
    scatter_vnchwconv_b32(VA0, VA2, rep16, dSt, sSt);
    set_flag(PIPE_V, PIPE_MTE3, curEv);

    wait_flag(PIPE_V, PIPE_MTE3, curEv);
    copy_ubuf_to_gm(ctx.outBase + curOff * 8ULL, ctx.outBuf[curBuf], 0, 1, static_cast<uint16_t>(curN), 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, curEv);
}

__aicore__ __attribute__((always_inline)) inline void ExecRbfStreamF32Nb8(
    GM_ADDR dGm,
    GM_ADDR idxGm,
    GM_ADDR outGm,
    const RbKernelArgs& args)
{
    const uint64_t baseChunks = (args.metaWord >> 20) & 0xFFFFFFFFFFULL;
    const uint64_t remCores = (args.metaWord >> 4) & 0xFFFFULL;
    const int32_t envOrder = static_cast<int32_t>(args.metaWord & 0xFULL);
    uint64_t startEdge = 0ULL;
    const uint64_t myEdges = ComputeRbStreamEdgeRange(args.totalEdges, baseChunks, remCores, startEdge);
    if (myEdges == 0ULL) {
        return;
    }

    RbStreamNb8Ctx ctx;
    InitRbStreamNb8Ctx(ctx, dGm, idxGm, outGm, startEdge, envOrder, args);
    constexpr uint32_t kTile = 1536U;
    const uint64_t numTiles = (myEdges + kTile - 1ULL) / kTile;
    const uint32_t n0 = (myEdges >= kTile) ? kTile : static_cast<uint32_t>(myEdges);
    IssueRbStreamNb8Load(ctx, 0U, 0ULL, n0);

    SetRbSrcVaNb8(ctx.u);
    InitRbZeroCmpMask(ctx.zero32B);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);

    for (uint64_t tileIdx = 0ULL; tileIdx < numTiles; ++tileIdx) {
        RunRbStreamNb8Tile(ctx, tileIdx, numTiles, myEdges);
    }

    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE2, (numTiles & 1ULL) == 0ULL ? EVENT_ID1 : EVENT_ID0);
    if (numTiles > 0ULL) {
        wait_flag(PIPE_V, PIPE_MTE2, (numTiles & 1ULL) == 0ULL ? EVENT_ID0 : EVENT_ID1);
    }
}

#endif

}
