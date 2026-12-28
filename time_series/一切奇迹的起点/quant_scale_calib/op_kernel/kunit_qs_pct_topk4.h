/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_PCT_TOPK4_H
#define QIJI_QS_PCT_TOPK4_H

#include <cstdint>
#include "kernel_operator.h"
#include "kunit_qs_vec_common.h"
#include "kunit_qs_universal.h"

namespace qiji_qs_dev {

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__) && \
    !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)

static __aicore__ inline void QsPctTopK4FillOffPair(
    __ubuf__ uint64_t* o64, int32_t slot, uint32_t baseOff)
{
    o64[slot] = static_cast<uint64_t>(baseOff) | (static_cast<uint64_t>(baseOff + 256u) << 32);
    o64[slot + 1] = static_cast<uint64_t>(baseOff + 512u) | (static_cast<uint64_t>(baseOff + 768u) << 32);
}

static __aicore__ inline void QsPctTopK4InitScalarTables(
    int32_t mLen, int32_t lo0, int32_t lo1, int32_t hi0, int32_t hi1)
{
    __ubuf__ uint64_t* i64 = reinterpret_cast<__ubuf__ uint64_t*>(32768);
    i64[0] = 0x0000000400000000ULL;
    i64[1] = 0x0000000C00000008ULL;
    i64[2] = 0x0000001400000010ULL;
    i64[3] = 0x0000001C00000018ULL;
    __ubuf__ uint64_t* g64 = reinterpret_cast<__ubuf__ uint64_t*>(139776);
    g64[0] = 0x0000001000000000ULL;
    g64[1] = 0x0000003000000020ULL;
    g64[2] = 0x0000005000000040ULL;
    g64[3] = 0x0000007000000060ULL;
    for (int32_t i = 4; i < 32; ++i) {
        g64[i] = 0ULL;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);

    __ubuf__ uint64_t* o64 = reinterpret_cast<__ubuf__ uint64_t*>(140032);
    for (int32_t i = 0; i < 32; ++i) {
        o64[i] = 0ULL;
    }
    QsPctTopK4FillOffPair(o64, 0, static_cast<uint32_t>((mLen - hi0 - 1) * 8));
    QsPctTopK4FillOffPair(o64, 4, static_cast<uint32_t>((128 + lo1) * 8));
    QsPctTopK4FillOffPair(o64, 8, static_cast<uint32_t>((mLen - 1 - hi1) * 8));
    QsPctTopK4FillOffPair(o64, 12, static_cast<uint32_t>((mLen - 1 - hi0) * 8));
    QsPctTopK4FillOffPair(o64, 16, static_cast<uint32_t>((128 + lo0) * 8));
    QsPctTopK4FillOffPair(o64, 20, static_cast<uint32_t>((128 + lo1) * 8));
    __ubuf__ uint64_t* b64 = reinterpret_cast<__ubuf__ uint64_t*>(142848);
    b64[0] = 0x0000000400000000ULL;
    b64[1] = 0x0000000C00000008ULL;
    b64[2] = 0x0000000400000000ULL;
    b64[3] = 0x0000000C00000008ULL;
    for (int32_t i = 4; i < 32; ++i) {
        b64[i] = 0ULL;
    }
}

static __aicore__ inline void QsPctTopK4InitVecAndIdx(int32_t nLen)
{
    __ubuf__ int32_t* idxI = reinterpret_cast<__ubuf__ int32_t*>(32768);
    __ubuf__ int32_t* gathI = reinterpret_cast<__ubuf__ int32_t*>(139776);
    float kNegInf = -3.4e38f;
    float kPosInf = 3.4e38f;
    float oneF = 1.0f;
    float zeroF = 0.0f;

    set_deqscale((1ULL << 46) | 0x3F800000ULL);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(143104), 132096u, 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(144128), oneF, 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(143616), zeroF, 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(138752), 0u, 4, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(142336), 0x0000800Cu, 1, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(122880), 0x00008000u, 3, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(123904), 0x00008000u, 3, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(129024), kNegInf, 4, 1, 1, 8, 8);
    vector_dup(reinterpret_cast<__ubuf__ float*>(130048), kPosInf, 4, 1, 1, 8, 8);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    set_vector_mask(0, 0xFFULL);
    vadds(idxI + 8, idxI, 32, 1, 1, 1, 8, 8);
    vadds(gathI + 8, gathI, 128, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFFFULL);
    vadds(idxI + 16, idxI, 64, 1, 1, 1, 8, 8);
    vadds(gathI + 16, gathI, 256, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFFFFFFFULL);
    vadds(idxI + 32, idxI, 128, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
    for (int32_t curLen = 64; curLen < nLen; curLen <<= 1) {
        vadds(idxI + curLen, idxI, curLen * 4, static_cast<uint8_t>(curLen >> 6), 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

static __aicore__ inline void QsPctTopK4SortBounds()
{
    __ubuf__ float* blkExt = reinterpret_cast<__ubuf__ float*>(134656);
    __ubuf__ float* sortDst = reinterpret_cast<__ubuf__ float*>(135680);
    __ubuf__ uint32_t* offTbl = reinterpret_cast<__ubuf__ uint32_t*>(140032);
    __ubuf__ float* sc0 = reinterpret_cast<__ubuf__ float*>(144384);
    __ubuf__ float* sc1 = reinterpret_cast<__ubuf__ float*>(144640);
    __ubuf__ float* sc2 = reinterpret_cast<__ubuf__ float*>(144896);
    __ubuf__ float* sc3 = reinterpret_cast<__ubuf__ float*>(145152);
    float negOne = -1.0f;
    float zeroF = 0.0f;

    set_vector_mask(0, ~0ULL);
    vmuls(blkExt + 128, blkExt + 128, negOne, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vbitsort(sortDst, blkExt, reinterpret_cast<__ubuf__ uint32_t*>(138752), 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFULL);
    uint32_t sBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sortDst));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sc0), offTbl, sBase, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sc1), offTbl + 8, sBase, 8, 1);
    pipe_barrier(PIPE_V);
    vmuls(sc1, sc1, negOne, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFULL);
    __ubuf__ uint32_t* bcast8 = reinterpret_cast<__ubuf__ uint32_t*>(142848);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sc2), bcast8,
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sc0)), 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sc3), bcast8,
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sc1)), 8, 1);
    pipe_barrier(PIPE_V);
    vadds(sc2 + 8, sc2, zeroF, 7, 1, 1, 1, 0);
    vadds(sc3 + 8, sc3, zeroF, 7, 1, 1, 1, 0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
}

static __aicore__ inline void QsPctTopK4FindBounds(uint8_t repAll)
{
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* bA = reinterpret_cast<__ubuf__ float*>(65536);
    __ubuf__ float* bB = reinterpret_cast<__ubuf__ float*>(81920);
    __ubuf__ float* blkExt = reinterpret_cast<__ubuf__ float*>(134656);
    __ubuf__ uint32_t* gathOff = reinterpret_cast<__ubuf__ uint32_t*>(139776);

    int32_t halfR = static_cast<int32_t>(repAll) >> 1;
    vmax(bA, xU, xU + halfR * 64, static_cast<uint8_t>(halfR), 1, 1, 1, 8, 8, 8);
    vmin(bB, xU, xU + halfR * 64, static_cast<uint8_t>(halfR), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t curRep = halfR; curRep > 2; curRep >>= 1) {
        int32_t hr = curRep >> 1;
        vmax(bA, bA, bA + hr * 64, static_cast<uint8_t>(hr), 1, 1, 1, 8, 8, 8);
        vmin(bB, bB, bB + hr * 64, static_cast<uint8_t>(hr), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vcmpv_eq(reinterpret_cast<__ubuf__ uint8_t*>(134400), bA, bA, 2, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0, 0xFFFFFFFFULL);
    uint32_t aBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bA));
    uint32_t bBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(bB));
    for (int32_t ch = 0; ch < 4; ++ch) {
        uint32_t chOff = static_cast<uint32_t>(ch * 4);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkExt + ch * 32), gathOff, aBase + chOff, 8, 1);
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(blkExt + 128 + ch * 32), gathOff, bBase + chOff, 8, 1);
    }
    pipe_barrier(PIPE_V);
    QsPctTopK4SortBounds();
}

static __aicore__ inline void QsPctTopK4FilterCandidates(int32_t nLen, uint8_t repAll)
{
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ uint32_t* idxBuf = reinterpret_cast<__ubuf__ uint32_t*>(32768);
    __ubuf__ uint32_t* candOff = reinterpret_cast<__ubuf__ uint32_t*>(122880);
    __ubuf__ uint32_t* candOffL = reinterpret_cast<__ubuf__ uint32_t*>(123904);
    __ubuf__ float* candVal = reinterpret_cast<__ubuf__ float*>(124928);
    __ubuf__ float* candValL = reinterpret_cast<__ubuf__ float*>(125952);
    __ubuf__ uint32_t* candCid = reinterpret_cast<__ubuf__ uint32_t*>(126976);
    __ubuf__ uint32_t* candCidL = reinterpret_cast<__ubuf__ uint32_t*>(128000);
    __ubuf__ uint8_t* mHi = reinterpret_cast<__ubuf__ uint8_t*>(131072);
    __ubuf__ uint8_t* mLo = reinterpret_cast<__ubuf__ uint8_t*>(132096);
    __ubuf__ uint16_t* mask12 = reinterpret_cast<__ubuf__ uint16_t*>(142336);

    vcmpv_ge(mHi, xU, reinterpret_cast<__ubuf__ float*>(144896), repAll, 1, 1, 1, 8, 8, 0);
    vcmpv_le(mLo, xU, reinterpret_cast<__ubuf__ float*>(145152), repAll, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, static_cast<uint64_t>(nLen));
    vreducev2(candOff, idxBuf, reinterpret_cast<__ubuf__ uint32_t*>(mHi), 1, 1, 0, 8, 0);
    vreducev2(candOffL, idxBuf, reinterpret_cast<__ubuf__ uint32_t*>(mLo), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    uint32_t xBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(xU));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(candVal), candOff, xBase, 8, 2);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(candValL), candOffL, xBase, 8, 2);
    set_vector_mask(~0ULL, ~0ULL);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(candCid),
        reinterpret_cast<__ubuf__ uint16_t*>(candOff), mask12, 2, 1, 1, 1, 8, 8, 0);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(candCidL),
        reinterpret_cast<__ubuf__ uint16_t*>(candOffL), mask12, 2, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
    vconv_s322f32(reinterpret_cast<__ubuf__ float*>(candCid),
        reinterpret_cast<__ubuf__ int32_t*>(candCid), 2, 1, 1, 8, 8);
    vconv_s322f32(reinterpret_cast<__ubuf__ float*>(candCidL),
        reinterpret_cast<__ubuf__ int32_t*>(candCidL), 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsPctTopK4SortChannels()
{
    __ubuf__ uint32_t* candVal = reinterpret_cast<__ubuf__ uint32_t*>(124928);
    __ubuf__ uint32_t* candValL = reinterpret_cast<__ubuf__ uint32_t*>(125952);
    __ubuf__ float* candCid = reinterpret_cast<__ubuf__ float*>(126976);
    __ubuf__ float* candCidL = reinterpret_cast<__ubuf__ float*>(128000);
    __ubuf__ float* hiSlots = reinterpret_cast<__ubuf__ float*>(129024);
    __ubuf__ float* loSlots = reinterpret_cast<__ubuf__ float*>(130048);
    __ubuf__ uint8_t* mHiS2 = reinterpret_cast<__ubuf__ uint8_t*>(133888);
    __ubuf__ uint8_t* mLoS2 = reinterpret_cast<__ubuf__ uint8_t*>(134144);
    __ubuf__ float* cand32 = reinterpret_cast<__ubuf__ float*>(137728);
    float zeroF = 0.0f;
    float negOne = -1.0f;

    for (int32_t ch = 0; ch < 4; ++ch) {
        float chF = static_cast<float>(ch * 4);
        vcmpvs_eq(mHiS2 + ch * 32, candCid, chF, 2, 1, 1, 8, 8);
        vcmpvs_eq(mLoS2 + ch * 32, candCidL, chF, 2, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0, 128ULL);
    for (int32_t ch = 0; ch < 4; ++ch) {
        __ubuf__ uint32_t* hiDst = reinterpret_cast<__ubuf__ uint32_t*>(hiSlots + ch * 64);
        __ubuf__ uint32_t* loDst = reinterpret_cast<__ubuf__ uint32_t*>(loSlots + ch * 64);
        vreducev2(hiDst, candVal, reinterpret_cast<__ubuf__ uint32_t*>(mHiS2 + ch * 32), 1, 1, 0, 8, 0);
        vreducev2(loDst, candValL, reinterpret_cast<__ubuf__ uint32_t*>(mLoS2 + ch * 32), 1, 1, 0, 8, 0);
    }
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
    set_vector_mask(0, 0xFFFFFFFFULL);
    vadds(cand32, hiSlots, zeroF, 4, 1, 1, 4, 8);
    vmuls(cand32 + 128, loSlots, negOne, 4, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
    vbitsort(reinterpret_cast<__ubuf__ float*>(135680), cand32, reinterpret_cast<__ubuf__ uint32_t*>(138752), 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsPctTopK4GatherEndpoints()
{
    __ubuf__ uint32_t* offTbl = reinterpret_cast<__ubuf__ uint32_t*>(140032);
    __ubuf__ float* vHi1V = reinterpret_cast<__ubuf__ float*>(145408);
    __ubuf__ float* vHi0V = reinterpret_cast<__ubuf__ float*>(145664);
    __ubuf__ float* vLo0V = reinterpret_cast<__ubuf__ float*>(145920);
    __ubuf__ float* vLo1V = reinterpret_cast<__ubuf__ float*>(146176);
    float negOne = -1.0f;
    set_vector_mask(0, 0xFULL);
    uint32_t sBase = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(reinterpret_cast<__ubuf__ float*>(135680)));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(vHi1V), offTbl + 16, sBase, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(vHi0V), offTbl + 24, sBase, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(vLo0V), offTbl + 32, sBase, 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(vLo1V), offTbl + 40, sBase, 8, 1);
    pipe_barrier(PIPE_V);
    vmuls(vLo0V, vLo0V, negOne, 1, 1, 1, 8, 8);
    vmuls(vLo1V, vLo1V, negOne, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsPctTopK4BuildInv(
    __gm__ float* sG, __gm__ int32_t* zG, int32_t bi,
    int32_t qmax, uint64_t packedIdx, uint64_t packedFrac)
{
    __ubuf__ float* sU = reinterpret_cast<__ubuf__ float*>(143360);
    __ubuf__ float* invU = reinterpret_cast<__ubuf__ float*>(143872);
    __ubuf__ float* oneV = reinterpret_cast<__ubuf__ float*>(144128);
    __ubuf__ float* sc0 = reinterpret_cast<__ubuf__ float*>(144384);
    __ubuf__ float* sc1 = reinterpret_cast<__ubuf__ float*>(144640);
    float zeroF = 0.0f;
    float invQm = (qmax == 127) ? (1.0f / 127.0f) : ((qmax == 0) ? 1.0f : (1.0f / static_cast<float>(qmax)));

    QsPctTopK4GatherEndpoints();
    int32_t lo0 = static_cast<int32_t>(static_cast<uint16_t>(packedIdx & 0xFFFFULL));
    int32_t lo1 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 16) & 0xFFFFULL));
    int32_t hi0 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 32) & 0xFFFFULL));
    int32_t hi1 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 48) & 0xFFFFULL));
    QsFloatBits uFLo;
    QsFloatBits uFHi;
    uFLo.u = static_cast<uint32_t>(packedFrac & 0xFFFFFFFFULL);
    uFHi.u = static_cast<uint32_t>(packedFrac >> 32);
    QsPctInterpEndpoints(sc0, sc1, reinterpret_cast<__ubuf__ float*>(145408),
        reinterpret_cast<__ubuf__ float*>(145664), reinterpret_cast<__ubuf__ float*>(145920),
        reinterpret_cast<__ubuf__ float*>(146176), hi0, hi1, lo0, lo1, uFHi.f, 1.0f - uFHi.f, uFLo.f, 1.0f - uFLo.f);
    QsPctEndpointsToScale(sU, reinterpret_cast<__ubuf__ float*>(65536), sc0, sc1, oneV,
        reinterpret_cast<__ubuf__ uint8_t*>(132096), reinterpret_cast<__ubuf__ uint32_t*>(143104), invQm);
    if (bi == 0) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0, 0xFFULL);
    uint32_t sUAddr = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sU));
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(sc0), reinterpret_cast<__ubuf__ uint32_t*>(142848), sUAddr, 8, 1);
    if (bi == 0) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b32(sG, sU, 0, 1, 16, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(zG, reinterpret_cast<__ubuf__ int32_t*>(143616), 0, 1, 16, 0, 0, 0, 0);
    }
    pipe_barrier(PIPE_V);
    vadds(sc0 + 8, sc0, zeroF, 7, 1, 1, 1, 0);
    pipe_barrier(PIPE_V);
    set_vector_mask(0, ~0ULL);
    vdiv(invU, oneV, sc0, 1, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ inline void QsPctTopK4QuantHalf(int32_t bi, int32_t nLen, int32_t qmin, int32_t qmax)
{
    __ubuf__ float* xU = reinterpret_cast<__ubuf__ float*>(0);
    __ubuf__ float* encBuf = reinterpret_cast<__ubuf__ float*>(32768);
    __ubuf__ int16_t* s16U = reinterpret_cast<__ubuf__ int16_t*>(98304);
    __ubuf__ int8_t* qOut = reinterpret_cast<__ubuf__ int8_t*>(114688);
    __ubuf__ float* invU = reinterpret_cast<__ubuf__ float*>(143872);
    float qminF = static_cast<float>(qmin);
    float qmaxF = static_cast<float>(qmax);
    int32_t qOff = bi * (nLen >> 1);
    int32_t qCnt = nLen >> 1;
    uint8_t qRep = static_cast<uint8_t>(qCnt >> 6);

    vmul(encBuf, xU + qOff, invU, qRep, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    if (!(qmin == -128 && qmax == 127)) {
        vmaxs(encBuf, encBuf, qminF, qRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vmins(encBuf, encBuf, qmaxF, qRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vconv_f322s16r(s16U, encBuf, qRep, 1, 1, 4, 8);
    pipe_barrier(PIPE_V);
    QsPackS16ToS8(qOut, s16U, qCnt);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
}

static __aicore__ inline bool QsPctTopK4VerifyOk()
{
    __ubuf__ uint64_t* mn64 = reinterpret_cast<__ubuf__ uint64_t*>(134400);
    __ubuf__ uint32_t* candOff = reinterpret_cast<__ubuf__ uint32_t*>(122880);
    __ubuf__ uint32_t* candOffL = reinterpret_cast<__ubuf__ uint32_t*>(123904);
    __ubuf__ float* hiSlots = reinterpret_cast<__ubuf__ float*>(129024);
    __ubuf__ float* loSlots = reinterpret_cast<__ubuf__ float*>(130048);
    float kNegInf = -3.4e38f;
    float kPosInf = 3.4e38f;
    if ((mn64[0] & mn64[1]) != ~0ULL) {
        return false;
    }
    if (candOff[128] != 0x00008000u || candOffL[128] != 0x00008000u) {
        return false;
    }
    for (int32_t ch = 0; ch < 4; ++ch) {
        int32_t idx = ch * 64 + 32;
        if (hiSlots[idx] != kNegInf || loSlots[idx] != kPosInf) {
            return false;
        }
    }
    return true;
}

static __aicore__ inline void QsPctTopK4Fallback(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    int32_t bi, int32_t mLen, int32_t qmin, int32_t qmax, uint64_t pctBits64)
{
    if (bi != 0) {
        return;
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID1);
    set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
    QsFloatBits uPct;
    uPct.u = static_cast<uint32_t>(pctBits64 & 0xFFFFFFFFULL);
    QsRunUniversalChunked(x, scale, zp, q, mLen, 4, 2, qmin, qmax, uPct.f, 0, 4);
}

static __aicore__ inline void QsPctTopK4ExecuteCore(
    GM_ADDR scale, GM_ADDR zp, int32_t bi, int32_t mLen, int32_t nLen,
    int32_t qmin, int32_t qmax, uint64_t packedIdx, uint64_t packedFrac)
{
    uint8_t repAll = static_cast<uint8_t>(nLen >> 6);
    int32_t lo0 = static_cast<int32_t>(static_cast<uint16_t>(packedIdx & 0xFFFFULL));
    int32_t lo1 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 16) & 0xFFFFULL));
    int32_t hi0 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 32) & 0xFFFFULL));
    int32_t hi1 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 48) & 0xFFFFULL));
    QsPctTopK4InitScalarTables(mLen, lo0, lo1, hi0, hi1);
    QsPctTopK4InitVecAndIdx(nLen);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    QsPctTopK4FindBounds(repAll);
    QsPctTopK4FilterCandidates(nLen, repAll);
    QsPctTopK4SortChannels();
    QsPctTopK4BuildInv(reinterpret_cast<__gm__ float*>(scale), reinterpret_cast<__gm__ int32_t*>(zp),
        bi, qmax, packedIdx, packedFrac);
    QsPctTopK4QuantHalf(bi, nLen, qmin, qmax);
}

static __aicore__ inline void QsRunPctTopK4(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR q,
    uint64_t packedMCQR, uint64_t packedIdx, uint64_t packedFrac, uint64_t pctBits64)
{
    int32_t bi = static_cast<int32_t>(get_block_idx());
    if (bi >= 2) {
        return;
    }
    int32_t mLen = static_cast<int32_t>((packedMCQR >> 48) & 0xFFFFULL);
    int32_t qmax = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>((packedMCQR >> 16) & 0xFFFFULL)));
    int32_t qmin = static_cast<int32_t>(static_cast<int16_t>(static_cast<uint16_t>(packedMCQR & 0xFFFFULL)));
    int32_t nLen = mLen << 2;
    int32_t lo1 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 16) & 0xFFFFULL));
    int32_t hi0 = static_cast<int32_t>(static_cast<uint16_t>((packedIdx >> 32) & 0xFFFFULL));

    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(0), reinterpret_cast<__gm__ float*>(x),
        0, 1, static_cast<uint16_t>(nLen >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    if (mLen - hi0 > 24 || lo1 + 1 > 24) {
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
        if (bi == 0) {
            QsFloatBits uPct;
            uPct.u = static_cast<uint32_t>(pctBits64 & 0xFFFFFFFFULL);
            QsRunUniversalChunked(x, scale, zp, q, mLen, 4, 2, qmin, qmax, uPct.f, 0, 4);
        }
        return;
    }
    QsPctTopK4ExecuteCore(scale, zp, bi, mLen, nLen, qmin, qmax, packedIdx, packedFrac);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    if (!QsPctTopK4VerifyOk()) {
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
        QsPctTopK4Fallback(x, scale, zp, q, bi, mLen, qmin, qmax, pctBits64);
        return;
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ int8_t*>(q) + bi * (nLen >> 1),
        reinterpret_cast<__ubuf__ int8_t*>(114688), 0, 1, static_cast<uint16_t>(nLen >> 6), 0, 0);
}

#endif

}

#endif
