/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_EC_VEC_BASE_H
#define KUNIT_EC_VEC_BASE_H

#include "kunit_ec_common.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

__aicore__ static constexpr uint64_t EcMrgCfg(uint8_t rep, uint8_t vbit)
{
    return static_cast<uint64_t>(rep) | (static_cast<uint64_t>(vbit) << 8);
}

__aicore__ static constexpr uint64_t EcMrgLen(uint16_t l0, uint16_t l1, uint16_t l2, uint16_t l3)
{
    return static_cast<uint64_t>(l0) | (static_cast<uint64_t>(l1) << 16) |
           (static_cast<uint64_t>(l2) << 32) | (static_cast<uint64_t>(l3) << 48);
}

template <int32_t N>
__aicore__ inline void EcInitIdx0(__ubuf__ uint32_t* idx0)
{
    __ubuf__ uint64_t* p64 = reinterpret_cast<__ubuf__ uint64_t*>(idx0);
    for (int32_t i = 0; i < 32; ++i) {
        uint64_t lo = static_cast<uint64_t>(i * 2);
        p64[i] = lo | ((lo + 1ULL) << 32);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    __ubuf__ int32_t* ip = reinterpret_cast<__ubuf__ int32_t*>(idx0);
    if constexpr (N >= 128) { vadds(ip + 64, ip, 64, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 256) { vadds(ip + 128, ip, 128, 2, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 512) { vadds(ip + 256, ip, 256, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 1024) { vadds(ip + 512, ip, 512, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 2048) { vadds(ip + 1024, ip, 1024, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
}

template <int32_t N>
__aicore__ inline void EcInitHalfIdx(__ubuf__ uint32_t* grpU32)
{
    __ubuf__ uint64_t* p64 = reinterpret_cast<__ubuf__ uint64_t*>(grpU32);
    for (int32_t i = 0; i < 32; ++i) {
        uint64_t v = static_cast<uint64_t>(i);
        p64[i] = v | (v << 32);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    __ubuf__ int32_t* ip = reinterpret_cast<__ubuf__ int32_t*>(grpU32);
    if constexpr (N >= 128) { vadds(ip + 64, ip, 32, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 256) { vadds(ip + 128, ip, 64, 2, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 512) { vadds(ip + 256, ip, 128, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 1024) { vadds(ip + 512, ip, 256, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 2048) { vadds(ip + 1024, ip, 512, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
}

template <int32_t N>
__aicore__ inline void EcInitNegIdxF(__ubuf__ float* negF)
{
    for (int32_t i = 0; i < 64; ++i) {
        negF[i] = -static_cast<float>(i);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
    float s64 = -64.0f;
    float s128 = -128.0f;
    float s256 = -256.0f;
    float s512 = -512.0f;
    float s1024 = -1024.0f;
    if constexpr (N >= 128) { vadds(negF + 64, negF, s64, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 256) { vadds(negF + 128, negF, s128, 2, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 512) { vadds(negF + 256, negF, s256, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 1024) { vadds(negF + 512, negF, s512, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
    if constexpr (N >= 2048) { vadds(negF + 1024, negF, s1024, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V); }
}

__aicore__ inline __ubuf__ float* EcSort4x512(
    __ubuf__ float* bufA, __ubuf__ float* bufB, __ubuf__ float* scores, __ubuf__ uint32_t* idx)
{
    vbitsort(bufA, scores, idx, 64);
    pipe_barrier(PIPE_V);
    __ubuf__ float* a1[4] = {bufA, bufA + 64, bufA + 128, bufA + 192};
    vmrgsort4(bufB, a1, EcMrgLen(32, 32, 32, 32), EcMrgCfg(16, 0xF));
    pipe_barrier(PIPE_V);
    __ubuf__ float* a2[4] = {bufB, bufB + 256, bufB + 512, bufB + 768};
    vmrgsort4(bufA, a2, EcMrgLen(128, 128, 128, 128), EcMrgCfg(4, 0xF));
    pipe_barrier(PIPE_V);
    return bufA;
}

__aicore__ inline int32_t EcCompactCnt(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* mask, int32_t count)
{
    EcMaskCount(count);
    vreducev2(dst, src, mask, 1, 1, 0, 8, 8);
    int32_t c = static_cast<int32_t>(get_rsvd_cnt());
    EcMaskNormAll();
    return c;
}

template <int32_t N>
__aicore__ inline void EcInitHalfFromIdx0(__ubuf__ uint32_t* grpU32, __ubuf__ uint32_t* idx0)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    vshr(grpU32, idx0, 1u, kRep, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
}

template <int32_t N>
__aicore__ inline __ubuf__ float* EcMergePass1(
    __ubuf__ float* bufA, __ubuf__ float* bufB, uint8_t rep4, bool pairOnly)
{
    __ubuf__ float* a1[4] = {bufA, bufA + 64, bufA + 128, bufA + 192};
    if (pairOnly) {
        a1[2] = bufA;
        a1[3] = bufA;
        vmrgsort4(bufB, a1, EcMrgLen(32, 32, 0, 0), EcMrgCfg(1, 0x3));
    } else {
        vmrgsort4(bufB, a1, EcMrgLen(32, 32, 32, 32), EcMrgCfg(rep4, 0xF));
    }
    pipe_barrier(PIPE_V);
    return bufB;
}

template <int32_t N>
__aicore__ inline __ubuf__ float* EcSort(
    __ubuf__ float* bufA, __ubuf__ float* bufB, __ubuf__ float* scores, __ubuf__ uint32_t* idx)
{
    vbitsort(bufA, scores, idx, static_cast<uint8_t>(N >> 5));
    pipe_barrier(PIPE_V);
    if constexpr (N == 32) {
        return bufA;
    } else if constexpr (N == 64) {
        return EcMergePass1<N>(bufA, bufB, 1, true);
    } else if constexpr (N == 128) {
        return EcMergePass1<N>(bufA, bufB, 1, false);
    } else if constexpr (N == 256) {
        EcMergePass1<N>(bufA, bufB, 2, false);
        __ubuf__ float* a2[4] = {bufB, bufB + 256, bufB, bufB};
        vmrgsort4(bufA, a2, EcMrgLen(128, 128, 0, 0), EcMrgCfg(1, 0x3));
        pipe_barrier(PIPE_V);
        return bufA;
    } else if constexpr (N == 512) {
        EcMergePass1<N>(bufA, bufB, 4, false);
        __ubuf__ float* a2[4] = {bufB, bufB + 256, bufB + 512, bufB + 768};
        vmrgsort4(bufA, a2, EcMrgLen(128, 128, 128, 128), EcMrgCfg(1, 0xF));
        pipe_barrier(PIPE_V);
        return bufA;
    } else if constexpr (N == 1024) {
        EcMergePass1<N>(bufA, bufB, 8, false);
        __ubuf__ float* a2[4] = {bufB, bufB + 256, bufB + 512, bufB + 768};
        vmrgsort4(bufA, a2, EcMrgLen(128, 128, 128, 128), EcMrgCfg(2, 0xF));
        pipe_barrier(PIPE_V);
        __ubuf__ float* a3[4] = {bufA, bufA + 1024, bufA, bufA};
        vmrgsort4(bufB, a3, EcMrgLen(512, 512, 0, 0), EcMrgCfg(1, 0x3));
        pipe_barrier(PIPE_V);
        return bufB;
    } else {
        EcMergePass1<N>(bufA, bufB, 16, false);
        __ubuf__ float* a2[4] = {bufB, bufB + 256, bufB + 512, bufB + 768};
        vmrgsort4(bufA, a2, EcMrgLen(128, 128, 128, 128), EcMrgCfg(4, 0xF));
        pipe_barrier(PIPE_V);
        __ubuf__ float* a3[4] = {bufA, bufA + 1024, bufA + 2048, bufA + 3072};
        vmrgsort4(bufB, a3, EcMrgLen(512, 512, 512, 512), EcMrgCfg(1, 0xF));
        pipe_barrier(PIPE_V);
        return bufB;
    }
}

template <int32_t N>
__aicore__ inline void EcExtractIdx(__ubuf__ uint32_t* dst, __ubuf__ float* props)
{
    __ubuf__ uint32_t* p32 = reinterpret_cast<__ubuf__ uint32_t*>(props);
    vreducev2(dst, p32, p32, static_cast<uint8_t>(N >> 5), 1, 2, 8, 0);
}

template <int32_t N>
__aicore__ inline void EcExtractVal(__ubuf__ float* dst, __ubuf__ float* props)
{
    __ubuf__ uint32_t* p32 = reinterpret_cast<__ubuf__ uint32_t*>(props);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(dst), p32, p32, static_cast<uint8_t>(N >> 5), 1, 1, 8, 0);
}

__aicore__ inline void EcCompactU32(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* src, __ubuf__ uint32_t* mask, int32_t count)
{
    EcMaskCount(count);
    vreducev2(dst, src, mask, 1, 1, 0, 8, 8);
    EcMaskNormAll();
}

__aicore__ inline void EcVaddN(__ubuf__ float* dst, __ubuf__ float* s0, __ubuf__ float* s1, int32_t count)
{
    if ((count & 63) == 0) {
        vadd(dst, s0, s1, static_cast<uint8_t>(count >> 6), 1, 1, 1, 8, 8, 8);
        return;
    }
    EcMaskCount(count);
    vadd(dst, s0, s1, 1, 1, 1, 1, 8, 8, 8);
    EcMaskNormAll();
}

__aicore__ inline void EcStoreInvSlice(
    __gm__ int32_t* inverse, int32_t lo, __ubuf__ uint32_t* invLoc, int32_t cnt)
{
    if ((cnt & 7) == 0) {
        copy_ubuf_to_gm(inverse + lo, reinterpret_cast<__ubuf__ int32_t*>(invLoc),
                        0, 1, static_cast<uint16_t>(cnt >> 3), 0, 0);
        return;
    }
    copy_ubuf_to_gm_align_b32(inverse + lo, reinterpret_cast<__ubuf__ int32_t*>(invLoc),
                              0, 1, static_cast<uint32_t>(cnt * 4), 0, 0, 0, 0);
}

template <int32_t N, bool LARGE_NODES>
__aicore__ inline void EcComputeScores(
    const EcBaseLayout& l, int32_t k, int32_t nodes, bool shiftNodes)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    vconv_s322f32(l.sf, l.s, kRep, 1, 1, 8, 8);
    vconv_s322f32(l.tf, l.t, kRep, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if constexpr (!LARGE_NODES) {
        float negNodes = -static_cast<float>(nodes);
        vmuls(l.sf, l.sf, negNodes, kRep, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        EcMaskCount(k);
        vsub(l.scores, l.sf, l.tf, 1, 1, 1, 1, 8, 8, 8);
        EcMaskNormAll();
    } else if (shiftNodes && nodes <= 4194304) {
        float negNm1 = -static_cast<float>(nodes - 1);
        float negInv = EcSafeNegInvF32(nodes);
        float negTwo = -2.0f;
        vadds(l.sf, l.sf, negNm1, kRep, 1, 1, 8, 8);
        EcMaskCount(k);
        vmuls(l.scores, l.tf, negInv, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(l.scores, l.sf, negTwo, 1, 1, 1, 8, 8);
        EcMaskNormAll();
    } else {
        float negTwo = -2.0f;
        float negInv = EcSafeNegInvF32(nodes);
        EcMaskCount(k);
        vmuls(l.scores, l.tf, negInv, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vaxpy(l.scores, l.sf, negTwo, 1, 1, 1, 8, 8);
        EcMaskNormAll();
    }
    pipe_barrier(PIPE_V);
}

template <int32_t N>
__aicore__ inline void EcPrepScorePadsAndIdx(const EcBaseLayout& l, bool withPad, bool withIdx4)
{
    static constexpr uint8_t kRep = static_cast<uint8_t>(N >> 6);
    if (withPad) {
        float posBig = 3.4e38f;
        EcMaskCount(8);
        vector_dup(l.scoresPad, posBig, 1, 1, 1, 8, 0);
        EcMaskNormAll();
    }
    float negBig = -3.4e38f;
    vector_dup(l.scores, negBig, kRep, 1, 1, 8, 0);
    EcInitIdx0<N>(l.idx0);
    if (withIdx4) {
        vmuls(reinterpret_cast<__ubuf__ int32_t*>(l.idx4),
              reinterpret_cast<__ubuf__ int32_t*>(l.idx0), 4, kRep, 1, 1, 8, 8);
    }
}

template <int32_t N>
__aicore__ inline void EcLoadSrcDstPair(
    const EcBaseLayout& l, __gm__ const int32_t* src, __gm__ const int32_t* dst, int32_t k, bool flipOrder)
{
    uint32_t kb = static_cast<uint32_t>(k * 4);
    if (flipOrder) {
        copy_gm_to_ubuf_align_b32(l.t, const_cast<__gm__ int32_t*>(dst), 0, 1, kb, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(l.s, const_cast<__gm__ int32_t*>(src), 0, 1, kb, 0, 0, 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(l.s, const_cast<__gm__ int32_t*>(src), 0, 1, kb, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(l.t, const_cast<__gm__ int32_t*>(dst), 0, 1, kb, 0, 0, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

#endif

}

#endif
