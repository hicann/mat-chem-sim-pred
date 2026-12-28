/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PEO_MICRO_HELPERS_H
#define PEO_MICRO_HELPERS_H

#ifndef PEO_OPP_BUILD

#include "peo_common.h"

namespace NsPeo {

__aicore__ inline void RunT1CopyAic(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
    const uint16_t nBlk = static_cast<uint16_t>(packed & 0xFFFFULL);
    const uint16_t maskBytes = static_cast<uint16_t>((packed >> 16U) & 0xFFFFULL);
#if PEO_IS_CUBE
    __cbuf__ uint32_t* cbZ = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    copy_gm_to_cbuf(cbZ, reinterpret_cast<__gm__ uint32_t*>(x), 0, 1U, nBlk, 0U, 0U, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if ((maskBytes & 31U) == 0U) {
        const uint16_t maskBlk = static_cast<uint16_t>(maskBytes >> 5U);
        __cbuf__ uint32_t* cbM = reinterpret_cast<__cbuf__ uint32_t*>(65536U);
        create_cbuf_matrix(cbM, (static_cast<int64_t>(maskBlk) << 16) | 1LL, 0x01010101U);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_cbuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(z), cbZ, 0, 1U, nBlk, 0U, 0U);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
        copy_cbuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(pad_mask), cbM, 0, 1U, maskBlk, 0U, 0U);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_cbuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(z), cbZ, 0, 1U, nBlk, 0U, 0U);
    }
#elif PEO_IS_VEC
    if ((maskBytes & 31U) != 0U) {
        __ubuf__ uint64_t* ubM = reinterpret_cast<__ubuf__ uint64_t*>(0U);
        ubM[0] = 0x0101010101010101ULL;
        ubM[1] = 0x0101010101010101ULL;
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(pad_mask),
                                 reinterpret_cast<__ubuf__ void*>(0U), 0, 1U, maskBytes, 0U, 0U, 0U, 0U);
    }
#else
    (void)x;
    (void)z;
    (void)pad_mask;
#endif
}

#if PEO_IS_CUBE
__aicore__ inline void RunPermAicPadZero(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
    const uint16_t L = static_cast<uint16_t>((packed >> 7U) & 0x3FFULL);
    const uint16_t nBlk = static_cast<uint16_t>((packed >> 25U) & 0xFFULL);
    __cbuf__ uint32_t* cbZ = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    copy_gm_to_cbuf_multi_nd2nz_b32s(cbZ, reinterpret_cast<__gm__ uint32_t*>(x),
                                     0, 1U, 1U, L, 0U, L, 1U, 1U, 0U);
    const uint16_t lBlk = static_cast<uint16_t>((L + 7U) >> 3U);
    if (nBlk > lBlk) {
        create_cbuf_matrix(cbZ + (static_cast<uint32_t>(lBlk) << 3U),
                           (static_cast<int64_t>(nBlk - lBlk) << 16) | 1LL, 0U);
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    AscendC::SetHF32Mode(false);
    set_nd_para(1ULL);
    set_quant_pre((1ULL << 46U) | 0x3f800000ULL);
    __ca__ uint32_t* l0aM = reinterpret_cast<__ca__ uint32_t*>(32768U);
    __cb__ uint32_t* l0bM = reinterpret_cast<__cb__ uint32_t*>(32768U);
    __cc__ float*    l0cM = reinterpret_cast<__cc__ float*>(65536U);
    create_ca_matrix(l0aM, (1LL << 16) | 1LL, 0U);
    create_cb_matrix(l0bM, (1LL << 16) | 1LL, 0U);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0cM, reinterpret_cast<__ca__ half*>(l0aM), reinterpret_cast<__cb__ half*>(l0bM), 1, 16, 16, 3, 0, 0, 1);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ int8_t*>(pad_mask), l0cM,
                         0, 1U, 1U, 1U, 16U, 3, QuantMode_t::QF322B8_PRE, 0, false, true);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_cbuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(z), cbZ, 0, 1U, nBlk, 0U, 0U);
}

__aicore__ inline void RunPermAicMatmul(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
    __cbuf__ float* cbA = reinterpret_cast<__cbuf__ float*>(0U);
    __cbuf__ float* cbB = reinterpret_cast<__cbuf__ float*>(4096U);
    const uint16_t M = static_cast<uint16_t>((packed >> 2U) & 0x1FULL);
    const uint16_t L = static_cast<uint16_t>((packed >> 7U) & 0x3FFULL);
    const uint16_t lUse = static_cast<uint16_t>((packed >> 17U) & 0xFFULL);
    const uint16_t PD = static_cast<uint16_t>((packed >> 25U) & 0xFFULL);
    const uint8_t kFracs = static_cast<uint8_t>((packed >> 33U) & 3ULL);
    const uint32_t slotIdx = static_cast<uint32_t>((packed >> 35U) & 0x3FULL);
    const uint16_t mByt = static_cast<uint16_t>((packed >> 41U) & 0xFFULL);
    copy_gm_to_cbuf_multi_nd2nz_b32s(cbA, reinterpret_cast<__gm__ float*>(x), 0, 1U, M, lUse, 0U, L, 16U, 1U, 0U);
    copy_gm_to_cbuf(cbB, const_cast<__gm__ float*>(&kPeoOvlp16Zn.entry[slotIdx].data[0]),
                    0, 1U, static_cast<uint16_t>(static_cast<uint16_t>(kFracs) << 4U), 0U, 0U, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    AscendC::SetHF32Mode(false);
    set_nd_para(1ULL);
    set_quant_pre((1ULL << 46U) | 0x3d800000ULL);
    __ca__ uint32_t* l0aM = reinterpret_cast<__ca__ uint32_t*>(32768U);
    __cb__ uint32_t* l0bM = reinterpret_cast<__cb__ uint32_t*>(32768U);
    __cc__ float*    l0cM = reinterpret_cast<__cc__ float*>(65536U);
    create_ca_matrix(l0aM, (1LL << 16) | 1LL, 0x3c003c00U);
    create_cb_matrix(l0bM, (1LL << 16) | 1LL, 0x3c003c00U);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    mad(l0cM, reinterpret_cast<__ca__ half*>(l0aM), reinterpret_cast<__cb__ half*>(l0bM), 1, 16, 16, 3, 0, 0, 1);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ int8_t*>(pad_mask), l0cM,
                         0, mByt, 1U, mByt, 16U, 3, QuantMode_t::QF322B8_PRE, 0, false, true);
    __ca__ float* l0a = reinterpret_cast<__ca__ float*>(0U);
    __cb__ float* l0b = reinterpret_cast<__cb__ float*>(0U);
    __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0U);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_ca(l0a, cbA, 0, kFracs, 1, 0, 0, 0, inc);
    load_cbuf_to_cb(l0b, cbB, 0, kFracs, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0c, l0a, l0b, 16, static_cast<uint16_t>(kFracs) << 3U, 16, 3, 0, 0, 1);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ float*>(z), l0c,
                         0, PD, M, PD, 16U, 3, QuantMode_t::NoQuant, 0, false, true);
}

__aicore__ inline void RunBulkCopyCoop2Cube(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint32_t blkIdx, uint32_t chunkElems, uint16_t maskBlk)
{
    const uint32_t c0 = (chunkElems >> 3U) & ~7U;
    const uint32_t c1 = (chunkElems >> 2U) & ~7U;
    const uint32_t c2 = ((chunkElems - c0 - c1) >> 1U) & ~7U;
    const uint32_t c3 = chunkElems - c0 - c1 - c2;
    const uint32_t o1 = c0;
    const uint32_t o2 = o1 + c1;
    const uint32_t o3 = o2 + c2;
    const uint64_t elemOff = static_cast<uint64_t>(blkIdx) * chunkElems;
    __gm__ uint32_t* gmX = reinterpret_cast<__gm__ uint32_t*>(x) + elemOff;
    __gm__ uint32_t* gmZ = reinterpret_cast<__gm__ uint32_t*>(z) + elemOff;
    __cbuf__ uint32_t* cb0 = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    __cbuf__ uint32_t* cb1 = reinterpret_cast<__cbuf__ uint32_t*>(static_cast<uintptr_t>(o1 << 2U));
    __cbuf__ uint32_t* cb2 = reinterpret_cast<__cbuf__ uint32_t*>(static_cast<uintptr_t>(o2 << 2U));
    __cbuf__ uint32_t* cb3 = reinterpret_cast<__cbuf__ uint32_t*>(static_cast<uintptr_t>(o3 << 2U));
    copy_gm_to_cbuf(cb0, gmX, 0, 1U, static_cast<uint16_t>(c0 >> 3U), 0U, 0U, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_gm_to_cbuf(cb1, gmX + o1, 0, 1U, static_cast<uint16_t>(c1 >> 3U), 0U, 0U, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_gm_to_cbuf(cb2, gmX + o2, 0, 1U, static_cast<uint16_t>(c2 >> 3U), 0U, 0U, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    copy_gm_to_cbuf(cb3, gmX + o3, 0, 1U, static_cast<uint16_t>(c3 >> 3U), 0U, 0U, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_cbuf_to_gm(gmZ, cb0, 0, 1U, static_cast<uint16_t>(c0 >> 3U), 0U, 0U);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_cbuf_to_gm(gmZ + o1, cb1, 0, 1U, static_cast<uint16_t>(c1 >> 3U), 0U, 0U);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    copy_cbuf_to_gm(gmZ + o2, cb2, 0, 1U, static_cast<uint16_t>(c2 >> 3U), 0U, 0U);
    if (blkIdx == 0U) {
        __cbuf__ uint32_t* cbM = reinterpret_cast<__cbuf__ uint32_t*>(65536U);
        create_cbuf_matrix(cbM, (static_cast<int64_t>(maskBlk) << 16) | 1LL, 0x01010101U);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
        copy_cbuf_to_gm(gmZ + o3, cb3, 0, 1U, static_cast<uint16_t>(c3 >> 3U), 0U, 0U);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        copy_cbuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(pad_mask), cbM, 0, 1U, maskBlk, 0U, 0U);
    } else {
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
        copy_cbuf_to_gm(gmZ + o3, cb3, 0, 1U, static_cast<uint16_t>(c3 >> 3U), 0U, 0U);
    }
}
#endif

#if PEO_IS_VEC
__aicore__ inline void RunBulkCopyCoop2Vec(
    GM_ADDR x, GM_ADDR z, uint32_t blkIdx, uint32_t chunkElems, uint32_t halfElems)
{
    const uint32_t c0 = (chunkElems >> 3U) & ~7U;
    const uint32_t c1 = (chunkElems >> 2U) & ~7U;
    const uint32_t c2 = ((chunkElems - c0 - c1) >> 1U) & ~7U;
    const uint32_t c3 = chunkElems - c0 - c1 - c2;
    const uint32_t o1 = c0;
    const uint32_t o2 = o1 + c1;
    const uint32_t o3 = o2 + c2;
    const uint64_t elemOff = static_cast<uint64_t>(halfElems) + static_cast<uint64_t>(blkIdx) * chunkElems;
    __gm__ uint32_t* gmX = reinterpret_cast<__gm__ uint32_t*>(x) + elemOff;
    __gm__ uint32_t* gmZ = reinterpret_cast<__gm__ uint32_t*>(z) + elemOff;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0U), gmX, 0, 1U, static_cast<uint16_t>(c0 >> 3U), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(o1 << 2U)),
                    gmX + o1, 0, 1U, static_cast<uint16_t>(c1 >> 3U), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(o2 << 2U)),
                    gmX + o2, 0, 1U, static_cast<uint16_t>(c2 >> 3U), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(o3 << 2U)),
                    gmX + o3, 0, 1U, static_cast<uint16_t>(c3 >> 3U), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(gmZ, reinterpret_cast<__ubuf__ void*>(0U), 0, 1U, static_cast<uint16_t>(c0 >> 3U), 0U, 0U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
    copy_ubuf_to_gm(gmZ + o1, reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(o1 << 2U)),
                    0, 1U, static_cast<uint16_t>(c1 >> 3U), 0U, 0U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID2);
    copy_ubuf_to_gm(gmZ + o2, reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(o2 << 2U)),
                    0, 1U, static_cast<uint16_t>(c2 >> 3U), 0U, 0U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID3);
    copy_ubuf_to_gm(gmZ + o3, reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(o3 << 2U)),
                    0, 1U, static_cast<uint16_t>(c3 >> 3U), 0U, 0U);
}

__aicore__ inline uint64_t D8s1PackVaLoWord(uint32_t base, uint32_t gR, uint32_t nG, uint32_t& r0, uint32_t& c0)
{
    uint64_t w0 = 0ULL;
    for (uint32_t i = 0U; i < 4U; ++i) {
        const uint32_t g = base + i;
        uint32_t v = 16U;
        if (g < nG) {
            v = 16U + g + r0;
            if (++c0 == gR) {
                c0 = 0U;
                ++r0;
            }
        }
        w0 |= static_cast<uint64_t>(v) << (i << 4U);
    }
    return w0;
}

__aicore__ inline void D8s1BuildVaLo(__ubuf__ uint64_t* vaU64, uint32_t gR, uint32_t nG)
{
    constexpr uint64_t kS4 = 0x0004000400040004ULL;
    uint64_t c4 = 0x0033003200310030ULL;
    vaU64[4] = c4;
    c4 += kS4;
    vaU64[5] = c4;
    c4 += kS4;
    vaU64[6] = c4;
    c4 += kS4;
    vaU64[7] = c4;
    uint32_t r0 = 0U;
    uint32_t c0 = 0U;
    #pragma unroll 1
    for (uint32_t q = 0U; q < 4U; ++q) {
        vaU64[q] = D8s1PackVaLoWord(q << 2U, gR, nG, r0, c0);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    vld_va_reg(VA0, vaU64,      L128);
    vld_va_reg(VA1, vaU64,      H128);
    vld_va_reg(VA2, vaU64 + 4U, L128);
    vld_va_reg(VA3, vaU64 + 4U, H128);
}

__aicore__ inline uint32_t D8s1NextDst(uint32_t g, uint32_t k, uint32_t nG, uint32_t gR, uint32_t& r, uint32_t& c)
{
    uint32_t v = 1280U + (k << 3U);
    if (g < nG) {
        v = 272U + (g << 3U) + r;
        if (++c == gR) {
            c = 0U;
            ++r;
        }
    }
    return v;
}

__aicore__ inline void D8s1BuildVaHi(__ubuf__ uint64_t* vaU64, uint32_t gR, uint32_t nG)
{
    const uint64_t c8 = 0x0076007400720070ULL;
    vaU64[8]  = c8;
    vaU64[9]  = c8 + 0x0008000800080008ULL;
    vaU64[10] = c8 + 0x0001000100010001ULL;
    vaU64[11] = c8 + 0x0009000900090009ULL;
    uint32_t rLo = 0U;
    uint32_t cLo = 0U;
    uint32_t rHi = 0U;
    uint32_t cHi = 8U;
    while (cHi >= gR) {
        cHi -= gR;
        ++rHi;
    }
    #pragma unroll 1
    for (uint32_t q = 0U; q < 4U; ++q) {
        const uint32_t g0 = q << 1U;
        const uint32_t k0 = q << 2U;
        const uint32_t v0 = D8s1NextDst(g0, k0, nG, gR, rLo, cLo);
        const uint32_t v1 = D8s1NextDst(g0 + 8U, k0 + 1U, nG, gR, rHi, cHi);
        const uint32_t v2 = D8s1NextDst(g0 + 1U, k0 + 2U, nG, gR, rLo, cLo);
        const uint32_t v3 = D8s1NextDst(g0 + 9U, k0 + 3U, nG, gR, rHi, cHi);
        vaU64[12U + q] = static_cast<uint64_t>(v0) | (static_cast<uint64_t>(v1) << 16U) |
                         (static_cast<uint64_t>(v2) << 32U) | (static_cast<uint64_t>(v3) << 48U);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    vld_va_reg(VA4, vaU64 + 8U,  L128);
    vld_va_reg(VA5, vaU64 + 8U,  H128);
    vld_va_reg(VA6, vaU64 + 12U, L128);
    vld_va_reg(VA7, vaU64 + 12U, H128);
}

__aicore__ inline void RunT1D8s1Vec(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
    constexpr uint32_t kRawBlk = 16U;
    constexpr uint32_t kTBlk = 48U;
    constexpr uint32_t kToutBlk = 112U;
    constexpr uint32_t kOutBlk = 272U;
    constexpr uint32_t kMskOff = 48128U;
    const uint16_t inBlk = static_cast<uint16_t>((packed >> 32U) & 0xFFFFULL);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kRawBlk << 5U),
                    reinterpret_cast<__gm__ void*>(x), 0, 1U, inBlk, 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    const uint32_t totalMask = static_cast<uint32_t>((packed >> 24U) & 0xFFULL);
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(kMskOff), static_cast<uint16_t>(0x0101U), 1U, 1U, 1U, 8U, 8U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(pad_mask),
                             reinterpret_cast<__ubuf__ void*>(kMskOff), 0, 1U, totalMask, 0U, 0U, 0U, 0U);
    const uint32_t M = static_cast<uint32_t>(packed & 0xFFULL);
    const uint32_t lBlk = static_cast<uint32_t>((packed >> 8U) & 0xFFULL);
    const uint32_t P = static_cast<uint32_t>((packed >> 16U) & 0xFFULL);
    const uint16_t outBlkCnt = static_cast<uint16_t>(packed >> 48U);
    __ubuf__ uint64_t* vaU64 = reinterpret_cast<__ubuf__ uint64_t*>(0U);
    D8s1BuildVaLo(vaU64, lBlk - 1U, M * (lBlk - 1U));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    scatter_vnchwconv_b32(VA2, VA0, 2U, 16U, 1U);
    AscendC::PipeBarrier<PIPE_V>();
    __ubuf__ int32_t* pT = reinterpret_cast<__ubuf__ int32_t*>(kTBlk << 5U);
    __ubuf__ int32_t* pTout = reinterpret_cast<__ubuf__ int32_t*>(kToutBlk << 5U);
    vadds(pTout, pT, 0, 8U, 1U, 1U, 16U, 2U);
    vadds(pTout + 64U, pT + 64U, 0, 8U, 1U, 1U, 16U, 2U);
    D8s1BuildVaHi(vaU64, lBlk - 1U, M * (lBlk - 1U));
    AscendC::PipeBarrier<PIPE_V>();
    scatter_vnchwconv_b32(VA6, VA4, 8U, 1U, 16U);
    __ubuf__ int32_t* pIn = reinterpret_cast<__ubuf__ int32_t*>(kRawBlk << 5U);
    __ubuf__ int32_t* pOut = reinterpret_cast<__ubuf__ int32_t*>(kOutBlk << 5U);
    set_vector_mask(0ULL, 0xFFULL);
    vadds(pOut + ((P - 1U) << 3U), pIn + ((lBlk - 1U) << 3U), 0, static_cast<uint8_t>(M),
          1U, 1U, static_cast<uint8_t>(P), static_cast<uint8_t>(lBlk));
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(z),
                    reinterpret_cast<__ubuf__ void*>(kOutBlk << 5U), 0, 1U, outBlkCnt, 0U, 0U);
}

__aicore__ inline void BuildPd64Idx(uint32_t idxOff, uint32_t M, uint32_t L, uint32_t P, uint32_t D, uint32_t S)
{
    __ubuf__ uint64_t* rawU64 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(idxOff));
    __ubuf__ int32_t* rawI32 = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(idxOff));
    const uint64_t sStep64 = (static_cast<uint64_t>(S) << 2U) | (static_cast<uint64_t>(S) << 34U);
    uint64_t pBase64 = (4ULL << 32U);
    #pragma unroll 1
    for (uint32_t p = 0U; p < P; ++p) {
        uint64_t dCur = pBase64;
        for (uint32_t d = 0U; d < D; d += 2U) {
            *rawU64++ = dCur;
            dCur += 0x0000000800000008ULL;
        }
        pBase64 += sStep64;
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID1);
    const uint32_t PD = P * D;
    if (M > 1U) {
        set_vector_mask(0ULL, (PD == 64U) ? ~0ULL : ((1ULL << PD) - 1ULL));
        #pragma unroll 1
        for (uint32_t r = 1U; r < M; ++r) {
            vadds(rawI32 + r * PD, rawI32, static_cast<int32_t>(r * (L << 2U)), 1U, 1U, 1U, 8U, 8U);
        }
        set_vector_mask(~0ULL, ~0ULL);
        AscendC::PipeBarrier<PIPE_V>();
    }
}

__aicore__ inline void RunT1OvlpPd64Vec(GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
    const uint32_t M = static_cast<uint32_t>(packed & 0xFFULL);
    const uint32_t L = static_cast<uint32_t>((packed >> 8U) & 0xFFULL);
    const uint32_t P = static_cast<uint32_t>((packed >> 16U) & 0xFFULL);
    const uint32_t D = static_cast<uint32_t>((packed >> 24U) & 0xFFULL);
    const uint32_t S = static_cast<uint32_t>((packed >> 32U) & 0xFFULL);
    const uint32_t PD = P * D;
    constexpr uint32_t kOutOff = 4096U;
    constexpr uint32_t kIdxOff = 8448U;
    constexpr uint32_t kMskOff = 14336U;
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(0U),
                              reinterpret_cast<__gm__ void*>(x), 0, 1U, (M * L) << 2U, 0U, 0U, 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vector_dup(reinterpret_cast<__ubuf__ uint16_t*>(kMskOff), static_cast<uint16_t>(0x0101U), 1U, 1U, 1U, 8U, 8U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID3);
    copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(pad_mask),
                             reinterpret_cast<__ubuf__ void*>(kMskOff), 0, 1U, M * P, 0U, 0U, 0U, 0U);
    BuildPd64Idx(kIdxOff, M, L, P, D, S);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawGatherU32(kOutOff, 0U, kIdxOff, M * PD);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID2);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(z),
                    reinterpret_cast<__ubuf__ void*>(kOutOff), 0, 1U, static_cast<uint16_t>((M * PD) >> 3U), 0U, 0U);
}
#endif

}  // namespace NsPeo

#endif  // PEO_OPP_BUILD

#endif  // PEO_MICRO_HELPERS_H
