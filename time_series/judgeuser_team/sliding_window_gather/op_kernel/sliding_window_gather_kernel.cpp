/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "kernel_operator.h"

#ifndef SWG_OPP_BUILD
#include "acl/acl.h"
#include "swg_common_types.h"
#endif

#include "swg_fallback.h"
#include "swg_d1_helpers.h"

#if !defined(ASCENDC_CPU_DEBUG) || (ASCENDC_CPU_DEBUG == 0)
#define SWG_ALN_64 __attribute__((aligned(64)))
#define SWG_ALN_512 __attribute__((aligned(512)))
#define SWG_ALN_2048 __attribute__((aligned(2048)))
#else
#define SWG_ALN_64
#define SWG_ALN_512
#define SWG_ALN_2048
#endif

namespace NsSwgConst {
struct Arange64Table {
    int32_t data[64];
};
constexpr Arange64Table MakeArange64()
{
    Arange64Table t{};
    for (int32_t i = 0; i < 64; ++i) {
        t.data[i] = i;
    }
    return t;
}
}  // namespace NsSwgConst

#if defined(__DAV_C220_CUBE__)
__gm__ __attribute__((aligned(512))) static const NsSwgConst::Arange64Table kSwgArange64 =
    NsSwgConst::MakeArange64();
#endif

#ifndef SWG_OPP_BUILD
namespace NsSwgDispatch {

struct SwgPlan {
    uint32_t uC;
    uint32_t uP;
    uint32_t uWin;
    uint32_t uStride;
    uint32_t uDil;
    uint32_t hwCores;
    uint32_t maxCoresSafe;
    uint64_t totalPI;
    uint64_t totalOut;
    uint64_t usedRows;
    uint64_t usedXBytes;
    uint64_t outBytes;
    uint64_t idxBytes;
    uint64_t winElems;
    uint64_t strideElems;
    bool xAln32;
    bool outAln32;
    bool idxAln32;
    bool isTiny;
};

static inline uint32_t TuneWarmBlocks(uint32_t blk, uint32_t cap, uint64_t ioB)
{
    constexpr uint64_t kWarmL2Limit = 64ULL << 20;
    if (blk > cap) {
        blk = cap;
    }
    if (blk <= 1U || ioB > kWarmL2Limit) {
        return (blk < 1U) ? 1U : blk;
    }
    if (blk > 6U && (blk & 1U) != 0U) {
        blk = (blk + 1U <= cap) ? (blk + 1U) : (blk - 1U);
    }
    return blk;
}

}  // namespace NsSwgDispatch

__global__ __vector__ SWG_ALN_2048 void swg_contig_1d_stream_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t baseBlk, uint32_t remBlk)
{
    const uint32_t rawB = static_cast<uint32_t>(get_block_idx());
    if ((rawB & 1U) != 0U) {
        return;
    }
    const uint32_t b = rawB >> 1U;
    const uint32_t myBlk = baseBlk + (b < remBlk ? 1U : 0U);
    const uint32_t piStart = (b * baseBlk + (b < remBlk ? b : remBlk)) << 6U;
    const uint32_t myPI = myBlk << 6U;
    const uint16_t myBlk32 = static_cast<uint16_t>(myPI >> 3U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0U),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint32_t*>(x) + piStart),
                    0, 1U, myBlk32, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    constexpr uint32_t kIdxOff = 64000U;
    NsSlidingWindowGather::SeedSeq8U64(kIdxOff, static_cast<int32_t>(piStart), 1);
    set_mask_norm();
    NsSlidingWindowGather::ExpandArange64(kIdxOff, 512U, true);
    __ubuf__ int32_t* ip = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kIdxOff));
    for (uint32_t k = 64U; k < 512U; k += 64U) {
        vadds(ip + k, ip, static_cast<int32_t>(k), 1U, 1U, 1U, 8U, 8U);
    }
    pipe_barrier(PIPE_V);
    for (uint32_t off = 512U; off < myPI; off += 512U) {
        vadds(ip + off, ip, static_cast<int32_t>(off), 8U, 1U, 1U, 8U, 8U);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(index) + piStart),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kIdxOff)), 0, 1U, myBlk32, 0U, 0U);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint32_t*>(out) + piStart),
                    reinterpret_cast<__ubuf__ void*>(0U), 0, 1U, myBlk32, 0U, 0U);
}

__global__ __vector__ SWG_ALN_512 void swg_d1_small_slab_2ph_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t strideBlk, uint32_t myP)
{
    const uint32_t rawB = static_cast<uint32_t>(get_block_idx());
    if ((rawB & 1U) != 0U) {
        return;
    }
    const uint32_t pStart = (rawB >> 1U) * myP;
    const uint32_t strideBytes = strideBlk << 5U;
    const uint32_t xOff = pStart * strideBytes;
    __gm__ uint8_t* gmOut = reinterpret_cast<__gm__ uint8_t*>(out) + (xOff << 1U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0U),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint8_t*>(x) + xOff),
                    0, 1U, static_cast<uint16_t>((myP + 1U) * strideBlk), 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    NsSlidingWindowGather::EmitSmallSlabIdx(
        reinterpret_cast<__gm__ int32_t*>(index) + (pStart << 6U), 32768U,
        static_cast<int32_t>(pStart << 5U), myP, 32);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    const uint16_t winBlk = static_cast<uint16_t>(strideBlk << 1U);
    __ubuf__ uint8_t* ubPtr = reinterpret_cast<__ubuf__ uint8_t*>(0U);
    for (uint32_t w = 0U; w < myP; ++w) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmOut), reinterpret_cast<__ubuf__ void*>(ubPtr),
                        0, 1U, winBlk, 0U, 0U);
        gmOut += strideBytes << 1U;
        ubPtr += strideBytes;
    }
}

__global__ __schedmode__(1) __mix__(1, 1) SWG_ALN_512 void swg_tiny_contig_dma_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t totalOut, uint32_t totalPI)
{
#if defined(__DAV_C220_CUBE__)
    __cbuf__ uint32_t* cbX = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    __cbuf__ int32_t* cbIdx = reinterpret_cast<__cbuf__ int32_t*>(8192U);
    const uint16_t outBlk = static_cast<uint16_t>(totalOut >> 3U);
    const uint16_t idxBlk = static_cast<uint16_t>(totalPI >> 3U);
    copy_gm_to_cbuf(cbX, reinterpret_cast<__gm__ uint32_t*>(x), 0, 1U, outBlk, 0U, 0U, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_gm_to_cbuf(cbIdx, const_cast<__gm__ int32_t*>(&kSwgArange64.data[0]), 0, 1U, idxBlk, 0U, 0U, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_cbuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(out), cbX, 0, 1U, outBlk, 0U, 0U);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_cbuf_to_gm(reinterpret_cast<__gm__ int32_t*>(index), cbIdx, 0, 1U, idxBlk, 0U, 0U);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) SWG_ALN_512 void swg_tiny_contig_coex_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t packed)
{
#if defined(__DAV_C220_CUBE__)
    const uint16_t outBlks = static_cast<uint16_t>((packed >> 8U) >> 3U);
    __cbuf__ uint32_t* cb = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    copy_gm_to_cbuf(cb, reinterpret_cast<__gm__ uint32_t*>(x), 0, 1U, outBlks, 0U, 0U, PAD_NONE);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_cbuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(out), cb, 0, 1U, outBlks, 0U, 0U);
#elif defined(__DAV_C220_VEC__)
    const uint32_t totalPI = packed & 0x7FU;
    __ubuf__ int32_t* ubIdx32 = reinterpret_cast<__ubuf__ int32_t*>(0U);
    __ubuf__ uint64_t* ubIdx64 = reinterpret_cast<__ubuf__ uint64_t*>(0U);
    for (uint32_t k = 0U; k < ((totalPI > 8U) ? 8U : 4U); ++k) {
        ubIdx64[k] = static_cast<uint64_t>(k * 2U) | (static_cast<uint64_t>(k * 2U + 1U) << 32U);
    }
    if (totalPI <= 20U) {
        for (uint32_t k = 8U; k < ((totalPI + 1U) >> 1U); ++k) {
            ubIdx64[k] = static_cast<uint64_t>(k * 2U) | (static_cast<uint64_t>(k * 2U + 1U) << 32U);
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    } else {
        set_flag(PIPE_S, PIPE_V, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID0);
        set_mask_norm();
        set_vector_mask(0ULL, 0xFFFFULL);
        vadds(ubIdx32 + 16, ubIdx32, 16, 1U, 1U, 1U, 8U, 8U);
        if (totalPI > 32U) {
            vadds(ubIdx32 + 32, ubIdx32, 32, 1U, 1U, 1U, 8U, 8U);
            vadds(ubIdx32 + 48, ubIdx32, 48, 1U, 1U, 1U, 8U, 8U);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    }
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(index), ubIdx32, 0, 1U, totalPI << 2U, 0U, 0U, 0U, 0U);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) SWG_ALN_512 void swg_tiny_contig_unalign_coex_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t totalOut, uint32_t totalPI)
{
#if defined(__DAV_C220_CUBE__)
    (void)out; (void)index; (void)totalPI;
    const uint16_t blks = static_cast<uint16_t>(totalOut >> 3U);
    if (blks > 0U) {
        copy_gm_to_cbuf(reinterpret_cast<__cbuf__ uint32_t*>(0U),
                        reinterpret_cast<__gm__ uint32_t*>(x), 0, 1U, blks, 0U, 0U, PAD_NONE);
    }
#elif defined(__DAV_C220_VEC__)
    __ubuf__ uint32_t* ubX = reinterpret_cast<__ubuf__ uint32_t*>(512U);
    copy_gm_to_ubuf_align_b32(ubX, reinterpret_cast<__gm__ uint32_t*>(x), 0, 1U, totalOut << 2U, 0U, 0U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    __ubuf__ uint64_t* ubIdx64 = reinterpret_cast<__ubuf__ uint64_t*>(0U);
    const uint32_t nPairs = (totalPI + 1U) >> 1U;
    #pragma unroll 1
    for (uint32_t k = 0U; k < nPairs; ++k) {
        const uint32_t v = k << 1U;
        ubIdx64[k] = static_cast<uint64_t>(v) | (static_cast<uint64_t>(v + 1U) << 32U);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(index),
                              reinterpret_cast<__ubuf__ int32_t*>(0U), 0, 1U, totalPI << 2U, 0U, 0U, 0U, 0U);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(out), ubX, 0, 1U, totalOut << 2U, 0U, 0U, 0U, 0U);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) SWG_ALN_512 void swg_tiny_sro_p1w3_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t dilation)
{
#if defined(__DAV_C220_CUBE__)
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(x), 0);
    __gm__ const uint32_t* gx = reinterpret_cast<__gm__ const uint32_t*>(x);
    const uint32_t d2 = dilation << 1U;
    const uint32_t x0 = gx[0];
    const uint32_t x1 = gx[dilation];
    const uint32_t x2 = gx[d2];
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(out), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(index), 0);
    __gm__ uint32_t* go = reinterpret_cast<__gm__ uint32_t*>(out);
    __gm__ uint32_t* gi = reinterpret_cast<__gm__ uint32_t*>(index);
    go[0] = x0; go[1] = x1; go[2] = x2;
    gi[0] = 0U; gi[1] = dilation; gi[2] = d2;
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) SWG_ALN_512 void swg_tiny_halfovlp_coex_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t P, uint32_t stride)
{
#if defined(__DAV_C220_CUBE__)
    __cbuf__ uint32_t* cbX = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    const uint16_t nEven = static_cast<uint16_t>((P + 1U) >> 1U);
    const uint16_t nOdd = static_cast<uint16_t>(P >> 1U);
    copy_gm_to_cbuf(cbX, reinterpret_cast<__gm__ uint32_t*>(x), 0, nEven, 1U, 0U, 1U, PAD_NONE);
    if (nOdd > 0U) {
        copy_gm_to_cbuf(cbX + 8U, reinterpret_cast<__gm__ uint32_t*>(x) + 4U, 0, nOdd, 1U, 0U, 1U, PAD_NONE);
    }
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_cbuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(out), cbX, 0, 1U, static_cast<uint16_t>(P), 0U, 0U);
#elif defined(__DAV_C220_VEC__)
    __ubuf__ uint64_t* idx64 = reinterpret_cast<__ubuf__ uint64_t*>(0U);
    const int32_t step2 = static_cast<int32_t>(stride << 1U);
    idx64[0] = 0ULL | (1ULL << 32U);
    idx64[1] = 2ULL | (3ULL << 32U);
    idx64[2] = static_cast<uint64_t>(stride) | (static_cast<uint64_t>(stride + 1U) << 32U);
    idx64[3] = static_cast<uint64_t>(stride + 2U) | (static_cast<uint64_t>(stride + 3U) << 32U);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    __ubuf__ int32_t* ip = reinterpret_cast<__ubuf__ int32_t*>(0U);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    for (int32_t g = 1; g < 8; ++g) {
        vadds(ip + g * 8, ip, step2 * g, 1U, 1U, 1U, 8U, 8U);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(index), reinterpret_cast<__ubuf__ void*>(0U),
                              0, 1U, P << 4U, 0U, 0U, 0U, 0U);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) SWG_ALN_512 void swg_tiny_strided_mix2_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t stride, uint32_t baseP, uint32_t remP)
{
#if defined(__DAV_C220_VEC__)
    const uint32_t cid = static_cast<uint32_t>(get_block_idx());
    const uint32_t myP = baseP + (cid < remP ? 1U : 0U);
    const uint32_t pStart = cid * baseP + (cid < remP ? cid : remP);
    const uint16_t strideBlk = static_cast<uint16_t>(stride >> 3U);
    const uint16_t usedBlk = static_cast<uint16_t>((myP - 1U) * strideBlk + 1U);
    constexpr uint32_t kIdxOff = 2304U;
    constexpr uint32_t kOutOff = 3840U;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0U),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint32_t*>(x) + pStart * stride),
                    0, 1U, usedBlk, 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    NsSlidingWindowGather::SeedSeq8U64(kIdxOff, static_cast<int32_t>(pStart * stride), 1);
    __ubuf__ int32_t* ip = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kIdxOff));
    const int32_t s1 = static_cast<int32_t>(stride);
    set_mask_norm();
    set_vector_mask(0ULL, 0xFFULL);
    for (int32_t g = 1; g < 8; ++g) {
        vadds(ip + g * 8, ip, s1 * g, 1U, 1U, 1U, 8U, 8U);
    }
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::PipeBarrier<PIPE_V>();
    vadds(ip + 64, ip, s1 << 3U, 1U, 1U, 1U, 8U, 8U);
    vadds(ip + 128, ip, s1 << 4U, 1U, 1U, 1U, 8U, 8U);
    vadds(ip + 192, ip, s1 * 24, 1U, 1U, 1U, 8U, 8U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(index) + (pStart << 3U)),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kIdxOff)),
                    0, 1U, static_cast<uint16_t>(myP), 0U, 0U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vadds(reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kOutOff)),
          reinterpret_cast<__ubuf__ int32_t*>(0U),
          0, static_cast<uint8_t>((myP + 7U) >> 3U), 1U, strideBlk, 8U, static_cast<uint16_t>(strideBlk << 3U));
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint32_t*>(out) + (pStart << 3U)),
                    reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kOutOff)),
                    0, 1U, static_cast<uint16_t>(myP), 0U, 0U);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) SWG_ALN_64 void swg_tiny_gather64_c1_gen_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t P, uint32_t win, uint32_t stride,
    uint32_t dilation, uint32_t usedElems)
{
#if defined(__DAV_C220_VEC__)
    constexpr uint32_t kOffOff = 8448U;
    constexpr uint32_t kOutOff = 8960U;
    constexpr uint32_t kIdxOff = 9216U;
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(0U), reinterpret_cast<__gm__ void*>(x),
                              0, 1U, usedElems << 2U, 0U, 0U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    __ubuf__ int32_t* ui = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kIdxOff));
    __ubuf__ uint32_t* uoff = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(kOffOff));
    uint32_t pos = 0U;
    uint32_t rowBase = 0U;
    #pragma unroll 1
    for (uint32_t p = 0U; p < P; ++p) {
        for (uint32_t i = 0U; i < win; ++i) {
            const uint32_t r = rowBase + i * dilation;
            ui[pos] = static_cast<int32_t>(r);
            uoff[pos++] = r << 2U;
        }
        rowBase += stride;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    NsSlidingWindowGather::TinyVgatherAndStore(out, index, kIdxOff, kOffOff, kOutOff, 0U, P * win);
#endif
}

__global__ __vector__ SWG_ALN_512 void swg_tiny_gather_slim_vec_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint64_t packed)
{
    const uint32_t P = static_cast<uint32_t>(packed & 0xFFFFULL);
    const uint32_t win = static_cast<uint32_t>((packed >> 16U) & 0xFFFFULL);
    const uint32_t stride = static_cast<uint32_t>((packed >> 32U) & 0xFFFFULL);
    const uint32_t dilation = static_cast<uint32_t>((packed >> 48U) & 0xFFFFULL);
    const uint32_t totalPI = P * win;
    const uint32_t usedElems = (P - 1U) * stride + (win - 1U) * dilation + 1U;
    constexpr uint32_t kUbOffByte = 512U;
    constexpr uint32_t kUbOutByte = 1024U;
    constexpr uint32_t kUbXByte = 1536U;
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ uint32_t*>(kUbXByte),
                              reinterpret_cast<__gm__ uint32_t*>(x), 0, 1U, usedElems << 2U, 0, 0, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    __ubuf__ uint64_t* ubIdx64 = reinterpret_cast<__ubuf__ uint64_t*>(0U);
    uint32_t ii = 0U;
    uint32_t baseVal = 0U;
    uint32_t val = 0U;
    #pragma unroll 1
    for (uint32_t k = 0U; k < ((totalPI + 1U) >> 1U); ++k) {
        const uint32_t v0 = val;
        val = (++ii == win) ? (ii = 0U, baseVal += stride) : (val + dilation);
        const uint32_t v1 = val;
        val = (++ii == win) ? (ii = 0U, baseVal += stride) : (val + dilation);
        ubIdx64[k] = static_cast<uint64_t>(v0) | (static_cast<uint64_t>(v1) << 32U);
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(index),
                              reinterpret_cast<__ubuf__ int32_t*>(0U), 0, 1U, totalPI << 2U, 0, 0, 0, 0);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    set_mask_norm();
    set_vector_mask(0ULL, (~0ULL) >> (64U - totalPI));
    vshl(reinterpret_cast<__ubuf__ uint32_t*>(kUbOffByte),
         reinterpret_cast<__ubuf__ uint32_t*>(0U), uint32_t(2U), 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(kUbOutByte),
            reinterpret_cast<__ubuf__ uint32_t*>(kUbOffByte), kUbXByte, 8U, 1U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(out),
                              reinterpret_cast<__ubuf__ uint32_t*>(kUbOutByte), 0, 1U, totalPI << 2U, 0, 0, 0, 0);
}

__global__ __schedmode__(1) __mix__(1, 1) SWG_ALN_512 void swg_tiny_gather64_w3_vecidx_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t P, uint32_t stride, uint32_t dilation, uint32_t usedElems)
{
#if defined(__DAV_C220_VEC__)
    constexpr uint32_t kOffOff = 8448U;
    constexpr uint32_t kOutOff = 9216U;
    constexpr uint32_t kIdxOff = 9472U;
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(0U), reinterpret_cast<__gm__ void*>(x),
                              0, 1U, usedElems << 2U, 0U, 0U, 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    NsSlidingWindowGather::FillTinyW3Idx(kIdxOff, kOffOff, 8U, stride, dilation, false);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    __ubuf__ int32_t* idxBase = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(kIdxOff));
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    vadds(idxBase + 24, idxBase, static_cast<int32_t>(stride << 3U), 1U, 1U, 1U, 8U, 8U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::PipeBarrier<PIPE_V>();
    vshl(reinterpret_cast<__ubuf__ uint16_t*>(static_cast<uintptr_t>(kOffOff)),
         reinterpret_cast<__ubuf__ uint16_t*>(idxBase), static_cast<uint16_t>(2U), 1U, 1U, 1U, 8U, 8U);
    AscendC::PipeBarrier<PIPE_V>();
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    NsSlidingWindowGather::TinyVgatherAndStore(out, index, kIdxOff, kOffOff, kOutOff, 0U, P * 3U);
#endif
}

__global__ __vector__ SWG_ALN_512 void swg_contig_1d_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t C, uint64_t totalPI,
    uint64_t baseBlk, uint64_t remBlk, uint32_t blkShift, uint32_t chunkPI)
{
    const uint64_t blkIdx = static_cast<uint64_t>(get_block_idx());
    const uint64_t myBlk = baseBlk + (blkIdx < remBlk ? 1ULL : 0ULL);
    if (myBlk == 0ULL) {
        return;
    }
    const uint64_t piStart = (blkIdx * baseBlk + (blkIdx < remBlk ? blkIdx : remBlk)) << blkShift;
    const uint64_t piEnd = (piStart + (myBlk << blkShift) > totalPI) ? totalPI : (piStart + (myBlk << blkShift));
    const uint32_t xOff[2] = {0U, 32768U};
    const uint32_t idxOff[2] = {65792U, 98816U};
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    uint32_t slot = 0U;
    bool busy[2] = {false, false};
    bool baseBuilt = false;
    for (uint64_t pos = piStart; pos < piEnd; pos += chunkPI) {
        NsSlidingWindowGather::Contig1DStep(
            x, out, index, C, chunkPI, xOff, idxOff, pos, piEnd, slot, busy, baseBuilt);
        slot ^= 1U;
    }
}

__global__ __vector__ SWG_ALN_2048 void swg_d1_direct_slab_1b_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t win, uint32_t stride, uint32_t totalP, uint32_t blkNum)
{
    if (blkNum == 0U) {
        return;
    }
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t pStart = (blkIdx * totalP) / blkNum;
    const uint32_t myP = (((blkIdx + 1U) * totalP) / blkNum) - pStart;
    if (myP == 0U) {
        return;
    }
    __gm__ uint32_t* gmX = reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(pStart) * stride;
    constexpr uint32_t kSplitW = 10U;
    constexpr uint32_t kIdxCapW = 6U;
    const uint32_t slabElems = (myP - 1U) * stride + win;
    const uint32_t e0 = (myP > kSplitW) ? ((kSplitW - 1U) * stride + win) : slabElems;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0U), reinterpret_cast<__gm__ void*>(gmX),
                    0, 1U, static_cast<uint16_t>(e0 >> 3U), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    if (slabElems > e0) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(e0 << 2U)),
                        reinterpret_cast<__gm__ void*>(gmX + e0),
                        0, 1U, static_cast<uint16_t>((slabElems - e0) >> 3U), 0U, 0U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID1);
    }
    const uint32_t baseOff = ((slabElems << 2U) + 511U) & ~511U;
    const uint32_t idxOff[2] = {baseOff + (win << 2U) + 256U,
                                baseOff + (win << 2U) + 256U + kIdxCapW * (win << 2U) + 256U};
    set_mask_norm();
    NsSlidingWindowGather::BuildArangeI32Fast64(baseOff, 0, win, true);
    __ubuf__ int32_t* basePtr = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(baseOff));
    uint32_t idxDoneW = 0U;
    uint32_t idxSlot = 0U;
    bool idxBusy[2] = {false, false};
    NsSlidingWindowGather::EmitDirectSlabIdxChunk(
        reinterpret_cast<__gm__ int32_t*>(index), basePtr, idxOff, win, stride, pStart, myP, kIdxCapW,
        idxDoneW, idxSlot, idxBusy);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    NsSlidingWindowGather::DirectSlabStoreLoop(
        reinterpret_cast<__gm__ uint32_t*>(out) + static_cast<uint64_t>(pStart) * win,
        reinterpret_cast<__gm__ int32_t*>(index), basePtr, idxOff, win, stride, pStart, myP,
        kSplitW, kIdxCapW, slabElems > e0, idxDoneW, idxSlot, idxBusy);
}

__global__ __vector__ SWG_ALN_2048 void swg_d1_ringbuf2_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index,
    uint32_t win, uint32_t stride, uint32_t strideElems,
    uint32_t totalH, uint32_t blkNum, uint32_t maxIdxW)
{
    const uint32_t cid = static_cast<uint32_t>(get_block_idx());
    if (blkNum == 0U || ((cid * totalH) / blkNum) >= (((cid + 1U) * totalH) / blkNum)) {
        return;
    }
    const uint32_t hStart = (cid * totalH) / blkNum;
    const uint32_t hEnd = ((cid + 1U) * totalH) / blkNum;
    const uint32_t strideBytes = strideElems << 2U;
    const uint16_t strideBlk = static_cast<uint16_t>(strideElems >> 3U);
    const uint32_t cFirst = (hStart + 1U) >> 1U;
    const uint32_t totalChunks = (hEnd >> 1U) - cFirst + 1U;
    uint32_t loadedUpTo = (totalChunks < 4U) ? totalChunks : 4U;
    const uint32_t wIdxStart = (hStart + 1U) >> 1U;
    const uint32_t myIdxW = ((hEnd + 1U) >> 1U) - wIdxStart;
    uint32_t idxDoneW = 0U, loadSlot = loadedUpTo & 3U, readyUpTo = 0U, readySlot = 0U, s0 = 0U, h = hStart;
    bool idxBusy = false, slotBusy[4] = {false, false, false, false};
    __gm__ uint32_t* gmXPtr = reinterpret_cast<__gm__ uint32_t*>(x);
    __gm__ uint32_t* gmOutPtr = reinterpret_cast<__gm__ uint32_t*>(out);
    __gm__ int32_t* gmIdxPtr = reinterpret_cast<__gm__ int32_t*>(index);
    NsSlidingWindowGather::Rb2PreloadAndEmitIdx(
        gmXPtr, gmIdxPtr, win, stride, strideElems, strideBytes, strideBlk,
        cFirst, loadedUpTo, wIdxStart, myIdxW, maxIdxW, idxDoneW, idxBusy);
    NsSlidingWindowGather::Rb2Prologue(
        gmOutPtr, strideElems, strideBytes, strideBlk, totalChunks, hEnd, h, readyUpTo, readySlot, s0, slotBusy);
    NsSlidingWindowGather::Rb2RunLoops(
        gmXPtr, gmOutPtr, gmIdxPtr, win, stride, strideElems, strideBytes, strideBlk, cFirst, totalChunks, hEnd,
        wIdxStart, myIdxW, maxIdxW, loadedUpTo, loadSlot, readyUpTo, readySlot, h, s0, slotBusy, idxDoneW, idxBusy);
}

__global__ __vector__ SWG_ALN_2048 void swg_d1_slab_reuse_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t C, uint32_t win,
    uint32_t stride, uint32_t baseP, uint32_t remP, uint32_t maxSlabW, uint32_t maxIdxW)
{
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t myP = baseP + (blkIdx < remP ? 1U : 0U);
    if (myP == 0U || maxIdxW == 0U) {
        return;
    }
    const uint32_t pStart = blkIdx * baseP + (blkIdx < remP ? blkIdx : remP);
    const uint32_t winElems = win * C;
    const uint32_t strideElems = stride * C;
    const uint32_t idxOff[2] = {90368U, 135936U};
    AscendC::LocalTensor<int32_t> ubBaseWin(AscendC::TPosition::VECCALC, 73728U, win);
    AscendC::LocalTensor<int32_t> ubIdx0(AscendC::TPosition::VECCALC, idxOff[0], 11264U);
    AscendC::LocalTensor<int32_t> ubIdx1(AscendC::TPosition::VECCALC, idxOff[1], 11264U);
    const uint32_t batchW0 = (myP < maxSlabW) ? myP : maxSlabW;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0U),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint32_t*>(x) + static_cast<uint64_t>(pStart) * strideElems),
                    0, 1U, static_cast<uint16_t>(((batchW0 - 1U) * strideElems + winElems) >> 3U), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    NsSlidingWindowGather::BuildArangeI32Fan8(ubBaseWin, 73728U, 0, 1, win, true);
    const uint32_t totalIdxChunks = (myP + maxIdxW - 1U) / maxIdxW;
    uint32_t idxChunkId = 0U, idxDoneW = 0U;
    bool idxBusy[2] = {false, false};
    NsSlidingWindowGather::EmitSlabIdxDbuf(
        reinterpret_cast<__gm__ int32_t*>(index), ubBaseWin, ubIdx0, ubIdx1, idxOff,
        win, stride, pStart, myP, maxIdxW, totalIdxChunks, idxChunkId, idxDoneW, idxBusy);
    NsSlidingWindowGather::SlabReuseBatchLoop(
        x, out, index, ubBaseWin, ubIdx0, ubIdx1, idxOff, win, stride, winElems, strideElems,
        pStart, myP, maxSlabW, maxIdxW, totalIdxChunks, idxChunkId, idxDoneW, idxBusy);
    while (idxDoneW < myP) {
        const uint32_t prev = idxDoneW;
        NsSlidingWindowGather::EmitSlabIdxDbuf(
            reinterpret_cast<__gm__ int32_t*>(index), ubBaseWin, ubIdx0, ubIdx1, idxOff,
            win, stride, pStart, myP, maxIdxW, totalIdxChunks, idxChunkId, idxDoneW, idxBusy);
        if (idxDoneW <= prev) {
            break;
        }
    }
}

__global__ __vector__ SWG_ALN_2048 void swg_d1_ringbuf_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t C,
    uint32_t win, uint32_t stride, uint32_t baseUnit, uint32_t remUnit)
{
    if (stride == 0U || C == 0U || win == 0U) {
        return;
    }
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t myP = baseUnit + (blkIdx < remUnit ? 1U : 0U);
    if (myP == 0U) {
        return;
    }
    const uint32_t pStart = blkIdx * baseUnit + (blkIdx < remUnit ? blkIdx : remUnit);
    const uint32_t ratio = win / stride;
    const uint32_t strideElems = stride * C;
    const uint32_t strideBytes = strideElems * 4U;
    const uint32_t winElems = win * C;
    uint32_t numSlots = 163840U / strideBytes;
    numSlots = (numSlots > 4U) ? 4U : numSlots;
    const uint32_t totalChunks = myP + ratio - 1U;
    const uint32_t initLoad = (totalChunks < numSlots) ? totalChunks : numSlots;
    __gm__ uint32_t* gmXPtr = reinterpret_cast<__gm__ uint32_t*>(x);
    for (uint32_t c = 0U; c < initLoad; ++c) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(c * strideBytes)),
                        reinterpret_cast<__gm__ void*>(gmXPtr + static_cast<uint64_t>(pStart + c) * strideElems),
                        0, 1U, static_cast<uint16_t>(strideElems >> 3U), 0U, 0U);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(static_cast<int32_t>(c));
    }
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::LocalTensor<int32_t> ubBaseWin(AscendC::TPosition::VECCALC, 163840U, win);
    AscendC::LocalTensor<int32_t> ubIdx(AscendC::TPosition::VECCALC, 168192U, 3072U);
    NsSlidingWindowGather::BuildArangeI32Fan8(ubBaseWin, 163840U, 0, 1, win, true);
    uint32_t readyUpTo = 0U;
    for (uint32_t w = 0U; w < myP; ++w) {
        NsSlidingWindowGather::RbGenStep(
            gmXPtr, reinterpret_cast<__gm__ uint32_t*>(out), pStart, w, ratio, numSlots, totalChunks,
            strideElems, strideBytes, winElems, static_cast<uint16_t>(strideElems >> 3U),
            static_cast<uint16_t>(winElems >> 3U), readyUpTo);
    }
    NsSlidingWindowGather::RbGenDrainIdx(
        reinterpret_cast<__gm__ int32_t*>(index), ubBaseWin, ubIdx, 168192U,
        win, stride, pStart, myP, 3072U / win);
}

__global__ __vector__ SWG_ALN_64 void swg_d1_small_slab_gen_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t stride,
    uint32_t strideElems, uint32_t winElems, uint32_t baseP, uint32_t remP)
{
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t myP = baseP + (blkIdx < remP ? 1U : 0U);
    const uint32_t pStart = blkIdx * baseP + (blkIdx < remP ? blkIdx : remP);
    const uint32_t slabElems = (myP - 1U) * strideElems + winElems;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0U),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ uint32_t*>(x) + pStart * strideElems),
                    0, 1U, static_cast<uint16_t>(slabElems >> 3U), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    NsSlidingWindowGather::EmitSmallSlabIdx(
        reinterpret_cast<__gm__ int32_t*>(index) + (pStart << 6U), 33024U,
        static_cast<int32_t>(pStart * stride), myP, static_cast<int32_t>(stride));
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    __gm__ uint32_t* gmOut = reinterpret_cast<__gm__ uint32_t*>(out) + pStart * winElems;
    const uint16_t winBlk = static_cast<uint16_t>(winElems >> 3U);
    uint32_t ubOff = 0U;
    for (uint32_t w = 0U; w < myP; ++w) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(gmOut),
                        reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(ubOff)), 0, 1U, winBlk, 0U, 0U);
        gmOut += winElems;
        ubOff += strideElems << 2U;
    }
}

__global__ __vector__ SWG_ALN_2048 void swg_general_fallback_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t C,
    uint32_t P, uint32_t win, uint32_t stride, uint32_t dilation, uint32_t blockNum)
{
    if (P > 0U) {
        AscendC::SetMaskNorm();
        set_vector_mask(~0ULL, ~0ULL);
        NsSlidingWindowGather::RunGatherFallback(
            reinterpret_cast<__gm__ uint32_t*>(x), reinterpret_cast<__gm__ uint32_t*>(out),
            reinterpret_cast<__gm__ int32_t*>(index), C, P, win, stride, dilation,
            static_cast<uint32_t>(get_block_idx()), blockNum);
    }
}

__global__ __schedmode__(1) __mix__(1, 1) SWG_ALN_512 void swg_tiny_gather64_c1_w3_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t P, uint32_t stride, uint32_t dilation, uint32_t usedElems)
{
#if defined(__DAV_C220_VEC__)
    constexpr uint32_t kOffOff = 8448U;
    constexpr uint32_t kOutOff = 8960U;
    constexpr uint32_t kIdxOff = 9216U;
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(0U), reinterpret_cast<__gm__ void*>(x),
                              0, 1U, usedElems << 2U, 0U, 0U, 0U, 0U);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    NsSlidingWindowGather::FillTinyW3Idx(kIdxOff, kOffOff, P, stride, dilation, true);
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    set_flag(PIPE_S, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    NsSlidingWindowGather::TinyVgatherAndStore(out, index, kIdxOff, kOffOff, kOutOff, 0U, P * 3U);
#endif
}

__global__ __vector__ SWG_ALN_512 void swg_tiny_halfovlp64_kernel(
    GM_ADDR x, GM_ADDR out, GM_ADDR index, uint32_t winElems, uint32_t totalOutBlk,
    uint32_t P, uint32_t win, uint32_t stride)
{
    __gm__ uint32_t* gmX = reinterpret_cast<__gm__ uint32_t*>(x);
    const uint32_t winBlk = winElems >> 3U;
    const uint32_t nEven = (P + 1U) >> 1U;
    const uint32_t nOdd = P >> 1U;
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(0U), reinterpret_cast<__gm__ void*>(gmX),
                              0, static_cast<uint16_t>(nEven), winElems * 4U, 0U, 0U, 0U, winBlk);
    if (nOdd > 0U) {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(winElems * 4U)),
                                  reinterpret_cast<__gm__ void*>(gmX + (winElems >> 1U)),
                                  0, static_cast<uint16_t>(nOdd), winElems * 4U, 0U, 0U, 0U, winBlk);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    constexpr uint32_t kIdxOff = 8448U;
    __ubuf__ uint64_t* idxU64 = reinterpret_cast<__ubuf__ uint64_t*>(static_cast<uintptr_t>(kIdxOff));
    uint32_t pos = 0U;
    for (uint32_t p = 0U; p < P; ++p) {
        for (uint32_t k = 0U; k < win; k += 2U) {
            const uint32_t v0 = p * stride + k;
            idxU64[pos++] = static_cast<uint64_t>(v0) | (static_cast<uint64_t>(v0 + 1U) << 32U);
        }
    }
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(out), reinterpret_cast<__ubuf__ void*>(0U),
                              0, 1U, totalOutBlk << 5U, 0U, 0U, 0U, 0U);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID1);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(index),
                              reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(kIdxOff)),
                              0, 1U, (P * win) * 4U, 0U, 0U, 0U, 0U);
}

namespace NsSwgDispatch {

static inline bool TryTinyContig(GM_ADDR x, GM_ADDR out, GM_ADDR index, aclrtStream stream, const SwgPlan& p)
{
    if (p.uDil != 1U || p.uStride != p.uWin || p.totalPI > 64ULL) {
        return false;
    }
    const bool outAln8 = ((p.totalOut & 7ULL) == 0ULL);
    const bool idxAln8 = ((p.totalPI & 7ULL) == 0ULL);
    if (outAln8 && idxAln8 && p.xAln32 && p.outAln32 && p.idxAln32) {
        swg_tiny_contig_dma_kernel<<<1U, nullptr, stream>>>(
            x, out, index, static_cast<uint32_t>(p.totalOut), static_cast<uint32_t>(p.totalPI));
        return true;
    }
    if (outAln8 && p.xAln32 && p.outAln32) {
        const uint32_t packed = static_cast<uint32_t>(p.totalPI) | (static_cast<uint32_t>(p.totalOut) << 8U);
        swg_tiny_contig_coex_kernel<<<1U, nullptr, stream>>>(x, out, index, packed);
        return true;
    }
    if (!outAln8 && p.xAln32 && p.outAln32 && p.idxAln32 && p.totalOut <= 64ULL) {
        swg_tiny_contig_unalign_coex_kernel<<<1U, nullptr, stream>>>(
            x, out, index, static_cast<uint32_t>(p.totalOut), static_cast<uint32_t>(p.totalPI));
        return true;
    }
    return false;
}

static inline bool TryTinyGatherC1(GM_ADDR x, GM_ADDR out, GM_ADDR index, aclrtStream stream, const SwgPlan& p)
{
    if (p.uC != 1U || p.totalOut > 64ULL) {
        return false;
    }
    if (p.uP == 1U && p.uWin == 3U && p.usedRows <= 16ULL) {
        swg_tiny_sro_p1w3_kernel<<<1U, nullptr, stream>>>(x, out, index, p.uDil);
    } else if (p.totalPI <= 16ULL) {
        const uint64_t packed = static_cast<uint64_t>(p.uP) | (static_cast<uint64_t>(p.uWin) << 16U) |
                                (static_cast<uint64_t>(p.uStride) << 32U) | (static_cast<uint64_t>(p.uDil) << 48U);
        swg_tiny_gather_slim_vec_kernel<<<1U, nullptr, stream>>>(x, out, index, packed);
    } else if (p.uWin == 3U && p.uP >= 9U && p.uP <= 16U) {
        swg_tiny_gather64_w3_vecidx_kernel<<<1U, nullptr, stream>>>(
            x, out, index, p.uP, p.uStride, p.uDil, static_cast<uint32_t>(p.usedRows));
    } else if (p.uWin == 3U) {
        swg_tiny_gather64_c1_w3_kernel<<<1U, nullptr, stream>>>(
            x, out, index, p.uP, p.uStride, p.uDil, static_cast<uint32_t>(p.usedRows));
    } else {
        swg_tiny_gather64_c1_gen_kernel<<<1U, nullptr, stream>>>(
            x, out, index, p.uP, p.uWin, p.uStride, p.uDil, static_cast<uint32_t>(p.usedRows));
    }
    return true;
}

static inline bool CanTinyStridedMix2(const SwgPlan& p)
{
    if (p.uDil != 1U || p.uStride <= p.uWin || p.uC != 1U || p.uWin != 8U || (p.uStride & 7U) != 0U) {
        return false;
    }
    if (p.uP < 16U || p.uP > 64U || p.maxCoresSafe < 2U || !p.xAln32 || !p.outAln32 || !p.idxAln32) {
        return false;
    }
    return ((((p.uP + 1U) >> 1U) - 1U) * (p.uStride >> 3U) + 1U) <= 72U;
}

static inline bool CanTinyHalfOvlpCoex(const SwgPlan& p)
{
    return p.uDil == 1U && p.uWin == 4U && p.uStride == 2U && p.winElems == 8ULL &&
           p.uP >= 2U && p.uP <= 16U && p.xAln32 && p.outAln32;
}

static inline bool CanTinyHalfOvlp64(const SwgPlan& p)
{
    return p.uDil == 1U && (p.winElems & 7ULL) == 0ULL && (p.uWin == 4U || p.uWin == 8U) &&
           p.uWin == p.uStride * 2U && p.totalPI <= 64ULL;
}

static inline bool TryTiny(GM_ADDR x, GM_ADDR out, GM_ADDR index, aclrtStream stream, const SwgPlan& p)
{
    if (!p.isTiny) {
        return false;
    }
    if (TryTinyContig(x, out, index, stream, p)) {
        return true;
    }
    if (CanTinyStridedMix2(p)) {
        swg_tiny_strided_mix2_kernel<<<2U, nullptr, stream>>>(x, out, index, p.uStride, p.uP >> 1U, p.uP & 1U);
        return true;
    }
    if (CanTinyHalfOvlpCoex(p)) {
        swg_tiny_halfovlp_coex_kernel<<<1U, nullptr, stream>>>(x, out, index, p.uP, p.uStride);
        return true;
    }
    if (CanTinyHalfOvlp64(p)) {
        swg_tiny_halfovlp64_kernel<<<1U, nullptr, stream>>>(
            x, out, index, static_cast<uint32_t>(p.winElems),
            static_cast<uint32_t>(p.totalOut >> 3ULL), p.uP, p.uWin, p.uStride);
        return true;
    }
    return TryTinyGatherC1(x, out, index, stream, p);
}

static inline bool CanContig1DStream(const SwgPlan& p, uint64_t& eb, uint64_t& er)
{
    if (p.uC != 1U || p.totalPI < 4096ULL || (p.totalPI & 63ULL) != 0ULL || p.totalPI > 0xFFFFFFFFULL) {
        return false;
    }
    if (p.hwCores < 20U || !p.xAln32 || !p.outAln32 || !p.idxAln32) {
        return false;
    }
    const uint64_t totalU = p.totalPI >> 6U;
    eb = totalU / 10ULL;
    er = totalU % 10ULL;
    return (eb + (er > 0ULL ? 1ULL : 0ULL)) <= 248ULL;
}

static inline bool TryContig(GM_ADDR x, GM_ADDR out, GM_ADDR index, aclrtStream stream, const SwgPlan& p)
{
    if (p.uDil != 1U || p.uStride != p.uWin) {
        return false;
    }
    uint64_t eb = 0ULL;
    uint64_t er = 0ULL;
    if (CanContig1DStream(p, eb, er)) {
        swg_contig_1d_stream_kernel<<<20U, nullptr, stream>>>(
            x, out, index, static_cast<uint32_t>(eb), static_cast<uint32_t>(er));
        return true;
    }
    const uint64_t ioBytes = p.outBytes * 2ULL + p.idxBytes;
    const uint32_t cap = p.isTiny ? 1U : ((ioBytes <= (2ULL << 20) && p.maxCoresSafe > 16U) ? 16U : p.maxCoresSafe);
    const uint32_t blkShift = (p.uC == 1U && p.totalPI >= 4096ULL) ? 10U : 7U;
    const uint64_t totalBlk = (p.totalPI + (1ULL << blkShift) - 1ULL) >> blkShift;
    const uint64_t bpc = (p.uC == 1U && ioBytes <= 4ULL * 1048576ULL) ? 73728ULL : 39322ULL;
    uint32_t needed = static_cast<uint32_t>((ioBytes + bpc - 1ULL) / bpc);
    needed = (needed > totalBlk) ? static_cast<uint32_t>(totalBlk) : needed;
    const uint32_t blockNum = TuneWarmBlocks(needed, cap, ioBytes);
    uint32_t chunkPI = 8192U / p.uC;
    chunkPI = (chunkPI >= 64U) ? (chunkPI & ~63U) : ((chunkPI > 8U) ? (chunkPI & ~7U) : (chunkPI ? chunkPI : 1U));
    swg_contig_1d_kernel<<<blockNum, nullptr, stream>>>(
        x, out, index, p.uC, p.totalPI, totalBlk / blockNum, totalBlk % blockNum, blkShift, chunkPI);
    return true;
}

static inline bool TryDirectSlab1B(GM_ADDR x, GM_ADDR out, GM_ADDR index, aclrtStream stream, const SwgPlan& p, uint64_t ioB)
{
    if (p.uC != 1U || p.uWin > 1024U || (p.uWin & 63U) != 0U || ioB <= 524288ULL || p.uP > 0x03FFFFFFU) {
        return false;
    }
    const uint32_t largeCap = (p.hwCores >= 24U) ? 24U : p.maxCoresSafe;
    const uint32_t vBlk = (p.uP < largeCap) ? p.uP : largeCap;
    const uint32_t vBaseP = p.uP / vBlk;
    const uint32_t vMaxP = vBaseP + ((p.uP % vBlk) > 0U ? 1U : 0U);
    const uint64_t vSlabB = (static_cast<uint64_t>(vMaxP - 1U) * p.strideElems + p.winElems) * 4ULL;
    if (vBaseP < 6U || (((vSlabB + 511ULL) & ~511ULL) + p.uWin * 52ULL + 512ULL) > 192512ULL) {
        return false;
    }
    swg_d1_direct_slab_1b_kernel<<<vBlk, nullptr, stream>>>(x, out, index, p.uWin, p.uStride, p.uP, vBlk);
    return true;
}

static inline bool TryOverlapSlab(GM_ADDR x, GM_ADDR out, GM_ADDR index, aclrtStream stream, const SwgPlan& p)
{
    const uint64_t ioBytes = p.usedXBytes + p.outBytes + p.idxBytes;
    if (TryDirectSlab1B(x, out, index, stream, p, ioBytes)) {
        return true;
    }
    const uint64_t bpc = (ioBytes <= 524288ULL) ? 32768ULL : 16384ULL;
    const uint32_t needed = static_cast<uint32_t>((ioBytes + bpc - 1ULL) / bpc);
    const uint32_t blockNum = TuneWarmBlocks((needed > p.uP) ? p.uP : needed, p.maxCoresSafe, ioBytes);
    const uint32_t safeBlk = (blockNum > 0U) ? blockNum : 1U;
    const uint32_t baseP = p.uP / safeBlk;
    const uint32_t remP = p.uP % safeBlk;
    const uint32_t maxMyP = baseP + (remP > 0U ? 1U : 0U);
    const uint64_t maxSlabE = static_cast<uint64_t>(maxMyP - 1U) * p.strideElems + p.winElems;
    if (p.uWin == 64U && baseP >= 1U && p.outBytes <= 0xFFFFFFFFULL && maxSlabE <= 8192ULL && maxMyP <= 64U) {
        if (p.uStride == 32U && remP == 0U && baseP >= 2U && (blockNum * 2U) <= p.maxCoresSafe) {
            swg_d1_small_slab_2ph_kernel<<<blockNum * 2U, nullptr, stream>>>(
                x, out, index, static_cast<uint32_t>(p.strideElems >> 3ULL), baseP);
        } else {
            swg_d1_small_slab_gen_kernel<<<blockNum, nullptr, stream>>>(
                x, out, index, p.uStride, static_cast<uint32_t>(p.strideElems),
                static_cast<uint32_t>(p.winElems), baseP, remP);
        }
        return true;
    }
    const uint32_t maxSlabW = (18432U - static_cast<uint32_t>(p.winElems)) /
                              static_cast<uint32_t>(p.strideElems) + 1U;
    swg_d1_slab_reuse_kernel<<<blockNum, nullptr, stream>>>(
        x, out, index, p.uC, p.uWin, p.uStride, baseP, remP, maxSlabW, 11264U / p.uWin);
    return true;
}

static inline bool IsAlignedOverlapD1(const SwgPlan& p)
{
    return !p.isTiny && p.uDil == 1U && p.uStride < p.uWin && (p.uWin & 7U) == 0U &&
           (p.winElems & 7ULL) == 0ULL && (p.strideElems & 7ULL) == 0ULL &&
           p.xAln32 && p.outAln32 && p.idxAln32;
}

static inline bool CanRingBuf(const SwgPlan& p, uint32_t& ratio)
{
    const uint64_t strideBytes = p.strideElems * 4ULL;
    ratio = p.uWin / p.uStride;
    return (p.uWin % p.uStride == 0U) && ratio >= 2U && ratio <= 4U && p.uWin <= 1024U &&
           strideBytes <= 32768ULL && (ratio + 1U) * strideBytes <= 163840ULL;
}

static inline bool TryOverlap(GM_ADDR x, GM_ADDR out, GM_ADDR index, aclrtStream stream, const SwgPlan& p)
{
    if (!IsAlignedOverlapD1(p)) {
        return false;
    }
    if (p.winElems <= 4096ULL) {
        return TryOverlapSlab(x, out, index, stream, p);
    }
    uint32_t ratio = 0U;
    if (!CanRingBuf(p, ratio)) {
        return false;
    }
    if (ratio == 2U && (p.uWin & 63U) == 0U && p.uP <= 0x01FFFFFFU) {
        const uint32_t totalH = p.uP * 2U;
        const uint32_t cap = (p.hwCores >= 24U) ? 24U : p.maxCoresSafe;
        const uint32_t vBlk = (totalH < cap) ? totalH : cap;
        swg_d1_ringbuf2_kernel<<<vBlk, nullptr, stream>>>(
            x, out, index, p.uWin, p.uStride, static_cast<uint32_t>(p.strideElems), totalH, vBlk, 12288U / p.uWin);
        return true;
    }
    const uint64_t ioBytes = p.usedXBytes + p.outBytes + p.idxBytes;
    const uint32_t needed = static_cast<uint32_t>((ioBytes + 65535ULL) >> 16U);
    const uint32_t blockNum = TuneWarmBlocks((needed > p.uP) ? p.uP : needed, p.maxCoresSafe, ioBytes);
    swg_d1_ringbuf_kernel<<<blockNum, nullptr, stream>>>(
        x, out, index, p.uC, p.uWin, p.uStride, p.uP / blockNum, p.uP % blockNum);
    return true;
}

static inline bool BuildPlan(
    GM_ADDR x, const TensorGroupInfo& infoX, GM_ADDR out, GM_ADDR index,
    int64_t availableCoreNum, int64_t win, int64_t stride, int64_t dilation, SwgPlan& p)
{
    if (infoX.numTensors <= 0 || infoX.tensors == nullptr || infoX.tensors[0].numDims < 2) {
        return false;
    }
    const int64_t N = infoX.tensors[0].shape[0];
    const int64_t C = infoX.tensors[0].shape[1];
    if (N <= 0 || C <= 0 || win <= 0 || stride <= 0 || dilation <= 0) {
        return false;
    }
    const int64_t span = (win - 1LL) * dilation + 1LL;
    const int64_t safeStride = (stride > 0) ? stride : 1LL;
    if (N < span || (N - span) / safeStride + 1LL <= 0) {
        return false;
    }
    uint32_t hw = (availableCoreNum > 0) ? static_cast<uint32_t>(availableCoreNum) : 1U;
#ifdef LOCAL_CAP_AIV
    hw = (hw > static_cast<uint32_t>(LOCAL_CAP_AIV)) ? static_cast<uint32_t>(LOCAL_CAP_AIV) : hw;
#endif
    p.uC = static_cast<uint32_t>(C);
    p.uP = static_cast<uint32_t>((N - span) / safeStride + 1LL);
    p.uWin = static_cast<uint32_t>(win);
    p.uStride = static_cast<uint32_t>(stride);
    p.uDil = static_cast<uint32_t>(dilation);
    p.hwCores = hw;
    p.maxCoresSafe = (hw > 20U) ? 20U : hw;
    p.totalPI = static_cast<uint64_t>(p.uP) * p.uWin;
    p.totalOut = p.totalPI * p.uC;
    p.usedRows = static_cast<uint64_t>(p.uP - 1U) * p.uStride + static_cast<uint64_t>(p.uWin - 1U) * p.uDil + 1ULL;
    p.usedXBytes = p.usedRows * p.uC * 4ULL;
    p.outBytes = p.totalOut * 4ULL;
    p.idxBytes = p.totalPI * 4ULL;
    p.winElems = static_cast<uint64_t>(p.uWin) * p.uC;
    p.strideElems = static_cast<uint64_t>(p.uStride) * p.uC;
    p.xAln32 = ((reinterpret_cast<uintptr_t>(x) & 31U) == 0U);
    p.outAln32 = ((reinterpret_cast<uintptr_t>(out) & 31U) == 0U);
    p.idxAln32 = ((reinterpret_cast<uintptr_t>(index) & 31U) == 0U);
    p.isTiny = (p.usedXBytes <= 8192ULL && p.outBytes <= 8192ULL && p.idxBytes <= 8192ULL);
    return true;
}

}  // namespace NsSwgDispatch

extern "C" void run_kernel(
    GM_ADDR x, const TensorGroupInfo& info_x, GM_ADDR out, const TensorGroupInfo& info_out, GM_ADDR index,
    const TensorGroupInfo& info_index, int64_t availableCoreNum, aclrtStream stream,
    int64_t win, int64_t stride, int64_t dilation)
{
    (void)info_out;
    (void)info_index;
    NsSwgDispatch::SwgPlan p{};
    if (!NsSwgDispatch::BuildPlan(x, info_x, out, index, availableCoreNum, win, stride, dilation, p)) {
        return;
    }
    if (NsSwgDispatch::TryTiny(x, out, index, stream, p) ||
        NsSwgDispatch::TryContig(x, out, index, stream, p) ||
        NsSwgDispatch::TryOverlap(x, out, index, stream, p)) {
        return;
    }
    const uint64_t ioBytes = p.usedXBytes + p.outBytes + p.idxBytes;
    const uint32_t coreCap = p.isTiny ? 1U : p.maxCoresSafe;
    uint32_t needed = static_cast<uint32_t>((ioBytes + 16383ULL) >> 14U);
    needed = (needed < 1U) ? 1U : needed;
    const uint32_t blockNum = (needed < coreCap) ? needed : coreCap;
    swg_general_fallback_kernel<<<blockNum, nullptr, stream>>>(
        x, out, index, p.uC, p.uP, p.uWin, p.uStride, p.uDil, blockNum);
}
#endif  // SWG_OPP_BUILD
