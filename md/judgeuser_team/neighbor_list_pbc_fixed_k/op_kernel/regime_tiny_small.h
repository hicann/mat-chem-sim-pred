/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

// 64B alignment on compact CUBE stubs & empty AIV stubs frees ~1.4 KiB vma_span; 128B on VEC hot kernels.
#if defined(__DAV_C220_CUBE__)
#define NL_TINY_ANCHOR_ATTR     __attribute__((aligned(64)))
#define NL_TINY_ATTR            __attribute__((aligned(64)))
#define NL_TINY_AIC_ATTR        __attribute__((aligned(64)))
#define NL_TINY_MIX_ACTIVE_ATTR __attribute__((aligned(64)))
#else
#define NL_TINY_ANCHOR_ATTR     __attribute__((aligned(2048)))
#define NL_TINY_ATTR            __attribute__((aligned(1024)))
#define NL_TINY_AIC_ATTR        __attribute__((aligned(64)))
#define NL_TINY_MIX_ACTIVE_ATTR __attribute__((aligned(1024)))
#endif
#define NL_TINY_COLD_ATTR __attribute__((aligned(64)))

namespace NsNeighborListPbc {
namespace NsSmall {

constexpr uint32_t OFF_KSMOUTIDX = 16896U;
constexpr uint32_t OFF_KSMOUTNUM = 33792U;

static __aicore__ inline void WriteTinyEmptyBatch(
    __gm__ int32_t* pGmIdx, __gm__ int32_t* pGmDist, __gm__ int32_t* pGmNum,
    __ubuf__ int32_t* pUI, __ubuf__ int32_t* pUD, __ubuf__ int32_t* pUN,
    uint32_t gmRowOff, uint32_t N, uint32_t K, uint32_t outCount, bool aln8)
{
    if (aln8) {
        const uint16_t blks = static_cast<uint16_t>(outCount >> 3U);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(pGmIdx + gmRowOff * K), reinterpret_cast<__ubuf__ void*>(pUI), 0, 1, blks, 0, 0);
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(pGmDist + gmRowOff * K), reinterpret_cast<__ubuf__ void*>(pUD), 0, 1, blks, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(pGmIdx + gmRowOff * K, pUI, 0, 1, outCount * 4U, 0, 0, 0, 0);
        copy_ubuf_to_gm_align_b32(pGmDist + gmRowOff * K, pUD, 0, 1, outCount * 4U, 0, 0, 0, 0);
    }
    copy_ubuf_to_gm_align_b32(pGmNum + gmRowOff, pUN, 0, 1, N * 4U, 0, 0, 0, 0);
}

static __aicore__ __attribute__((noinline, minsize)) void RunTinyEmptyFallbackCold(
    GM_ADDR idxAddr, GM_ADDR distAddr, GM_ADDR numAddr, uint32_t B, uint64_t packedNKBlk)
{
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t blkNum = static_cast<uint32_t>(packedNKBlk >> 32U);
    const uint32_t safeBlk = (blkNum > 0U) ? blkNum : 1U;
    const uint32_t packedNK = static_cast<uint32_t>(packedNKBlk & 0xFFFFFFFFULL);
    const uint32_t bSpan = (B + safeBlk - 1U) / safeBlk;
    const uint32_t bStart = blkIdx * bSpan;
    if (bStart >= B) return;
    const uint32_t bEnd = ((bStart + bSpan) < B) ? (bStart + bSpan) : B;
    const uint32_t N = packedNK >> 16U, K = packedNK & 0xFFFFU, outCount = N * K;
    const uint8_t outReps8 = static_cast<uint8_t>(((outCount + 63U) & ~63U) >> 6U);
    __ubuf__ int32_t* pBase = reinterpret_cast<__ubuf__ int32_t*>(
        AscendC::LocalTensor<int32_t>(AscendC::TPosition::VECCALC, 0U, 1U).GetPhyAddr());
    __ubuf__ int32_t* pUI = pBase + (OFF_KSMOUTIDX >> 2U), *pUN = pBase + (OFF_KSMOUTNUM >> 2U);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    float infF = __builtin_inff();
    vector_dup(reinterpret_cast<__ubuf__ float*>(pBase), infF, outReps8, 1U, 1U, 8U, 0U);
    vector_dup(pUI, int32_t(-1), outReps8, 1U, 1U, 8U, 0U);
    vector_dup(pUN, int32_t(0), 1U, 1U, 1U, 8U, 0U);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    #pragma clang loop unroll(disable)
    for (uint32_t bCur = bStart; bCur < bEnd; ++bCur) {
        WriteTinyEmptyBatch(reinterpret_cast<__gm__ int32_t*>(idxAddr), reinterpret_cast<__gm__ int32_t*>(distAddr),
                            reinterpret_cast<__gm__ int32_t*>(numAddr), pUI, pBase, pUN, bCur * N, N, K, outCount, (outCount & 7U) == 0U);
    }
}

} // namespace NsSmall

namespace NsMicro {

constexpr uint32_t OFF_KMUOUTDIST   =      0U;
constexpr uint32_t OFF_KMUOUTIDX    =   8192U;
constexpr uint32_t OFF_KMUSEQSMALL  =  16384U;
constexpr uint32_t OFF_KMUOUTNUM    =  18464U;
constexpr uint32_t OFF_KMUBOXMETA   =  18720U;
constexpr uint32_t OFF_KMUPOSCHUNK  =  19008U;
constexpr uint32_t OFF_KMUPOSOFF    =  19264U;
constexpr uint32_t OFF_KMUNOSELF    =  19520U;
constexpr uint32_t OFF_KMUNEGD2     =  20480U;
constexpr uint32_t OFF_KMUQI        =  23552U;
constexpr uint32_t OFF_KMUPROPA     =  24576U;
constexpr uint32_t OFF_KMUDHI       =  27648U;
constexpr uint32_t OFF_KMUSORTEDI   =  30208U;
constexpr uint32_t OFF_KMUDLO       =  31232U;
constexpr uint32_t OFF_KMUJLO       =  34816U;
constexpr uint32_t OFF_KMUXYZ       =  38400U;
constexpr uint32_t OFF_KMUD32       =  38912U;
constexpr uint32_t OFF_KMUMASK      =  40960U;
constexpr uint32_t OFF_KMUMASKEDIDX =  41472U;
constexpr uint32_t OFF_KMUCONST     =  42496U;
constexpr uint32_t OFF_KMUNEGIDX    =  44032U;

template <typename T>
__aicore__ inline __ubuf__ T* UbAt(__ubuf__ uint8_t* pUB, uint32_t off)
{
    return reinterpret_cast<__ubuf__ T*>(pUB + off);
}

__aicore__ inline float AbsF32Micro(float x)
{
    return (x < 0.0f) ? (-x) : x;
}

__aicore__ inline void StoreInvEntry(__ubuf__ float* pInvDst, uint32_t idx, float val, float& mi)
{
    pInvDst[idx] = val;
    const float av = AbsF32Micro(val);
    if (av > mi) mi = av;
}

__aicore__ inline bool ComputeBoxInvToMeta(__ubuf__ const float* pBoxSrc, __ubuf__ float* pInvDst)
{
    __ubuf__ const uint32_t* pU = reinterpret_cast<__ubuf__ const uint32_t*>(pBoxSrc);
    const uint32_t offBits = (pU[1] | pU[2] | pU[3] | pU[5] | pU[6] | pU[7]) & 0x7FFFFFFFU;
    if (__builtin_expect(offBits == 0U, 1)) {
        const float b0 = pBoxSrc[0], b4 = pBoxSrc[4], b8 = pBoxSrc[8];
        const float i0 = 1.0f / b0;
        const float i4 = (b4 == b0) ? i0 : (1.0f / b4);
        const float i8 = (b8 == b0) ? i0 : (1.0f / b8);
        float mi = 0.0f;
        StoreInvEntry(pInvDst, 40U, i0, mi);
        StoreInvEntry(pInvDst, 44U, i4, mi);
        StoreInvEntry(pInvDst, 48U, i8, mi);
        pInvDst[49] = mi;
        return true;
    }
    const float a00 = pBoxSrc[0], a01 = pBoxSrc[1], a02 = pBoxSrc[2];
    const float a10 = pBoxSrc[3], a11 = pBoxSrc[4], a12 = pBoxSrc[5];
    const float a20 = pBoxSrc[6], a21 = pBoxSrc[7], a22 = pBoxSrc[8];
    const float c00 = a11 * a22 - a12 * a21, c01 = a12 * a20 - a10 * a22, c02 = a10 * a21 - a11 * a20;
    const float invDet = 1.0f / (a00 * c00 + a01 * c01 + a02 * c02);
    float mi = 0.0f;
    StoreInvEntry(pInvDst, 40U, c00 * invDet, mi);
    StoreInvEntry(pInvDst, 41U, (a02 * a21 - a01 * a22) * invDet, mi);
    StoreInvEntry(pInvDst, 42U, (a01 * a12 - a02 * a11) * invDet, mi);
    StoreInvEntry(pInvDst, 43U, c01 * invDet, mi);
    StoreInvEntry(pInvDst, 44U, (a00 * a22 - a02 * a20) * invDet, mi);
    StoreInvEntry(pInvDst, 45U, (a02 * a10 - a00 * a12) * invDet, mi);
    StoreInvEntry(pInvDst, 46U, c02 * invDet, mi);
    StoreInvEntry(pInvDst, 47U, (a01 * a20 - a00 * a21) * invDet, mi);
    StoreInvEntry(pInvDst, 48U, (a00 * a11 - a01 * a10) * invDet, mi);
    pInvDst[49] = mi;
    return false;
}

} // namespace NsMicro
} // namespace NsNeighborListPbc
