/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PEO_OPP_BUILD
#include "acl/acl.h"
#endif

#include <cstdint>
#include "kernel_operator.h"

#ifndef PEO_OPP_BUILD
#include "../op_host/peo_common_types.h"
#endif

#include "peo_common.h"
#include "peo_fallback.h"
#include "peo_micro_helpers.h"
#include "peo_vec_helpers.h"

#ifndef PEO_OPP_BUILD
__global__ __schedmode__(1) __mix__(1, 1) PEO_MIX_AIC_ATTR void peo_t1_copy_aic_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
    NsPeo::RunT1CopyAic(x, z, pad_mask, packed);
}

__global__ __schedmode__(1) __mix__(1, 1) PEO_MIX_AIC_ATTR void peo_t1_perm_aic_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
#if PEO_IS_CUBE
    if ((packed & 1ULL) != 0ULL) {
        NsPeo::RunPermAicPadZero(x, z, pad_mask, packed);
    } else {
        NsPeo::RunPermAicMatmul(x, z, pad_mask, packed);
    }
#else
    (void)x;
    (void)z;
    (void)pad_mask;
    (void)packed;
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) PEO_PADLAST_ATTR void peo_t1_padlast_rfo_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
#if PEO_IS_CUBE
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(x), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(z), 0);
    const uint32_t L = static_cast<uint32_t>(packed & 0xFFFFULL);
    const uint32_t D = static_cast<uint32_t>((packed >> 16U) & 0xFFFFULL);
    __gm__ const uint32_t* gmX = reinterpret_cast<__gm__ const uint32_t*>(x);
    __gm__ uint32_t* gmZ = reinterpret_cast<__gm__ uint32_t*>(z);
    uint32_t lastVal = 0U;
    for (uint32_t i = 0U; i < L; ++i) {
        lastVal = gmX[i];
        gmZ[i] = lastVal;
    }
    for (uint32_t i = L; i < D; ++i) {
        gmZ[i] = lastVal;
    }
    dcci(reinterpret_cast<__gm__ uint64_t*>(z), SINGLE_CACHE_LINE, CACHELINE_OUT);
#elif PEO_IS_VEC
    __ubuf__ uint64_t* ubM = reinterpret_cast<__ubuf__ uint64_t*>(0U);
    ubM[0] = 0ULL;
    AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b8(reinterpret_cast<__gm__ void*>(pad_mask),
                             reinterpret_cast<__ubuf__ void*>(0U), 0, 1U, 1U, 0U, 0U, 0U, 0U);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) __attribute__((aligned(512))) void peo_bulk_copy_coop2_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t chunkElems = static_cast<uint32_t>(packed & 0xFFFFFFFFULL);
    const uint16_t maskBlk = static_cast<uint16_t>((packed >> 32U) & 0xFFFFULL);
    const uint32_t halfElems = static_cast<uint32_t>(packed >> 48U) * chunkElems;
#if PEO_IS_CUBE
    (void)halfElems;
    NsPeo::RunBulkCopyCoop2Cube(x, z, pad_mask, blkIdx, chunkElems, maskBlk);
#elif PEO_IS_VEC
    (void)pad_mask;
    (void)maskBlk;
    NsPeo::RunBulkCopyCoop2Vec(x, z, blkIdx, chunkElems, halfElems);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) PEO_MIX_AIV_2K void peo_t1_d8s1_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
#if PEO_IS_VEC
    NsPeo::RunT1D8s1Vec(x, z, pad_mask, packed);
#else
    (void)x;
    (void)z;
    (void)pad_mask;
    (void)packed;
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) PEO_MIX_AIV_2K void peo_t1_ovlp_pd64_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t packed)
{
#if PEO_IS_VEC
    NsPeo::RunT1OvlpPd64Vec(x, z, pad_mask, packed);
#else
    (void)x;
    (void)z;
    (void)pad_mask;
    (void)packed;
#endif
}

__global__ __vector__ __attribute__((aligned(2048))) void peo_half_ovlp_1row_kernel(
    NsPeo::HalfOvlp1RowPacket3 pkt)
{
    NsPeo::RunHalfOvlp1Row(pkt);
}

__global__ __vector__ __attribute__((aligned(2048))) void peo_half_ovlp_batched_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask,
    uint64_t pack0, uint64_t pack1, uint64_t pack2, uint64_t pack3)
{
    const uint32_t blkIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    const NsPeo::HalfOvlpBatchCfg cfg = NsPeo::DecodeHalfOvlpBatch(blkIdx, pack0, pack1, pack2, pack3);
    __gm__ int8_t* gmMask = reinterpret_cast<__gm__ int8_t*>(pad_mask);
    if (cfg.coreM == 0U) {
        if (blkIdx >= cfg.maskStartCore) {
            NsPeo::StoreMaskVecSlice(gmMask, static_cast<uint64_t>(cfg.M) * cfg.P,
                                     blkIdx - cfg.maskStartCore, cfg.maskBaseB, cfg.maskRemB, 0U);
        }
        return;
    }
    const uint32_t initR = ((blkIdx & 1U) != 0U) ? cfg.batchR : cfg.firstR;
    const uint32_t r0 = (cfg.coreM < initR) ? cfg.coreM : initR;
    __gm__ uint32_t* gmX = reinterpret_cast<__gm__ uint32_t*>(x);
    __gm__ uint32_t* gmZ = reinterpret_cast<__gm__ uint32_t*>(z);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(0U),
                    gmX + static_cast<uint64_t>(cfg.mStart) * cfg.L,
                    0, 1U, static_cast<uint16_t>((r0 * cfg.L) >> 3U), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    icache_preload(1);
    NsPeo::RunHalfOvlpBatchLoop(gmX, gmZ, cfg, r0);
    if (blkIdx >= cfg.maskStartCore) {
        AscendC::PipeBarrier<PIPE_V>();
        NsPeo::StoreMaskVecSlice(gmMask, static_cast<uint64_t>(cfg.M) * cfg.P,
                                 blkIdx - cfg.maskStartCore, cfg.maskBaseB, cfg.maskRemB, 0U);
    }
}

__global__ __vector__ __attribute__((aligned(2048))) void peo_vnchw16_kernel(
    NsPeo::Vnchw16Packet3 pkt)
{
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t q3 = (blkIdx * 43U) >> 7U;
    const uint32_t g3 = blkIdx - q3 * 3U;
    const NsPeo::Vnchw16Params& prm = (g3 == 0U) ? pkt.s0.p : ((g3 == 1U) ? pkt.s1.p : pkt.s2);
    const uint32_t L = static_cast<uint32_t>(prm.pack0 & 0xFFFULL);
    const uint32_t M = static_cast<uint32_t>(prm.pack0 >> 50U);
    const uint32_t strideM = static_cast<uint32_t>(prm.pack1 & 0x1FULL);
    const uint32_t mStart = blkIdx * strideM;
    if (mStart >= M) {
        return;
    }
    const uint32_t coreM = ((M - mStart) < strideM) ? (M - mStart) : strideM;
    __gm__ uint32_t* gmX = reinterpret_cast<__gm__ uint32_t*>(prm.x) + static_cast<uint64_t>(mStart) * L;
    const uint32_t inElems = coreM * L;
    const uint32_t inAlnElems = (inElems + 7U) & ~7U;
    if ((inElems & 7U) == 0U || (static_cast<uint64_t>(M - mStart) * L) >= inAlnElems) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(512U), gmX, 0, 1U,
                        static_cast<uint16_t>(inAlnElems >> 3U), 0U, 0U);
    } else {
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(512U), gmX, 0, 1U,
                                  inElems << 2U, 0U, 0U, 0U, 0U);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    icache_preload(1);
    const uint32_t P = static_cast<uint32_t>((prm.pack0 >> 12U) & 0xFFULL);
    const uint32_t D = static_cast<uint32_t>((prm.pack0 >> 20U) & 0xFFULL);
    NsPeo::Vnchw16StoreMask(reinterpret_cast<__gm__ int8_t*>(prm.pad_mask), blkIdx,
                            static_cast<uint32_t>((prm.pack1 >> 13U) & 0xFFULL),
                            static_cast<uint32_t>((prm.pack1 >> 21U) & 0xFFFFFULL),
                            static_cast<uint32_t>((prm.pack1 >> 41U) & 0xFFULL),
                            M * P, static_cast<uint32_t>((prm.pack1 >> 49U) & 0x1FFFULL) << 5U);
    __gm__ uint32_t* gmZ = reinterpret_cast<__gm__ uint32_t*>(prm.z) + static_cast<uint64_t>(mStart) * (P * D);
    NsPeo::RunVnchw16Compute(prm.pack0, prm.pack2, coreM, inElems, gmZ);
}

__global__ __vector__ __attribute__((minsize, aligned(128))) void peo_bulk_copy_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint64_t totalElems, uint64_t totalMaskBytes,
    uint32_t baseB16, uint32_t remB16, uint32_t maskBaseB, uint32_t maskRemB)
{
    constexpr uint32_t kChunkElems = 14336U;
    const uint32_t blkIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
    __gm__ uint32_t* gmX = reinterpret_cast<__gm__ uint32_t*>(x);
    __gm__ uint32_t* gmZ = reinterpret_cast<__gm__ uint32_t*>(z);
    __gm__ int8_t* gmMask = reinterpret_cast<__gm__ int8_t*>(pad_mask);
    const uint64_t bIdx = static_cast<uint64_t>(blkIdx);
    const uint64_t bStart = bIdx * baseB16 + ((blkIdx < remB16) ? bIdx : static_cast<uint64_t>(remB16));
    const uint64_t bCount = static_cast<uint64_t>(baseB16) + ((blkIdx < remB16) ? 1ULL : 0ULL);
    const uint64_t eStart = bStart << 4U;
    uint64_t eEnd = (bStart + bCount) << 4U;
    if (eEnd > totalElems) {
        eEnd = totalElems;
    }
    const bool useVecMask = (totalMaskBytes > 128ULL);
    if (bCount == 0ULL || eStart >= totalElems) {
        NsPeo::StoreGmMaskSliceRaw(gmMask, totalMaskBytes, blkIdx, maskBaseB, maskRemB, 1U, 0U, useVecMask);
        return;
    }
    const uint64_t coreElems = eEnd - eStart;
    const uint32_t c0Elems = (coreElems > kChunkElems) ? kChunkElems : static_cast<uint32_t>(coreElems);
    NsPeo::RawLoadU32(0U, gmX + eStart, c0Elems);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
    NsPeo::StoreGmMaskSliceRaw(gmMask, totalMaskBytes, blkIdx, maskBaseB, maskRemB, 1U, 114688U, useVecMask);
    if (coreElems <= kChunkElems) {
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_MTE3>(EVENT_ID0);
        NsPeo::RawStoreU32(gmZ + eStart, 0U, c0Elems);
        return;
    }
    NsPeo::RunBulkCopyLoop(gmX, gmZ, eStart, eEnd, kChunkElems);
}

__global__ __vector__ __attribute__((minsize, aligned(128))) void peo_general_batch_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint32_t M, uint32_t L, uint32_t P, uint32_t D, uint32_t S,
    uint32_t stepM, uint32_t baseB, uint32_t remB, uint32_t maskBaseB, uint32_t maskRemB)
{
    NsPeo::RunGeneralBatchDevice(x, z, pad_mask, M, L, P, D, S, stepM, baseB, remB, maskBaseB, maskRemB);
}

__global__ __vector__ __attribute__((minsize, aligned(128))) void peo_general_fallback_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, uint32_t M, uint32_t L, uint32_t P, uint32_t D, uint32_t S,
    uint32_t padLast, uint32_t maskVal, uint32_t stepUnit,
    uint32_t baseB, uint32_t remB, uint32_t maskBaseB, uint32_t maskRemB)
{
    NsPeo::RunGeneralFallbackDevice(
        x, z, pad_mask, M, L, P, D, S, padLast, maskVal, stepUnit, baseB, remB, maskBaseB, maskRemB);
}

#include "peo_dispatch.h"

extern "C" void run_kernel(
    GM_ADDR x, const TensorGroupInfo& info_x, GM_ADDR z, const TensorGroupInfo& info_z,
    GM_ADDR pad_mask, const TensorGroupInfo& info_pad_mask,
    int64_t availableCoreNum, aclrtStream stream,
    int64_t patch_len, int64_t stride, const char* pad)
{
    (void)info_z;
    (void)info_pad_mask;
    NsPeoHost::PeoCtx c{};
    if (!NsPeoHost::BuildPeoCtx(info_x, availableCoreNum, patch_len, stride, pad, c)) {
        return;
    }
    if (c.L < c.D) {
        NsPeoHost::LaunchShortPad(x, z, pad_mask, stream, c);
        return;
    }
    if (c.S == c.D && c.pd64 == static_cast<uint64_t>(c.L)) {
        NsPeoHost::LaunchBulkCopy(x, z, pad_mask, stream, c);
        return;
    }
    const uint32_t lUse = (c.P - 1U) * c.S + c.D;
    if (NsPeoHost::TryTinyOverlap(x, z, pad_mask, stream, c, lUse)) {
        return;
    }
    if (c.D == (c.S << 1U) && (((c.L | c.S) & 7U) == 0U) && c.M >= 4U && (c.L + c.pd64) <= 20480ULL) {
        const uint32_t sBlk = c.S >> 3U;
        if (NsPeoHost::TryHalfOvlp1Row(x, z, pad_mask, stream, c, sBlk) ||
            NsPeoHost::TryHalfOvlpBatched(x, z, pad_mask, stream, c, sBlk)) {
            return;
        }
    }
    NsPeoHost::LaunchGeneralGather(x, z, pad_mask, stream, c, lUse);
}
#endif  // PEO_OPP_BUILD
