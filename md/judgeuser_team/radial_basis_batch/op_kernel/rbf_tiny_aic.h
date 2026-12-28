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

#if defined(__DAV_C220_VEC__)
#define RBF_TINY_AIV_2K   __attribute__((aligned(2048)))
#define RBF_TINY_AIV_1K   __attribute__((aligned(1024)))
#define RBF_TINY_AIV_512  __attribute__((aligned(512)))
#define RBF_TINY_AIC_2K   __attribute__((aligned(64)))
#define RBF_TINY_AIC_512  __attribute__((aligned(64)))
#elif defined(__DAV_C220_CUBE__)
#define RBF_TINY_AIV_2K   __attribute__((aligned(64)))
#define RBF_TINY_AIV_1K   __attribute__((aligned(64)))
#define RBF_TINY_AIV_512  __attribute__((aligned(64)))
#define RBF_TINY_AIC_2K   __attribute__((aligned(2048)))
#define RBF_TINY_AIC_512  __attribute__((aligned(512)))
#else
#define RBF_TINY_AIV_2K
#define RBF_TINY_AIV_1K
#define RBF_TINY_AIV_512
#define RBF_TINY_AIC_2K
#define RBF_TINY_AIC_512
#endif

#if defined(__DAV_C220_CUBE__)
static __aicore__ __attribute__((noinline, minsize)) void RbfMicroNb2P5FallbackAic(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots,
    float r_c, float r_min, float negSpInvRc, float invSpan);
static __aicore__ __attribute__((noinline, minsize)) void RbfMicroNb8Tiny8ActiveAic(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots,
    float r_c, float r_min, float negSpInvRc, float invSpan);
#endif

namespace NsRadialBasis {

__aicore__ inline void Nb2FillConstMat(uint32_t curSlots, uint64_t f12Bits, uint32_t mAligned16)
{
#if defined(__DAV_C220_CUBE__)
    const uint32_t f1Bits = static_cast<uint32_t>(f12Bits);
    const uint32_t f2Bits = static_cast<uint32_t>(f12Bits >> 32U);
    auto* cB = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    create_cbuf_matrix(cB, (1LL << 16) | 1LL, f1Bits);
    create_cbuf_matrix(cB + 8U, (1LL << 16) | 1LL, f2Bits);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    create_ca_matrix(reinterpret_cast<__ca__ uint32_t*>(0U),
                     (static_cast<int64_t>(mAligned16) << 16) | 1LL, 0x3e000000U);
    set_nd_para(1ULL);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_cb(reinterpret_cast<__cb__ float*>(0U),
                    reinterpret_cast<__cbuf__ float*>(0U), 0, 1, 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(reinterpret_cast<__cc__ float*>(0U), reinterpret_cast<__ca__ float*>(0U),
        reinterpret_cast<__cb__ float*>(0U), curSlots, 8, 16, 3, 0, 0, 1);
#else
    (void)curSlots;
    (void)f12Bits;
    (void)mAligned16;
#endif
}

__aicore__ inline void MicroNb1Waves(float r_c, float r_min)
{
#if defined(__DAV_C220_VEC__)
    auto* ps0 = reinterpret_cast<__ubuf__ float*>(kGenOffS0E);
    auto* ps2 = reinterpret_cast<__ubuf__ float*>(kGenOffS2E);
    auto* posMskPtr = reinterpret_cast<__ubuf__ uint16_t*>(kGenOffS4E);
    vmins(RbfUbP(0U), reinterpret_cast<__ubuf__ float*>(kGenOffD), r_c, 1U, 1U, 1U, 8U, 8U);
    vshr(reinterpret_cast<__ubuf__ int32_t*>(RbfUbP(3U)),
         reinterpret_cast<__ubuf__ int32_t*>(kGenOffIdx), 31, 1U, 1U, 1U, 8U, 8U, false);
    pipe_barrier(PIPE_V);
    vmaxs(RbfUbP(0U), RbfUbP(0U), r_min, 1U, 1U, 1U, 8U, 8U);
    vnot(posMskPtr, reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(3U)), 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmla(RbfUbC(0U), RbfUbP(0U), RbfUbC(1U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(2U), RbfUbP(0U), RbfUbC(3U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbC(0U), RbfUbC(0U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps0, RbfUbC(2U), RbfUbC(2U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(0U)),
         reinterpret_cast<__ubuf__ uint16_t*>(RbfUbC(0U)), posMskPtr, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbP(4U), RbfUbP(4U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps2, ps0, ps0, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(4U), ps0, RbfUbC(5U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(6U), ps0, RbfUbC(7U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbP(4U), RbfUbP(0U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(4U), RbfUbC(6U), ps2, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(0U), RbfUbP(4U), RbfUbC(4U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
#else
    (void)r_c; (void)r_min;
#endif
}

__aicore__ inline void MicroNb1RunVec(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
#if defined(__DAV_C220_VEC__)
    const uint16_t blks = static_cast<uint16_t>(curSlots >> 3U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffD), reinterpret_cast<__gm__ void*>(d),
                    0, 1U, blks, 0U, 0U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffIdx), reinterpret_cast<__gm__ void*>(idx),
                    0, 1U, blks, 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RbfVdup(RbfUbC(4U), kCs3_0, 1U);
    RbfVdup(RbfUbC(5U), kCs3_1, 1U);
    RbfVdup(RbfUbC(6U), kCs3_2, 1U);
    RbfVdup(RbfUbC(7U), kCs3_3, 1U);
    PreDupVmlaParams03(1U, r_c, r_min, negSpInvRc, invSpan);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    MicroNb1Waves(r_c, r_min);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(rbf), reinterpret_cast<__ubuf__ void*>(RbfUbP(0U)),
                    0, 1U, blks, 0U, 0U);
#else
    (void)d; (void)idx; (void)rbf; (void)curSlots;
    (void)r_c; (void)r_min; (void)negSpInvRc; (void)invSpan;
#endif
}

__aicore__ inline void Pack16LoadDIdx(GM_ADDR d, GM_ADDR idx, uint32_t sStart, uint32_t curSlots)
{
    if ((curSlots & 7U) == 0U) {
        const uint16_t inBlks = static_cast<uint16_t>(curSlots >> 3U);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffD),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ float*>(d) + sStart),
                        0, 1U, inBlks, 0U, 0U);
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffIdx),
                        reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idx) + sStart),
                        0, 1U, inBlks, 0U, 0U);
    } else {
        const uint32_t inBytes = curSlots << 2U;
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(kGenOffD),
                                  reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ float*>(d) + sStart),
                                  0, 1U, inBytes, 0U, 0U, 0U, 0U);
        copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ void*>(kGenOffIdx),
                                  reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idx) + sStart),
                                  0, 1U, inBytes, 0U, 0U, 0U, 0U);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
}

__aicore__ inline void Pack16ReduceAndStore(GM_ADDR rbf, uint32_t sStart, uint32_t curSlots, uint32_t uNb)
{
    const uint8_t vnRep = static_cast<uint8_t>((curSlots + 15U) >> 4U);
    const uint16_t dstRS = (vnRep == 1U) ? 0U : 32U;
    const uint16_t srcRS = (vnRep == 1U) ? 0U : 2U;
    scatter_vnchwconv_b32(VA0, VA2, vnRep, dstRS, srcRS);
    scatter_vnchwconv_b32(VA4, VA6, vnRep, dstRS, srcRS);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(curSlots) * 16ULL);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(kGenOffCmpF32),
              reinterpret_cast<__ubuf__ uint32_t*>(kGenOffOutF32),
              reinterpret_cast<__ubuf__ uint32_t*>(kGenOffGmPat), 1U, 1U, 0U, 8U, 0U);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    auto* dstGm = reinterpret_cast<__gm__ float*>(rbf) + static_cast<uint64_t>(sStart) * static_cast<uint64_t>(uNb);
    if ((curSlots & 7U) == 0U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dstGm),
                        reinterpret_cast<__ubuf__ void*>(kGenOffCmpF32),
                        0, 1U, static_cast<uint16_t>((curSlots >> 3U) * uNb), 0U, 0U);
    } else {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(dstGm),
                                  reinterpret_cast<__ubuf__ void*>(kGenOffCmpF32),
                                  0, 1U, curSlots * uNb * 4U, 0U, 0U, 0U, 0U);
    }
}

}  // namespace NsRadialBasis

__global__ __schedmode__(1) __mix__(1, 1) RBF_TINY_AIC_2K void rbf_micro_nb2_p5_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots, uint64_t f12Bits,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
#if defined(__DAV_C220_CUBE__)
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(d), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(idx), 0);
    AscendC::SetHF32Mode(false);
    const uint32_t mAligned16 = (curSlots + 15U) & ~15U;
    NsRadialBasis::Nb2FillConstMat(curSlots, f12Bits, mAligned16);
    copy_matrix_cc_to_gm(reinterpret_cast<__gm__ float*>(rbf), reinterpret_cast<__cc__ float*>(0U),
                         0, 2, curSlots, 2, mAligned16, 3, QuantMode_t::NoQuant, 0, false, true);
    const float rMinLim = r_min + 5.0e-8f * (r_c - r_min);
    const __gm__ float* dGm = reinterpret_cast<const __gm__ float*>(d);
    const __gm__ uint64_t* idx64 = reinterpret_cast<const __gm__ uint64_t*>(idx);
    uint64_t negIdxOr = 0ULL;
    uint32_t okD = 1U;
    #pragma unroll 1
    for (uint32_t i = 0U; i < curSlots; i += 8U) {
        const uint32_t h = i >> 1U;
        negIdxOr |= idx64[h] | idx64[h + 1U] | idx64[h + 2U] | idx64[h + 3U];
        okD &= static_cast<uint32_t>(dGm[i] <= rMinLim) & static_cast<uint32_t>(dGm[i + 1U] <= rMinLim)
            & static_cast<uint32_t>(dGm[i + 2U] <= rMinLim) & static_cast<uint32_t>(dGm[i + 3U] <= rMinLim)
            & static_cast<uint32_t>(dGm[i + 4U] <= rMinLim) & static_cast<uint32_t>(dGm[i + 5U] <= rMinLim)
            & static_cast<uint32_t>(dGm[i + 6U] <= rMinLim) & static_cast<uint32_t>(dGm[i + 7U] <= rMinLim);
    }
    if (__builtin_expect((okD != 0U) && ((negIdxOr & 0x8000000080000000ULL) == 0ULL), 1)) {
        return;
    }
    RbfMicroNb2P5FallbackAic(d, idx, rbf, curSlots, r_c, r_min, negSpInvRc, invSpan);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) RBF_TINY_AIC_512 void rbf_micro_nb8_tiny8_p5_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots,
    float r_c, float r_min, float negSpInvRc, float invSpan, float rZero)
{
#if defined(__DAV_C220_CUBE__)
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(d), 0);
    dc_preload(reinterpret_cast<__gm__ uint64_t*>(idx), 0);
    auto* cOut = reinterpret_cast<__cbuf__ uint32_t*>(0U);
    create_cbuf_matrix(cOut, (static_cast<int64_t>(curSlots) << 16) | 1LL, 0U);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_cbuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(rbf), cOut, 0, 1, static_cast<uint16_t>(curSlots), 0, 0);
    const __gm__ float* dGm = reinterpret_cast<const __gm__ float*>(d);
    const __gm__ int32_t* idxGm = reinterpret_cast<const __gm__ int32_t*>(idx);
    uint32_t anyActive = 0U;
    #pragma unroll 1
    for (uint32_t i = 0U; i < curSlots; ++i) {
        anyActive |= static_cast<uint32_t>(idxGm[i] >= 0) & static_cast<uint32_t>(dGm[i] < rZero);
    }
    if (__builtin_expect(anyActive != 0U, 0)) {
        RbfMicroNb8Tiny8ActiveAic(d, idx, rbf, curSlots, r_c, r_min, negSpInvRc, invSpan);
    }
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) RBF_TINY_AIV_512 void rbf_micro_nb1_p5_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
    NsRadialBasis::MicroNb1RunVec(d, idx, rbf, curSlots, r_c, r_min, negSpInvRc, invSpan);
}

__global__ __vector__ RBF_TINY_AIV_2K void rbf_micro_pack16_p5_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t packedMeta,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
    using namespace NsRadialBasis;
    icache_preload(1);
    const uint32_t totalSlots = packedMeta & 0xFFFFU;
    const uint32_t uNb = (packedMeta >> 16U) & 0xFFU;
    const uint32_t sStart = static_cast<uint32_t>(get_block_idx()) << 6U;
    if (sStart >= totalSlots) return;
    const uint32_t rem = totalSlots - sStart;
    const uint32_t curSlots = (rem < 64U) ? rem : 64U;
    Pack16LoadDIdx(d, idx, sStart, curSlots);
    auto* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
    StartWriteVa16(vaBase, kGenOffOutF32, kGenOffPlanes, kGenPlaneByte);
    PreDupVmlaConst234<16U>(1U);
    PreDupVmlaParams03(1U, r_c, r_min, negSpInvRc, invSpan);
    PreDupVmlaEstrinP5(1U);
    const uint32_t m16 = (1U << uNb) - 1U;
    vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(kGenOffGmPat), m16 | (m16 << 16U), 1U, 1U, 1U, 8U, 8U);
    FinishLoadVa16(vaBase);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawWaveCompressedP5Compute<15U, false>(
        reinterpret_cast<__ubuf__ float*>(kGenOffPlanes),
        reinterpret_cast<__ubuf__ float*>(kGenOffD),
        reinterpret_cast<__ubuf__ int32_t*>(kGenOffIdx), 1U, uNb, r_c, r_min);
    Pack16ReduceAndStore(rbf, sStart, curSlots, uNb);
}
