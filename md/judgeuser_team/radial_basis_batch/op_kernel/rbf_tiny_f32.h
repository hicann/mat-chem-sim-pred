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

namespace NsRadialBasis {

__aicore__ inline void Nb16McEstrinTail(uint8_t reps, float cs0, float cs1, float cs2, float cs3,
                                        float cq0, float cq1, float cq2, float cq3)
{
    auto* s0E = reinterpret_cast<__ubuf__ float*>(kGenOffS0E);
    auto* s1O = reinterpret_cast<__ubuf__ float*>(kGenOffS1O);
    auto* s2E = reinterpret_cast<__ubuf__ float*>(kGenOffS2E);
    vmul(s2E, s0E, s0E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(RbfUbP(1U), s0E, cs1, reps, 1U, 1U, 8U, 8U);
    vmuls(RbfUbP(3U), s0E, cs3, reps, 1U, 1U, 8U, 8U);
    vmuls(RbfUbP(7U), s0E, cq1, reps, 1U, 1U, 8U, 8U);
    vmuls(s1O, s0E, cq3, reps, 1U, 1U, 8U, 8U);
    vmul(RbfUbP(4U), RbfUbP(4U), RbfUbP(4U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vadds(RbfUbP(1U), RbfUbP(1U), cs0, reps, 1U, 1U, 8U, 8U);
    vadds(RbfUbP(3U), RbfUbP(3U), cs2, reps, 1U, 1U, 8U, 8U);
    vadds(RbfUbP(7U), RbfUbP(7U), cq0, reps, 1U, 1U, 8U, 8U);
    vadds(s1O, s1O, cq2, reps, 1U, 1U, 8U, 8U);
    vmul(RbfUbP(4U), RbfUbP(4U), RbfUbP(2U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(1U), RbfUbP(3U), s2E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(7U), s1O, s2E, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(0U), RbfUbP(4U), RbfUbP(1U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(s1O, s0E, RbfUbP(7U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void Nb16McWaves1To7(uint8_t reps, float r_c, float r_min, float invSpan, float cEnv5)
{
    const float invSp2 = invSpan * invSpan;
    const float invSp4 = invSp2 * invSp2;
    const float invSp6 = invSp4 * invSp2;
    const float invSp8 = invSp4 * invSp4;
    auto* s0E = reinterpret_cast<__ubuf__ float*>(kGenOffS0E);
    auto* posMskPtr = reinterpret_cast<__ubuf__ uint16_t*>(kGenOffS4E);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vmins(RbfUbP(0U), reinterpret_cast<__ubuf__ float*>(kGenOffD), r_c, reps, 1U, 1U, 8U, 8U);
    vshr(reinterpret_cast<__ubuf__ int32_t*>(RbfUbP(3U)),
         reinterpret_cast<__ubuf__ int32_t*>(kGenOffIdx), 31, reps, 1U, 1U, 8U, 8U, false);
    pipe_barrier(PIPE_V);
    vmaxs(RbfUbP(0U), RbfUbP(0U), r_min, reps, 1U, 1U, 8U, 8U);
    vnot(posMskPtr, reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(3U)), reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vadds(RbfUbP(2U), RbfUbP(0U), -r_c, reps, 1U, 1U, 8U, 8U);
    vadds(RbfUbP(5U), RbfUbP(0U), -r_min, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbP(2U), RbfUbP(2U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(s0E, RbfUbP(5U), RbfUbP(5U), reps, 1U, 1U, 1U, 8U, 8U, 8U);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(2U)),
         reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(2U)), posMskPtr, reps, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    Nb16McEstrinTail(reps, cEnv5 * kCs3_0, cEnv5 * kCs3_1 * invSp2, cEnv5 * kCs3_2 * invSp4,
                     cEnv5 * kCs3_3 * invSp6, kCq3_0 * invSp2, kCq3_1 * invSp4,
                     kCq3_2 * invSp6, kCq3_3 * invSp8);
}

__aicore__ inline void Nb8ShadowZeroAndPreDup(
    uint32_t curSlots, GM_ADDR rbf, float r_c, float r_min, float negSpInvRc, float invSpan)
{
    vector_dup(reinterpret_cast<__ubuf__ float*>(kGenOffCmpF32), 0.0f, 8U, 1U, 1U, 8U, 8U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID1);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(rbf),
                    reinterpret_cast<__ubuf__ void*>(kGenOffCmpF32),
                    0, 1U, static_cast<uint16_t>(curSlots), 0U, 0U);
    auto* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
    StartWriteVa8(vaBase, kGenOffOutF32, kGenOffPlanes, kGenPlaneByte);
    PreDupVmlaConst234<8U>(1U);
    PreDupVmlaParams03(1U, r_c, r_min, negSpInvRc, invSpan);
    PreDupVmlaEstrinP5(1U);
    FinishLoadVa8(vaBase);
}

__aicore__ inline void Nb8LoadAndFinishVa8(
    uint8_t reps, float r_c, float r_min, float negSpInvRc, float invSpan)
{
    auto* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
    StartWriteVa8(vaBase, kGenOffOutF32, kGenOffPlanes, kGenPlaneByte);
    PreDupVmlaConst234<8U>(reps);
    PreDupVmlaParams03(reps, r_c, r_min, negSpInvRc, invSpan);
    PreDupVmlaEstrinP5(reps);
    FinishLoadVa8(vaBase);
}

__aicore__ inline void Nb16McExpandAndStore(GM_ADDR rbf, uint32_t sStart, uint32_t curSlots, uint8_t reps)
{
    auto* pBase = reinterpret_cast<__ubuf__ float*>(kGenOffPlanes);
    auto* s0E = reinterpret_cast<__ubuf__ float*>(kGenOffS0E);
    auto* s1O = reinterpret_cast<__ubuf__ float*>(kGenOffS1O);
    auto* s2E = reinterpret_cast<__ubuf__ float*>(kGenOffS2E);
    auto* s3O = reinterpret_cast<__ubuf__ float*>(kGenOffS3O);
    auto* s4E = reinterpret_cast<__ubuf__ float*>(kGenOffS4E);
    RawExpandNb8NdSafe(RbfUbP(0U), RbfUbP(1U), RbfUbP(2U), RbfUbP(3U),
                       RbfUbP(4U), RbfUbP(5U), RbfUbP(6U), RbfUbP(7U), s0E, s1O, s2E, s3O, s4E, reps);
    vadds(s4E, s1O, 2.0f, reps, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    RawExpandNb9To16Super(pBase, kGenPlaneStr, s0E, s3O, 16U, reps);
    const uint8_t vnRep = static_cast<uint8_t>((curSlots + 15U) >> 4U);
    const uint16_t dstRS = (vnRep == 1U) ? 0U : 32U;
    const uint16_t srcRS = (vnRep == 1U) ? 0U : 2U;
    scatter_vnchwconv_b32(VA0, VA2, vnRep, dstRS, srcRS);
    scatter_vnchwconv_b32(VA4, VA6, vnRep, dstRS, srcRS);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(
                        reinterpret_cast<__gm__ float*>(rbf) + static_cast<uint64_t>(sStart) * 16ULL),
                    reinterpret_cast<__ubuf__ void*>(kGenOffOutF32),
                    0, 1U, static_cast<uint16_t>(curSlots * 2U), 0U, 0U);
}

}  // namespace NsRadialBasis

__global__ __vector__ RBF_TINY_AIV_2K void rbf_micro_nb16_mc_p5_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t packedQRem,
    float r_c, float r_min, float invSpan, float cEnv5)
{
    using namespace NsRadialBasis;
    icache_preload(1);
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t q = packedQRem & 0xFFFFU;
    const uint32_t r = packedQRem >> 16U;
    const uint32_t gStart = blkIdx * q + ((blkIdx < r) ? blkIdx : r);
    const uint32_t gCnt = q + ((blkIdx < r) ? 1U : 0U);
    const uint32_t sStart = gStart << 3U;
    const uint32_t curSlots = gCnt << 3U;
    if (curSlots == 0U) return;
    const uint16_t inBlks = static_cast<uint16_t>(gCnt);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffD),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ float*>(d) + sStart),
                    0, 1U, inBlks, 0U, 0U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffIdx),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idx) + sStart),
                    0, 1U, inBlks, 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    auto* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
    StartWriteVa16(vaBase, kGenOffOutF32, kGenOffPlanes, kGenPlaneByte);
    FinishLoadVa16(vaBase);
    const uint8_t reps = static_cast<uint8_t>((curSlots + 63U) >> 6U);
    Nb16McWaves1To7(reps, r_c, r_min, invSpan, cEnv5);
    Nb16McExpandAndStore(rbf, sStart, curSlots, reps);
}

__global__ __schedmode__(1) __mix__(1, 1) RBF_TINY_AIV_1K void rbf_micro_nb8_mid64_p5_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
#if defined(__DAV_C220_CUBE__)
    copy_gm_to_cbuf(reinterpret_cast<__cbuf__ uint32_t*>(0U), reinterpret_cast<__gm__ uint32_t*>(idx),
                    0, 1U, static_cast<uint16_t>(curSlots >> 3U), 0U, 0U, PAD_NONE);
#elif defined(__DAV_C220_VEC__)
    using namespace NsRadialBasis;
    const uint16_t inBlks = static_cast<uint16_t>(curSlots >> 3U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffD), reinterpret_cast<__gm__ void*>(d),
                    0, 1U, inBlks, 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    Nb8ShadowZeroAndPreDup(curSlots, rbf, r_c, r_min, negSpInvRc, invSpan);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vcmpvs_lt(reinterpret_cast<__ubuf__ uint8_t*>(kGenOffMLt),
              reinterpret_cast<__ubuf__ float*>(kGenOffD), r_c, 1U, 1U, 1U, 8U, 8U);
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    const uint64_t b0 = *reinterpret_cast<__ubuf__ uint64_t*>(kGenOffMLt);
    const uint64_t m0 = (curSlots == 64U) ? ~0ULL : ((1ULL << curSlots) - 1ULL);
    if (__builtin_expect((b0 & m0) == 0ULL, 1)) return;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffIdx), reinterpret_cast<__gm__ void*>(idx),
                    0, 1U, inBlks, 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID1);
    P5DeferredWaves1To8(reinterpret_cast<__ubuf__ float*>(kGenOffD), r_c, r_min);
    P5DeferredMaskAndFinishNb8(reinterpret_cast<__ubuf__ int32_t*>(kGenOffIdx));
    const uint8_t vnRep = static_cast<uint8_t>((curSlots + 15U) >> 4U);
    scatter_vnchwconv_b32(VA0, VA2, vnRep, (vnRep == 1U) ? 0U : 16U, (vnRep == 1U) ? 0U : 2U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    pipe_barrier(PIPE_MTE3);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(rbf), reinterpret_cast<__ubuf__ void*>(kGenOffOutF32),
                    0, 1U, static_cast<uint16_t>(curSlots), 0U, 0U);
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) RBF_TINY_AIV_1K void rbf_micro_nb8_p4_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
#if defined(__DAV_C220_VEC__)
    using namespace NsRadialBasis;
    const uint16_t inBlks = static_cast<uint16_t>(curSlots >> 3U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffD), reinterpret_cast<__gm__ void*>(d),
                    0, 1U, inBlks, 0U, 0U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffIdx), reinterpret_cast<__gm__ void*>(idx),
                    0, 1U, inBlks, 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    auto* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
    StartWriteVa8(vaBase, kGenOffOutF32, kGenOffPlanes, kGenPlaneByte);
    PreDupVmlaParams03(1U, r_c, r_min, negSpInvRc, invSpan);
    PreDupVmlaU6P4(1U);
    FinishLoadVa8(vaBase);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawWaveCompressedP4Nb8Compute(reinterpret_cast<__ubuf__ float*>(kGenOffPlanes),
                                  reinterpret_cast<__ubuf__ float*>(kGenOffD),
                                  reinterpret_cast<__ubuf__ int32_t*>(kGenOffIdx), 1U, r_c, r_min);
    const uint8_t vnRep = static_cast<uint8_t>((curSlots + 15U) >> 4U);
    scatter_vnchwconv_b32(VA0, VA2, vnRep, (vnRep == 1U) ? 0U : 16U, (vnRep == 1U) ? 0U : 2U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(rbf), reinterpret_cast<__ubuf__ void*>(kGenOffOutF32),
                    0, 1U, static_cast<uint16_t>(curSlots), 0U, 0U);
#endif
}

__aicore__ inline void TinyF32LoadAndSignal(GM_ADDR d, GM_ADDR idx, uint32_t curSlots)
{
    const uint16_t inBlks = static_cast<uint16_t>(curSlots >> 3U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(NsRadialBasis::kGenOffD), reinterpret_cast<__gm__ void*>(d),
                    0, 1U, inBlks, 0U, 0U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(NsRadialBasis::kGenOffIdx), reinterpret_cast<__gm__ void*>(idx),
                    0, 1U, inBlks, 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
}

__aicore__ inline void TinyF32FlushOut(GM_ADDR rbf, uint16_t outBlks)
{
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(rbf), reinterpret_cast<__ubuf__ void*>(NsRadialBasis::kGenOffOutF32),
                    0, 1U, outBlks, 0U, 0U);
}

__global__ __schedmode__(1) __mix__(1, 1) RBF_TINY_AIV_1K void rbf_micro_nb16_1c_p5_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots, float r_c, float r_min, float negSpInvRc, float invSpan)
{
#if defined(__DAV_C220_VEC__)
    using namespace NsRadialBasis;
    TinyF32LoadAndSignal(d, idx, curSlots);
    StartWriteVa16(reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0),
                    kGenOffOutF32, kGenOffPlanes, kGenPlaneByte);
    PreDupVmlaConst234<16U>(1U);
    PreDupVmlaParams03(1U, r_c, r_min, negSpInvRc, invSpan);
    PreDupVmlaEstrinP5(1U);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawWaveCompressedP5Compute<16U, true>(reinterpret_cast<__ubuf__ float*>(kGenOffPlanes),
                                          reinterpret_cast<__ubuf__ float*>(kGenOffD),
                                          reinterpret_cast<__ubuf__ int32_t*>(kGenOffIdx), 1U, 16U, r_c, r_min);
    const uint8_t vnRep = static_cast<uint8_t>((curSlots + 15U) >> 4U);
    const uint16_t dstRS = (vnRep == 1U) ? 0U : 32U;
    const uint16_t srcRS = (vnRep == 1U) ? 0U : 2U;
    scatter_vnchwconv_b32(VA0, VA2, vnRep, dstRS, srcRS);
    scatter_vnchwconv_b32(VA4, VA6, vnRep, dstRS, srcRS);
    TinyF32FlushOut(rbf, static_cast<uint16_t>(curSlots * 2U));
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) RBF_TINY_AIV_1K void rbf_micro_nb8_tiny16_p5_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots, float r_c, float r_min, float negSpInvRc, float invSpan)
{
#if defined(__DAV_C220_VEC__)
    using namespace NsRadialBasis;
    TinyF32LoadAndSignal(d, idx, curSlots);
    Nb8LoadAndFinishVa8(1U, r_c, r_min, negSpInvRc, invSpan);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawWaveCompressedP5Compute<8U, false>(reinterpret_cast<__ubuf__ float*>(kGenOffPlanes),
                                          reinterpret_cast<__ubuf__ float*>(kGenOffD),
                                          reinterpret_cast<__ubuf__ int32_t*>(kGenOffIdx), 1U, 8U, r_c, r_min);
    scatter_vnchwconv_b32(VA0, VA2, 1U, 0U, 0U);
    TinyF32FlushOut(rbf, static_cast<uint16_t>(curSlots));
#endif
}

__global__ __schedmode__(1) __mix__(1, 1) RBF_TINY_AIV_512 void rbf_micro_nb8_2c_p5_f32_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t packedInBlks,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
#if defined(__DAV_C220_VEC__)
    using namespace NsRadialBasis;
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t halfBlks = packedInBlks >> 16U;
    const uint32_t inBlks = blkIdx ? (packedInBlks & 0xFFFFU) : halfBlks;
    const uint32_t byteOff = blkIdx ? (halfBlks << 5U) : 0U;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffD), reinterpret_cast<__gm__ void*>(d + byteOff),
                    0, 1U, static_cast<uint16_t>(inBlks), 0U, 0U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffIdx), reinterpret_cast<__gm__ void*>(idx + byteOff),
                    0, 1U, static_cast<uint16_t>(inBlks), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    Nb8LoadAndFinishVa8(2U, r_c, r_min, negSpInvRc, invSpan);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    RawWaveCompressedP5Compute<8U, false>(reinterpret_cast<__ubuf__ float*>(kGenOffPlanes),
                                          reinterpret_cast<__ubuf__ float*>(kGenOffD),
                                          reinterpret_cast<__ubuf__ int32_t*>(kGenOffIdx), 2U, 8U, r_c, r_min);
    scatter_vnchwconv_b32(VA0, VA2, 8U, 16U, 2U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(rbf + (byteOff << 3U)),
                    reinterpret_cast<__ubuf__ void*>(kGenOffOutF32),
                    0, 1U, static_cast<uint16_t>(inBlks << 3U), 0U, 0U);
#endif
}
