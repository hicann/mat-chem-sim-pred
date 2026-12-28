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

#include "rbf_common.h"

namespace NsRadialBasis {

struct GenCtx {
    int32_t dtype;
    uint32_t uNb;
    int32_t pOrder;
    bool needPack;
    float r_c;
    float r_min;
    float negSpInvRc;
    float invSpan;
};

__aicore__ inline void GenSetupVaAndPat(uint32_t uNb, bool needPack)
{
    if (uNb <= 1U || uNb > 16U) return;
    auto* vaDst0 = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
    auto* vaSrc0 = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaS0);
    auto* vaDst1 = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD1);
    auto* vaSrc1 = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaS1);
    if (uNb <= 8U) {
        WriteVaDst8(vaDst0, kGenOffOutF32);
        WriteVaSrc8(vaSrc0, kGenOffPlanes, kGenPlaneByte, uNb);
    } else {
        WriteVaDst16Pair(vaDst0, vaDst1, kGenOffOutF32);
        WriteVaSrc8(vaSrc0, kGenOffPlanes, kGenPlaneByte, 8U);
        WriteVaSrc8(vaSrc1, kGenOffPlanes + 8U * kGenPlaneByte, kGenPlaneByte, uNb - 8U);
    }
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    vld_va_reg(VA0, vaDst0, L128); vld_va_reg(VA1, vaDst0, H128);
    vld_va_reg(VA2, vaSrc0, L128); vld_va_reg(VA3, vaSrc0, H128);
    if (uNb > 8U) {
        vld_va_reg(VA4, vaDst1, L128); vld_va_reg(VA5, vaDst1, H128);
        vld_va_reg(VA6, vaSrc1, L128); vld_va_reg(VA7, vaSrc1, H128);
    }
    if (!needPack) return;
    const uint32_t m = (1U << uNb) - 1U;
    const uint32_t patWord = (uNb < 8U) ? (m | (m << 8U) | (m << 16U) | (m << 24U)) : (m | (m << 16U));
    AscendC::LocalTensor<uint32_t> ubGmPat(AscendC::TPosition::VECCALC, kGenOffGmPat, 192U);
    AscendC::Duplicate<uint32_t>(ubGmPat, patWord, 192U);
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
}

__aicore__ inline AscendC::LocalTensor<float> GenExpandAndPack(uint32_t curSlots, uint8_t reps, const GenCtx& ctx)
{
    AscendC::LocalTensor<float> planes(AscendC::TPosition::VECCALC, kGenOffPlanes, 16U * kGenPlaneStr);
    if (ctx.uNb <= 1U) return planes[0U];
    auto* pBase = reinterpret_cast<__ubuf__ float*>(kGenOffPlanes);
    auto* ps0 = reinterpret_cast<__ubuf__ float*>(kGenOffS0E);
    auto* ps1 = reinterpret_cast<__ubuf__ float*>(kGenOffS1O);
    auto* ps2 = reinterpret_cast<__ubuf__ float*>(kGenOffS2E);
    auto* ps3 = reinterpret_cast<__ubuf__ float*>(kGenOffS3O);
    auto* ps4 = reinterpret_cast<__ubuf__ float*>(kGenOffS4E);
    RawExpandNb8NdSafe(RbfUbP(0U), RbfUbP(1U), RbfUbP(2U), RbfUbP(3U),
                       RbfUbP(4U), RbfUbP(5U), RbfUbP(6U), RbfUbP(7U), ps0, ps1, ps2, ps3, ps4, reps);
    if (ctx.uNb > 8U) {
        RawExpandNb9To16Super(pBase, kGenPlaneStr, ps0, ps3, ctx.uNb, reps);
    }
    const uint8_t vnRep = static_cast<uint8_t>((curSlots + 15U) >> 4U);
    if (ctx.uNb <= 8U) {
        scatter_vnchwconv_b32(VA0, VA2, vnRep, (vnRep == 1U) ? 0U : 16U, (vnRep == 1U) ? 0U : 2U);
    } else {
        const uint16_t dstRS = (vnRep == 1U) ? 0U : 32U;
        const uint16_t srcRS = (vnRep == 1U) ? 0U : 2U;
        scatter_vnchwconv_b32(VA0, VA2, vnRep, dstRS, srcRS);
        scatter_vnchwconv_b32(VA4, VA6, vnRep, dstRS, srcRS);
    }
    pipe_barrier(PIPE_V);
    AscendC::LocalTensor<float> ubOutF32(AscendC::TPosition::VECCALC, kGenOffOutF32, 16U * kGenMaxSlots);
    if (!ctx.needPack) return ubOutF32;
    AscendC::LocalTensor<float> ubCmpF32(AscendC::TPosition::VECCALC, kGenOffCmpF32, 16U * kGenMaxSlots);
    AscendC::LocalTensor<uint32_t> ubGmPat(AscendC::TPosition::VECCALC, kGenOffGmPat, 192U);
    uint64_t rsvd = 0ULL;
    const uint32_t totalSrcElems = curSlots * ((ctx.uNb < 8U) ? 8U : 16U);
    AscendC::GatherMask(ubCmpF32, ubOutF32, ubGmPat, true, totalSrcElems, {1U, 1U, 8U, 0U}, rsvd);
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    pipe_barrier(PIPE_V);
    return ubCmpF32;
}

__aicore__ inline void GenStoreTile(
    const AscendC::GlobalTensor<float>& gmRbfF32, const AscendC::GlobalTensor<half>& gmRbfHalf,
    const AscendC::LocalTensor<float>& finalF32, uint64_t outOff, uint32_t outElems, int32_t dtype)
{
    if (dtype == 1) {
        AscendC::LocalTensor<half> ubOutHalf(AscendC::TPosition::VECCALC, kGenOffOutH, 16U * kGenMaxSlots);
        const uint8_t castReps = static_cast<uint8_t>((outElems + 63U) >> 6U);
        AscendC::Cast<half, float, false>(ubOutHalf, finalF32, AscendC::RoundMode::CAST_RINT,
                                          AscendC::MASK_PLACEHOLDER, castReps, {1U, 1U, 4U, 8U});
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        CopyUbToGmHalf(gmRbfHalf[outOff], ubOutHalf, outElems);
    } else {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        CopyUbToGmF32(gmRbfF32[outOff], finalF32, outElems);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(EVENT_ID0);
}

__aicore__ inline void GenFlushScalarChunk(
    const AscendC::GlobalTensor<float>& gmRbfF32, const AscendC::GlobalTensor<half>& gmRbfHalf,
    uint64_t dstIdx, uint32_t cnt, int32_t dtype)
{
    AscendC::LocalTensor<float> ubOutF32(AscendC::TPosition::VECCALC, kGenOffOutF32, 16U * kGenMaxSlots);
    if (dtype == 1) {
        AscendC::LocalTensor<half> ubOutHalf(AscendC::TPosition::VECCALC, kGenOffOutH, 16U * kGenMaxSlots);
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
        AscendC::Cast<half, float, false>(ubOutHalf, ubOutF32, AscendC::RoundMode::CAST_RINT,
                                          AscendC::MASK_PLACEHOLDER, static_cast<uint8_t>((cnt + 63U) >> 6U),
                                          {1U, 1U, 4U, 8U});
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
        CopyUbToGmHalf(gmRbfHalf[dstIdx], ubOutHalf, cnt);
    } else {
        AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(EVENT_ID0);
        CopyUbToGmF32(gmRbfF32[dstIdx], ubOutF32, cnt);
    }
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
}

__aicore__ inline void GenRunLargeNbScalar(
    const AscendC::GlobalTensor<float>& gmRbfF32, const AscendC::GlobalTensor<half>& gmRbfHalf,
    uint64_t outOff, uint32_t curSlots, uint32_t uNb, int32_t dtype)
{
    AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
    auto* p0 = RbfUbP(0U);
    auto* ps1 = reinterpret_cast<__ubuf__ float*>(kGenOffS1O);
    auto* outPtr = reinterpret_cast<__ubuf__ float*>(kGenOffOutF32);
    for (uint32_t i = 0U; i < curSlots; ++i) {
        const float f1 = p0[i];
        const float c2 = ps1[i] + 2.0f;
        float prev2 = f1;
        float prev1 = c2 * f1;
        for (uint32_t ch = 0U; ch < uNb; ch += 256U) {
            const uint32_t cnt = (uNb - ch < 256U) ? (uNb - ch) : 256U;
            for (uint32_t j = 0U; j < cnt; ++j) {
                const uint32_t n = ch + j;
                float val = (n == 0U) ? prev2 : ((n == 1U) ? prev1 : (c2 * prev1 - prev2));
                if (n >= 2U) { prev2 = prev1; prev1 = val; }
                outPtr[j] = val;
            }
            GenFlushScalarChunk(gmRbfF32, gmRbfHalf, outOff + static_cast<uint64_t>(i) * uNb + ch, cnt, dtype);
        }
    }
}

__aicore__ inline void GenProcessTile(
    const AscendC::GlobalTensor<float>& gmDF32, const AscendC::GlobalTensor<half>& gmDHalf,
    const AscendC::GlobalTensor<int32_t>& gmIdx, const AscendC::GlobalTensor<float>& gmRbfF32,
    const AscendC::GlobalTensor<half>& gmRbfHalf, int64_t sCur, uint32_t curSlots, const GenCtx& ctx)
{
    AscendC::LocalTensor<int32_t> ubIdx(AscendC::TPosition::VECCALC, kGenOffIdx, kGenMaxSlots);
    AscendC::LocalTensor<float> ubD(AscendC::TPosition::VECCALC, kGenOffD, kGenMaxSlots);
    AscendC::LocalTensor<half> ubDHalf(AscendC::TPosition::VECCALC, kGenOffDHalf, kGenMaxSlots);
    AscendC::LocalTensor<float> planes(AscendC::TPosition::VECCALC, kGenOffPlanes, 16U * kGenPlaneStr);
    const uint8_t reps = static_cast<uint8_t>((curSlots + 63U) >> 6U);
    const uint64_t sOff = static_cast<uint64_t>(sCur);
    const uint64_t outOff = sOff * static_cast<uint64_t>(ctx.uNb);
    CopyGmToUbS32(ubIdx, gmIdx[sOff], curSlots);
    if (ctx.dtype == 1) CopyGmToUbHalf(ubDHalf, gmDHalf[sOff], curSlots);
    else CopyGmToUbF32(ubD, gmDF32[sOff], curSlots);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    if (ctx.dtype == 1) {
        AscendC::Cast<float, half, false>(ubD, ubDHalf, AscendC::RoundMode::CAST_NONE,
                                          AscendC::MASK_PLACEHOLDER, reps, {1U, 1U, 8U, 4U});
        pipe_barrier(PIPE_V);
    }
    RawOverlappedEnvEstrinF1D2(
        RbfUbP(0U), RbfUbP(1U), RbfUbP(2U), RbfUbP(3U), RbfUbP(4U), RbfUbP(5U), RbfUbP(6U), RbfUbP(7U),
        reinterpret_cast<__ubuf__ float*>(kGenOffS0E), reinterpret_cast<__ubuf__ float*>(kGenOffS1O),
        reinterpret_cast<__ubuf__ float*>(kGenOffS2E), reinterpret_cast<__ubuf__ float*>(kGenOffS3O),
        reinterpret_cast<__ubuf__ float*>(kGenOffS4E), reinterpret_cast<__ubuf__ float*>(kGenOffD),
        reinterpret_cast<__ubuf__ int32_t*>(kGenOffIdx), planes[4U * kGenPlaneStr],
        reps, -ctx.pOrder, ctx.r_c, ctx.r_min, ctx.negSpInvRc, ctx.invSpan);
    if (ctx.uNb <= 16U) {
        auto finalF32 = GenExpandAndPack(curSlots, reps, ctx);
        GenStoreTile(gmRbfF32, gmRbfHalf, finalF32, outOff, curSlots * ctx.uNb, ctx.dtype);
    } else {
        GenRunLargeNbScalar(gmRbfF32, gmRbfHalf, outOff, curSlots, ctx.uNb, ctx.dtype);
    }
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(EVENT_ID0);
}

__aicore__ inline void RunGeneralDevice(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, int64_t totalSlots, int64_t slotAlign,
    int32_t dtype, uint32_t uNb, int32_t pOrder, uint32_t launchBlks,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
    const int64_t blkIdx = static_cast<int64_t>(get_block_idx());
    const int64_t blkNum = (launchBlks > 0U) ? static_cast<int64_t>(launchBlks) : 1;
    const int64_t safeAlign = (slotAlign > 0) ? slotAlign : 1;
    const int64_t numGroups = (totalSlots + safeAlign - 1) / safeAlign;
    const int64_t grpPerCore = numGroups / blkNum;
    const int64_t grpRem = numGroups % blkNum;
    const int64_t grpStart = blkIdx * grpPerCore + ((blkIdx < grpRem) ? blkIdx : grpRem);
    const int64_t sStart = grpStart * safeAlign;
    int64_t sEnd = (grpStart + grpPerCore + ((blkIdx < grpRem) ? 1 : 0)) * safeAlign;
    if (sEnd > totalSlots) sEnd = totalSlots;
    if (sStart >= sEnd || uNb == 0U) return;
    set_ctrl(get_ctrl() & ~((3ULL << 6U) | (1ULL << 56U)));
    AscendC::SetMaskNorm();
    set_vector_mask(~0ULL, ~0ULL);
    AscendC::GlobalTensor<int32_t> gmIdx;
    AscendC::GlobalTensor<float> gmDF32, gmRbfF32;
    AscendC::GlobalTensor<half> gmDHalf, gmRbfHalf;
    gmIdx.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(idx));
    if (dtype == 1) {
        gmDHalf.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(d));
        gmRbfHalf.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rbf));
    } else {
        gmDF32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d));
        gmRbfF32.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rbf));
    }
    const bool needPack = (uNb != 1U && uNb != 8U && uNb != 16U && uNb <= 16U);
    const GenCtx ctx{dtype, uNb, pOrder, needPack, r_c, r_min, negSpInvRc, invSpan};
    GenSetupVaAndPat(uNb, needPack);
    int64_t sCur = sStart;
    #pragma unroll 1
    while (sCur < sEnd) {
        const int64_t rem = sEnd - sCur;
        const uint32_t curSlots = (rem < static_cast<int64_t>(kGenMaxSlots))
                                ? static_cast<uint32_t>(rem) : kGenMaxSlots;
        GenProcessTile(gmDF32, gmDHalf, gmIdx, gmRbfF32, gmRbfHalf, sCur, curSlots, ctx);
        sCur += static_cast<int64_t>(curSlots);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
}

}  // namespace NsRadialBasis

#if defined(__DAV_C220_CUBE__)
static __aicore__ inline float EvalP5EnvAndQ(
    float r, float r_c, float r_min, float negSpInvRc, float invSpan, float& zOut, float& envOut)
{
    const float w = (r - r_c) * negSpInvRc;
    const float u = (r - r_min) * invSpan;
    const float w2 = w * w;
    envOut = (w2 * w2) * w;
    zOut = u * u;
    return ((NsRadialBasis::kCq3_3 * zOut + NsRadialBasis::kCq3_2) * zOut +
            NsRadialBasis::kCq3_1) * zOut + NsRadialBasis::kCq3_0;
}

static __aicore__ __attribute__((noinline, minsize)) void RbfMicroNb2P5FallbackAic(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
    pipe_barrier(PIPE_ALL);
    const __gm__ float* dGm = reinterpret_cast<const __gm__ float*>(d);
    const __gm__ int32_t* idxGm = reinterpret_cast<const __gm__ int32_t*>(idx);
    auto* outF = reinterpret_cast<__gm__ float*>(rbf);
    const float wMin = (r_min - r_c) * negSpInvRc;
    const float wMin2 = wMin * wMin;
    const float f1Rmin = (wMin2 * wMin2) * wMin;
    const float rMinLim = r_min + 5.0e-8f * (r_c - r_min);
    #pragma unroll 1
    for (uint32_t i = 0U; i < curSlots; ++i) {
        const float dv = dGm[i];
        if (idxGm[i] < 0 || !(dv < r_c)) {
            outF[2U * i] = 0.0f;
            outF[2U * i + 1U] = 0.0f;
        } else if (dv <= rMinLim) {
            outF[2U * i] = f1Rmin;
            outF[2U * i + 1U] = f1Rmin + f1Rmin;
        } else {
            float z = 0.0f, env = 0.0f;
            const float q = EvalP5EnvAndQ(dv, r_c, r_min, negSpInvRc, invSpan, z, env);
            const float s = ((NsRadialBasis::kCs3_3 * z + NsRadialBasis::kCs3_2) * z +
                             NsRadialBasis::kCs3_1) * z + NsRadialBasis::kCs3_0;
            const float f1 = env * s;
            outF[2U * i] = f1;
            outF[2U * i + 1U] = f1 * (2.0f + z * q);
        }
    }
}

static __aicore__ __attribute__((noinline, minsize)) void RbfMicroNb8Tiny8ActiveAic(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t curSlots,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
    pipe_barrier(PIPE_ALL);
    const __gm__ float* dGm = reinterpret_cast<const __gm__ float*>(d);
    const __gm__ int32_t* idxGm = reinterpret_cast<const __gm__ int32_t*>(idx);
    auto* outF = reinterpret_cast<__gm__ float*>(rbf);
    #pragma unroll 1
    for (uint32_t i = 0U; i < curSlots; ++i) {
        const float dv = dGm[i];
        if (idxGm[i] < 0 || !(dv < r_c)) continue;
        float z = 0.0f, env = 0.0f;
        const float q = EvalP5EnvAndQ((dv < r_min) ? r_min : dv, r_c, r_min, negSpInvRc, invSpan, z, env);
        const float f1Base = env * (1.0f - z);
        if (f1Base < 1.17549435e-38f) continue;
        const float r4 = (((NsRadialBasis::kR4_4 * z + NsRadialBasis::kR4_3) * z +
                           NsRadialBasis::kR4_2) * z + NsRadialBasis::kR4_1) * z + NsRadialBasis::kR4_0;
        const float f1 = f1Base * r4;
        const float nd2 = z * q;
        const float f2 = (nd2 + 2.0f) * f1;
        const float nd4 = nd2 * (nd2 + 4.0f);
        const float c4 = nd4 + 2.0f;
        float a0 = f1, a1 = f2, b0 = (nd4 + 3.0f) * f1, b1 = c4 * f2;
        auto* rowF = outF + i * 8U;
        rowF[0] = a0; rowF[1] = a1; rowF[2] = b0; rowF[3] = b1;
        #pragma unroll 1
        for (uint32_t k = 4U; k < 8U; k += 2U) {
            const float n0 = c4 * b0 - a0;
            const float n1 = c4 * b1 - a1;
            rowF[k] = n0; rowF[k + 1U] = n1;
            a0 = b0; a1 = b1; b0 = n0; b1 = n1;
        }
    }
}
#endif

#ifndef RBF_OPP_BUILD
__global__ __vector__ __attribute__((minsize, aligned(64))) void rbf_general_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, int64_t totalSlots, int64_t slotAlign,
    int32_t dtype, uint32_t uNb, int32_t pOrder, uint32_t launchBlks,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
    NsRadialBasis::RunGeneralDevice(
        d, idx, rbf, totalSlots, slotAlign, dtype, uNb, pOrder, launchBlks, r_c, r_min, negSpInvRc, invSpan);
}
#endif  // RBF_OPP_BUILD
