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

constexpr float kF16Z3_S1_0 = 1.0f;
constexpr float kF16Z3_S1_1 = -1.64488542f;
constexpr float kF16Z3_S1_2 = 0.809708238f;
constexpr float kF16Z3_S1_3 = -0.175773576f;
constexpr float kF16Z3_S2_0 = 2.0f;
constexpr float kF16Z3_S2_1 = -13.1253004f;
constexpr float kF16Z3_S2_2 = 24.9602165f;
constexpr float kF16Z3_S2_3 = -17.776907f;
constexpr float kF16Z3_ND2_1 = -9.86946487f;
constexpr float kF16Z3_ND2_2 = 8.1008091f;
constexpr float kF16Z3_ND2_3 = -2.47234082f;

__aicore__ inline __ubuf__ half* RbfUbH(uint32_t i)
{
    return reinterpret_cast<__ubuf__ half*>(kGenOffOutF32 + i * 160U);
}

__aicore__ inline void WriteVa16B16(__ubuf__ uint64_t* vaBase)
{
    uint64_t d = 0x08F308F208F108F0ULL;
    uint64_t s = 0x03FF03FA03F503F0ULL;
    constexpr uint64_t kStepD = 0x0004000400040004ULL;
    constexpr uint64_t kStepS = 0x0014001400140014ULL;
    #pragma unroll 1
    for (uint32_t i = 0U; i < 4U; ++i) {
        vaBase[i] = d;
        vaBase[i + 4U] = s;
        d += kStepD;
        s += kStepS;
    }
}

__aicore__ inline void DupF16Const(__ubuf__ float* p, float val)
{
    vector_dup(p, val, 1U, 1U, 1U, 8U, 8U);
}

__aicore__ inline void PreDupF16Z3(float r_c, float r_min, float negSpInvRc, float invSpan)
{
    constexpr uint32_t CS = kGenConstStr;
    auto* cPtr = reinterpret_cast<__ubuf__ float*>(kGenOffConst);
    DupF16Const(cPtr, -r_c * negSpInvRc); cPtr += CS;
    DupF16Const(cPtr, negSpInvRc); cPtr += CS;
    DupF16Const(cPtr, -r_min * invSpan); cPtr += CS;
    DupF16Const(cPtr, invSpan); cPtr += CS;
    DupF16Const(cPtr, 2.0f); cPtr += CS;
    DupF16Const(cPtr, 3.0f); cPtr += CS;
    DupF16Const(cPtr, 4.0f); cPtr += CS;
    DupF16Const(cPtr, 2.0f); cPtr += CS;
    DupF16Const(cPtr, 3.0f); cPtr += CS;
    DupF16Const(cPtr, 4.0f); cPtr += CS;
    DupF16Const(cPtr, 2.0f); cPtr += 2U * CS;
    DupF16Const(cPtr, kF16Z3_S1_0); cPtr += CS;
    DupF16Const(cPtr, kF16Z3_S1_1); cPtr += CS;
    DupF16Const(cPtr, kF16Z3_S2_0); cPtr += CS;
    DupF16Const(cPtr, kF16Z3_S1_2); cPtr += CS;
    DupF16Const(cPtr, 4.0f); cPtr += CS;
    DupF16Const(cPtr, kF16Z3_S1_3); cPtr += 2U * CS;
    DupF16Const(cPtr, kF16Z3_S2_1); cPtr += 2U * CS;
    DupF16Const(cPtr, kF16Z3_S2_2); cPtr += 2U * CS;
    DupF16Const(cPtr, kF16Z3_S2_3); cPtr += 2U * CS;
    DupF16Const(cPtr, kF16Z3_ND2_2); cPtr += 2U * CS;
    DupF16Const(cPtr, kF16Z3_ND2_3); cPtr += 2U * CS;
    DupF16Const(cPtr, kF16Z3_ND2_1);
}

__aicore__ inline void F16Z3ClampAndSquares(float r_c, float r_min)
{
    auto* ps0 = reinterpret_cast<__ubuf__ float*>(kGenOffS0E);
    auto* posMskPtr = reinterpret_cast<__ubuf__ uint16_t*>(kGenOffS4E);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    vconv_f162f32(reinterpret_cast<__ubuf__ float*>(kGenOffD),
                  reinterpret_cast<__ubuf__ half*>(kGenOffDHalf), 1U, 1U, 1U, 8U, 4U);
    vshr(reinterpret_cast<__ubuf__ int32_t*>(RbfUbP(3U)),
         reinterpret_cast<__ubuf__ int32_t*>(kGenOffIdx), 31, 1U, 1U, 1U, 8U, 8U, false);
    pipe_barrier(PIPE_V);
    vmins(RbfUbP(0U), reinterpret_cast<__ubuf__ float*>(kGenOffD), r_c, 1U, 1U, 1U, 8U, 8U);
    vnot(posMskPtr, reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(3U)), 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmaxs(RbfUbP(0U), RbfUbP(0U), r_min, 1U, 1U, 1U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmla(RbfUbC(0U), RbfUbP(0U), RbfUbC(1U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(2U), RbfUbP(0U), RbfUbC(3U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vmul(RbfUbP(4U), RbfUbC(0U), RbfUbC(0U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps0, RbfUbC(2U), RbfUbC(2U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vand(reinterpret_cast<__ubuf__ uint16_t*>(RbfUbP(0U)),
         reinterpret_cast<__ubuf__ uint16_t*>(RbfUbC(0U)), posMskPtr, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void F16Z3EstrinWaves(__ubuf__ uint64_t* vaBase)
{
    auto* ps0 = reinterpret_cast<__ubuf__ float*>(kGenOffS0E);
    auto* ps1 = reinterpret_cast<__ubuf__ float*>(kGenOffS1O);
    auto* ps2 = reinterpret_cast<__ubuf__ float*>(kGenOffS2E);
    auto* ps3 = reinterpret_cast<__ubuf__ float*>(kGenOffS3O);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    vld_va_reg(VA0, vaBase + 0U, L128);
    vmla(RbfUbC(12U), ps0, RbfUbC(13U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(15U), ps0, RbfUbC(17U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(14U), ps0, RbfUbC(19U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(21U), ps0, RbfUbC(23U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(16U), ps0, RbfUbC(29U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(25U), ps0, RbfUbC(27U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps1, ps0, RbfUbC(29U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(4U), RbfUbP(4U), RbfUbP(4U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps2, ps0, ps0, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vld_va_reg(VA2, vaBase + 4U, L128);
    vmla(RbfUbC(12U), RbfUbC(15U), ps2, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(14U), RbfUbC(21U), ps2, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(ps1, RbfUbC(25U), ps2, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(16U), RbfUbC(25U), ps2, 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(4U), RbfUbP(4U), RbfUbP(0U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
    vld_va_reg(VA1, vaBase + 0U, H128);
    vmla(RbfUbC(4U), ps1, RbfUbC(16U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(5U), ps1, RbfUbC(16U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(6U), ps1, RbfUbC(16U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps3, ps1, RbfUbC(16U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(0U), RbfUbP(4U), RbfUbC(12U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(1U), RbfUbP(4U), RbfUbC(14U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void F16Z3ExpandAndCastLo(__ubuf__ uint64_t* vaBase)
{
    auto* ps2 = reinterpret_cast<__ubuf__ float*>(kGenOffS2E);
    auto* ps3 = reinterpret_cast<__ubuf__ float*>(kGenOffS3O);
    vld_va_reg(VA3, vaBase + 4U, H128);
    vmla(RbfUbC(7U), ps3, RbfUbC(6U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(8U), ps3, RbfUbC(6U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(9U), ps3, RbfUbC(6U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(ps2, ps3, RbfUbC(6U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(2U), RbfUbC(5U), RbfUbP(0U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(3U), RbfUbC(4U), RbfUbP(1U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(RbfUbP(4U), RbfUbP(0U), -1.0f, 1U, 1U, 1U, 8U, 8U);
    vmuls(RbfUbP(8U), RbfUbP(0U), -1.0f, 1U, 1U, 1U, 8U, 8U);
    vmuls(RbfUbP(9U), RbfUbP(1U), -1.0f, 1U, 1U, 1U, 8U, 8U);
    vadds(RbfUbP(6U), RbfUbP(0U), 0.0f, 1U, 1U, 1U, 8U, 8U);
    vadds(RbfUbP(13U), RbfUbP(1U), 0.0f, 1U, 1U, 1U, 8U, 8U);
    vadds(RbfUbP(14U), RbfUbP(0U), 0.0f, 1U, 1U, 1U, 8U, 8U);
    vconv_f322f16(RbfUbH(0U), RbfUbP(0U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(1U), RbfUbP(1U), 1U, 1U, 1U, 4U, 8U);
    pipe_barrier(PIPE_V);
    vmla(RbfUbP(4U), RbfUbC(4U), RbfUbP(2U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(6U), RbfUbC(7U), RbfUbP(2U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbC(10U), ps2, RbfUbC(9U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(5U), RbfUbC(8U), RbfUbP(1U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(7U), RbfUbC(7U), RbfUbP(3U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmuls(RbfUbP(10U), RbfUbP(2U), -1.0f, 1U, 1U, 1U, 8U, 8U);
    vmuls(RbfUbP(11U), RbfUbP(3U), -1.0f, 1U, 1U, 1U, 8U, 8U);
    vadds(RbfUbP(12U), RbfUbP(2U), 0.0f, 1U, 1U, 1U, 8U, 8U);
    vconv_f322f16(RbfUbH(2U), RbfUbP(2U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(3U), RbfUbP(3U), 1U, 1U, 1U, 4U, 8U);
    pipe_barrier(PIPE_V);
}

__aicore__ inline void F16Z3ExpandAndCastHi()
{
    vmla(RbfUbP(8U), RbfUbC(7U), RbfUbP(4U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(12U), RbfUbC(10U), RbfUbP(4U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(9U), RbfUbC(7U), RbfUbP(5U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(10U), RbfUbC(7U), RbfUbP(6U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(11U), RbfUbC(7U), RbfUbP(7U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(13U), RbfUbC(10U), RbfUbP(5U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmla(RbfUbP(14U), RbfUbC(10U), RbfUbP(6U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vmul(RbfUbP(15U), RbfUbC(10U), RbfUbP(7U), 1U, 1U, 1U, 1U, 8U, 8U, 8U);
    vconv_f322f16(RbfUbH(4U), RbfUbP(4U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(5U), RbfUbP(5U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(6U), RbfUbP(6U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(7U), RbfUbP(7U), 1U, 1U, 1U, 4U, 8U);
    pipe_barrier(PIPE_V);
    vconv_f322f16(RbfUbH(8U), RbfUbP(8U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(9U), RbfUbP(9U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(10U), RbfUbP(10U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(11U), RbfUbP(11U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(12U), RbfUbP(12U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(13U), RbfUbP(13U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(14U), RbfUbP(14U), 1U, 1U, 1U, 4U, 8U);
    vconv_f322f16(RbfUbH(15U), RbfUbP(15U), 1U, 1U, 1U, 4U, 8U);
    pipe_barrier(PIPE_V);
}

}  // namespace NsRadialBasis

__global__ __vector__ RBF_TINY_AIV_1K void rbf_micro_nb16_p5_f16_kernel(
    GM_ADDR d, GM_ADDR idx, GM_ADDR rbf, uint32_t totalSlots,
    float r_c, float r_min, float negSpInvRc, float invSpan)
{
    using namespace NsRadialBasis;
    icache_preload(1);
    const uint32_t sStart = static_cast<uint32_t>(get_block_idx()) << 6U;
    if (sStart >= totalSlots) return;
    const uint32_t rem = totalSlots - sStart;
    const uint32_t curSlots = (rem < 64U) ? rem : 64U;
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffDHalf),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ half*>(d) + sStart),
                    0, 1U, static_cast<uint16_t>(curSlots >> 4U), 0U, 0U);
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(kGenOffIdx),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(idx) + sStart),
                    0, 1U, static_cast<uint16_t>(curSlots >> 3U), 0U, 0U);
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(EVENT_ID0);
    auto* vaBase = reinterpret_cast<__ubuf__ uint64_t*>(kGenOffVaD0);
    WriteVa16B16(vaBase);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    PreDupF16Z3(r_c, r_min, negSpInvRc, invSpan);
    F16Z3ClampAndSquares(r_c, r_min);
    F16Z3EstrinWaves(vaBase);
    F16Z3ExpandAndCastLo(vaBase);
    F16Z3ExpandAndCastHi();
    const uint8_t vnRep = static_cast<uint8_t>(curSlots >> 4U);
    scatter_vnchwconv_b16(VA0, VA2, vnRep, (vnRep == 1U) ? 0U : 16U, (vnRep == 1U) ? 0U : 1U);
    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(
                        reinterpret_cast<__gm__ half*>(rbf) + static_cast<uint64_t>(sStart) * 16ULL),
                    reinterpret_cast<__ubuf__ void*>(kGenOffOutH),
                    0, 1U, static_cast<uint16_t>(curSlots), 0U, 0U);
}
