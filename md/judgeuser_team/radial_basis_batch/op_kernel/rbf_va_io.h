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

__aicore__ inline uint64_t PackVa4(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3)
{
    return (static_cast<uint64_t>(b0 >> 5U)) | (static_cast<uint64_t>(b1 >> 5U) << 16U) |
           (static_cast<uint64_t>(b2 >> 5U) << 32U) | (static_cast<uint64_t>(b3 >> 5U) << 48U);
}

__aicore__ inline void WriteVaDst8(__ubuf__ uint64_t* vaDst, uint32_t outByteBase)
{
    vaDst[0] = PackVa4(outByteBase, outByteBase + 8U * 32U, outByteBase + 32U, outByteBase + 9U * 32U);
    vaDst[1] = PackVa4(outByteBase + 2U * 32U, outByteBase + 10U * 32U, outByteBase + 3U * 32U, outByteBase + 11U * 32U);
    vaDst[2] = PackVa4(outByteBase + 4U * 32U, outByteBase + 12U * 32U, outByteBase + 5U * 32U, outByteBase + 13U * 32U);
    vaDst[3] = PackVa4(outByteBase + 6U * 32U, outByteBase + 14U * 32U, outByteBase + 7U * 32U, outByteBase + 15U * 32U);
}

__aicore__ inline void WriteVaDst16Pair(__ubuf__ uint64_t* vaDst0, __ubuf__ uint64_t* vaDst1, uint32_t outByteBase)
{
    const uint64_t w0 = PackVa4(outByteBase, outByteBase + 8U * 64U, outByteBase + 64U, outByteBase + 9U * 64U);
    const uint64_t w1 = PackVa4(outByteBase + 2U * 64U, outByteBase + 10U * 64U, outByteBase + 3U * 64U, outByteBase + 11U * 64U);
    const uint64_t w2 = PackVa4(outByteBase + 4U * 64U, outByteBase + 12U * 64U, outByteBase + 5U * 64U, outByteBase + 13U * 64U);
    const uint64_t w3 = PackVa4(outByteBase + 6U * 64U, outByteBase + 14U * 64U, outByteBase + 7U * 64U, outByteBase + 15U * 64U);
    vaDst0[0] = w0;
    vaDst0[1] = w1;
    vaDst0[2] = w2;
    vaDst0[3] = w3;
    vaDst1[0] = w0 + 0x0001000100010001ULL;
    vaDst1[1] = w1 + 0x0001000100010001ULL;
    vaDst1[2] = w2 + 0x0001000100010001ULL;
    vaDst1[3] = w3 + 0x0001000100010001ULL;
}

__aicore__ inline void WriteVaSrc8(
    __ubuf__ uint64_t* vaSrc, uint32_t planeBaseBytes, uint32_t planeStrideBytes, uint32_t validChans)
{
    uint32_t p[8];
    for (uint32_t i = 0U; i < 8U; ++i) {
        p[i] = planeBaseBytes + ((i < validChans) ? i : 0U) * planeStrideBytes;
    }
    const uint64_t w0 = PackVa4(p[0], p[1], p[2], p[3]);
    const uint64_t w1 = PackVa4(p[4], p[5], p[6], p[7]);
    vaSrc[0] = w0;
    vaSrc[1] = w1;
    vaSrc[2] = w0 + 0x0001000100010001ULL;
    vaSrc[3] = w1 + 0x0001000100010001ULL;
}

__aicore__ inline void WriteVaSrc8Ptrs(
    __ubuf__ uint64_t* vaSrc, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t b4, uint32_t b5, uint32_t b6, uint32_t b7)
{
    const uint64_t w0 = PackVa4(b0, b1, b2, b3);
    const uint64_t w1 = PackVa4(b4, b5, b6, b7);
    vaSrc[0] = w0;
    vaSrc[1] = w1;
    vaSrc[2] = w0 + 0x0001000100010001ULL;
    vaSrc[3] = w1 + 0x0001000100010001ULL;
}

__aicore__ inline void WriteVa8All(
    __ubuf__ uint64_t* vaBase, uint32_t outByteBase, uint32_t planeBaseBytes, uint32_t planeStrideBytes)
{
    uint64_t d = PackVa4(outByteBase, outByteBase + 8U * 32U, outByteBase + 32U, outByteBase + 9U * 32U);
    #pragma unroll 1
    for (uint32_t i = 0U; i < 4U; ++i) {
        vaBase[i] = d;
        d += 0x0002000200020002ULL;
    }
    const uint64_t s0 = PackVa4(planeBaseBytes, planeBaseBytes + planeStrideBytes,
                                planeBaseBytes + 2U * planeStrideBytes, planeBaseBytes + 3U * planeStrideBytes);
    const uint64_t s1 = s0 + 0x00a800a800a800a8ULL;
    vaBase[4] = s0;
    vaBase[5] = s1;
    vaBase[6] = s0 + 0x0001000100010001ULL;
    vaBase[7] = s1 + 0x0001000100010001ULL;
}

__aicore__ inline void WriteVa16All(
    __ubuf__ uint64_t* vaBase, uint32_t outByteBase, uint32_t planeBaseBytes, uint32_t planeStrideBytes)
{
    uint64_t d = PackVa4(outByteBase, outByteBase + 8U * 64U, outByteBase + 64U, outByteBase + 9U * 64U);
    constexpr uint64_t kStep1 = 0x0001000100010001ULL;
    #pragma unroll 1
    for (uint32_t i = 0U; i < 4U; ++i) {
        vaBase[i] = d;
        vaBase[i + 8U] = d + kStep1;
        d += 0x0004000400040004ULL;
    }
    const uint64_t s0 = PackVa4(planeBaseBytes, planeBaseBytes + planeStrideBytes,
                                planeBaseBytes + 2U * planeStrideBytes, planeBaseBytes + 3U * planeStrideBytes);
    const uint64_t s1 = s0 + 0x00a800a800a800a8ULL;
    constexpr uint64_t kP8 = 0x0150015001500150ULL;
    vaBase[4] = s0;
    vaBase[12] = s0 + kP8;
    vaBase[5] = s1;
    vaBase[13] = s1 + kP8;
    vaBase[6] = s0 + kStep1;
    vaBase[14] = s0 + kStep1 + kP8;
    vaBase[7] = s1 + kStep1;
    vaBase[15] = s1 + kStep1 + kP8;
}

__aicore__ inline void StartWriteVa8(
    __ubuf__ uint64_t* vaBase, uint32_t outByteBase, uint32_t planeBaseBytes, uint32_t planeStrideBytes)
{
    WriteVa8All(vaBase, outByteBase, planeBaseBytes, planeStrideBytes);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void FinishLoadVa8(__ubuf__ uint64_t* vaBase)
{
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    vld_va_reg(VA0, vaBase, L128);
    vld_va_reg(VA2, vaBase + 4U, L128);
    vld_va_reg(VA1, vaBase, H128);
    vld_va_reg(VA3, vaBase + 4U, H128);
}

__aicore__ inline void StartWriteVa16(
    __ubuf__ uint64_t* vaBase, uint32_t outByteBase, uint32_t planeBaseBytes, uint32_t planeStrideBytes)
{
    WriteVa16All(vaBase, outByteBase, planeBaseBytes, planeStrideBytes);
    AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
}

__aicore__ inline void FinishLoadVa16(__ubuf__ uint64_t* vaBase)
{
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID0);
    vld_va_reg(VA0, vaBase, L128);
    vld_va_reg(VA2, vaBase + 4U, L128);
    vld_va_reg(VA4, vaBase + 8U, L128);
    vld_va_reg(VA6, vaBase + 12U, L128);
    vld_va_reg(VA1, vaBase, H128);
    vld_va_reg(VA3, vaBase + 4U, H128);
    vld_va_reg(VA5, vaBase + 8U, H128);
    vld_va_reg(VA7, vaBase + 12U, H128);
}

__aicore__ inline void CopyGmToUbF32(
    const AscendC::LocalTensor<float>& dst, const AscendC::GlobalTensor<float>& src, uint32_t count)
{
    if ((count & 7U) == 0U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst.GetPhyAddr()),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ float*>(src.GetPhyAddr())),
                        0, 1U, static_cast<uint16_t>(count >> 3U), 0U, 0U);
    } else {
        AscendC::DataCopyExtParams cp{1U, count * 4U, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<float> pp{true, 0U, static_cast<uint8_t>((8U - (count & 7U)) & 7U), 0.0f};
        AscendC::DataCopyPad(dst, src, cp, pp);
    }
}

__aicore__ inline void CopyGmToUbHalf(
    const AscendC::LocalTensor<half>& dst, const AscendC::GlobalTensor<half>& src, uint32_t count)
{
    if ((count & 15U) == 0U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst.GetPhyAddr()),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ half*>(src.GetPhyAddr())),
                        0, 1U, static_cast<uint16_t>(count >> 4U), 0U, 0U);
    } else {
        AscendC::DataCopyExtParams cp{1U, count * 2U, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<half> pp{
            true, 0U, static_cast<uint8_t>((16U - (count & 15U)) & 15U), static_cast<half>(0.0f)};
        AscendC::DataCopyPad(dst, src, cp, pp);
    }
}

__aicore__ inline void CopyGmToUbS32(
    const AscendC::LocalTensor<int32_t>& dst, const AscendC::GlobalTensor<int32_t>& src, uint32_t count)
{
    if ((count & 7U) == 0U) {
        copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst.GetPhyAddr()),
                        reinterpret_cast<__gm__ void*>(const_cast<__gm__ int32_t*>(src.GetPhyAddr())),
                        0, 1U, static_cast<uint16_t>(count >> 3U), 0U, 0U);
    } else {
        AscendC::DataCopyExtParams cp{1U, count * 4U, 0U, 0U, 0U};
        AscendC::DataCopyPadExtParams<int32_t> pp{true, 0U, static_cast<uint8_t>((8U - (count & 7U)) & 7U), -1};
        AscendC::DataCopyPad(dst, src, cp, pp);
    }
}

__aicore__ inline void CopyUbToGmF32(
    const AscendC::GlobalTensor<float>& dst, const AscendC::LocalTensor<float>& src, uint32_t count)
{
    if ((count & 7U) == 0U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(const_cast<__gm__ float*>(dst.GetPhyAddr())),
                        reinterpret_cast<__ubuf__ void*>(src.GetPhyAddr()),
                        0, 1U, static_cast<uint16_t>(count >> 3U), 0U, 0U);
    } else {
        AscendC::DataCopyPad(dst, src, AscendC::DataCopyExtParams{1U, count * 4U, 0U, 0U, 0U});
    }
}

__aicore__ inline void CopyUbToGmHalf(
    const AscendC::GlobalTensor<half>& dst, const AscendC::LocalTensor<half>& src, uint32_t count)
{
    if ((count & 15U) == 0U) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(const_cast<__gm__ half*>(dst.GetPhyAddr())),
                        reinterpret_cast<__ubuf__ void*>(src.GetPhyAddr()),
                        0, 1U, static_cast<uint16_t>(count >> 4U), 0U, 0U);
    } else {
        AscendC::DataCopyPad(dst, src, AscendC::DataCopyExtParams{1U, count * 2U, 0U, 0U, 0U});
    }
}

template <uint32_t MAX_NB = 8U, uint32_t CONST_STR = kGenConstStr, uint32_t OFF_CONST = kGenOffConst>
__aicore__ inline void PreDupVmlaConst234(uint8_t reps)
{
    auto* cPtr = reinterpret_cast<__ubuf__ float*>(OFF_CONST + 4U * CONST_STR * 4U);
    vector_dup(cPtr, 2.0f, reps, 1U, 1U, 8U, 8U);
    cPtr += CONST_STR;
    vector_dup(cPtr, 4.0f, reps, 1U, 1U, 8U, 8U);
    cPtr += CONST_STR;
    vector_dup(cPtr, 2.0f, reps, 1U, 1U, 8U, 8U);
    cPtr += CONST_STR;
    vector_dup(cPtr, 3.0f, reps, 1U, 1U, 8U, 8U);
    cPtr += CONST_STR;
    vector_dup(cPtr, 4.0f, reps, 1U, 1U, 8U, 8U);
    cPtr += CONST_STR;
    vector_dup(cPtr, 2.0f, reps, 1U, 1U, 8U, 8U);
    cPtr += CONST_STR;
    vector_dup(cPtr, 3.0f, reps, 1U, 1U, 8U, 8U);
    if constexpr (MAX_NB > 8U) {
        cPtr += CONST_STR;
        vector_dup(cPtr, 4.0f, reps, 1U, 1U, 8U, 8U);
        cPtr += CONST_STR;
        vector_dup(cPtr, 2.0f, reps, 1U, 1U, 8U, 8U);
    }
}

template <uint32_t CONST_STR = kGenConstStr, uint32_t OFF_CONST = kGenOffConst>
__aicore__ inline void PreDupVmlaParams03(uint8_t reps, float r_c, float r_min, float negSpInvRc, float invSpan)
{
    auto* cPtr = reinterpret_cast<__ubuf__ float*>(OFF_CONST);
    vector_dup(cPtr, -r_c * negSpInvRc, reps, 1U, 1U, 8U, 8U);
    cPtr += CONST_STR;
    vector_dup(cPtr, negSpInvRc, reps, 1U, 1U, 8U, 8U);
    cPtr += CONST_STR;
    vector_dup(cPtr, -r_min * invSpan, reps, 1U, 1U, 8U, 8U);
    cPtr += CONST_STR;
    vector_dup(cPtr, invSpan, reps, 1U, 1U, 8U, 8U);
}

template <uint32_t CONST_STR = kGenConstStr, uint32_t OFF_CONST = kGenOffConst>
__aicore__ inline void PreDupVmlaEstrinP5(uint8_t reps)
{
    auto* cPtr = reinterpret_cast<__ubuf__ float*>(OFF_CONST + 13U * CONST_STR * 4U);
    RbfVdup(cPtr, kCs3_1, reps);
    cPtr += CONST_STR;
    RbfVdup(cPtr, kCs3_0, reps);
    cPtr += CONST_STR;
    RbfVdup(cPtr, kCs3_2, reps);
    cPtr += 2U * CONST_STR;
    RbfVdup(cPtr, kCs3_3, reps);
    cPtr += 2U * CONST_STR;
    RbfVdup(cPtr, kCq3_0, reps);
    cPtr += 2U * CONST_STR;
    RbfVdup(cPtr, kCq3_1, reps);
    cPtr += 2U * CONST_STR;
    RbfVdup(cPtr, kCq3_2, reps);
    cPtr += 2U * CONST_STR;
    RbfVdup(cPtr, kCq3_3, reps);
}

template <uint32_t CONST_STR = kGenConstStr, uint32_t OFF_CONST = kGenOffConst>
__aicore__ inline void PreDupVmlaU6P4(uint8_t reps)
{
    auto* cPtr = reinterpret_cast<__ubuf__ float*>(OFF_CONST + 12U * CONST_STR * 4U);
    const float vals[13] = {
        kCsU6_0, kCsU6_1, kCsU6_2, kCsU6_3, kCsU6_4, kCsU6_5,
        kCqU6_0, kCqU6_1, kCqU6_2, kCqU6_3, kCqU6_4, kCqU6_5, kCsU6_6
    };
    for (uint32_t i = 0U; i < 13U; ++i) {
        RbfVdup(cPtr, vals[i], reps);
        cPtr += CONST_STR;
    }
    RbfVdup(reinterpret_cast<__ubuf__ float*>(kGenOffPlanes + 5U * kGenPlaneByte), kCqU6_6, reps);
}

}  // namespace NsRadialBasis
