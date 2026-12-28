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

namespace NsSphericalHarmonicsYlm {

__aicore__ inline float ScalarRsqrtExact(float x)
{
    uint32_t u = __builtin_bit_cast(uint32_t, x);
    u = 0x5f375a86U - (u >> 1U);
    float y = __builtin_bit_cast(float, u);
    const float hx = 0.5f * x;
    { const float y2 = y * y; y = y * (1.5f - hx * y2); }
    { const float y2 = y * y; y = y * (1.5f - hx * y2); }
    { const float y2 = y * y; y = y + y * (0.5f - hx * y2); }
    return y;
}

__aicore__ inline float ScalarSqrtExact(float x) { return (x <= 0.0f) ? 0.0f : (x * ScalarRsqrtExact(x)); }

constexpr uint64_t Pack4U16(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    return (static_cast<uint64_t>(a & 0xFFFFU)) | (static_cast<uint64_t>(b & 0xFFFFU) << 16U) |
           (static_cast<uint64_t>(c & 0xFFFFU) << 32U) | (static_cast<uint64_t>(d & 0xFFFFU) << 48U);
}

__aicore__ inline uint64_t Pack4U16Rt(uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    return (static_cast<uint64_t>(a & 0xFFFFU)) | (static_cast<uint64_t>(b & 0xFFFFU) << 16U) |
           (static_cast<uint64_t>(c & 0xFFFFU) << 32U) | (static_cast<uint64_t>(d & 0xFFFFU) << 48U);
}

struct DynamicYlmCoeffs {
    float sp[5][5][5];
    float sc[5][5][5];
    float s1;
    float r1s;
    float r2s;
};

constexpr double ConstexprSqrtD(double x)
{
    if (x <= 0.0) {
        return 0.0;
    }
    double y = (x >= 1.0) ? x : 1.0;
    for (int i = 0; i < 64; ++i) {
        y = 0.5 * (y + x / y);
    }
    return y;
}

template <uint32_t LMAX>
constexpr void FillRecurrenceL(
    DynamicYlmCoeffs& out, const double* fact, const double* invSPow,
    uint32_t m, double mScale, double* pPrev2, double* pPrev1)
{
    constexpr double k4Pi = 12.566370614359172953850573533118;
    double pCur[LMAX + 2U] = {};
    for (uint32_t l = m + 2U; l <= LMAX; ++l) {
        const double c1 = static_cast<double>(2U * l - 1U);
        const double c2 = static_cast<double>(l + m - 1U);
        const double d = static_cast<double>(l - m);
        const double safeD = (d != 0.0) ? d : 1.0;
        const uint32_t deg = l - m;
        const double norm = mScale * ConstexprSqrtD(
            (static_cast<double>(2U * l + 1U) / k4Pi) * (fact[l - m] / fact[l + m]));
        for (uint32_t k = 0U; k <= deg; ++k) {
            double v = 0.0;
            if (k >= 1U) {
                v += c1 * pPrev1[k - 1U];
            }
            if (k <= deg - 2U) {
                v -= c2 * pPrev2[k];
            }
            const double pk = v / safeD;
            pCur[k] = pk;
            out.sp[l][m][k] = (pk != 0.0) ? static_cast<float>(norm * pk) : 0.0f;
            out.sc[l][m][k] = (pk != 0.0) ? static_cast<float>(norm * pk * invSPow[m + k]) : 0.0f;
        }
        for (uint32_t k = 0U; k <= deg; ++k) {
            pPrev2[k] = pPrev1[k];
            pPrev1[k] = pCur[k];
        }
    }
}

template <uint32_t LMAX>
constexpr void FillCoeffsForM(
    DynamicYlmCoeffs& out, const double* fact, const double* invSPow, uint32_t m, double kSqrt2)
{
    constexpr double k4Pi = 12.566370614359172953850573533118;
    double pPrev2[LMAX + 2U] = {};
    double pPrev1[LMAX + 2U] = {};
    double oddDf = 1.0;
    for (uint32_t i = 1U; i <= m; ++i) {
        oddDf *= static_cast<double>(2U * i - 1U);
    }
    const double mScale = (m > 0U) ? kSqrt2 : 1.0;
    pPrev2[0] = oddDf;
    const double n0 = mScale * ConstexprSqrtD((static_cast<double>(2U * m + 1U) / k4Pi) * (fact[0] / fact[2U * m]));
    const double v0 = n0 * pPrev2[0];
    out.sp[m][m][0] = static_cast<float>(v0);
    out.sc[m][m][0] = static_cast<float>(v0 * invSPow[m]);
    if (m + 1U <= LMAX) {
        pPrev1[1] = static_cast<double>(2U * m + 1U) * pPrev2[0];
        const double n1 = mScale * ConstexprSqrtD(
            (static_cast<double>(2U * m + 3U) / k4Pi) * (fact[1] / fact[2U * m + 1U]));
        const double v1 = n1 * pPrev1[1];
        out.sp[m + 1U][m][0] = 0.0f;
        out.sc[m + 1U][m][0] = 0.0f;
        out.sp[m + 1U][m][1] = static_cast<float>(v1);
        out.sc[m + 1U][m][1] = static_cast<float>(v1 * invSPow[m + 1U]);
    }
    FillRecurrenceL<LMAX>(out, fact, invSPow, m, mScale, pPrev2, pPrev1);
}

template <uint32_t LMAX>
constexpr DynamicYlmCoeffs ComputeDynamicCoeffs()
{
    DynamicYlmCoeffs out{};
    constexpr double k4Pi = 12.566370614359172953850573533118;
    constexpr double kSqrt2 = ConstexprSqrtD(2.0);
    constexpr double kS1 = ConstexprSqrtD(3.0 / k4Pi);
    constexpr double kSafeS1 = (kS1 != 0.0) ? kS1 : 1.0;
    constexpr double kSq120 = ConstexprSqrtD(120.0);
    out.s1 = static_cast<float>(kS1);
    out.r1s = static_cast<float>((kS1 * kS1) * (15.0 + kSq120) / 35.0);
    out.r2s = static_cast<float>((kS1 * kS1) * (15.0 - kSq120) / 35.0);
    double invSPow[10] = {};
    invSPow[0] = 1.0;
    for (uint32_t d = 1U; d < 10U; ++d) {
        invSPow[d] = invSPow[d - 1U] / kSafeS1;
    }
    double fact[2U * LMAX + 2U] = {};
    fact[0] = 1.0;
    for (uint32_t k = 1U; k <= 2U * LMAX; ++k) {
        fact[k] = fact[k - 1U] * static_cast<double>(k);
    }
    for (uint32_t m = 0U; m <= LMAX; ++m) {
        FillCoeffsForM<LMAX>(out, fact, invSPow, m, kSqrt2);
    }
    return out;
}

template <uint32_t LMAX>
struct DynCoeffsHolder {
    static constexpr DynamicYlmCoeffs val = ComputeDynamicCoeffs<LMAX>();
};

__aicore__ inline __ubuf__ float* UbF32(uint32_t byteOff)
{
    return reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(byteOff));
}
__aicore__ inline void MulR(uint32_t d, uint32_t a, uint32_t b, uint8_t rep)
{
    vmul(UbF32(d), UbF32(a), UbF32(b), rep, 1U, 1U, 1U, 8U, 8U, 8U);
}
__aicore__ inline void AddR(uint32_t d, uint32_t a, uint32_t b, uint8_t rep)
{
    vadd(UbF32(d), UbF32(a), UbF32(b), rep, 1U, 1U, 1U, 8U, 8U, 8U);
}
__aicore__ inline void SubR(uint32_t d, uint32_t a, uint32_t b, uint8_t rep)
{
    vsub(UbF32(d), UbF32(a), UbF32(b), rep, 1U, 1U, 1U, 8U, 8U, 8U);
}
__aicore__ inline void DivR(uint32_t d, uint32_t a, uint32_t b, uint8_t rep)
{
    vdiv(UbF32(d), UbF32(a), UbF32(b), rep, 1U, 1U, 1U, 8U, 8U, 8U);
}
__aicore__ inline void DivBrcR(uint32_t d, uint32_t aBrc, uint32_t b, uint8_t rep)
{
    vdiv(UbF32(d), UbF32(aBrc), UbF32(b), rep, 1U, 1U, 1U, 8U, 0U, 8U);
}
__aicore__ inline void MulsR(uint32_t d, uint32_t a, float s, uint8_t rep)
{
    vmuls(UbF32(d), UbF32(a), s, rep, 1U, 1U, 8U, 8U);
}
__aicore__ inline void AddsR(uint32_t d, uint32_t a, float s, uint8_t rep)
{
    vadds(UbF32(d), UbF32(a), s, rep, 1U, 1U, 8U, 8U);
}
__aicore__ inline void DupR(uint32_t d, float s, uint8_t rep)
{
    vector_dup(UbF32(d), s, rep, 1U, 1U, 8U, 8U);
}
__aicore__ inline void DupI32R(uint32_t d, int32_t s, uint8_t rep)
{
    vector_dup(reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(d)), s, rep, 1U, 1U, 8U, 8U);
}
__aicore__ inline void SqrtR(uint32_t d, uint32_t a, uint8_t rep)
{
    vsqrt(UbF32(d), UbF32(a), rep, 1U, 1U, 8U, 8U);
}
__aicore__ inline void AxpyR(uint32_t d, uint32_t a, float s, uint8_t rep)
{
    vaxpy(UbF32(d), UbF32(a), s, rep, 1U, 1U, 8U, 8U);
}

__aicore__ inline void RawLoadF32(uint32_t ubByteOff, GM_ADDR gmBase, uint64_t elemOff, uint32_t count)
{
    __ubuf__ void* dst = reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(ubByteOff));
    __gm__ void* src = reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ float*>(gmBase) + elemOff);
    if (((elemOff & 7ULL) == 0ULL) && ((count & 7U) == 0U)) {
        copy_gm_to_ubuf(dst, src, 0, 1U, static_cast<uint16_t>(count >> 3U), 0U, 0U);
    } else {
        copy_gm_to_ubuf_align_b32(dst, src, 0, 1U, count * 4U, 0U, 0U, 0U, 0U);
    }
}

__aicore__ inline void RawStoreF32(GM_ADDR gmBase, uint64_t elemOff, uint32_t ubByteOff, uint32_t count)
{
    __gm__ void* dst = reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ float*>(gmBase) + elemOff);
    __ubuf__ void* src = reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(ubByteOff));
    if (((elemOff & 7ULL) == 0ULL) && ((count & 7U) == 0U)) {
        copy_ubuf_to_gm(dst, src, 0, 1U, static_cast<uint16_t>(count >> 3U), 0U, 0U);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, 1U, count * 4U, 0U, 0U, 0U, 0U);
    }
}

__aicore__ inline void RawLoadTbl32B(uint32_t ubByteOff, const __gm__ void* tblSrc, uint16_t nBlocks32B)
{
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(static_cast<uintptr_t>(ubByteOff)),
                    const_cast<__gm__ void*>(tblSrc), 0, 1U, nBlocks32B, 0U, 0U);
}

__aicore__ inline bool SplitDirsFast(
    uint32_t totalDirs, uint32_t baseB8, uint32_t remB8, uint32_t& dirBegin, uint32_t& dirEnd)
{
    const uint32_t blkIdx = static_cast<uint32_t>(get_block_idx());
    const uint32_t myB8 = baseB8 + ((blkIdx < remB8) ? 1U : 0U);
    if (myB8 == 0U) {
        return false;
    }
    const uint32_t b8Start = blkIdx * baseB8 + ((blkIdx < remB8) ? blkIdx : remB8);
    dirBegin = b8Start << 3U;
    dirEnd = (b8Start + myB8) << 3U;
    if (dirEnd > totalDirs) {
        dirEnd = totalDirs;
    }
    return dirBegin < dirEnd;
}

__aicore__ inline void PadInTailF32(uint32_t curInOff, uint32_t cur, uint32_t curRound)
{
    const uint32_t curF = cur * 3U;
    const uint32_t validF = (curF + 7U) & ~7U;
    if (validF > curF) {
        AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID2);
        __ubuf__ float* inF = UbF32(curInOff);
        for (uint32_t f = curF; f < validF; ++f) {
            inF[f] = 1.0f;
        }
        AscendC::SetFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
        AscendC::WaitFlag<AscendC::HardEvent::S_V>(EVENT_ID2);
    }
    const uint32_t padF = curRound * 3U - validF;
    if (padF > 0U) {
        const uint32_t fullR = padF >> 6U;
        const uint32_t remF = padF & 63U;
        if (fullR > 0U) {
            DupR(curInOff + validF * 4U, 1.0f, static_cast<uint8_t>(fullR));
        }
        if (remF > 0U) {
            set_vector_mask(0ULL, (1ULL << remF) - 1ULL);
            DupR(curInOff + (validF + fullR * 64U) * 4U, 1.0f, 1U);
            set_vector_mask(~0ULL, ~0ULL);
        }
        pipe_barrier(PIPE_V);
    }
}

__aicore__ inline void BuildMask3Small(uint32_t m3ByteOff)
{
    __ubuf__ int32_t* const m3 = reinterpret_cast<__ubuf__ int32_t*>(static_cast<uintptr_t>(m3ByteOff));
    set_vector_mask(0ULL, 0x9249249249249249ULL);
    vector_dup(m3, static_cast<int32_t>(0x49249249U), 1U, 1U, 1U, 8U, 8U);
    set_vector_mask(0ULL, 0x2492492492492492ULL);
    vector_dup(m3, static_cast<int32_t>(0x92492492U), 1U, 1U, 1U, 8U, 8U);
    set_vector_mask(0ULL, 0x4924924924924924ULL);
    vector_dup(m3, static_cast<int32_t>(0x24924924U), 1U, 1U, 1U, 8U, 8U);
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void UnpackXYZMask3(uint32_t dstX, uint32_t dstY, uint32_t dstZ,
                                       uint32_t inBase, uint32_t mask3Base, uint32_t cur)
{
    __ubuf__ uint32_t* const inU = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(inBase));
    __ubuf__ uint32_t* const m3U = reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(mask3Base));
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(cur) * 3ULL);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstX)), inU, m3U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstY)), inU, m3U + 16U, 1U, 1U, 0U, 8U, 0U);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(static_cast<uintptr_t>(dstZ)), inU, m3U + 8U, 1U, 1U, 0U, 8U, 0U);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
}

__aicore__ inline void WriteScalarL3FromP1(
    __ubuf__ float* d, float px, float py, float pz, bool writeY0)
{
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    constexpr float kQ32s = cf.sc[3][2][1] / cf.sc[2][2][0];
    if (writeY0) {
        d[0] = cf.sc[0][0][0];
    }
    const float px2 = px * px;
    const float py2 = py * py;
    const float pz2 = pz * pz;
    const float c2 = px2 - py2;
    const float y4 = (2.0f * cf.sc[2][2][0]) * (px * py);
    const float y8 = cf.sc[2][2][0] * c2;
    const float q21 = cf.sc[2][1][1] * pz;
    const float q31 = cf.sc[3][1][2] * pz2 + cf.sc[3][1][0];
    const float q32 = kQ32s * pz;
    d[1] = py;
    d[2] = pz;
    d[3] = px;
    d[4] = y4;
    d[5] = q21 * py;
    d[6] = cf.sc[2][0][2] * pz2 + cf.sc[2][0][0];
    d[7] = q21 * px;
    d[8] = y8;
    d[9] = cf.sc[3][3][0] * (py * ((px2 + px2) + c2));
    d[10] = q32 * y4;
    d[11] = q31 * py;
    d[12] = pz * (cf.sc[3][0][3] * pz2 + cf.sc[3][0][1]);
    d[13] = q31 * px;
    d[14] = q32 * y8;
    d[15] = cf.sc[3][3][0] * (px * (c2 - (py2 + py2)));
}

__aicore__ inline bool EvalNearPoleP1(float dx, float dy, float dz, float& px, float& py, float& pz)
{
    constexpr DynamicYlmCoeffs cf = DynCoeffsHolder<3U>::val;
    const float rxy2 = dx * dx + dy * dy;
    const float dz2 = dz * dz;
    if (!(rxy2 > 1.0e-12f * dz2 && rxy2 < 1.0e-4f * dz2)) {
        return false;
    }
    const float re = __builtin_cce_sqrtf(rxy2 + dz2);
    const float safeRe = (re != 0.0f) ? re : 1.0f;
    const float z = dz / safeRe;
    pz = cf.s1 * z;
    const float s2 = (1.0f - z) * (1.0f + z);
    const float safeRxy2 = (rxy2 != 0.0f) ? rxy2 : 1.0f;
    const float scNp = (s2 > 0.0f) ? (cf.s1 * __builtin_cce_sqrtf(s2 / safeRxy2)) : 0.0f;
    px = dx * scNp;
    py = dy * scNp;
    return true;
}

}  // namespace NsSphericalHarmonicsYlm
