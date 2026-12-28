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
#include "kernel_operator.h"

namespace NsNeighborListPbc {

struct DfPair {
    float hi;
    float lo;
};

__aicore__ inline DfPair DfMake(float hi, float lo)
{
    DfPair r;
    r.hi = hi;
    r.lo = lo;
    return r;
}

#pragma clang fp contract(off)
__aicore__ inline DfPair DfNorm(float hi, float lo)
{
    float s = hi + lo;
    float e = lo - (s - hi);
    return DfMake(s, e);
}

__aicore__ inline DfPair DfTwoSum(float a, float b)
{
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return DfMake(s, e);
}

__aicore__ inline DfPair DfSplit(float a)
{
    float c = 4097.0f * a;
    float abig = c - a;
    float hi = c - abig;
    float lo = a - hi;
    return DfMake(hi, lo);
}

__aicore__ inline DfPair DfTwoProd(float a, float b)
{
    float p = a * b;
    DfPair sa = DfSplit(a);
    DfPair sb = DfSplit(b);
    float err = ((sa.hi * sb.hi - p) + sa.hi * sb.lo + sa.lo * sb.hi) + sa.lo * sb.lo;
    return DfMake(p, err);
}

__aicore__ inline DfPair DfAdd(DfPair a, DfPair b)
{
    DfPair s = DfTwoSum(a.hi, b.hi);
    float e = s.lo + (a.lo + b.lo);
    return DfNorm(s.hi, e);
}

__aicore__ inline DfPair DfSub(DfPair a, DfPair b)
{
    return DfAdd(a, DfMake(-b.hi, -b.lo));
}

__aicore__ inline DfPair DfMul(DfPair a, DfPair b)
{
    DfPair p = DfTwoProd(a.hi, b.hi);
    float e = p.lo + (a.hi * b.lo + a.lo * b.hi);
    return DfNorm(p.hi, e);
}

__aicore__ inline DfPair DfMulF(DfPair a, float b)
{
    DfPair p = DfTwoProd(a.hi, b);
    float e = p.lo + a.lo * b;
    return DfNorm(p.hi, e);
}

__aicore__ inline DfPair DfDiv(DfPair a, DfPair b)
{
    float q1 = a.hi / b.hi;
    DfPair r1 = DfSub(a, DfMulF(b, q1));
    float q2 = r1.hi / b.hi;
    return DfTwoSum(q1, q2);
}

__aicore__ inline float RintScalarF32(float x)
{
    constexpr float kMagic = 8388608.0f;
    float ax = (x < 0.0f) ? (-x) : x;
    if (ax >= kMagic) {
        return x;
    }
    if (x >= 0.0f) {
        return (x + kMagic) - kMagic;
    }
    return (x - kMagic) + kMagic;
}

__aicore__ inline DfPair DfRint(DfPair a)
{
    constexpr float kMagic = 8388608.0f;
    float ahi = (a.hi < 0.0f) ? (-a.hi) : a.hi;
    if (ahi >= kMagic) {
        float rlo = RintScalarF32(a.lo);
        return DfNorm(a.hi, rlo);
    }
    float r = RintScalarF32(a.hi);
    float diff = a.hi - r;
    if (diff == 0.5f && a.lo > 0.0f) {
        r = r + 1.0f;
    } else if (diff == -0.5f && a.lo < 0.0f) {
        r = r - 1.0f;
    }
    return DfMake(r, 0.0f);
}

__aicore__ inline bool DfLt(DfPair a, DfPair b)
{
    DfPair d = DfSub(a, b);
    return (d.hi < 0.0f) || (d.hi == 0.0f && d.lo < 0.0f);
}

__aicore__ inline float ScalarSqrtF32(float x)
{
    if (x <= 0.0f) {
        return 0.0f;
    }
    const uint32_t bits = __builtin_bit_cast(uint32_t, x);
    const uint32_t rbits = 0x5f375a86U - (bits >> 1U);
    float r = __builtin_bit_cast(float, rbits);
    const float halfX = 0.5f * x;
    r = r * (1.5f - halfX * r * r);
    r = r * (1.5f - halfX * r * r);
    r = r * (1.5f - halfX * r * r);
    return x * r;
}

__aicore__ inline float DfSqrtToF32(DfPair a)
{
    if (a.hi <= 0.0f) {
        return 0.0f;
    }
    float y0 = ScalarSqrtF32(a.hi);
    DfPair y0Sq = DfTwoProd(y0, y0);
    DfPair rem = DfSub(a, y0Sq);
    float corr = rem.hi / (2.0f * y0);
    DfPair res = DfAdd(DfMake(y0, 0.0f), DfMake(corr, 0.0f));
    return res.hi;
}
#pragma clang fp contract(on)

inline int64_t ResolveMaxAiv(int64_t availableCoreNum)
{
    int64_t maxAiv = (availableCoreNum > 0) ? (availableCoreNum * 2LL) : 1LL;
    if (maxAiv > 40LL) {
        maxAiv = 40LL;
    }
#ifdef LOCAL_CAP_AIV
    if (maxAiv > static_cast<int64_t>(LOCAL_CAP_AIV)) {
        maxAiv = static_cast<int64_t>(LOCAL_CAP_AIV);
    }
#endif
    if (maxAiv < 1LL) {
        maxAiv = 1LL;
    }
    return maxAiv;
}


// Shared UB meta offset & raw DMA helpers
constexpr uint32_t kOffMeta = 0U;

__aicore__ inline void CopyG2U_Ptr(__ubuf__ int32_t* dst, GM_ADDR baseAddr, uint32_t wordOff, uint32_t cntAln8) {
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst),
                    reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(baseAddr) + wordOff),
                    0, 1, static_cast<uint16_t>(cntAln8 >> 3U), 0, 0);
}
__aicore__ inline void CopyU2G_Ptr(GM_ADDR baseAddr, uint32_t wordOff, __ubuf__ int32_t* src, uint32_t cntAln8) {
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(reinterpret_cast<__gm__ int32_t*>(baseAddr) + wordOff),
                    reinterpret_cast<__ubuf__ void*>(src),
                    0, 1, static_cast<uint16_t>(cntAln8 >> 3U), 0, 0);
}
__aicore__ inline void LoadGmPadPtr(__ubuf__ int32_t* dst, GM_ADDR baseAddr, uint32_t wordOff, uint32_t count, int32_t padVal)
{
    const uint8_t rPad = static_cast<uint8_t>((8U - (count & 7U)) & 7U);
    set_mov_pad_val(static_cast<uint64_t>(static_cast<uint32_t>(padVal)));
    copy_gm_to_ubuf_align_b32(dst, reinterpret_cast<__gm__ int32_t*>(baseAddr) + wordOff,
                              0, 1, count * 4U, 0, rPad, 0, 0);
}
__aicore__ inline void StoreGmBytePtr(GM_ADDR baseAddr, uint32_t wordOff, __ubuf__ int32_t* src, uint32_t count)
{
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(baseAddr) + wordOff, src,
                              0, 1, count * 4U, 0, 0, 0, 0);
}

// Cell/Fallback SIMD wrappers
__aicore__ inline void VecSubF(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& a, const AscendC::LocalTensor<float>& b, uint32_t r) {
    AscendC::Sub<float, false>(d, a, b, 64, static_cast<uint8_t>(r), {1, 1, 1, 8, 8, 8});
}
__aicore__ inline void VecAddsI(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<int32_t>& a, int32_t v, uint32_t r) {
    AscendC::Adds<int32_t, false>(d, a, v, 64, static_cast<uint8_t>(r), {1, 1, 8, 8});
}
__aicore__ inline void VecMulsF(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& a, float v, uint32_t r) {
    AscendC::Muls<float, false>(d, a, v, 64, static_cast<uint8_t>(r), {1, 1, 8, 8});
}
__aicore__ inline void VecAxpyF(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& a, float v, uint32_t r) {
    AscendC::Axpy<float, float, false>(d, a, v, 64, static_cast<uint8_t>(r), {1, 1, 8, 8});
}
__aicore__ inline void VecDupF(const AscendC::LocalTensor<float>& d, float v, uint32_t r) {
    AscendC::Duplicate<float, false>(d, v, 64, static_cast<uint8_t>(r), 1, 8);
}
__aicore__ inline void VecDupI(const AscendC::LocalTensor<int32_t>& d, int32_t v, uint32_t r) {
    AscendC::Duplicate<int32_t, false>(d, v, 64, static_cast<uint8_t>(r), 1, 8);
}
__aicore__ inline void VecCastF2F(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<float>& a, AscendC::RoundMode rm, uint32_t r) {
    AscendC::Cast<float, float, false>(d, a, rm, 64, static_cast<uint8_t>(r), {1, 1, 8, 8});
}
__aicore__ inline void VecCastF2I(const AscendC::LocalTensor<int32_t>& d, const AscendC::LocalTensor<float>& a, AscendC::RoundMode rm, uint32_t r) {
    AscendC::Cast<int32_t, float, false>(d, a, rm, 64, static_cast<uint8_t>(r), {1, 1, 8, 8});
}
__aicore__ inline void VecCastI2F(const AscendC::LocalTensor<float>& d, const AscendC::LocalTensor<int32_t>& a, AscendC::RoundMode rm, uint32_t r) {
    AscendC::Cast<float, int32_t, false>(d, a, rm, 64, static_cast<uint8_t>(r), {1, 1, 8, 8});
}

__aicore__ inline void ComputeBoxInverseRows(__ubuf__ float* pMeta, DfPair& detOut)
{
    DfPair det = DfMake(0.0f, 0.0f);
    float rMaxSq = 0.0f;
    #pragma clang loop unroll(disable)
    for (int r = 0; r < 3; ++r) {
        const int r1 = (r == 2) ? 0 : (r + 1);
        const int r2 = (r == 0) ? 2 : (r - 1);
        float rowSq = 0.0f;
        #pragma clang loop unroll(disable)
        for (int c = 0; c < 3; ++c) {
            const float lv = pMeta[r * 3 + c];
            rowSq += lv * lv;
            const int c1 = (c == 2) ? 0 : (c + 1);
            const int c2 = (c == 0) ? 2 : (c - 1);
            const DfPair cof = DfSub(DfTwoProd(pMeta[r1 * 3 + c1], pMeta[r2 * 3 + c2]),
                                     DfTwoProd(pMeta[r1 * 3 + c2], pMeta[r2 * 3 + c1]));
            const int dst = c * 3 + r;
            pMeta[16 + dst] = cof.hi;
            pMeta[25 + dst] = cof.lo;
            if (r == 0) det = DfAdd(det, DfMulF(cof, lv));
        }
        if (rowSq > rMaxSq) rMaxSq = rowSq;
    }
    pMeta[73] = rMaxSq;
    detOut = det;
}

__aicore__ inline void ComputeBoxMetaPtr(__ubuf__ float* pMeta, float rCut)
{
    bool isOrtho = true;
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 9; ++i) {
        if ((i != 0 && i != 4 && i != 8) && pMeta[i] != 0.0f) isOrtho = false;
    }
    pMeta[9] = isOrtho ? 1.0f : 0.0f;
    DfPair det = DfMake(0.0f, 0.0f);
    ComputeBoxInverseRows(pMeta, det);
    const DfPair invDet = DfDiv(DfMake(1.0f, 0.0f), det);
    #pragma clang loop unroll(disable)
    for (int c = 0; c < 3; ++c) {
        float colSq = 0.0f;
        #pragma clang loop unroll(disable)
        for (int r = 0; r < 3; ++r) {
            const int idx = r * 3 + c;
            const DfPair iv = DfMul(DfMake(pMeta[16 + idx], pMeta[25 + idx]), invDet);
            pMeta[16 + idx] = iv.hi;
            pMeta[25 + idx] = iv.lo;
            colSq += iv.hi * iv.hi;
        }
        pMeta[70 + c] = colSq;
    }
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 4; ++i) pMeta[70 + i] = ScalarSqrtF32(pMeta[70 + i]);
    float hMin = 1.0e30f;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < 3; ++c) {
        const float h = 1.0f / pMeta[70 + c];
        pMeta[11 + c] = h;
        if (h < hMin) hMin = h;
    }
    pMeta[14] = hMin;
    float pad = rCut * 1.01f + 0.05f;
    if (!isOrtho && rCut > 0.48f * hMin) pad = rCut + pMeta[73] + 0.1f;
    pMeta[10] = pad * pad;
}

__aicore__ inline DfPair EvalExactOrthoAxis(float qc, float pc, float L, float invL)
{
    DfPair dv = DfTwoSum(qc, -pc);
    #pragma clang loop unroll(disable)
    for (int it = 0; it < 2; ++it) {
        const float n0 = RintScalarF32(dv.hi * invL);
        if (n0 == 0.0f) break;
        dv = DfSub(dv, DfTwoProd(n0, L));
    }
    const float aL = (L < 0.0f) ? (-L) : L;
    const float tHi = 2.0f * dv.hi;
    const float tLo = 2.0f * dv.lo;
    if (tHi > aL || (tHi == aL && tLo > 0.0f)) dv = DfSub(dv, DfMake(aL, 0.0f));
    else if (tHi < -aL || (tHi == -aL && tLo < 0.0f)) dv = DfAdd(dv, DfMake(aL, 0.0f));
    return DfMul(dv, dv);
}

__aicore__ inline DfPair EvalExactTriclinicD2(__ubuf__ float* pMeta, float qx, float qy, float qz, float xj, float yj, float zj)
{
    pMeta[34] = qx; pMeta[35] = qy; pMeta[36] = qz;
    pMeta[37] = xj; pMeta[38] = yj; pMeta[39] = zj;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < 3; ++c) {
        DfPair f0 = DfMake(0.0f, 0.0f), f1 = DfMake(0.0f, 0.0f);
        #pragma clang loop unroll(disable)
        for (int s = 0; s < 2; ++s) {
            DfPair acc = DfMake(0.0f, 0.0f);
            #pragma clang loop unroll(disable)
            for (int r = 0; r < 3; ++r) {
                acc = DfAdd(acc, DfMulF(DfMake(pMeta[16 + r * 3 + c], pMeta[25 + r * 3 + c]), pMeta[34 + s * 3 + r]));
            }
            if (s == 0) f0 = acc; else f1 = acc;
        }
        DfPair df = DfSub(f0, f1);
        df = DfSub(df, DfRint(df));
        pMeta[80 + c * 2] = df.hi;
        pMeta[81 + c * 2] = df.lo;
    }
    DfPair d2Df = DfMake(0.0f, 0.0f);
    #pragma clang loop unroll(disable)
    for (int c = 0; c < 3; ++c) {
        DfPair dv = DfMake(0.0f, 0.0f);
        #pragma clang loop unroll(disable)
        for (int r = 0; r < 3; ++r) dv = DfAdd(dv, DfMulF(DfMake(pMeta[80 + r * 2], pMeta[81 + r * 2]), pMeta[r * 3 + c]));
        d2Df = DfAdd(d2Df, DfMul(dv, dv));
    }
    return d2Df;
}

__aicore__ inline bool EvalExactPairPtr(__ubuf__ float* pMeta,
                                        bool isOrtho,
                                        float boxLx, float boxLy, float boxLz,
                                        float invLx, float invLy, float invLz,
                                        float qx, float qy, float qz,
                                        float xj, float yj, float zj,
                                        DfPair rCutSqDf,
                                        float& outD32)
{
    DfPair d2Df = DfMake(0.0f, 0.0f);
    if (__builtin_expect(isOrtho, 1)) {
        d2Df = DfAdd(d2Df, EvalExactOrthoAxis(qx, xj, boxLx, invLx));
        d2Df = DfAdd(d2Df, EvalExactOrthoAxis(qy, yj, boxLy, invLy));
        d2Df = DfAdd(d2Df, EvalExactOrthoAxis(qz, zj, boxLz, invLz));
    } else {
        d2Df = EvalExactTriclinicD2(pMeta, qx, qy, qz, xj, yj, zj);
    }
    if (!DfLt(d2Df, rCutSqDf)) return false;
    outD32 = DfSqrtToF32(d2Df);
    return true;
}

__aicore__ inline void InsertTopKPtr(__ubuf__ float* pDist,
                                     __ubuf__ int32_t* pIdx,
                                     uint32_t& cnt,
                                     uint32_t capK,
                                     float d32,
                                     int32_t globalJ)
{
    if (cnt == capK) {
        const float worstD = pDist[capK - 1U];
        const int32_t worstJ = pIdx[capK - 1U];
        if (!((d32 < worstD) || (d32 == worstD && globalJ < worstJ))) return;
    }
    uint32_t ins = (cnt < capK) ? cnt : (capK - 1U);
    #pragma clang loop unroll(disable)
    while (ins > 0U) {
        const float prevD = pDist[ins - 1U];
        const int32_t prevJ = pIdx[ins - 1U];
        if ((d32 < prevD) || (d32 == prevD && globalJ < prevJ)) {
            pDist[ins] = prevD;
            pIdx[ins] = prevJ;
            --ins;
        } else {
            break;
        }
    }
    pDist[ins] = d32;
    pIdx[ins] = globalJ;
    if (cnt < capK) ++cnt;
}

} // namespace NsNeighborListPbc
