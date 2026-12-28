/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include "kernel_operator.h"
#ifndef SPHERICAL_HARMONICS_YLM_OPP
#include "spherical_harmonics_ylm_tiling.h"
#endif

#ifdef __DAV_C220_VEC__
#define VEC_ALIGN4K __attribute__((aligned(4096)))
#define VEC_ALIGN64 __attribute__((aligned(64)))
#else
#define VEC_ALIGN4K
#define VEC_ALIGN64
#endif

namespace sh_v113 {
using namespace AscendC;

constexpr double safe_div_d(double num, double den) {
    if (den == 0.0) {
        return 0.0;
    }
    return num / den;
}

constexpr double eval_sh_norm(int l, int m) {
    constexpr double kFourPi = 12.566370614359172953850573533118;
    double den = kFourPi;
    for (int k = l - m + 1; k <= l + m; ++k) {
        den *= static_cast<double>(k);
    }
    if (den == 0.0 || den < 0.0) {
        return 0.0;
    }
    const double val = static_cast<double>((m == 0 ? 1 : 2) * (2 * l + 1)) / den;
    double r = (val > 1.0) ? val : 1.0;
    for (int it = 0; it < 48; ++it) {
        if (r == 0.0 || r < 0.0) {
            return 0.0;
        }
        r = 0.5 * (r + val / r);
    }
    return r;
}

struct HarmonicConst {
    static constexpr double n00 = eval_sh_norm(0, 0), n10 = eval_sh_norm(1, 0);
    static constexpr double n20 = eval_sh_norm(2, 0), n21 = eval_sh_norm(2, 1), n22 = eval_sh_norm(2, 2);
    static constexpr double n30 = eval_sh_norm(3, 0), n31 = eval_sh_norm(3, 1);
    static constexpr double n32 = eval_sh_norm(3, 2), n33 = eval_sh_norm(3, 3);
    static constexpr double n40 = eval_sh_norm(4, 0), n41 = eval_sh_norm(4, 1), n42 = eval_sh_norm(4, 2);
    static constexpr double n43 = eval_sh_norm(4, 3), n44 = eval_sh_norm(4, 4);
    static constexpr double k12 = n10 * n10, k13 = k12 * n10, k14 = k12 * k12;
    static constexpr double b21 = 3.0 * n21, b22 = 3.0 * n22, b32 = 15.0 * n32, b33 = 15.0 * n33;

    static constexpr float k00    = static_cast<float>(n00);
    static constexpr float k1     = static_cast<float>(n10);
    static constexpr float k1sq   = static_cast<float>(k12);
    static constexpr float k20a   = static_cast<float>(safe_div_d(1.5 * n20, k12));
    static constexpr float k20b   = static_cast<float>(-0.5 * n20);
    static constexpr float k21    = static_cast<float>(safe_div_d(b21, k12));
    static constexpr float k22    = static_cast<float>(safe_div_d(b22, k12));
    static constexpr float k22_2  = static_cast<float>(safe_div_d(2.0 * b22, k12));
    static constexpr float k30a   = static_cast<float>(safe_div_d(2.5 * n30, k13));
    static constexpr float k30b   = static_cast<float>(safe_div_d(-1.5 * n30, n10));
    static constexpr float k31a   = static_cast<float>(safe_div_d(7.5 * n31, k13));
    static constexpr float k31b   = static_cast<float>(safe_div_d(-1.5 * n31, n10));
    static constexpr float k32s   = static_cast<float>(safe_div_d(b32, b22 * n10));
    static constexpr float k32raw = static_cast<float>(safe_div_d(2.0 * b32, k13));
    static constexpr float k33p   = static_cast<float>(safe_div_d(b33, k13));
    static constexpr float k33_3p = static_cast<float>(safe_div_d(3.0 * b33, k13));
    static constexpr float k33n   = static_cast<float>(safe_div_d(-b33, k13));
    static constexpr float k33_3n = static_cast<float>(safe_div_d(-3.0 * b33, k13));
    static constexpr float k40a   = static_cast<float>(safe_div_d(4.375 * n40, k14));
    static constexpr float k40b   = static_cast<float>(safe_div_d(-3.75 * n40, k12));
    static constexpr float k40c   = static_cast<float>(0.375 * n40);
    static constexpr float k41a   = static_cast<float>(safe_div_d(17.5 * n41, b21 * k12));
    static constexpr float k41b   = static_cast<float>(safe_div_d(-7.5 * n41, b21));
    static constexpr float k42a   = static_cast<float>(safe_div_d(52.5 * n42, b22 * k12));
    static constexpr float k42b   = static_cast<float>(safe_div_d(-7.5 * n42, b22));
    static constexpr float k43s   = static_cast<float>(safe_div_d(105.0 * n43, b33 * n10));
    static constexpr float k44    = static_cast<float>(safe_div_d(105.0 * n44, k14));
    static constexpr float k44_y4 = static_cast<float>(safe_div_d(210.0 * n44, b22 * k12));
};

#ifdef __DAV_C220_VEC__

struct VaBlock {
    uint64_t q[4];
};

#define VMUL(d, a, b)   vmul((d), (a), (b), R, 1, 1, 1, 8, 8, 8)
#define VADD(d, a, b)   vadd((d), (a), (b), R, 1, 1, 1, 8, 8, 8)
#define VSUB(d, a, b)   vsub((d), (a), (b), R, 1, 1, 1, 8, 8, 8)
#define VMULS(d, a, s)  vmuls((d), (a), (s), R, 1, 1, 8, 8)
#define VADDS(d, a, s)  vadds((d), (a), (s), R, 1, 1, 8, 8)
#define VAXPY(d, a, s)  vaxpy((d), (a), (s), R, 1, 1, 8, 8)
#define VSQRT(d, a)     vsqrt((d), (a), R, 1, 1, 8, 8)
#define VDIV(d, o, a)   vdiv((d), (o), (a), R, 1, 0, 1, 8, 0, 8)
#define HC(x)           static_cast<float>(HarmonicConst::x)

#define U16X4(a, b, c, d) (static_cast<uint64_t>(static_cast<uint16_t>(a)) | \
                           (static_cast<uint64_t>(static_cast<uint16_t>(b)) << 16) | \
                           (static_cast<uint64_t>(static_cast<uint16_t>(c)) << 32) | \
                           (static_cast<uint64_t>(static_cast<uint16_t>(d)) << 48))
#define UBP(T, off)       reinterpret_cast<__ubuf__ T*>(off)
#define GM_LD(dst, src, nf) \
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ void*>(dst), \
                    reinterpret_cast<__gm__ void*>(const_cast<__gm__ float*>(src)), \
                    0, 1, static_cast<uint16_t>(((nf) + 7) >> 3), 0, 0)

#define GM_ST(dst, src, nf) \
    do { \
        if (((nf) & 7) == 0) { \
            copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src), \
                            0, 1, static_cast<uint16_t>((nf) >> 3), 0, 0); \
        } else { \
            copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src), \
                                      0, 1, static_cast<uint32_t>((nf) * 4), 0, 0, 0, 0); \
        } \
    } while (0)

#define gm_store_aligned8(dst, src, nf) \
    copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst), reinterpret_cast<__ubuf__ void*>(src), \
                    0, 1, static_cast<uint16_t>((nf) >> 3), 0, 0)

#define gm_store_compact(dst, src, nf) GM_ST((dst), (src), (nf))

__aicore__ __attribute__((always_inline)) inline void gm_store_split_fast(
    __gm__ float* dst, __ubuf__ float* src, int32_t nf)
{
    const int32_t mainF = nf & ~7;
    const int32_t tailF = nf & 7;
    if (mainF > 0) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ void*>(dst),
                        reinterpret_cast<__ubuf__ void*>(src),
                        0, 1, static_cast<uint16_t>(mainF >> 3), 0, 0);
    }
    if (tailF > 0) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(dst + mainF),
                                  reinterpret_cast<__ubuf__ void*>(src + mainF),
                                  0, 1, static_cast<uint32_t>(tailF * 4), 0, 0, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void pad_floats_ones(
    __ubuf__ float* buf, int32_t validF, int32_t limF)
{
    int32_t cur = validF;
    float one = 1.0f;
    const int32_t lo = cur & 63;
    if (lo != 0) {
        set_vector_mask(0ULL, ~((1ULL << lo) - 1ULL));
        vector_dup(buf + (cur & ~63), one, 1, 1, 1, 8, 8);
        set_vector_mask(~0ULL, ~0ULL);
        cur = (cur & ~63) + 64;
    }
    if (cur < limF) {
        vector_dup(buf + cur, one, static_cast<uint8_t>((limF - cur) >> 6), 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <int Slots>
__aicore__ __attribute__((always_inline)) inline void fill_cyclic3_masks(__ubuf__ uint64_t* m64) {
    constexpr uint64_t kM0 = 0x9249249249249249ULL;
    constexpr uint64_t kM1 = 0x4924924924924924ULL;
    constexpr uint64_t kM2 = 0x2492492492492492ULL;
    m64[0] = kM0; m64[4] = kM1; m64[8] = kM2;
    if (Slots >= 5) { m64[12] = kM0; m64[16] = kM1; }
    if (Slots >= 8) { m64[20] = kM2; m64[24] = kM0; m64[28] = kM1; }
}

__aicore__ __attribute__((always_inline)) inline void demux_cyclic3(
    __ubuf__ float* px, __ubuf__ float* py, __ubuf__ float* pz,
    __ubuf__ uint32_t* uIn, __ubuf__ uint64_t* m64, uint8_t dReps)
{
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(px), uIn,
              reinterpret_cast<__ubuf__ uint32_t*>(m64 + 0), dReps, 1, 0, 8, 1);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(py), uIn,
              reinterpret_cast<__ubuf__ uint32_t*>(m64 + 8), dReps, 1, 0, 8, 1);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pz), uIn,
              reinterpret_cast<__ubuf__ uint32_t*>(m64 + 4), dReps, 1, 0, 8, 1);
}

__aicore__ __attribute__((always_inline)) inline void pad_input_tail(
    __ubuf__ float* buf, int32_t rawPts, int32_t padPts)
{
    int32_t cur = rawPts * 3;
    const int32_t lim = padPts * 3;
    float one = 1.0f;
    const int32_t lo = cur & 63;
    if (lo != 0) {
        set_vector_mask(0ULL, ~((1ULL << lo) - 1ULL));
        vector_dup(buf + (cur & ~63), one, 1, 1, 1, 8, 8);
        set_vector_mask(~0ULL, ~0ULL);
        cur = (cur & ~63) + 64;
    }
    if (cur < lim) {
        vector_dup(buf + cur, one, static_cast<uint8_t>((lim - cur) >> 6), 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}



__aicore__ __attribute__((always_inline)) inline void build_gather_idx_fast(
    __ubuf__ uint32_t* pIdx, int32_t raw, uint8_t vR)
{
    __ubuf__ int32_t* pI = reinterpret_cast<__ubuf__ int32_t*>(pIdx);
    vadds(pI + 8,  pI, 96,  1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(pI + 16, pI, 192, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(pI + 32, pI, 384, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    if (vR > 1) {
        vadds(pI + 64, pI, 768, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    const int32_t cap = static_cast<int32_t>(vR) * 64;
    if (raw < cap) {
        const int32_t rem = raw & 63;
        if (rem > 0) {
            set_vector_mask(0ULL, ~((1ULL << rem) - 1ULL));
            vector_dup(pIdx + (raw & ~63), 0U, 1, 1, 1, 8, 8);
            set_vector_mask(~0ULL, ~0ULL);
            pipe_barrier(PIPE_V);
        }
    }
}

template <uint16_t Dx, uint16_t Dy, uint16_t Dz, uint16_t In0>
__aicore__ __attribute__((always_inline)) inline void emit_demux1(__ubuf__ VaBlock* dQ, __ubuf__ VaBlock* sQ) {
    dQ[0].q[0] = U16X4(Dx + 0,  Dx + 1,  Dy + 0,  Dy + 1);
    dQ[0].q[1] = U16X4(Dz + 0,  Dz + 1,  Dx + 2,  Dx + 3);
    dQ[0].q[2] = U16X4(Dy + 2,  Dy + 3,  Dz + 2,  Dz + 3);
    dQ[0].q[3] = U16X4(Dx + 4,  Dx + 5,  Dy + 4,  Dy + 5);
    dQ[1].q[0] = U16X4(Dz + 4,  Dz + 5,  Dx + 6,  Dx + 7);
    dQ[1].q[1] = U16X4(Dy + 6,  Dy + 7,  Dz + 6,  Dz + 7);
    dQ[1].q[2] = U16X4(Dx + 8,  Dx + 9,  Dy + 8,  Dy + 9);
    dQ[1].q[3] = U16X4(Dz + 8,  Dz + 9,  Dx + 10, Dx + 11);
    dQ[2].q[0] = U16X4(Dy + 10, Dy + 11, Dz + 10, Dz + 11);
    dQ[2].q[1] = U16X4(Dx + 12, Dx + 13, Dy + 12, Dy + 13);
    dQ[2].q[2] = U16X4(Dz + 12, Dz + 13, Dx + 14, Dx + 15);
    dQ[2].q[3] = U16X4(Dy + 14, Dy + 15, Dz + 14, Dz + 15);

    constexpr uint64_t kOne4 = 0x0001000100010001ULL;
    constexpr uint64_t w0 = U16X4(In0 + 0,  In0 + 3,  In0 + 6,  In0 + 9);
    constexpr uint64_t w1 = U16X4(In0 + 12, In0 + 15, In0 + 18, In0 + 21);
    constexpr uint64_t w2 = U16X4(In0 + 24, In0 + 27, In0 + 30, In0 + 33);
    constexpr uint64_t w3 = U16X4(In0 + 36, In0 + 39, In0 + 42, In0 + 45);
    sQ[0].q[0] = w0;           sQ[0].q[1] = w1;           sQ[0].q[2] = w2;           sQ[0].q[3] = w3;
    sQ[1].q[0] = w0 + kOne4;   sQ[1].q[1] = w1 + kOne4;   sQ[1].q[2] = w2 + kOne4;   sQ[1].q[3] = w3 + kOne4;
    sQ[2].q[0] = w0 + 2*kOne4; sQ[2].q[1] = w1 + 2*kOne4; sQ[2].q[2] = w2 + 2*kOne4; sQ[2].q[3] = w3 + 2*kOne4;
}

__aicore__ __attribute__((always_inline)) inline void emit_demux2_one(
    __ubuf__ VaBlock* dQ, __ubuf__ VaBlock* sQ, uint16_t tB, uint16_t lB)
{
    constexpr uint64_t kOne4 = 0x0001000100010001ULL;
    const uint64_t t4 = static_cast<uint64_t>(tB) * kOne4;
    const uint64_t l4 = static_cast<uint64_t>(lB) * kOne4;
    sQ->q[0] = t4 + U16X4(0, 2, 4, 6);    sQ->q[1] = t4 + U16X4(8, 10, 12, 14);
    sQ->q[2] = t4 + U16X4(1, 3, 5, 7);    sQ->q[3] = t4 + U16X4(9, 11, 13, 15);
    dQ->q[0] = l4 + U16X4(0, 8, 1, 9);    dQ->q[1] = l4 + U16X4(2, 10, 3, 11);
    dQ->q[2] = l4 + U16X4(4, 12, 5, 13);  dQ->q[3] = l4 + U16X4(6, 14, 7, 15);
}

__aicore__ __attribute__((always_inline)) inline void fire_trio(
    __ubuf__ VaBlock* dQ, __ubuf__ VaBlock* sQ, uint8_t reps, uint16_t dSt, uint16_t sSt)
{
    vld_va_reg(VA0, dQ[0].q, L128); vld_va_reg(VA1, dQ[0].q, H128);
    vld_va_reg(VA2, sQ[0].q, L128); vld_va_reg(VA3, sQ[0].q, H128);
    scatter_vnchwconv_b32(VA0, VA2, reps, dSt, sSt);

    vld_va_reg(VA4, dQ[1].q, L128); vld_va_reg(VA5, dQ[1].q, H128);
    vld_va_reg(VA6, sQ[1].q, L128); vld_va_reg(VA7, sQ[1].q, H128);
    scatter_vnchwconv_b32(VA4, VA6, reps, dSt, sSt);

    vld_va_reg(VA0, dQ[2].q, L128); vld_va_reg(VA1, dQ[2].q, H128);
    vld_va_reg(VA2, sQ[2].q, L128); vld_va_reg(VA3, sQ[2].q, H128);
    scatter_vnchwconv_b32(VA0, VA2, reps, dSt, sSt);
}

template <uint64_t SoaOff, int32_t RowF>
__aicore__ __attribute__((always_inline)) inline void fill_pack25_src_entry(
    __ubuf__ VaBlock& sa, __ubuf__ VaBlock& sb, uint64_t srcDt, int& c, uint64_t& q4)
{
    constexpr uint64_t kOne4 = 0x0001000100010001ULL;
    constexpr uint16_t kRB = static_cast<uint16_t>(RowF >> 3);
    constexpr uint16_t kSoa = static_cast<uint16_t>(SoaOff >> 5);
    constexpr uint64_t kBase0 = U16X4(kSoa + 0 * kRB, kSoa + 1 * kRB, kSoa + 2 * kRB, kSoa + 3 * kRB);
    constexpr uint64_t kBase1 = U16X4(kSoa + 4 * kRB, kSoa + 5 * kRB, kSoa + 6 * kRB, kSoa + 7 * kRB);
    constexpr uint64_t kCh4 = static_cast<uint64_t>(kRB) * kOne4;
    constexpr uint64_t kWrap4 = (25ULL * static_cast<uint64_t>(kRB) - 2ULL) * kOne4;

    const uint64_t cOff = static_cast<uint64_t>(c) * kCh4 + q4;
    uint64_t v0 = kBase0 + cOff;
    uint64_t v1 = kBase1 + cOff;
    if (c >= 18) {
        const int w1 = (c <= 21) ? ((21 - c) << 4) : 0;
        v1 -= (kWrap4 >> w1) << w1;
        if (c >= 22) {
            const int w0 = (25 - c) << 4;
            v0 -= (kWrap4 >> w0) << w0;
        }
    }
    sa.q[0] = v0;
    sa.q[1] = v1;
    sa.q[2] = v0 + kOne4;
    sa.q[3] = v1 + kOne4;
    sb.q[0] = v0 + srcDt;
    sb.q[1] = v1 + srcDt;
    sb.q[2] = v0 + kOne4 + srcDt;
    sb.q[3] = v1 + kOne4 + srcDt;
    c += 8;
    if (c >= 25) {
        c -= 25;
        q4 += 2ULL * kOne4;
    }
}

template <uint64_t SoaOff, int32_t RowF, uint64_t OutAOff, uint64_t OutBOff>
__aicore__ __attribute__((always_inline)) inline void build_pack25_va(
    __ubuf__ VaBlock* sA, __ubuf__ VaBlock* sB, __ubuf__ VaBlock* dA, __ubuf__ VaBlock* dB,
    uint16_t splitBlkShift)
{
    constexpr uint64_t kOne4 = 0x0001000100010001ULL;
    constexpr uint16_t kOutA = static_cast<uint16_t>(OutAOff >> 5);
    constexpr uint64_t kOutDt = static_cast<uint64_t>((OutBOff - OutAOff) >> 5) * kOne4;
    const uint64_t srcDt = static_cast<uint64_t>(splitBlkShift) * kOne4;

    uint64_t dq0 = U16X4(kOutA + 0,   kOutA + 200, kOutA + 25,  kOutA + 225);
    uint64_t dq1 = U16X4(kOutA + 50,  kOutA + 250, kOutA + 75,  kOutA + 275);
    uint64_t dq2 = U16X4(kOutA + 100, kOutA + 300, kOutA + 125, kOutA + 325);
    uint64_t dq3 = U16X4(kOutA + 150, kOutA + 350, kOutA + 175, kOutA + 375);

    int c = 0;
    uint64_t q4 = 0ULL;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 25; ++k) {
        dA[k].q[0] = dq0;          dA[k].q[1] = dq1;          dA[k].q[2] = dq2;          dA[k].q[3] = dq3;
        dB[k].q[0] = dq0 + kOutDt; dB[k].q[1] = dq1 + kOutDt; dB[k].q[2] = dq2 + kOutDt; dB[k].q[3] = dq3 + kOutDt;
        dq0 += kOne4; dq1 += kOne4; dq2 += kOne4; dq3 += kOne4;
        fill_pack25_src_entry<SoaOff, RowF>(sA[k], sB[k], srcDt, c, q4);
    }
}

__aicore__ __attribute__((always_inline)) inline void fire_pack25(
    __ubuf__ VaBlock* dP, __ubuf__ VaBlock* sP, uint8_t b128)
{
    const uint16_t dSt = (b128 > 1) ? 400 : 0;
    const uint16_t sSt = (b128 > 1) ? 16 : 0;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 24; k += 2) {
        vld_va_reg(VA0, dP[k].q,     L128); vld_va_reg(VA1, dP[k].q,     H128);
        vld_va_reg(VA2, sP[k].q,     L128); vld_va_reg(VA3, sP[k].q,     H128);
        scatter_vnchwconv_b32(VA0, VA2, b128, dSt, sSt);
        vld_va_reg(VA4, dP[k + 1].q, L128); vld_va_reg(VA5, dP[k + 1].q, H128);
        vld_va_reg(VA6, sP[k + 1].q, L128); vld_va_reg(VA7, sP[k + 1].q, H128);
        scatter_vnchwconv_b32(VA4, VA6, b128, dSt, sSt);
    }
    vld_va_reg(VA0, dP[24].q, L128); vld_va_reg(VA1, dP[24].q, H128);
    vld_va_reg(VA2, sP[24].q, L128); vld_va_reg(VA3, sP[24].q, H128);
    scatter_vnchwconv_b32(VA0, VA2, b128, dSt, sSt);
}

__aicore__ constexpr int deg3_bank_slot(int ch) {
    constexpr int kMap[16] = {15, 4, 1, 3, 6, 13, 10, 7, 2, 12, 5, 14, 9, 0, 8, 11};
    return kMap[ch];
}

template <uint64_t BaseOff, uint64_t StrideB>
__aicore__ __attribute__((always_inline)) inline __ubuf__ float* ub_ch(int c) {
    return UBP(float, BaseOff + static_cast<uint64_t>(c) * StrideB);
}

__aicore__ __attribute__((always_inline)) inline float calc_inv_norm_k1(float rx, float ry, float rz) {
    const float norm = __builtin_cce_sqrtf(rx * rx + ry * ry + rz * rz);
    if (norm == 0.0f) {
        return 0.0f;
    }
    return HarmonicConst::k1 / norm;
}

__aicore__ __attribute__((always_inline)) inline void fill_short_xyz_masks(__ubuf__ uint64_t* m) {
    m[0] = 0x9249249249249249ULL;
    m[4] = 0x2492492492492492ULL;
    m[8] = 0x4924924924924924ULL;
}

__aicore__ __attribute__((always_inline)) inline void demux_short_xyz(
    __ubuf__ float* px, __ubuf__ float* py, __ubuf__ float* pz,
    __ubuf__ float* pIn, __ubuf__ uint64_t* m)
{
    auto uIn = reinterpret_cast<__ubuf__ uint32_t*>(pIn);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(px), uIn,
              reinterpret_cast<__ubuf__ uint32_t*>(m + 0), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(py), uIn,
              reinterpret_cast<__ubuf__ uint32_t*>(m + 4), 1, 1, 0, 8, 0);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(pz), uIn,
              reinterpret_cast<__ubuf__ uint32_t*>(m + 8), 1, 1, 0, 8, 0);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void pad_short_tail_xyz(
    __ubuf__ float* px, __ubuf__ float* py, __ubuf__ float* pz,
    int32_t raw, int32_t n8, uint64_t m8)
{
    if (raw < n8) {
        float one = 1.0f;
        set_vector_mask(0ULL, m8 ^ ((1ULL << raw) - 1ULL));
        vector_dup(px, one, 1, 1, 1, 8, 8);
        vector_dup(py, one, 1, 1, 1, 8, 8);
        vector_dup(pz, one, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(0ULL, m8);
}

__aicore__ __attribute__((always_inline)) inline void compute_deg1_norm(
    __ubuf__ float* px, __ubuf__ float* py, __ubuf__ float* pz,
    __ubuf__ float* pr2, __ubuf__ float* pt0, uint8_t reps)
{
    vmul(pr2, px, px, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmla(pr2, py, py, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmla(pr2, pz, pz, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsqrt(pr2, pr2, reps, 1, 1, 8, 8);         pipe_barrier(PIPE_V);
    vdiv(pt0, pt0, pr2, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vmul(px, px, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmul(py, py, pt0, reps, 1, 1, 1, 8, 8, 8);
    vmul(pz, pz, pt0, reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int32_t Row>
__aicore__ __attribute__((always_inline)) inline void fill_deg1_short8_idx(__ubuf__ uint64_t* p64) {
    constexpr uint32_t kS0 = 0U;
    constexpr uint32_t kS1 = static_cast<uint32_t>(Row) * 4U;
    constexpr uint32_t kS2 = 2U * static_cast<uint32_t>(Row) * 4U;
    constexpr uint32_t kS3 = 3U * static_cast<uint32_t>(Row) * 4U;
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        const uint32_t off = static_cast<uint32_t>(i * 4);
        p64[i * 2 + 0] = (static_cast<uint64_t>(kS1 + off) << 32) | (kS0 + off);
        p64[i * 2 + 1] = (static_cast<uint64_t>(kS3 + off) << 32) | (kS2 + off);
    }
}

#endif // __DAV_C220_VEC__

__aicore__ inline uint64_t pack_span(int64_t total, int64_t chunk) {
    return static_cast<uint64_t>(static_cast<uint32_t>(total)) |
           (static_cast<uint64_t>(static_cast<uint32_t>(chunk)) << 32);
}

// =============================================================================
// Ultra-Compact Small-Batch Hot Kernels (Page 1: all 4 starts < 0x1800, 0-CROSS)
// =============================================================================

__aicore__ inline void k_vec_deg0_one(__gm__ float* o) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    if (GetBlockIdx() != 0) return;
    __ubuf__ float* u = UBP(float, 0ULL);
    u[0] = HarmonicConst::k00;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(o),
                              reinterpret_cast<__ubuf__ void*>(u), 0, 1, 4, 0, 0, 0, 0);
#endif
}

__aicore__ inline void k_vec_deg1_one(__gm__ const float* d, __gm__ float* o) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    if (GetBlockIdx() != 0) return;
    __ubuf__ float* u = UBP(float, 0ULL);
    const float x = d[0], y = d[1], z = d[2];
    const float s = calc_inv_norm_k1(x, y, z);
    u[0] = HarmonicConst::k00; u[1] = s * y; u[2] = s * z; u[3] = s * x;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ void*>(o),
                              reinterpret_cast<__ubuf__ void*>(u), 0, 1, 16, 0, 0, 0, 0);
#endif
}

__aicore__ inline void k_vec_scalar_d3(__gm__ const float* d, __gm__ float* o, uint64_t tc) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    const int32_t total = static_cast<int32_t>(tc & 0xffffffffULL);
    const int32_t chunk = static_cast<int32_t>(tc >> 32);
    const int32_t beg   = static_cast<int32_t>(GetBlockIdx()) * chunk;
    const int32_t end   = (beg + chunk < total) ? (beg + chunk) : total;
    if (beg >= end) return;
    const int32_t n = end - beg;
    __ubuf__ float* uOut = UBP(float, 0ULL);

    for (int32_t p = 0; p < n; ++p) {
        const int32_t gi = (beg + p) * 3;
        const float rx = d[gi], ry = d[gi + 1], rz = d[gi + 2];
        const float s = calc_inv_norm_k1(rx, ry, rz);
        const float x = rx * s, y = ry * s, z = rz * s;
        const float x2 = x * x, y2 = y * y, z2 = z * z, diff = x2 - y2;
        const float y4 = HarmonicConst::k22_2 * (x * y), y8 = HarmonicConst::k22 * diff;
        const float r21 = HarmonicConst::k21 * z;
        const float r32 = HarmonicConst::k32s * z;
        const float r31 = HarmonicConst::k31a * z2 + HarmonicConst::k31b;
        __ubuf__ float* op = uOut + p * 16;
        op[0]  = HarmonicConst::k00;
        op[1]  = y; op[2] = z; op[3] = x;
        op[4]  = y4; op[5] = r21 * y; op[6] = HarmonicConst::k20a * z2 + HarmonicConst::k20b;
        op[7]  = r21 * x; op[8] = y8;
        op[9]  = y * (HarmonicConst::k33_3p * x2 + HarmonicConst::k33n * y2);
        op[10] = y4 * r32;
        op[11] = r31 * y;
        op[12] = (HarmonicConst::k30a * z2 + HarmonicConst::k30b) * z;
        op[13] = r31 * x;
        op[14] = y8 * r32;
        op[15] = x * (HarmonicConst::k33p * x2 + HarmonicConst::k33_3n * y2);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    gm_store_aligned8(o + beg * 16, uOut, n * 16);
#endif
}

__aicore__ inline void k_vec_deg1_short8(__gm__ const float* d, __gm__ float* o, int64_t total) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    if (GetBlockIdx() != 0) return;
    const int32_t raw = static_cast<int32_t>(total);
    constexpr int32_t kRow = 24;
    constexpr uint64_t kInOff  = 0ULL;
    constexpr uint64_t kSoaOff = 256ULL;
    constexpr uint64_t kWrkOff = 768ULL;
    constexpr uint64_t kOutOff = 1024ULL;
    constexpr uint64_t kMskOff = 1280ULL;
    constexpr uint64_t kIdxOff = 1408ULL;

    set_atomic_none(); set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    GM_LD(UBP(float, kInOff), d, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    float k00 = HarmonicConst::k00, k1 = HarmonicConst::k1;
    const uint64_t laneM = (1ULL << raw) - 1ULL;
    vector_dup(UBP(float, kSoaOff), k00, 1, 1, 1, 8, 8);
    vector_dup(UBP(float, kWrkOff + 64ULL), k1, 1, 1, 1, 8, 8);

    __ubuf__ uint64_t* m = UBP(uint64_t, kMskOff);
    fill_short_xyz_masks(m);
    fill_deg1_short8_idx<kRow>(UBP(uint64_t, kIdxOff));
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    __ubuf__ float* py  = ub_ch<kSoaOff, kRow * 4ULL>(1);
    __ubuf__ float* pz  = ub_ch<kSoaOff, kRow * 4ULL>(2);
    __ubuf__ float* px  = ub_ch<kSoaOff, kRow * 4ULL>(3);
    demux_short_xyz(px, py, pz, UBP(float, kInOff), m);

    set_vector_mask(0ULL, laneM);
    compute_deg1_norm(px, py, pz, UBP(float, kWrkOff), UBP(float, kWrkOff + 64ULL), 1);

    set_vector_mask(0ULL, (1ULL << (raw * 4)) - 1ULL);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(UBP(float, kOutOff)),
            UBP(uint32_t, kIdxOff), static_cast<uint32_t>(kSoaOff), 8, 1);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GM_ST(o, UBP(float, kOutOff), raw * 4);
#endif
}

// =============================================================================
// Medium-Batch Compact Vector Kernels (Page 2/3/4, 0-CROSS, 0-odd2K, 0-Conflict)
// =============================================================================

#ifdef __DAV_C220_VEC__

template <uint64_t AosOff, uint64_t SoaOff, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void fill_deg2_pack_va(__ubuf__ VaBlock* va) {
    constexpr uint16_t ab = static_cast<uint16_t>(AosOff >> 5);
    constexpr uint16_t sb = static_cast<uint16_t>(SoaOff >> 5);
    constexpr uint16_t rb = static_cast<uint16_t>(Row >> 3);
    va[0].q[0] = U16X4(ab + 0,  ab + 1,  ab + 2,  ab + 3);
    va[0].q[1] = U16X4(ab + 4,  ab + 5,  ab + 6,  ab + 7);
    va[0].q[2] = U16X4(ab + 8,  ab + 9,  ab + 10, ab + 11);
    va[0].q[3] = U16X4(ab + 12, ab + 13, ab + 14, ab + 15);
    va[1].q[0] = U16X4(sb + 0 * rb, sb + 1 * rb, sb + 2 * rb, sb + 3 * rb);
    va[1].q[1] = U16X4(sb + 4 * rb, sb + 5 * rb, sb + 6 * rb, sb + 7 * rb);
    va[1].q[2] = U16X4(sb + 8 * rb, sb + 11,     sb + 14,     sb + 1);
    va[1].q[3] = U16X4(sb + 4,      sb + 7,      sb + 10,     sb + 13);
    SetFlag<HardEvent::S_V>(EVENT_ID2);
}

template <uint64_t SoaOff, uint64_t AosOff, uint64_t K1Off, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void compute_deg2_short16_vec(__ubuf__ VaBlock* va) {
    const uint8_t R = 1;
    #define S2(c) ub_ch<SoaOff, Row * 4ULL>(c)
    #define W2(c) ub_ch<AosOff, Row * 4ULL>(c)
    __ubuf__ float* pr2 = W2(0);
    __ubuf__ float* pt0 = W2(1);
    __ubuf__ float* px2 = W2(2);
    __ubuf__ float* py2 = W2(3);
    __ubuf__ float* pz2 = W2(4);

    VMUL(px2, S2(3), S2(3)); VMUL(py2, S2(1), S2(1));
    VMUL(pz2, S2(2), S2(2)); VMUL(S2(4), S2(3), S2(1));
    pipe_barrier(PIPE_V);
    VADD(pr2, px2, py2); pipe_barrier(PIPE_V);
    VADD(pr2, pr2, pz2); pipe_barrier(PIPE_V);
    VDIV(pt0, UBP(float, K1Off), pr2);
    fill_deg2_pack_va<AosOff, SoaOff, Row>(va);
    pipe_barrier(PIPE_V);
    VSQRT(pr2, pt0);
    VMUL(px2, px2, pt0); VMUL(py2, py2, pt0); VMUL(pz2, pz2, pt0); VMUL(S2(4), S2(4), pt0);
    pipe_barrier(PIPE_V);

    VMUL(S2(3), S2(3), pr2); VMUL(S2(1), S2(1), pr2); VMUL(S2(2), S2(2), pr2);
    VSUB(S2(8), px2, py2); VMULS(S2(4), S2(4), HC(k22_2)); VMULS(S2(6), pz2, HC(k20a));
    pipe_barrier(PIPE_V);

    VMULS(pt0, S2(2), HC(k21)); VMULS(S2(8), S2(8), HC(k22)); VADDS(S2(6), S2(6), HC(k20b));
    pipe_barrier(PIPE_V);
    VMUL(S2(5), S2(1), pt0); VMUL(S2(7), S2(3), pt0);
    #undef S2
    #undef W2
}

template <uint64_t AosOff, uint64_t OutOff>
__aicore__ __attribute__((always_inline)) inline void pack_deg2_short16_and_store(
    __gm__ float* o, __ubuf__ VaBlock* va, __ubuf__ uint64_t* m, int32_t raw, int32_t n8)
{
    set_vector_mask(~0ULL, ~0ULL);
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
    vld_va_reg(VA0, va[0].q, L128); vld_va_reg(VA1, va[0].q, H128);
    vld_va_reg(VA2, va[1].q, L128); vld_va_reg(VA3, va[1].q, H128);
    pipe_barrier(PIPE_V);

    const uint8_t pReps = static_cast<uint8_t>(n8 >> 3);
    scatter_vnchwconv_b32(VA0, VA2, pReps, pReps > 1 ? 16 : 0, pReps > 1 ? 1 : 0);
    pipe_barrier(PIPE_V);
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(UBP(float, OutOff)),
              reinterpret_cast<__ubuf__ uint32_t*>(UBP(float, AosOff)),
              reinterpret_cast<__ubuf__ uint32_t*>(m + 12),
              static_cast<uint8_t>((raw + 3) >> 2), 1, 0, 8, 0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GM_ST(o, UBP(float, OutOff), raw * 9);
}

#endif // __DAV_C220_VEC__

__aicore__ inline void k_vec_deg2_short16(__gm__ const float* d, __gm__ float* o, int64_t total) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    if (GetBlockIdx() != 0) return;
    const int32_t raw = static_cast<int32_t>(total);
    const int32_t n8  = (raw + 7) & ~7;
    const uint64_t m8 = (1ULL << n8) - 1ULL;
    set_atomic_none(); set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);

    constexpr int32_t kRow = 24;
    constexpr uint64_t kInOff  = 0ULL;
    constexpr uint64_t kSoaOff = 256ULL;
    constexpr uint64_t kAosOff = 1280ULL;
    constexpr uint64_t kOutOff = 2304ULL;
    constexpr uint64_t kMskOff = 3072ULL;
    constexpr uint64_t kVaOff  = 3200ULL;
    constexpr uint64_t kK1Off  = 3328ULL;

    GM_LD(UBP(float, kInOff), d, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    float k00 = HarmonicConst::k00, k1sq = HarmonicConst::k1sq;
    vector_dup(ub_ch<kSoaOff, kRow * 4ULL>(0), k00, 1, 1, 1, 8, 8);
    vector_dup(UBP(float, kK1Off), k1sq, 1, 1, 1, 8, 8);

    __ubuf__ uint64_t* m = UBP(uint64_t, kMskOff);
    fill_short_xyz_masks(m);
    m[12] = 0x01ff01ff01ff01ffULL;
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    __ubuf__ float* px = ub_ch<kSoaOff, kRow * 4ULL>(3);
    __ubuf__ float* py = ub_ch<kSoaOff, kRow * 4ULL>(1);
    __ubuf__ float* pz = ub_ch<kSoaOff, kRow * 4ULL>(2);
    demux_short_xyz(px, py, pz, UBP(float, kInOff), m);
    pad_short_tail_xyz(px, py, pz, raw, n8, m8);

    __ubuf__ VaBlock* va = UBP(VaBlock, kVaOff);
    compute_deg2_short16_vec<kSoaOff, kAosOff, kK1Off, kRow>(va);
    pack_deg2_short16_and_store<kAosOff, kOutOff>(o, va, m, raw, n8);
#endif
}

#ifdef __DAV_C220_VEC__

template <uint64_t InOff, uint64_t SoaOff, uint64_t OutOff, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void build_deg1_reduce_va(__ubuf__ VaBlock* va) {
    constexpr uint16_t kIB = static_cast<uint16_t>(InOff >> 5);
    constexpr uint16_t kSB = static_cast<uint16_t>(SoaOff >> 5);
    constexpr uint16_t kRB = static_cast<uint16_t>(Row >> 3);
    constexpr uint16_t kOB = static_cast<uint16_t>(OutOff >> 5);
    constexpr uint64_t kOne4 = 0x0001000100010001ULL;
    constexpr uint16_t b0 = static_cast<uint16_t>(kSB + 0 * kRB);
    constexpr uint16_t b1 = static_cast<uint16_t>(kSB + 1 * kRB);
    constexpr uint16_t b2 = static_cast<uint16_t>(kSB + 2 * kRB);
    constexpr uint16_t b3 = static_cast<uint16_t>(kSB + 3 * kRB);
    emit_demux1<b3, b1, b2, kIB>(va + 0, va + 3);

    constexpr uint64_t PD0 = U16X4(kOB + 0,  kOB + 1,  kOB + 4,  kOB + 5);
    constexpr uint64_t PD1 = U16X4(kOB + 8,  kOB + 9,  kOB + 12, kOB + 13);
    constexpr uint64_t PD2 = U16X4(kOB + 16, kOB + 17, kOB + 20, kOB + 21);
    constexpr uint64_t PD3 = U16X4(kOB + 24, kOB + 25, kOB + 28, kOB + 29);
    constexpr uint64_t PS0 = U16X4(b0 + 0, b1 + 0, b2 + 0, b3 + 0);
    constexpr uint64_t PS1 = U16X4(b0 + 2, b1 + 2, b2 + 2, b3 + 2);
    constexpr uint64_t PS2 = U16X4(b0 + 4, b1 + 4, b2 + 4, b3 + 4);
    constexpr uint64_t PS3 = U16X4(b0 + 6, b1 + 6, b2 + 6, b3 + 6);
    constexpr uint64_t ADD32 = 32ULL * kOne4;
    va[6].q[0] = PD0; va[6].q[1] = PD1; va[6].q[2] = PD2; va[6].q[3] = PD3;
    va[7].q[0] = PS0; va[7].q[1] = PS1; va[7].q[2] = PS2; va[7].q[3] = PS3;
    va[8].q[0] = PD0 + ADD32; va[8].q[1] = PD1 + ADD32;
    va[8].q[2] = PD2 + ADD32; va[8].q[3] = PD3 + ADD32;
    va[9].q[0] = PS0 + kOne4; va[9].q[1] = PS1 + kOne4;
    va[9].q[2] = PS2 + kOne4; va[9].q[3] = PS3 + kOne4;

    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    vld_va_reg(VA0, va[0].q, L128); vld_va_reg(VA1, va[0].q, H128);
    vld_va_reg(VA2, va[3].q, L128); vld_va_reg(VA3, va[3].q, H128);
    vld_va_reg(VA4, va[1].q, L128); vld_va_reg(VA5, va[1].q, H128);
    vld_va_reg(VA6, va[4].q, L128); vld_va_reg(VA7, va[4].q, H128);
}

__aicore__ __attribute__((always_inline)) inline void demux_and_load_pack_va_deg1(__ubuf__ VaBlock* va) {
    scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
    scatter_vnchwconv_b32(VA4, VA6, 1, 0, 0);
    vld_va_reg(VA0, va[2].q, L128); vld_va_reg(VA1, va[2].q, H128);
    vld_va_reg(VA2, va[5].q, L128); vld_va_reg(VA3, va[5].q, H128);
    scatter_vnchwconv_b32(VA0, VA2, 1, 0, 0);
    vld_va_reg(VA0, va[6].q, L128); vld_va_reg(VA1, va[6].q, H128);
    vld_va_reg(VA2, va[7].q, L128); vld_va_reg(VA3, va[7].q, H128);
    vld_va_reg(VA4, va[8].q, L128); vld_va_reg(VA5, va[8].q, H128);
    vld_va_reg(VA6, va[9].q, L128); vld_va_reg(VA7, va[9].q, H128);
    pipe_barrier(PIPE_V);
}

#endif // __DAV_C220_VEC__

__aicore__ inline void k_vec_deg1_reduce(__gm__ const float* d, __gm__ float* o, uint64_t tc) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    const int32_t total = static_cast<int32_t>(tc & 0xffffffffULL);
    const int32_t chunk = static_cast<int32_t>(tc >> 32);
    const int32_t beg   = static_cast<int32_t>(GetBlockIdx()) * chunk;
    const int32_t end   = (beg + chunk < total) ? (beg + chunk) : total;
    if (beg >= end) return;
    const int32_t raw   = end - beg;
    set_atomic_none(); set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);

    constexpr int32_t kMaxN = 128, kRow = 144;
    constexpr uint64_t kInOff  = 0ULL;
    constexpr uint64_t kSoaOff = 2048ULL;
    constexpr uint64_t kWrkOff = 4608ULL;
    constexpr uint64_t kOutOff = 6144ULL;
    constexpr uint64_t kVaOff  = 8192ULL;

    GM_LD(UBP(float, kInOff), d + beg * 3, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    // Zero-conflict bank shift for pt0 (+608B -> bank 3 vs py bank 2, pz bank 4, px bank 6)
    __ubuf__ float* pSoa = UBP(float, kSoaOff);
    __ubuf__ float* pr2  = UBP(float, kWrkOff);
    __ubuf__ float* pt0  = UBP(float, kWrkOff + 608ULL);
    float k00 = HarmonicConst::k00, k1 = HarmonicConst::k1;
    vector_dup(pSoa, k00, 2, 1, 1, 8, 8);
    vector_dup(pt0,  k1,  2, 1, 1, 8, 8);

    __ubuf__ VaBlock* va = UBP(VaBlock, kVaOff);
    build_deg1_reduce_va<kInOff, kSoaOff, kOutOff, kRow>(va);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    if (__builtin_expect(raw < kMaxN, 0)) pad_input_tail(UBP(float, kInOff), raw, kMaxN);
    demux_and_load_pack_va_deg1(va);
    compute_deg1_norm(pSoa + 3 * kRow, pSoa + 1 * kRow, pSoa + 2 * kRow, pr2, pt0, 2);

    scatter_vnchwconv_b32(VA0, VA2, 2, 2, 8);
    scatter_vnchwconv_b32(VA4, VA6, 2, 2, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    GM_ST(o + beg * 4, UBP(float, kOutOff), raw * 4);
#endif
}

#ifdef __DAV_C220_VEC__

template <uint64_t OutOff, uint64_t SoaOff, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void fill_pack16_va(__ubuf__ VaBlock* va) {
    constexpr uint16_t sb = static_cast<uint16_t>(SoaOff >> 5);
    constexpr uint16_t rb = static_cast<uint16_t>(Row >> 3);
    constexpr uint16_t ob = static_cast<uint16_t>(OutOff >> 5);
    va[0].q[0] = U16X4(ob + 0,  ob + 1,  ob + 2,  ob + 3);
    va[0].q[1] = U16X4(ob + 4,  ob + 5,  ob + 6,  ob + 7);
    va[0].q[2] = U16X4(ob + 8,  ob + 9,  ob + 10, ob + 11);
    va[0].q[3] = U16X4(ob + 12, ob + 13, ob + 14, ob + 15);
    va[1].q[0] = U16X4(sb + 0 * rb,  sb + 1 * rb,  sb + 2 * rb,  sb + 3 * rb);
    va[1].q[1] = U16X4(sb + 4 * rb,  sb + 5 * rb,  sb + 6 * rb,  sb + 7 * rb);
    va[1].q[2] = U16X4(sb + 8 * rb,  sb + 9 * rb,  sb + 10 * rb, sb + 11 * rb);
    va[1].q[3] = U16X4(sb + 12 * rb, sb + 13 * rb, sb + 14 * rb, sb + 15 * rb);
    SetFlag<HardEvent::S_V>(EVENT_ID2);
}

template <uint64_t SoaOff, uint64_t OutOff, uint64_t K1Off, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void compute_deg3_soa_stage1(__ubuf__ VaBlock* va, uint8_t R) {
    #define S3(c) ub_ch<SoaOff, Row * 4ULL>(c)
    #define W3(c) ub_ch<OutOff, Row * 4ULL>(c)
    __ubuf__ float* pr2 = W3(0);
    __ubuf__ float* pt0 = W3(1);
    __ubuf__ float* pt1 = W3(2);
    __ubuf__ float* px2 = W3(3);
    __ubuf__ float* py2 = W3(4);
    __ubuf__ float* pz2 = W3(5);

    VMUL(px2, S3(3), S3(3)); VMUL(py2, S3(1), S3(1));
    VMUL(pz2, S3(2), S3(2)); VMUL(pt1, S3(3), S3(1));
    pipe_barrier(PIPE_V);
    VADD(pr2, px2, py2); pipe_barrier(PIPE_V);
    VADD(pr2, pr2, pz2); pipe_barrier(PIPE_V);
    VDIV(pt0, UBP(float, K1Off), pr2);
    fill_pack16_va<OutOff, SoaOff, Row>(va);
    pipe_barrier(PIPE_V);
    VSQRT(pr2, pt0);
    VMUL(px2, px2, pt0); VMUL(py2, py2, pt0); VMUL(pz2, pz2, pt0); VMUL(pt1, pt1, pt0);
    pipe_barrier(PIPE_V);
    #undef S3
    #undef W3
}

template <uint64_t SoaOff, uint64_t OutOff, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void compute_deg3_soa_stage2(uint8_t R) {
    #define S3(c) ub_ch<SoaOff, Row * 4ULL>(c)
    #define W3(c) ub_ch<OutOff, Row * 4ULL>(c)
    __ubuf__ float* pr2 = W3(0);
    __ubuf__ float* pt0 = W3(1);
    __ubuf__ float* pt1 = W3(2);
    __ubuf__ float* px2 = W3(3);
    __ubuf__ float* py2 = W3(4);
    __ubuf__ float* pz2 = W3(5);

    VMUL(S3(3), S3(3), pr2); VMUL(S3(1), S3(1), pr2); VMUL(S3(2), S3(2), pr2);
    VSUB(S3(8), px2, py2); VMULS(S3(4), pt1, HC(k22_2)); VMULS(S3(6), pz2, HC(k20a));
    VMULS(S3(12), pz2, HC(k30a)); VMULS(S3(15), py2, HC(k33_3n)); VMULS(S3(9), py2, HC(k33n));
    VMULS(pt0, pz2, HC(k31a)); pipe_barrier(PIPE_V);

    VMULS(pt1, S3(2), HC(k21)); VMULS(pr2, S3(2), HC(k32s));
    VMULS(S3(8), S3(8), HC(k22)); VADDS(S3(6), S3(6), HC(k20b));
    VAXPY(S3(15), px2, HC(k33p)); VAXPY(S3(9), px2, HC(k33_3p));
    VADDS(pt0, pt0, HC(k31b)); VADDS(S3(12), S3(12), HC(k30b)); pipe_barrier(PIPE_V);

    VMUL(S3(5),  S3(1), pt1);    VMUL(S3(7),  S3(3), pt1);
    VMUL(S3(15), S3(3), S3(15)); VMUL(S3(9),  S3(1), S3(9));
    VMUL(S3(10), S3(4), pr2);    VMUL(S3(14), S3(8), pr2);
    VMUL(S3(11), S3(1), pt0);    VMUL(S3(13), S3(3), pt0);
    VMUL(S3(12), S3(2), S3(12));
    #undef S3
    #undef W3
}

__aicore__ __attribute__((always_inline)) inline void pack16_and_store(
    __gm__ float* dst, __ubuf__ VaBlock* va, __ubuf__ float* pOut, uint8_t pReps, int32_t raw)
{
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
    vld_va_reg(VA0, va[0].q, L128); vld_va_reg(VA1, va[0].q, H128);
    vld_va_reg(VA2, va[1].q, L128); vld_va_reg(VA3, va[1].q, H128);
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA0, VA2, pReps, pReps > 1 ? 16 : 0, pReps > 1 ? 1 : 0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    gm_store_aligned8(dst, pOut, raw * 16);
}

#endif // __DAV_C220_VEC__

__aicore__ inline void k_vec_deg3_reduce(__gm__ const float* d, __gm__ float* o, uint64_t tc) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    const int32_t total = static_cast<int32_t>(tc & 0xffffffffULL);
    const int32_t chunk = static_cast<int32_t>(tc >> 32);
    const int32_t beg   = static_cast<int32_t>(GetBlockIdx()) * chunk;
    const int32_t end   = (beg + chunk < total) ? (beg + chunk) : total;
    if (beg >= end) return;
    const int32_t raw   = end - beg;
    const uint8_t R     = static_cast<uint8_t>((raw + 63) >> 6);
    set_atomic_none(); set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);

    // kRow=136 (rb=17, coprime to 16) -> 16 distinct UB banks in pack16!
    constexpr int32_t kRow = 136;
    constexpr uint64_t kInOff  = 0ULL;
    constexpr uint64_t kSoaOff = 2048ULL;
    constexpr uint64_t kOutOff = 11520ULL;
    constexpr uint64_t kIdxOff = 19712ULL;
    constexpr uint64_t kVaOff  = 20224ULL;
    constexpr uint64_t kK1Off  = 20352ULL;

    GM_LD(UBP(float, kInOff), d + beg * 3, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    float k00 = HarmonicConst::k00, k1sq = HarmonicConst::k1sq;
    vector_dup(ub_ch<kSoaOff, kRow * 4ULL>(0), k00, R, 1, 1, 8, 8);
    vector_dup(UBP(float, kK1Off), k1sq, 1, 1, 1, 8, 8);

    __ubuf__ uint64_t* i64 = UBP(uint64_t, kIdxOff);
    i64[0] = (12ULL << 32) | 0ULL;  i64[1] = (36ULL << 32) | 24ULL;
    i64[2] = (60ULL << 32) | 48ULL; i64[3] = (84ULL << 32) | 72ULL;
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);

    __ubuf__ uint32_t* pIdx = UBP(uint32_t, kIdxOff);
    build_gather_idx_fast(pIdx, raw, R);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    vgather(reinterpret_cast<__ubuf__ uint32_t*>(ub_ch<kSoaOff, kRow * 4ULL>(3)),
            pIdx, static_cast<uint32_t>(kInOff + 0), 8, R);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(ub_ch<kSoaOff, kRow * 4ULL>(1)),
            pIdx, static_cast<uint32_t>(kInOff + 4), 8, R);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(ub_ch<kSoaOff, kRow * 4ULL>(2)),
            pIdx, static_cast<uint32_t>(kInOff + 8), 8, R);
    pipe_barrier(PIPE_V);

    __ubuf__ VaBlock* va = UBP(VaBlock, kVaOff);
    compute_deg3_soa_stage1<kSoaOff, kOutOff, kK1Off, kRow>(va, R);
    compute_deg3_soa_stage2<kSoaOff, kOutOff, kRow>(R);
    pack16_and_store(o + beg * 16, va, UBP(float, kOutOff), static_cast<uint8_t>((raw + 7) >> 3), raw);
#endif
}

__aicore__ inline void k_vec_deg3_short16(__gm__ const float* d, __gm__ float* o, int64_t total) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    if (GetBlockIdx() != 0) return;
    const int32_t raw = static_cast<int32_t>(total);
    const int32_t n8  = (raw + 7) & ~7;
    const uint64_t m8 = (1ULL << n8) - 1ULL;
    set_atomic_none(); set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);

    constexpr int32_t kRow = 24;
    constexpr uint64_t kInOff  = 0ULL;
    constexpr uint64_t kSoaOff = 512ULL;
    constexpr uint64_t kOutOff = 2048ULL;
    constexpr uint64_t kMskOff = 3584ULL;
    constexpr uint64_t kVaOff  = 3712ULL;
    constexpr uint64_t kK1Off  = 3840ULL;

    GM_LD(UBP(float, kInOff), d, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    float k00 = HarmonicConst::k00, k1sq = HarmonicConst::k1sq;
    vector_dup(ub_ch<kSoaOff, kRow * 4ULL>(0), k00, 1, 1, 1, 8, 8);
    vector_dup(UBP(float, kK1Off), k1sq, 1, 1, 1, 8, 8);

    __ubuf__ uint64_t* m = UBP(uint64_t, kMskOff);
    fill_short_xyz_masks(m);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    __ubuf__ float* px = ub_ch<kSoaOff, kRow * 4ULL>(3);
    __ubuf__ float* py = ub_ch<kSoaOff, kRow * 4ULL>(1);
    __ubuf__ float* pz = ub_ch<kSoaOff, kRow * 4ULL>(2);
    demux_short_xyz(px, py, pz, UBP(float, kInOff), m);
    pad_short_tail_xyz(px, py, pz, raw, n8, m8);

    __ubuf__ VaBlock* va = UBP(VaBlock, kVaOff);
    compute_deg3_soa_stage1<kSoaOff, kOutOff, kK1Off, kRow>(va, 1);
    compute_deg3_soa_stage2<kSoaOff, kOutOff, kRow>(1);
    set_vector_mask(~0ULL, ~0ULL);
    pack16_and_store(o, va, UBP(float, kOutOff), static_cast<uint8_t>(n8 >> 3), raw);
#endif
}

#ifdef __DAV_C220_VEC__

template <uint64_t AosOff, uint64_t SoaOff, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void fill_deg4_reduce_va(__ubuf__ VaBlock* va) {
    constexpr uint16_t ab = static_cast<uint16_t>(AosOff >> 5);
    constexpr uint16_t sb = static_cast<uint16_t>(SoaOff >> 5);
    constexpr uint16_t rb = static_cast<uint16_t>(Row >> 3);
    va[0].q[0] = U16X4(ab + 0,  ab + 1,  ab + 4,  ab + 5);
    va[0].q[1] = U16X4(ab + 8,  ab + 9,  ab + 12, ab + 13);
    va[0].q[2] = U16X4(ab + 16, ab + 17, ab + 20, ab + 21);
    va[0].q[3] = U16X4(ab + 24, ab + 25, ab + 28, ab + 29);
    va[1].q[0] = U16X4(sb + 0 * rb,  sb + 1 * rb,  sb + 2 * rb,  sb + 3 * rb);
    va[1].q[1] = U16X4(sb + 4 * rb,  sb + 5 * rb,  sb + 6 * rb,  sb + 7 * rb);
    va[1].q[2] = U16X4(sb + 8 * rb,  sb + 9 * rb,  sb + 10 * rb, sb + 11 * rb);
    va[1].q[3] = U16X4(sb + 12 * rb, sb + 13 * rb, sb + 14 * rb, sb + 15 * rb);
    va[2].q[0] = U16X4(ab + 2,  ab + 3,  ab + 6,  ab + 7);
    va[2].q[1] = U16X4(ab + 10, ab + 11, ab + 14, ab + 15);
    va[2].q[2] = U16X4(ab + 18, ab + 19, ab + 22, ab + 23);
    va[2].q[3] = U16X4(ab + 26, ab + 27, ab + 30, ab + 31);
    va[3].q[0] = U16X4(sb + 16 * rb, sb + 17 * rb, sb + 18 * rb, sb + 19 * rb);
    va[3].q[1] = U16X4(sb + 20 * rb, sb + 21 * rb, sb + 22 * rb, sb + 23 * rb);
    va[3].q[2] = U16X4(sb + 24 * rb, sb + 9 * rb,  sb + 10 * rb, sb + 11 * rb);
    va[3].q[3] = U16X4(sb + 12 * rb, sb + 13 * rb, sb + 14 * rb, sb + 15 * rb);
    SetFlag<HardEvent::S_V>(EVENT_ID2);
}

template <uint64_t SoaOff, uint64_t AosOff, uint64_t K1Off, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void compute_deg4_reduce_part1(__ubuf__ VaBlock* va) {
    const uint8_t R = 1;
    #define S4(c) ub_ch<SoaOff, Row * 4ULL>(c)
    #define W4(c) ub_ch<AosOff, 288ULL>(c)
    __ubuf__ float* pr2 = W4(0);
    __ubuf__ float* pt0 = W4(1);
    __ubuf__ float* px2 = W4(3);
    __ubuf__ float* py2 = W4(4);
    __ubuf__ float* pz2 = W4(5);
    __ubuf__ float* pd  = W4(6);
    __ubuf__ float* p41 = W4(7);

    VMUL(px2, S4(3), S4(3)); VMUL(py2, S4(1), S4(1));
    VMUL(pz2, S4(2), S4(2)); VMUL(S4(4), S4(3), S4(1));
    pipe_barrier(PIPE_V);
    VADD(pr2, px2, py2); pipe_barrier(PIPE_V);
    VADD(pr2, pr2, pz2); pipe_barrier(PIPE_V);
    VDIV(pt0, UBP(float, K1Off), pr2);
    // Hide pack25 VA table writes inside VDIV/VSQRT SFU stall shadow
    fill_deg4_reduce_va<AosOff, SoaOff, Row>(va);
    pipe_barrier(PIPE_V);
    VSQRT(pr2, pt0);
    VMUL(px2, px2, pt0); VMUL(py2, py2, pt0); VMUL(pz2, pz2, pt0); VMUL(S4(4), S4(4), pt0);
    pipe_barrier(PIPE_V);

    VMUL(S4(3), S4(3), pr2); VMUL(S4(1), S4(1), pr2); VMUL(S4(2), S4(2), pr2); VSUB(pd, px2, py2);
    VMULS(S4(4), S4(4), HC(k22_2)); VMULS(S4(6), pz2, HC(k20a)); VMULS(S4(12), pz2, HC(k30a));
    VMULS(S4(15), py2, HC(k33_3n)); VMULS(S4(9), py2, HC(k33n)); VMULS(S4(18), pz2, HC(k42a));
    VMULS(S4(20), pz2, HC(k40a)); VMULS(p41, pz2, HC(k41a)); VMULS(pt0, pz2, HC(k31a));
    pipe_barrier(PIPE_V);
    #undef S4
    #undef W4
}

template <uint64_t SoaOff, uint64_t AosOff, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void compute_deg4_reduce_part2() {
    const uint8_t R = 1;
    #define S4(c) ub_ch<SoaOff, Row * 4ULL>(c)
    #define W4(c) ub_ch<AosOff, 288ULL>(c)
    __ubuf__ float* pr2 = W4(0);
    __ubuf__ float* pt0 = W4(1);
    __ubuf__ float* pt1 = W4(2);
    __ubuf__ float* px2 = W4(3);
    __ubuf__ float* py2 = W4(4);
    __ubuf__ float* pz2 = W4(5);
    __ubuf__ float* pd  = W4(6);
    __ubuf__ float* p41 = W4(7);

    VMULS(pr2, S4(2), HC(k21)); VMULS(pt1, S4(2), HC(k32s));
    VMULS(S4(8), pd, HC(k22)); VADDS(S4(6), S4(6), HC(k20b));
    VAXPY(S4(15), px2, HC(k33p)); VAXPY(S4(9), px2, HC(k33_3p));
    VADDS(pt0, pt0, HC(k31b)); VADDS(S4(12), S4(12), HC(k30b));
    VADDS(S4(18), S4(18), HC(k42b)); VADDS(S4(20), S4(20), HC(k40b)); VADDS(p41, p41, HC(k41b));
    VMUL(S4(24), pd, pd); VMUL(S4(16), S4(4), pd); VMUL(S4(17), px2, py2);
    pipe_barrier(PIPE_V);

    VMUL(S4(5), S4(1), pr2); VMUL(S4(7), S4(3), pr2); VMUL(S4(15), S4(3), S4(15)); VMUL(S4(9), S4(1), S4(9));
    VMUL(S4(14), S4(8), pt1); VMUL(S4(10), S4(4), pt1); VMUL(S4(11), S4(1), pt0); VMUL(S4(13), S4(3), pt0);
    VMUL(S4(12), S4(2), S4(12)); VMULS(S4(16), S4(16), HC(k44_y4));
    VMUL(S4(22), S4(8), S4(18)); VMUL(S4(18), S4(4), S4(18));
    VMUL(S4(20), pz2, S4(20)); VAXPY(S4(24), S4(17), -4.0f); VMULS(px2, S4(2), HC(k43s));
    pipe_barrier(PIPE_V);

    VMULS(S4(24), S4(24), HC(k44)); VADDS(S4(20), S4(20), HC(k40c));
    VMUL(S4(17), S4(9), px2); VMUL(S4(23), S4(15), px2);
    VMUL(S4(19), S4(5), p41); VMUL(S4(21), S4(7), p41);
    #undef S4
    #undef W4
}

template <uint64_t AosOff, uint64_t OutOff, uint64_t MskOff>
__aicore__ __attribute__((always_inline)) inline void pack25_reduce_and_store(
    __gm__ float* dst, __ubuf__ VaBlock* va, int32_t raw)
{
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
    vld_va_reg(VA0, va[0].q, L128); vld_va_reg(VA1, va[0].q, H128);
    vld_va_reg(VA2, va[1].q, L128); vld_va_reg(VA3, va[1].q, H128);
    vld_va_reg(VA4, va[2].q, L128); vld_va_reg(VA5, va[2].q, H128);
    vld_va_reg(VA6, va[3].q, L128); vld_va_reg(VA7, va[3].q, H128);
    pipe_barrier(PIPE_V);

    const uint8_t pReps = static_cast<uint8_t>((raw + 7) >> 3);
    const uint16_t dSt = (pReps > 1) ? 32 : 0;
    const uint16_t sSt = (pReps > 1) ? 1 : 0;
    scatter_vnchwconv_b32(VA0, VA2, pReps, dSt, sSt);
    scatter_vnchwconv_b32(VA4, VA6, pReps, dSt, sSt);
    pipe_barrier(PIPE_V);

    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(UBP(float, OutOff)),
              reinterpret_cast<__ubuf__ uint32_t*>(UBP(float, AosOff)),
              UBP(uint32_t, MskOff), static_cast<uint8_t>((raw + 1) >> 1), 1, 0, 8, 0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    gm_store_split_fast(dst, UBP(float, OutOff), raw * 25);
}

template <uint64_t InOff, uint64_t SoaOff, uint64_t CycOff, uint64_t MskOff, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void demux_deg4_reduce(int32_t raw, bool fast32) {
    __ubuf__ uint64_t* c64 = UBP(uint64_t, CycOff);
    fill_cyclic3_masks<5>(c64);
    *UBP(uint64_t, MskOff) = 0x01ffffff01ffffffULL;
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

    const uint8_t dReps = fast32 ? 2 : 3;
    const int32_t limF  = fast32 ? 128 : 192;
    if (raw * 3 < limF) {
        pad_floats_ones(UBP(float, InOff), raw * 3, limF);
    }
    demux_cyclic3(ub_ch<SoaOff, Row * 4ULL>(3), ub_ch<SoaOff, Row * 4ULL>(1),
                  ub_ch<SoaOff, Row * 4ULL>(2),
                  reinterpret_cast<__ubuf__ uint32_t*>(UBP(float, InOff)), c64, dReps);
    pipe_barrier(PIPE_V);
}

#endif // __DAV_C220_VEC__

__aicore__ inline void k_vec_deg4_reduce(__gm__ const float* d, __gm__ float* o, uint64_t tc) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    const int32_t total = static_cast<int32_t>(tc & 0xffffffffULL);
    const int32_t chunk = static_cast<int32_t>(tc >> 32);
    const int32_t beg   = static_cast<int32_t>(GetBlockIdx()) * chunk;
    const int32_t end   = (beg + chunk < total) ? (beg + chunk) : total;
    if (beg >= end) return;
    const int32_t raw   = end - beg;
    set_atomic_none(); set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);

    // kRow=72 (rb=9, coprime to 16) -> 16 distinct UB banks in both scatter_vnchwconv_b32 calls!
    constexpr int32_t kRow = 72;
    constexpr uint64_t kInOff  = 0ULL;
    constexpr uint64_t kAosOff = 1024ULL;
    constexpr uint64_t kOutOff = 9216ULL;
    constexpr uint64_t kSoaOff = 15872ULL;
    constexpr uint64_t kCycOff = 24064ULL;
    constexpr uint64_t kMskOff = 24576ULL;
    constexpr uint64_t kVaOff  = 24704ULL;
    constexpr uint64_t kK1Off  = 24960ULL;

    GM_LD(UBP(float, kInOff), d + beg * 3, raw * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    float k00 = HarmonicConst::k00, k1sq = HarmonicConst::k1sq;
    vector_dup(UBP(float, kSoaOff), k00, 1, 1, 1, 8, 8);
    vector_dup(UBP(float, kK1Off), k1sq, 1, 1, 1, 8, 8);

    const bool fast32 = (raw <= 32);
    demux_deg4_reduce<kInOff, kSoaOff, kCycOff, kMskOff, kRow>(raw, fast32);

    if (fast32) set_vector_mask(0ULL, 0xffffffffULL);
    __ubuf__ VaBlock* va = UBP(VaBlock, kVaOff);
    compute_deg4_reduce_part1<kSoaOff, kAosOff, kK1Off, kRow>(va);
    compute_deg4_reduce_part2<kSoaOff, kAosOff, kRow>();
    if (fast32) set_vector_mask(~0ULL, ~0ULL);
    pack25_reduce_and_store<kAosOff, kOutOff, kMskOff>(o + beg * 25, va, raw);
#endif
}

#ifdef __DAV_C220_VEC__

struct ScalarDeg2Ctx {
    float x;
    float y;
    float z;
    float x2;
    float y2;
    float z2;
    float diff;
    float y4;
    float y5;
    float y7;
    float y8;
};

__aicore__ __attribute__((always_inline)) inline void fallback_deg0(
    __gm__ float* o, int64_t beg, int64_t end)
{
    set_atomic_none(); set_mask_norm(); set_vector_mask(~0ULL, ~0ULL);
    __ubuf__ float* p = UBP(float, 0ULL);
    const int64_t cnt = end - beg;
    constexpr int32_t kC = 2048;
    float k00 = HarmonicConst::k00;
    const uint8_t reps = static_cast<uint8_t>((cnt < kC) ? ((cnt + 63) >> 6) : (kC >> 6));
    vector_dup(p, k00, reps, 1, 1, 8, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    for (int64_t pos = 0; pos < cnt; pos += kC) {
        const int32_t cur = static_cast<int32_t>((cnt - pos < kC) ? (cnt - pos) : kC);
        GM_ST(o + beg + pos, p, cur);
    }
}

__aicore__ __attribute__((always_inline)) inline void eval_scalar_deg4(
    __ubuf__ float* op, const ScalarDeg2Ctx& c, float y9, float y15)
{
    const float r43 = HarmonicConst::k43s * c.z;
    const float r42 = HarmonicConst::k42a * c.z2 + HarmonicConst::k42b;
    const float r41 = HarmonicConst::k41a * c.z2 + HarmonicConst::k41b;
    op[16] = HarmonicConst::k44_y4 * (c.y4 * c.diff);
    op[17] = y9 * r43;
    op[18] = c.y4 * r42;
    op[19] = c.y5 * r41;
    op[20] = (HarmonicConst::k40a * c.z2 + HarmonicConst::k40b) * c.z2 + HarmonicConst::k40c;
    op[21] = c.y7 * r41;
    op[22] = c.y8 * r42;
    op[23] = y15 * r43;
    op[24] = HarmonicConst::k44 * (c.diff * c.diff - 4.0f * c.x2 * c.y2);
}

__aicore__ __attribute__((always_inline)) inline void eval_scalar_deg2_to_4(
    __ubuf__ float* op, float x, float y, float z, int32_t deg)
{
    const float x2 = x * x, y2 = y * y, z2 = z * z, diff = x2 - y2;
    const float y4 = HarmonicConst::k22_2 * (x * y), y8 = HarmonicConst::k22 * diff;
    const float r21 = HarmonicConst::k21 * z;
    const float y5 = r21 * y, y7 = r21 * x;
    op[4] = y4; op[5] = y5; op[6] = HarmonicConst::k20a * z2 + HarmonicConst::k20b;
    op[7] = y7; op[8] = y8;
    if (deg < 3) {
        return;
    }
    const float y9  = y * (HarmonicConst::k33_3p * x2 + HarmonicConst::k33n * y2);
    const float y15 = x * (HarmonicConst::k33p * x2 + HarmonicConst::k33_3n * y2);
    const float r32 = HarmonicConst::k32s * z;
    const float r31 = HarmonicConst::k31a * z2 + HarmonicConst::k31b;
    op[9] = y9; op[10] = y4 * r32; op[11] = r31 * y;
    op[12] = (HarmonicConst::k30a * z2 + HarmonicConst::k30b) * z;
    op[13] = r31 * x; op[14] = y8 * r32; op[15] = y15;
    if (deg >= 4) {
        const ScalarDeg2Ctx ctx{x, y, z, x2, y2, z2, diff, y4, y5, y7, y8};
        eval_scalar_deg4(op, ctx, y9, y15);
    }
}

#endif // __DAV_C220_VEC__

__aicore__ inline void k_vec_fallback(__gm__ const float* d, __gm__ float* o, uint64_t tc, int32_t deg) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    const int64_t total = static_cast<int64_t>(tc & 0xffffffffULL);
    const int64_t chunk = static_cast<int64_t>(tc >> 32);
    const int64_t beg   = static_cast<int64_t>(GetBlockIdx()) * chunk;
    const int64_t end0  = beg + chunk;
    const int64_t end   = (end0 < total) ? end0 : total;
    if (beg >= end) return;

    if (deg == 0) {
        fallback_deg0(o, beg, end);
        return;
    }

    const int32_t comp = (deg + 1) * (deg + 1);
    constexpr int32_t kBuf = 64;
    __ubuf__ float* pIn  = UBP(float, 0ULL);
    __ubuf__ float* pOut = UBP(float, 1024ULL);
    for (int64_t pos = beg; pos < end; pos += kBuf) {
        const int32_t n = static_cast<int32_t>((end - pos < kBuf) ? (end - pos) : kBuf);
        GM_LD(pIn, d + pos * 3, n * 3);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0); WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
        for (int32_t i = 0; i < n; ++i) {
            const float rx = pIn[i * 3], ry = pIn[i * 3 + 1], rz = pIn[i * 3 + 2];
            const float s = calc_inv_norm_k1(rx, ry, rz);
            const float x = rx * s, y = ry * s, z = rz * s;
            __ubuf__ float* op = pOut + i * comp;
            op[0] = HarmonicConst::k00; op[1] = y; op[2] = z; op[3] = x;
            if (deg >= 2) {
                eval_scalar_deg2_to_4(op, x, y, z, deg);
            }
        }
        SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
        GM_ST(o + pos * comp, pOut, n * comp);
        if (pos + kBuf < end) {
            SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
        }
    }
#endif
}

// =============================================================================
// High-Throughput Double-Buffered Streaming Kernels (Page 5/6, Zero Conflicts)
// =============================================================================

#ifdef __DAV_C220_VEC__

template <uint64_t SoaOff, uint64_t RowB>
__aicore__ __attribute__((always_inline)) inline __ubuf__ float* p3_ptr(int c) {
    return UBP(float, SoaOff + static_cast<uint64_t>(deg3_bank_slot(c)) * RowB);
}

template <uint64_t SoaOff, uint64_t RowB>
__aicore__ constexpr uint16_t b3_blk(int c) {
    return static_cast<uint16_t>((SoaOff + static_cast<uint64_t>(deg3_bank_slot(c)) * RowB) >> 5);
}

template <uint64_t In0Off, uint64_t SoaOff, uint64_t RowB>
__aicore__ __attribute__((always_inline)) inline void init_deg3_p896_demux_va(__ubuf__ VaBlock* va) {
    // Zero-bank-conflict demux1 temp slots: banks {0, 6, 12} -> channels {13, 4, 9}
    emit_demux1<b3_blk<SoaOff, RowB>(13), b3_blk<SoaOff, RowB>(4), b3_blk<SoaOff, RowB>(9),
                static_cast<uint16_t>(In0Off >> 5)>(va + 0, va + 3);
    const uint16_t tB[3] = {b3_blk<SoaOff, RowB>(13), b3_blk<SoaOff, RowB>(4), b3_blk<SoaOff, RowB>(9)};
    const uint16_t lB[3] = {b3_blk<SoaOff, RowB>(3),  b3_blk<SoaOff, RowB>(1), b3_blk<SoaOff, RowB>(2)};
    #pragma clang loop unroll(disable)
    for (int c = 0; c < 3; ++c) {
        emit_demux2_one(va + 9 + c, va + 12 + c, tB[c], lB[c]);
    }
    SetFlag<HardEvent::S_V>(EVENT_ID2);
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
    vld_va_reg(VA0, va[0].q, L128); vld_va_reg(VA1, va[0].q, H128);
    vld_va_reg(VA2, va[3].q, L128); vld_va_reg(VA3, va[3].q, H128);
    vld_va_reg(VA4, va[1].q, L128); vld_va_reg(VA5, va[1].q, H128);
    vld_va_reg(VA6, va[4].q, L128); vld_va_reg(VA7, va[4].q, H128);
}

template <uint64_t In0Off, uint64_t In1Off, uint64_t Out0Off, uint64_t Out1Off,
          uint64_t SoaOff, uint64_t RowB>
__aicore__ __attribute__((always_inline)) inline void init_deg3_p896_pack_va(
    __ubuf__ VaBlock* va, bool dual)
{
    constexpr uint64_t kOne4 = 0x0001000100010001ULL;
    if (dual) {
        constexpr uint64_t dtIn = static_cast<uint64_t>((In1Off - In0Off) >> 5) * kOne4;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 3; ++p) {
            va[6 + p].q[0] = va[3 + p].q[0] + dtIn; va[6 + p].q[1] = va[3 + p].q[1] + dtIn;
            va[6 + p].q[2] = va[3 + p].q[2] + dtIn; va[6 + p].q[3] = va[3 + p].q[3] + dtIn;
        }
    }
    #define B3(c) b3_blk<SoaOff, RowB>(c)
    va[15].q[0] = U16X4(B3(0),  B3(1),  B3(2),  B3(3));
    va[15].q[1] = U16X4(B3(4),  B3(5),  B3(6),  B3(7));
    va[15].q[2] = U16X4(B3(8),  B3(9),  B3(10), B3(11));
    va[15].q[3] = U16X4(B3(12), B3(13), B3(14), B3(15));
    #undef B3
    constexpr uint16_t ob0 = static_cast<uint16_t>(Out0Off >> 5);
    va[16].q[0] = U16X4(ob0 + 0,  ob0 + 1,  ob0 + 2,  ob0 + 3);
    va[16].q[1] = U16X4(ob0 + 4,  ob0 + 5,  ob0 + 6,  ob0 + 7);
    va[16].q[2] = U16X4(ob0 + 8,  ob0 + 9,  ob0 + 10, ob0 + 11);
    va[16].q[3] = U16X4(ob0 + 12, ob0 + 13, ob0 + 14, ob0 + 15);
    if (dual) {
        constexpr uint64_t dtO = static_cast<uint64_t>((Out1Off - Out0Off) >> 5) * kOne4;
        for (int q = 0; q < 4; ++q) {
            va[17].q[q] = va[16].q[q] + dtO;
        }
    }
    SetFlag<HardEvent::S_V>(EVENT_ID2);
}

template <int32_t Tile>
__aicore__ __attribute__((always_inline)) inline void deg3_p896_prefetch_and_demux(
    __gm__ const float* d, __ubuf__ VaBlock* va, uint64_t cInOff, uint64_t nInOff,
    int64_t nextPos, int64_t end, int32_t raw, int32_t pad64, uint8_t b128,
    int32_t step, event_t evCur, event_t evNxt, bool hasNext, bool hasNext2)
{
    WaitFlag<HardEvent::MTE2_V>(evCur);
    if (hasNext) {
        if (step >= 1) WaitFlag<HardEvent::V_MTE2>(evNxt);
        const int32_t nr = static_cast<int32_t>((end - nextPos < Tile) ? (end - nextPos) : Tile);
        GM_LD(UBP(float, nInOff), d + nextPos * 3, nr * 3);
        SetFlag<HardEvent::MTE2_V>(evNxt);
    }
    if (__builtin_expect(raw < pad64, 0)) {
        pad_input_tail(UBP(float, cInOff), raw, pad64);
    }
    const uint16_t dSt = (b128 > 1) ? 16 : 0;
    const uint16_t sSt = (b128 > 1) ? 48 : 0;
    if (step == 0) {
        scatter_vnchwconv_b32(VA0, VA2, b128, dSt, sSt);
        scatter_vnchwconv_b32(VA4, VA6, b128, dSt, sSt);
        vld_va_reg(VA0, va[2].q, L128); vld_va_reg(VA1, va[2].q, H128);
        vld_va_reg(VA2, va[5].q, L128); vld_va_reg(VA3, va[5].q, H128);
        scatter_vnchwconv_b32(VA0, VA2, b128, dSt, sSt);
    } else {
        fire_trio(va + 0, va + ((step & 1) ? 6 : 3), b128, dSt, sSt);
    }
    if (hasNext2) SetFlag<HardEvent::V_MTE2>(evCur);
    pipe_barrier(PIPE_V);
    fire_trio(va + 9, va + 12, b128, dSt, dSt);
    pipe_barrier(PIPE_V);
}

template <uint64_t In0Off, uint64_t In1Off, uint64_t Out0Off, uint64_t Out1Off,
          uint64_t SoaOff, uint64_t RowB, uint64_t K1Off>
__aicore__ __attribute__((always_inline)) inline void compute_deg3_p896_stage1(
    __ubuf__ VaBlock* va, uint64_t wOff, uint8_t R, bool isFirst, bool dual)
{
    #define P3(c) p3_ptr<SoaOff, RowB>(c)
    __ubuf__ float* pr2 = UBP(float, wOff + 0 * 4096ULL + 11 * 32ULL);
    __ubuf__ float* pt0 = UBP(float, wOff + 1 * 4096ULL + 11 * 32ULL);
    __ubuf__ float* px2 = UBP(float, wOff + 3 * 4096ULL + 3  * 32ULL);
    __ubuf__ float* py2 = UBP(float, wOff + 4 * 4096ULL + 11 * 32ULL);
    __ubuf__ float* pz2 = UBP(float, wOff + 5 * 4096ULL + 3  * 32ULL);

    VMUL(px2, P3(3), P3(3)); VMUL(py2, P3(1), P3(1)); VMUL(pz2, P3(2), P3(2));
    pipe_barrier(PIPE_V);
    VADD(pr2, px2, py2); pipe_barrier(PIPE_V);
    VADD(pr2, pr2, pz2); pipe_barrier(PIPE_V);
    VDIV(pt0, UBP(float, K1Off), pr2); pipe_barrier(PIPE_V);
    VSQRT(pr2, pt0);
    VMUL(px2, px2, pt0); VMUL(py2, py2, pt0); VMUL(pz2, pz2, pt0);
    if (isFirst) {
        init_deg3_p896_pack_va<In0Off, In1Off, Out0Off, Out1Off, SoaOff, RowB>(va, dual);
    }
    pipe_barrier(PIPE_V);
    #undef P3
}

template <uint64_t SoaOff, uint64_t RowB>
__aicore__ __attribute__((always_inline)) inline void compute_deg3_p896_stage2(uint64_t wOff, uint8_t R) {
    #define P3(c) p3_ptr<SoaOff, RowB>(c)
    __ubuf__ float* pr2    = UBP(float, wOff + 0 * 4096ULL + 11 * 32ULL);
    __ubuf__ float* pt0    = UBP(float, wOff + 1 * 4096ULL + 11 * 32ULL);
    __ubuf__ float* pt1_in = UBP(float, wOff + 2 * 4096ULL + 13 * 32ULL);
    __ubuf__ float* px2    = UBP(float, wOff + 3 * 4096ULL + 3  * 32ULL);
    __ubuf__ float* py2    = UBP(float, wOff + 4 * 4096ULL + 11 * 32ULL);
    __ubuf__ float* pz2    = UBP(float, wOff + 5 * 4096ULL + 3  * 32ULL);
    __ubuf__ float* pt1_o  = UBP(float, wOff + 6 * 4096ULL + 11 * 32ULL);

    VMUL(P3(3), P3(3), pr2); VMUL(P3(1), P3(1), pr2); VMUL(P3(2), P3(2), pr2);
    VSUB(P3(8), px2, py2); VMULS(P3(6), pz2, HC(k20a)); VMULS(P3(12), pz2, HC(k30a));
    VMULS(P3(15), py2, HC(k33_3n)); VMULS(P3(9), py2, HC(k33n)); VMULS(pt0, pz2, HC(k31a));
    pipe_barrier(PIPE_V);

    VMUL(pt1_in, P3(3), P3(1)); VMULS(pt1_o, P3(2), HC(k21));
    VMULS(pr2, P3(2), HC(k32s)); VMULS(P3(10), P3(2), HC(k32raw));
    VMULS(P3(8), P3(8), HC(k22)); VADDS(P3(6), P3(6), HC(k20b)); VAXPY(P3(15), px2, HC(k33p));
    VAXPY(P3(9), px2, HC(k33_3p)); VADDS(pt0, pt0, HC(k31b)); VADDS(P3(12), P3(12), HC(k30b));
    pipe_barrier(PIPE_V);

    VMUL(P3(10), pt1_in, P3(10)); VMULS(P3(4), pt1_in, HC(k22_2));
    VMUL(P3(5), P3(1), pt1_o); VMUL(P3(7), P3(3), pt1_o);
    VMUL(P3(15), P3(3), P3(15)); VMUL(P3(9), P3(1), P3(9));
    VMUL(P3(14), P3(8), pr2); VMUL(P3(11), P3(1), pt0);
    VMUL(P3(13), P3(3), pt0); VMUL(P3(12), P3(2), P3(12));
    #undef P3
}

__aicore__ __attribute__((always_inline)) inline void deg3_p896_pack_and_store(
    __gm__ float* dst, __ubuf__ VaBlock* va, uint64_t wOff, int cur,
    int32_t raw, event_t evCur, bool isFirst, bool hasNext2)
{
    if (isFirst) WaitFlag<HardEvent::S_V>(EVENT_ID2);
    vld_va_reg(VA0, va[16 + cur].q, L128); vld_va_reg(VA1, va[16 + cur].q, H128);
    vld_va_reg(VA2, va[15].q,       L128); vld_va_reg(VA3, va[15].q,       H128);
    pipe_barrier(PIPE_V);

    const uint8_t pReps = static_cast<uint8_t>((raw + 7) >> 3);
    scatter_vnchwconv_b32(VA0, VA2, pReps, pReps > 1 ? 16 : 0, pReps > 1 ? 1 : 0);
    SetFlag<HardEvent::V_MTE3>(evCur); WaitFlag<HardEvent::V_MTE3>(evCur);
    gm_store_aligned8(dst, UBP(float, wOff), raw * 16);
    if (hasNext2) SetFlag<HardEvent::MTE3_V>(evCur);
}

template <int32_t Tile, uint64_t In0Off, uint64_t In1Off, uint64_t Out0Off, uint64_t Out1Off,
          uint64_t SoaOff, uint64_t RowB, uint64_t K1Off>
__aicore__ __attribute__((always_inline)) inline void deg3_p896_tile_step(
    __gm__ const float* d, __gm__ float* o, __ubuf__ VaBlock* va,
    int64_t pos, int64_t end, int32_t step, bool dual)
{
    const int cur = step & 1;
    const event_t evs[2] = {EVENT_ID0, EVENT_ID1};
    const uint64_t inOffs[2] = {In0Off, In1Off};
    const uint64_t outOffs[2] = {Out0Off, Out1Off};
    const event_t evCur = evs[cur];
    const event_t evNxt = evs[cur ^ 1];
    const uint64_t wOff = outOffs[cur];
    const int32_t raw   = static_cast<int32_t>((end - pos < Tile) ? (end - pos) : Tile);
    const int32_t pad64 = (raw + 63) & ~63;
    const int32_t g128  = (raw + 127) & ~127;
    const uint8_t b128  = static_cast<uint8_t>(g128 >> 7);
    const uint8_t R     = static_cast<uint8_t>(pad64 >> 6);
    const int64_t nextPos = pos + Tile;
    const bool hasNext    = (nextPos < end);
    const bool hasNext2   = (pos + 2 * Tile < end);

    deg3_p896_prefetch_and_demux<Tile>(d, va, inOffs[cur], inOffs[cur ^ 1], nextPos, end,
                                       raw, pad64, b128, step, evCur, evNxt, hasNext, hasNext2);
    if (step >= 2) WaitFlag<HardEvent::MTE3_V>(evCur);
    compute_deg3_p896_stage1<In0Off, In1Off, Out0Off, Out1Off, SoaOff, RowB, K1Off>(
        va, wOff, R, step == 0, dual);
    compute_deg3_p896_stage2<SoaOff, RowB>(wOff, R);
    deg3_p896_pack_and_store(o + pos * 16, va, wOff, cur, raw, evCur, step == 0, hasNext2);
}

#endif // __DAV_C220_VEC__

#ifdef __DAV_C220_VEC__
static __aicore__ __attribute__((always_inline)) inline bool InitYlmBlockRange(
    uint64_t tc, int64_t& beg, int64_t& end)
{
    const int64_t total = static_cast<int64_t>(tc & 0xffffffffULL);
    const int64_t chunk = static_cast<int64_t>(tc >> 32);
    beg = static_cast<int64_t>(GetBlockIdx()) * chunk;
    const int64_t end0 = beg + chunk;
    end = (end0 < total) ? end0 : total;
    if (beg >= end) {
        return false;
    }
    set_atomic_none();
    set_mask_norm();
    set_vector_mask(~0ULL, ~0ULL);
    return true;
}
#endif // __DAV_C220_VEC__

__aicore__ inline void k_vec_deg3_p896(__gm__ const float* d, __gm__ float* o, uint64_t tc) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    int64_t beg = 0;
    int64_t end = 0;
    if (!InitYlmBlockRange(tc, beg, end)) { return; }

    constexpr int32_t kTile     = 896;
    constexpr uint64_t kRowB    = 3616ULL;
    constexpr uint64_t kIn0Off  = 0ULL;
    constexpr uint64_t kIn1Off  = 10752ULL;
    constexpr uint64_t kOut0Off = 21504ULL;
    constexpr uint64_t kOut1Off = 78848ULL;
    constexpr uint64_t kSoaOff  = 136192ULL;
    constexpr uint64_t kVaOff   = 194048ULL;
    constexpr uint64_t kK1Off   = 195168ULL;

    __ubuf__ VaBlock* va = UBP(VaBlock, kVaOff);
    const int64_t myPts = end - beg;
    const bool dual = (myPts > kTile);
    const int32_t raw0 = static_cast<int32_t>(dual ? kTile : myPts);
    GM_LD(UBP(float, kIn0Off), d + beg * 3, raw0 * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    float k00 = HarmonicConst::k00, k1sq = HarmonicConst::k1sq;
    vector_dup(p3_ptr<kSoaOff, kRowB>(0), k00, static_cast<uint8_t>(dual ? 14 : ((raw0 + 63) >> 6)), 1, 1, 8, 8);
    vector_dup(UBP(float, kK1Off), k1sq, 1, 1, 1, 8, 8);
    init_deg3_p896_demux_va<kIn0Off, kSoaOff, kRowB>(va);

    int32_t step = 0;
    for (int64_t pos = beg; pos < end; pos += kTile, ++step) {
        deg3_p896_tile_step<kTile, kIn0Off, kIn1Off, kOut0Off, kOut1Off, kSoaOff, kRowB, kK1Off>(
            d, o, va, pos, end, step, dual);
    }
#endif
}

#ifdef __DAV_C220_VEC__

struct Deg4SplitCfg {
    int32_t split;
    uint8_t repsA;
    uint16_t shift;
};

struct Deg4Scratch {
    __ubuf__ float* x2;
    __ubuf__ float* y2;
    __ubuf__ float* z2;
    __ubuf__ float* z21;
    __ubuf__ float* z32;
    __ubuf__ float* p31;
    __ubuf__ float* p41;
    __ubuf__ float* z43;
    __ubuf__ float* p42;
};

template <int32_t Tile>
__aicore__ __attribute__((always_inline)) inline Deg4SplitCfg make_deg4_split_cfg(int64_t myPts) {
    if (Tile == 0 || Tile < 0) {
        return Deg4SplitCfg{640, 5, 80};
    }
    const int32_t lastRaw = static_cast<int32_t>(myPts - ((myPts - 1) / Tile) * Tile);
    if (lastRaw > 768) {
        return Deg4SplitCfg{768, 6, 96};
    }
    return Deg4SplitCfg{640, 5, 80};
}

template <uint64_t SoaOff, uint64_t InOff, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void init_deg4_s896_demux_va(__ubuf__ VaBlock* deVa) {
    constexpr uint16_t kSB = static_cast<uint16_t>(SoaOff >> 5);
    constexpr uint16_t kRB = static_cast<uint16_t>(Row >> 3);
    // Zero-bank-conflict demux1 temp slots: channels {5, 8, 11} -> banks {10, 0, 6}!
    emit_demux1<kSB + 5 * kRB, kSB + 8 * kRB, kSB + 11 * kRB,
                static_cast<uint16_t>(InOff >> 5)>(deVa + 0, deVa + 3);
    SetFlag<HardEvent::S_V>(EVENT_ID1);
    WaitFlag<HardEvent::S_V>(EVENT_ID1);
    vld_va_reg(VA0, deVa[0].q, L128); vld_va_reg(VA1, deVa[0].q, H128);
    vld_va_reg(VA2, deVa[3].q, L128); vld_va_reg(VA3, deVa[3].q, H128);
    vld_va_reg(VA4, deVa[1].q, L128); vld_va_reg(VA5, deVa[1].q, H128);
    vld_va_reg(VA6, deVa[4].q, L128); vld_va_reg(VA7, deVa[4].q, H128);
}

template <uint64_t SoaOff, int32_t Row>
__aicore__ __attribute__((always_inline)) inline Deg4Scratch make_deg4_scratch(bool t0) {
    #define S4(c) ub_ch<SoaOff, Row * 4ULL>(c)
    // 16-bank conflict-minimized scratch offsets for both t0 (banks 0,8,0,12,12,14,2,10,8) and !t0 (2,10,0)
    if (t0) {
        return Deg4Scratch{
            UBP(float, 0ULL),     UBP(float, 4352ULL),  UBP(float, 8192ULL),
            UBP(float, 12672ULL), UBP(float, 16768ULL), UBP(float, 20928ULL),
            UBP(float, 24640ULL), UBP(float, 28992ULL), UBP(float, 33024ULL)
        };
    }
    __ubuf__ float* y2 = UBP(float, 185152ULL);
    return Deg4Scratch{
        UBP(float, 181312ULL), y2, UBP(float, 188928ULL),
        S4(23), S4(10), S4(13), S4(19), y2, S4(18)
    };
    #undef S4
}

template <uint64_t InOff, int32_t Tile>
__aicore__ __attribute__((always_inline)) inline void deg4_s896_demux_tile(
    __gm__ const float* d, __ubuf__ VaBlock* deVa, int64_t nextPos, int64_t end,
    int32_t raw, int32_t g128, uint8_t b128, bool t0, bool hasNext)
{
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (__builtin_expect(raw < g128, 0)) {
        pad_input_tail(UBP(float, InOff), raw, g128);
    }
    const uint16_t dSt = (b128 > 1) ? 16 : 0;
    const uint16_t sSt = (b128 > 1) ? 48 : 0;
    if (t0) {
        scatter_vnchwconv_b32(VA0, VA2, b128, dSt, sSt);
        scatter_vnchwconv_b32(VA4, VA6, b128, dSt, sSt);
        vld_va_reg(VA0, deVa[2].q, L128); vld_va_reg(VA1, deVa[2].q, H128);
        vld_va_reg(VA2, deVa[5].q, L128); vld_va_reg(VA3, deVa[5].q, H128);
        scatter_vnchwconv_b32(VA0, VA2, b128, dSt, sSt);
    } else {
        fire_trio(deVa + 0, deVa + 3, b128, dSt, sSt);
    }
    if (t0 && hasNext) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        const int32_t nr = static_cast<int32_t>((end - nextPos < Tile) ? (end - nextPos) : Tile);
        GM_LD(UBP(float, InOff), d + nextPos * 3, nr * 3);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    pipe_barrier(PIPE_V);
}

template <uint64_t SoaOff, int32_t Row, uint64_t K1Off>
__aicore__ __attribute__((always_inline)) inline void compute_deg4_s896_stage1(
    const Deg4Scratch& sc, uint8_t R)
{
    #define S4(c) ub_ch<SoaOff, Row * 4ULL>(c)
    VMUL(sc.x2, S4(5), S4(5)); VMUL(sc.y2, S4(8), S4(8));
    VMUL(sc.z2, S4(11), S4(11)); VMUL(S4(4), S4(5), S4(8));
    pipe_barrier(PIPE_V);
    VADD(S4(18), sc.x2, sc.y2); pipe_barrier(PIPE_V);
    VADD(S4(18), S4(18), sc.z2); pipe_barrier(PIPE_V);
    VDIV(S4(22), UBP(float, K1Off), S4(18)); pipe_barrier(PIPE_V);
    VSQRT(S4(18), S4(22));
    VMUL(sc.x2, sc.x2, S4(22)); VMUL(sc.y2, sc.y2, S4(22));
    VMUL(sc.z2, sc.z2, S4(22)); VMUL(S4(4), S4(4), S4(22));
    pipe_barrier(PIPE_V);

    VMUL(S4(3), S4(5), S4(18)); VMUL(S4(1), S4(8), S4(18));
    VMUL(S4(2), S4(11), S4(18)); VSUB(S4(14), sc.x2, sc.y2);
    VMULS(S4(4), S4(4), HC(k22_2)); VMULS(S4(6), sc.z2, HC(k20a)); VMULS(S4(12), sc.z2, HC(k30a));
    VMULS(S4(15), sc.y2, HC(k33_3n)); VMULS(S4(9), sc.y2, HC(k33n)); VMULS(sc.p42, sc.z2, HC(k42a));
    VMULS(S4(20), sc.z2, HC(k40a)); VMULS(sc.p41, sc.z2, HC(k41a)); VMULS(sc.p31, sc.z2, HC(k31a));
    pipe_barrier(PIPE_V);
    #undef S4
}

template <uint64_t SoaOff, int32_t Row>
__aicore__ __attribute__((always_inline)) inline void compute_deg4_s896_stage2(
    const Deg4Scratch& sc, uint8_t R)
{
    #define S4(c) ub_ch<SoaOff, Row * 4ULL>(c)
    VMULS(sc.z21, S4(2), HC(k21)); VMULS(sc.z32, S4(2), HC(k32s));
    VMULS(S4(8), S4(14), HC(k22)); VADDS(S4(6), S4(6), HC(k20b));
    VAXPY(S4(15), sc.x2, HC(k33p)); VAXPY(S4(9), sc.x2, HC(k33_3p));
    VADDS(sc.p31, sc.p31, HC(k31b)); VADDS(S4(12), S4(12), HC(k30b)); VADDS(sc.p42, sc.p42, HC(k42b));
    VADDS(S4(20), S4(20), HC(k40b)); VADDS(sc.p41, sc.p41, HC(k41b));
    VMUL(S4(24), S4(14), S4(14)); VMUL(S4(16), S4(4), S4(14)); VMUL(S4(17), sc.x2, sc.y2);
    pipe_barrier(PIPE_V);

    VMUL(S4(5), S4(1), sc.z21); VMUL(S4(7), S4(3), sc.z21);
    VMUL(S4(15), S4(3), S4(15)); VMUL(S4(9), S4(1), S4(9));
    VMUL(S4(14), S4(8), sc.z32);
    VMUL(S4(11), S4(1), sc.p31); VMUL(S4(12), S4(2), S4(12));
    VMULS(S4(16), S4(16), HC(k44_y4)); VMUL(S4(22), S4(8), sc.p42);
    VMUL(S4(20), sc.z2, S4(20)); VAXPY(S4(24), S4(17), -4.0f);
    VMULS(sc.z43, S4(2), HC(k43s));
    #undef S4
}

template <uint64_t SoaOff, int32_t Row, uint64_t OutAOff, uint64_t OutBOff, uint64_t PaVaOff>
__aicore__ __attribute__((always_inline)) inline void compute_deg4_s896_stage3(
    const Deg4Scratch& sc, uint16_t dynShift, uint8_t R, bool t0)
{
    #define S4(c) ub_ch<SoaOff, Row * 4ULL>(c)
    if (t0) {
        VMUL(S4(10), S4(4), sc.z32);
        VMUL(S4(13), S4(3), sc.p31);
        VMUL(S4(18), S4(4), sc.p42);
        __ubuf__ VaBlock* sPA = UBP(VaBlock, PaVaOff + 0 * 800ULL);
        __ubuf__ VaBlock* sPB = UBP(VaBlock, PaVaOff + 1 * 800ULL);
        __ubuf__ VaBlock* dPA = UBP(VaBlock, PaVaOff + 2 * 800ULL);
        __ubuf__ VaBlock* dPB = UBP(VaBlock, PaVaOff + 3 * 800ULL);
        build_pack25_va<SoaOff, Row, OutAOff, OutBOff>(sPA, sPB, dPA, dPB, dynShift);
        SetFlag<HardEvent::S_V>(EVENT_ID2);
    }
    pipe_barrier(PIPE_V);

    if (!t0) {
        VMUL(S4(10), S4(4), sc.z32);
        VMUL(S4(13), S4(3), sc.p31);
        VMUL(S4(18), S4(4), sc.p42);
    }
    VMULS(S4(24), S4(24), HC(k44)); VADDS(S4(20), S4(20), HC(k40c));
    VMUL(S4(17), S4(9), sc.z43); VMUL(S4(23), S4(15), sc.z43);
    VMUL(S4(21), S4(7), sc.p41); VMUL(S4(19), S4(5), sc.p41);
    #undef S4
}

template <uint64_t InOff, uint64_t OutAOff, uint64_t OutBOff, uint64_t PaVaOff, int32_t Tile>
__aicore__ __attribute__((always_inline)) inline void deg4_s896_pack_and_store(
    __gm__ const float* d, __gm__ float* o, int64_t pos, int64_t end,
    int32_t raw, uint8_t b128, bool t0, bool hasNext, const Deg4SplitCfg& cfg)
{
    if (!t0 && hasNext) {
        SetFlag<HardEvent::V_MTE2>(EVENT_ID0); WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        const int64_t nextPos = pos + Tile;
        const int32_t nr = static_cast<int32_t>((end - nextPos < Tile) ? (end - nextPos) : Tile);
        GM_LD(UBP(float, InOff), d + nextPos * 3, nr * 3);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    if (t0) WaitFlag<HardEvent::S_V>(EVENT_ID2);
    pipe_barrier(PIPE_V);

    if (!t0) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    __ubuf__ VaBlock* sPA = UBP(VaBlock, PaVaOff + 0 * 800ULL);
    __ubuf__ VaBlock* sPB = UBP(VaBlock, PaVaOff + 1 * 800ULL);
    __ubuf__ VaBlock* dPA = UBP(VaBlock, PaVaOff + 2 * 800ULL);
    __ubuf__ VaBlock* dPB = UBP(VaBlock, PaVaOff + 3 * 800ULL);
    const bool splitLast = (!hasNext && raw > cfg.split);
    fire_pack25(dPA, sPA, splitLast ? cfg.repsA : b128);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    const int32_t nA = splitLast ? cfg.split : raw;
    gm_store_compact(o + pos * 25, UBP(float, OutAOff), nA * 25);
    if (hasNext) {
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    } else if (splitLast) {
        const int32_t rem = raw - cfg.split;
        fire_pack25(dPB, sPB, static_cast<uint8_t>((rem + 127) >> 7));
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
        gm_store_compact(o + (pos + cfg.split) * 25, UBP(float, OutBOff), rem * 25);
    }
}

template <int32_t Tile, int32_t Row, uint64_t OutAOff, uint64_t OutBOff,
          uint64_t SoaOff, uint64_t InOff, uint64_t PaVaOff, uint64_t K1Off>
__aicore__ __attribute__((always_inline)) inline void deg4_s896_tile_step(
    __gm__ const float* d, __gm__ float* o, __ubuf__ VaBlock* deVa,
    int64_t pos, int64_t end, int32_t step, const Deg4SplitCfg& cfg)
{
    const int32_t raw   = static_cast<int32_t>((end - pos < Tile) ? (end - pos) : Tile);
    const int32_t g128  = (raw + 127) & ~127;
    const uint8_t b128  = static_cast<uint8_t>(g128 >> 7);
    const uint8_t R     = static_cast<uint8_t>(g128 >> 6);
    const int64_t nextPos = pos + Tile;
    const bool hasNext  = (nextPos < end);
    const bool t0       = (step == 0);

    deg4_s896_demux_tile<InOff, Tile>(d, deVa, nextPos, end, raw, g128, b128, t0, hasNext);
    const Deg4Scratch sc = make_deg4_scratch<SoaOff, Row>(t0);
    compute_deg4_s896_stage1<SoaOff, Row, K1Off>(sc, R);
    compute_deg4_s896_stage2<SoaOff, Row>(sc, R);
    compute_deg4_s896_stage3<SoaOff, Row, OutAOff, OutBOff, PaVaOff>(sc, cfg.shift, R, t0);
    deg4_s896_pack_and_store<InOff, OutAOff, OutBOff, PaVaOff, Tile>(
        d, o, pos, end, raw, b128, t0, hasNext, cfg);
}

#endif // __DAV_C220_VEC__

__aicore__ inline void k_vec_deg4_s896(__gm__ const float* d, __gm__ float* o, uint64_t tc) {

    if ASCEND_IS_AIC { return; }
#ifdef __DAV_C220_VEC__
    int64_t beg = 0;
    int64_t end = 0;
    if (!InitYlmBlockRange(tc, beg, end)) { return; }

    constexpr int32_t kTile  = 896;
    constexpr int32_t kRow   = 912;
    constexpr uint64_t kOutAOff = 0ULL;
    constexpr uint64_t kOutBOff = 76800ULL;
    constexpr uint64_t kSoaOff  = 89600ULL;
    constexpr uint64_t kInOff   = 180928ULL;
    constexpr uint64_t kDeVaOff = 192512ULL;
    constexpr uint64_t kPaVaOff = 192704ULL;
    constexpr uint64_t kK1Off   = 195968ULL;
    static_assert(kOutBOff + 12800ULL <= kSoaOff, "OutB overlaps SoA");
    static_assert(188928ULL + static_cast<uint64_t>(kTile) * 4ULL <= kDeVaOff, "z2 overlaps deVa");
    static_assert(kPaVaOff + 3200ULL <= kK1Off && kK1Off + 256ULL <= 196608ULL, "UB overflow");

    const int64_t myPts = end - beg;
    const int32_t raw0 = static_cast<int32_t>((myPts < kTile) ? myPts : kTile);
    const Deg4SplitCfg cfg = make_deg4_split_cfg<kTile>(myPts);
    GM_LD(UBP(float, kInOff), d + beg * 3, raw0 * 3);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);

    float k00 = HarmonicConst::k00, k1sq = HarmonicConst::k1sq;
    const uint8_t dupReps = static_cast<uint8_t>((myPts > kTile) ? 14 : (((raw0 + 127) & ~127) >> 6));
    vector_dup(UBP(float, kSoaOff), k00, dupReps, 1, 1, 8, 8);
    vector_dup(UBP(float, kK1Off), k1sq, 1, 1, 1, 8, 8);

    __ubuf__ VaBlock* deVa = UBP(VaBlock, kDeVaOff);
    init_deg4_s896_demux_va<kSoaOff, kInOff, kRow>(deVa);

    int32_t step = 0;
    for (int64_t pos = beg; pos < end; pos += kTile, ++step) {
        deg4_s896_tile_step<kTile, kRow, kOutAOff, kOutBOff, kSoaOff, kInOff, kPaVaOff, kK1Off>(
            d, o, deVa, pos, end, step, cfg);
    }
#endif
}

} // namespace sh_v113

namespace ylm_dispatch
{
template <typename Tiling>
__aicore__ inline void Run(GM_ADDR direction, GM_ADDR ylm, const Tiling& data)
{
    auto* dPtr = reinterpret_cast<__gm__ const float*>(direction);
    auto* oPtr = reinterpret_cast<__gm__ float*>(ylm);
    switch (data.kind)
    {
        case 1U: sh_v113::k_vec_deg0_one(oPtr); break;
        case 2U: sh_v113::k_vec_deg1_one(dPtr, oPtr); break;
        case 3U: sh_v113::k_vec_deg1_short8(dPtr, oPtr, data.total); break;
        case 4U: sh_v113::k_vec_deg1_reduce(dPtr, oPtr, data.tc); break;
        case 5U: sh_v113::k_vec_deg2_short16(dPtr, oPtr, data.total); break;
        case 6U: sh_v113::k_vec_scalar_d3(dPtr, oPtr, data.tc); break;
        case 7U: sh_v113::k_vec_deg3_short16(dPtr, oPtr, data.total); break;
        case 8U: sh_v113::k_vec_deg3_reduce(dPtr, oPtr, data.tc); break;
        case 9U: sh_v113::k_vec_deg3_p896(dPtr, oPtr, data.tc); break;
        case 10U: sh_v113::k_vec_deg4_reduce(dPtr, oPtr, data.tc); break;
        case 11U: sh_v113::k_vec_deg4_s896(dPtr, oPtr, data.tc); break;
        default: sh_v113::k_vec_fallback(dPtr, oPtr, data.tc, data.lmax); break;
    }
}
}  // namespace ylm_dispatch

#ifndef SPHERICAL_HARMONICS_YLM_OPP
extern "C" __global__ __aicore__ void spherical_harmonics_ylm_kernel(
    GM_ADDR direction, GM_ADDR ylm, SphericalHarmonicsYlmTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    ylm_dispatch::Run(direction, ylm, tiling);
}
#endif
