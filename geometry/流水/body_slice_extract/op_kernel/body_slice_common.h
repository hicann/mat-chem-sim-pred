/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BODY_SLICE_COMMON_H_
#define BODY_SLICE_COMMON_H_

#include <cstdint>
#include "kernel_operator.h"

#ifndef GM_ADDR
#define GM_ADDR __gm__ uint8_t*
#endif

#if defined(__CCE_AICORE__) && !defined(__DAV_CUBE__) && !defined(__DAV_C220_CUBE__)
#if !defined(__DAV_C310_CUBE__) && !defined(ASCENDC_CPU_DEBUG)
#define BS_HAS_AIV_INTRINSICS 1
#else
#define BS_HAS_AIV_INTRINSICS 0
#endif
#else
#define BS_HAS_AIV_INTRINSICS 0
#endif

namespace body_slice_detail
{
constexpr uint32_t kUbFull = 192U * 1024U;
constexpr uint32_t kUbLim = 192U * 1024U - 1024U;
constexpr uint32_t kUbStBuf = 192U * 1024U - 1024U;
constexpr uint32_t kUbSpBuf = 192U * 1024U - 512U;

__aicore__ inline uint32_t SafeDivU32(uint32_t num, uint32_t den)
{
    if (den == 0U) {
        return 0U;
    }
    return num / den;
}

__aicore__ inline uint32_t SafeModU32(uint32_t num, uint32_t den)
{
    if (den == 0U) {
        return 0U;
    }
    return num % den;
}

__aicore__ inline int64_t SafeDivI64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num / den;
}

__aicore__ inline int64_t SafeModI64(int64_t num, int64_t den)
{
    if (den == 0) {
        return 0;
    }
    return num % den;
}

template <typename T>
__aicore__ inline __ubuf__ T* ub_ptr_off(uint32_t byte_off)
{
    return reinterpret_cast<__ubuf__ T*>(static_cast<uint64_t>(byte_off));
}

__aicore__ inline int32_t ls_fix_neg_origin(int32_t v, int32_t dim)
{
    int32_t u = (v < 0) ? (v + dim) : v;
    return (u < 0) ? 0 : u;
}

__aicore__ inline int64_t ls_norm_nonneg64(int64_t v, int64_t dim)
{
    if (v < 0) {
        v += dim;
    }
    return (v < 0) ? 0 : v;
}

__aicore__ inline bool ls_axis_disjoint(int32_t a, int32_t step, int32_t sz, int32_t dim)
{
    int32_t last = a + (sz - 1) * step;
    int32_t lo = (a < last) ? a : last;
    int32_t hi = (a < last) ? last : a;
    return (hi < 0) || (lo >= dim);
}

__aicore__ inline int32_t ls_step_clamp_i32(int32_t s, int32_t step, int32_t dim)
{
    if (s < 0 && step > 0) {
        while (s < 0) {
            s += step;
        }
    } else if (s >= dim && step < 0) {
        while (s >= dim) {
            s += step;
        }
    }
    return s;
}

struct LsBitSet
{
    uint64_t r0, r1, r2, r3, r4, r5, r6, r7;

    __aicore__ inline void clear()
    {
        r0 = 0ULL;
        r1 = 0ULL;
        r2 = 0ULL;
        r3 = 0ULL;
        r4 = 0ULL;
        r5 = 0ULL;
        r6 = 0ULL;
        r7 = 0ULL;
    }

    __aicore__ inline void or_word(uint32_t k, uint64_t v)
    {
        switch (k) {
            case 0U: r0 |= v; break;
            case 1U: r1 |= v; break;
            case 2U: r2 |= v; break;
            case 3U: r3 |= v; break;
            case 4U: r4 |= v; break;
            case 5U: r5 |= v; break;
            case 6U: r6 |= v; break;
            default: r7 |= v; break;
        }
    }

    __aicore__ inline void stamp_3d(int32_t planes, int32_t pitch, uint64_t slice_bits)
    {
        clear();
        #pragma unroll(1)
        for (int32_t n = 0, cursor = 0; n < planes; ++n, cursor += pitch) {
            uint32_t k = static_cast<uint32_t>(cursor >> 6);
            uint32_t o = static_cast<uint32_t>(cursor & 63);
            or_word(k, slice_bits << o);
            if (o != 0U && k < 7U) {
                or_word(k + 1U, slice_bits >> (64U - o));
            }
        }
    }

    __aicore__ inline void flush8(__ubuf__ uint64_t* dst, uint32_t sh) const
    {
        uint64_t cm = (sh != 0U) ? ~0ULL : 0ULL;
        uint32_t rs = (64U - sh) & 63U;
        dst[0] = r0 << sh;
        dst[1] = (r1 << sh) | ((r0 >> rs) & cm);
        dst[2] = (r2 << sh) | ((r1 >> rs) & cm);
        dst[3] = (r3 << sh) | ((r2 >> rs) & cm);
        dst[4] = (r4 << sh) | ((r3 >> rs) & cm);
        dst[5] = (r5 << sh) | ((r4 >> rs) & cm);
        dst[6] = (r6 << sh) | ((r5 >> rs) & cm);
        dst[7] = (r7 << sh) | ((r6 >> rs) & cm);
    }
};

struct LsGrid3D
{
    int64_t p0, p1, p2, d0, d1, d2;
    int32_t j, k, S2, S3;

    __aicore__ inline void init(int64_t a0, int64_t a1, int64_t a2,
                                int64_t t0, int64_t t1, int64_t t2, int32_t s2, int32_t s3)
    {
        p0 = a0;
        p1 = a1;
        p2 = a2;
        d0 = t0;
        d1 = t1;
        d2 = t2;
        j = 0;
        k = 0;
        S2 = s2;
        S3 = s3;
    }

    __aicore__ inline void next(int64_t base1, int64_t base2)
    {
        p2 += d2;
        if (++k == S3) {
            k = 0;
            p2 = base2;
            p1 += d1;
            if (++j == S2) {
                j = 0;
                p1 = base1;
                p0 += d0;
            }
        }
    }
};

struct AxisBounds
{
    int64_t eff_s;
    int64_t step;
    int64_t vlo;
    int64_t vcnt;
};

struct Packed3DArgs
{
    uint32_t B;
    int64_t D1;
    int64_t D2;
    int64_t D3;
    uint32_t S1;
    int64_t S2;
    int64_t S3;
    int32_t is_f16;
    int64_t eb;
};

__aicore__ inline Packed3DArgs DecodePacked3DArgs(uint64_t pBD1, uint64_t pD23S1, uint64_t pS23_f16)
{
    Packed3DArgs a{};
    a.B = static_cast<uint32_t>(pBD1 & 0xFFFFULL);
    a.D1 = static_cast<int64_t>((pBD1 >> 16) & 0xFFFFFFULL);
    a.D2 = static_cast<int64_t>(pD23S1 & 0xFFFFULL);
    a.D3 = static_cast<int64_t>((pD23S1 >> 16) & 0xFFFFULL);
    a.S1 = static_cast<uint32_t>((pD23S1 >> 32) & 0xFFFFFFULL);
    a.S2 = static_cast<int64_t>(pS23_f16 & 0xFFFFULL);
    a.S3 = static_cast<int64_t>((pS23_f16 >> 16) & 0xFFFFULL);
    a.is_f16 = static_cast<int32_t>((pS23_f16 >> 32) & 1ULL);
    a.eb = a.is_f16 ? 2LL : 4LL;
    return a;
}

struct BlockPlaneSlice
{
    uint32_t bid;
    uint32_t nb;
    uint32_t p0;
    uint32_t pn;
    uint32_t p1;
    uint32_t b_lo;
    uint32_t b_hi;
    uint32_t n_bat;
};

__aicore__ inline BlockPlaneSlice ComputeBlockPlaneSlice(uint32_t B, uint32_t S1)
{
    BlockPlaneSlice s{};
#if BS_HAS_AIV_INTRINSICS
    s.bid = static_cast<uint32_t>(AscendC::GetBlockIdx());
    s.nb = static_cast<uint32_t>(AscendC::GetBlockNum());
    uint32_t tot_p = B * S1;
    uint32_t q = SafeDivU32(tot_p, s.nb);
    uint32_t r = SafeModU32(tot_p, s.nb);
    s.p0 = s.bid * q + ((s.bid < r) ? s.bid : r);
    s.pn = q + ((s.bid < r) ? 1U : 0U);
    s.p1 = s.p0 + s.pn;
    if (s.pn > 0U) {
        s.b_lo = SafeDivU32(s.p0, S1);
        s.b_hi = SafeDivU32(s.p1 - 1U, S1);
        s.n_bat = s.b_hi - s.b_lo + 1U;
    }
#else
    (void)B;
    (void)S1;
#endif
    return s;
}

__aicore__ inline uint32_t CountBatchedIters(uint32_t p0, uint32_t p1, uint32_t b_lo, uint32_t S1, uint32_t mp)
{
    uint32_t n_it = 0U;
    uint32_t tp = p0;
    uint32_t ti = p0 - b_lo * S1;
    while (tp < p1) {
        uint32_t rem = p1 - tp;
        uint32_t rb = S1 - ti;
        if (rem > rb) {
            rem = rb;
        }
        n_it += SafeDivU32(rem + mp - 1U, mp);
        tp += rem;
        ti = 0U;
    }
    return n_it;
}

__aicore__ inline bool AllUnitSteps(__ubuf__ const int32_t* usp, uint32_t b_lo, uint32_t b_hi, uint32_t st_base)
{
    for (uint32_t bb = b_lo; bb <= b_hi; ++bb) {
        uint32_t mo = (bb - st_base) * 3U;
        if (((usp[mo] ^ 1) | (usp[mo + 1U] ^ 1) | (usp[mo + 2U] ^ 1)) != 0) {
            return false;
        }
    }
    return true;
}

__aicore__ inline void emit_gm_u32(__gm__ uint32_t* dst, __ubuf__ uint32_t* src, uint32_t nbytes)
{
#if BS_HAS_AIV_INTRINSICS
    if ((nbytes & 31U) == 0U) {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else {
        copy_ubuf_to_gm_align_b32(dst, src, 0, 1, nbytes, 0, 0, 0, 0);
    }
#else
    (void)dst; (void)src; (void)nbytes;
#endif
}

__aicore__ inline void emit_gm_u16(__gm__ uint16_t* dst, __ubuf__ uint16_t* src, uint32_t nbytes)
{
#if BS_HAS_AIV_INTRINSICS
    if ((nbytes & 31U) == 0U) {
        copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
    } else if ((nbytes & 3U) == 0U) {
        copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ uint32_t*>(dst),
                                  reinterpret_cast<__ubuf__ uint32_t*>(src), 0, 1, nbytes, 0, 0, 0, 0);
    } else {
        copy_ubuf_to_gm_align_b16(dst, src, 0, 1, nbytes, 0, 0, 0, 0);
    }
#else
    (void)dst; (void)src; (void)nbytes;
#endif
}

__aicore__ inline void SetS3BlockMask(uint16_t s3_blk)
{
#if BS_HAS_AIV_INTRINSICS
    uint64_t mask = (s3_blk == 8U) ? ~0ULL : ((1ULL << (static_cast<uint32_t>(s3_blk) * 8U)) - 1ULL);
    set_vector_mask(0ULL, mask);
#else
    (void)s3_blk;
#endif
}

__aicore__ inline void DupMask64(__ubuf__ uint32_t* dst, uint64_t mask, uint8_t rep)
{
#if BS_HAS_AIV_INTRINSICS
    set_vector_mask(0ULL, 0x5555555555555555ULL);
    vector_dup(dst, static_cast<uint32_t>(mask), rep, 1, 1, 8, 0);
    set_vector_mask(0ULL, 0xAAAAAAAAAAAAAAAAULL);
    vector_dup(dst, static_cast<uint32_t>(mask >> 32), rep, 1, 1, 8, 0);
#else
    (void)dst; (void)mask; (void)rep;
#endif
}

__aicore__ inline void StreamPre2LoadStep(__gm__ const uint32_t* xp, uint32_t gn,
                                          uint32_t& m_off, event_t ev)
{
#if BS_HAS_AIV_INTRINSICS
    constexpr uint32_t kWM = 512U;
    if (m_off < gn) {
        uint32_t nw = (gn - m_off < kWM) ? (gn - m_off) : kWM;
        copy_gm_to_ubuf(ub_ptr_off<uint32_t>(m_off << 5),
                        const_cast<__gm__ uint32_t*>(xp) + static_cast<int64_t>(m_off) * 8,
                        0, 1, static_cast<uint16_t>(nw), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, ev);
        m_off += nw;
    }
#else
    (void)xp; (void)gn; (void)m_off; (void)ev;
#endif
}

__aicore__ inline void StreamPre2StoreStep(__gm__ const uint32_t* xp, __gm__ uint32_t* yp, uint32_t gn,
                                           uint32_t& m_off, uint32_t& c_off, event_t cev, event_t mev)
{
#if BS_HAS_AIV_INTRINSICS
    constexpr uint32_t kWM = 512U;
    if (c_off < gn) {
        uint32_t cw = (gn - c_off < kWM) ? (gn - c_off) : kWM;
        wait_flag(PIPE_MTE2, PIPE_MTE3, cev);
        copy_ubuf_to_gm(yp + static_cast<int64_t>(c_off) * 8,
                        ub_ptr_off<uint32_t>(c_off << 5), 0, 1, static_cast<uint16_t>(cw), 0, 0);
        c_off += cw;
        StreamPre2LoadStep(xp, gn, m_off, mev);
    }
#else
    (void)xp; (void)yp; (void)gn; (void)m_off; (void)c_off; (void)cev; (void)mev;
#endif
}

__aicore__ inline void StreamPre2Steady(__gm__ const uint32_t* xp, __gm__ uint32_t* yp,
                                        uint32_t gn, uint32_t w0)
{
#if BS_HAS_AIV_INTRINSICS
    uint32_t m_off = w0;
    uint32_t c_off = 0U;
    StreamPre2LoadStep(xp, gn, m_off, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(yp, ub_ptr_off<uint32_t>(0U), 0, 1, static_cast<uint16_t>(w0), 0, 0);
    c_off = w0;
    StreamPre2LoadStep(xp, gn, m_off, EVENT_ID2);
    #pragma unroll(1)
    while (c_off < gn) {
        StreamPre2StoreStep(xp, yp, gn, m_off, c_off, EVENT_ID1, EVENT_ID3);
        StreamPre2StoreStep(xp, yp, gn, m_off, c_off, EVENT_ID2, EVENT_ID0);
        StreamPre2StoreStep(xp, yp, gn, m_off, c_off, EVENT_ID3, EVENT_ID1);
        StreamPre2StoreStep(xp, yp, gn, m_off, c_off, EVENT_ID0, EVENT_ID2);
    }
#else
    (void)xp; (void)yp; (void)gn; (void)w0;
#endif
}

}  // namespace body_slice_detail

namespace ls39b_cold
{
template <int = 0>
inline __aicore__ __attribute__((noinline)) void build_periodic_mask_vec(
    __ubuf__ uint32_t* ub_m32, int32_t s2, int32_t S3, uint32_t wpr, uint32_t S2);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void vred_planes_core(
    __gm__ const uint32_t* x, __ubuf__ int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, int64_t D2, int64_t D3, int64_t S1, int64_t S2, int64_t S3,
    int32_t is_f16, uint32_t p0, uint32_t p1, uint32_t st_base_b);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void cold_3d_unalign_s2(
    __gm__ const uint32_t* x, __ubuf__ int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, int64_t D2, int64_t D3, int64_t S1, int64_t S2, int64_t S3,
    int32_t is_f16, uint32_t p0, uint32_t p1, uint32_t st_base_b);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void sdma_unalign_strips(
    __gm__ const uint8_t* xb8, __gm__ uint32_t* y, int64_t d23_b, int64_t d3_b,
    int64_t strip_u32, uint16_t strip_rows, uint32_t split_mask, uint32_t split_shift,
    uint32_t s3_b32, uint32_t gap_b32, uint16_t out_blk, uint32_t out_slot,
    uint32_t u0, uint32_t un, bool al4);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void crop_fallback_planes(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, int64_t D1, int64_t D2, int64_t D3,
    int64_t S1, int64_t S2, int64_t S3, int32_t is_f16, uint32_t p0, uint32_t pn);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void crop_fallback_blk_range(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, int64_t D1, int64_t D2, int64_t D3,
    int64_t S1, int32_t is_f16, uint32_t g0_blk, uint32_t gn_blk);

template <int = 0>
inline __aicore__ __attribute__((noinline)) body_slice_detail::AxisBounds resolve_axis(
    int32_t rs, int32_t stp, int64_t D, int64_t S, int32_t pad_mode);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void fill_u32_range(
    __gm__ uint32_t* y_u32, uint32_t pad_u32, uint32_t n_u32);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void universal_rows_any(
    __gm__ const uint32_t* x32, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y32, int64_t D1, int64_t D2, int64_t D3,
    int64_t S1, int64_t S2, int64_t S3, int32_t flags, uint32_t pad_u32,
    int64_t row_beg, int64_t row_cnt);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void ls_strip_fallback(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, __ubuf__ int32_t* ust, uint32_t B, int64_t D1, int64_t D2, int64_t D3,
    uint32_t S1, int64_t S2, int64_t S3, int32_t is_f16, uint32_t bid, uint32_t nb, uint32_t unit_ok);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void ls_mp_fallback(
    __gm__ const uint32_t* x, __gm__ const int32_t* st, __gm__ const int32_t* sp,
    __gm__ uint32_t* y, __ubuf__ int32_t* ust, int64_t D1, int64_t D2, int64_t D3,
    int64_t S1, int64_t S2, int64_t S3, int32_t is_f16, uint32_t p0, uint32_t pn, uint32_t flags);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void vcopy_ring_fallback(
    __gm__ const uint32_t* x, __ubuf__ int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, int64_t D2, int64_t D3, uint32_t S1, int64_t S2, int64_t S3,
    int32_t is_f16, uint32_t p0, uint32_t p1, uint32_t st_base_b);

template <int = 0>
inline __aicore__ __attribute__((noinline)) void plane1d_ring_fallback(
    __gm__ const uint32_t* x, __ubuf__ int32_t* ust, __gm__ uint32_t* y,
    int64_t D1, uint32_t d23_blk, uint32_t bat_blk, int64_t d123_blk,
    uint32_t g0, uint32_t gn, uint32_t b_lo, uint32_t b_hi, uint32_t st_base);
}  // namespace ls39b_cold

#endif  // BODY_SLICE_COMMON_H_
