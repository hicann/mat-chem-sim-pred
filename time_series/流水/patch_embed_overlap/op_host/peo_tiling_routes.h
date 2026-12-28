/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PEO_TILING_ROUTES_H_
#define PEO_TILING_ROUTES_H_

#include <cstdint>

namespace peo_planner {

enum class RouteKind : uint8_t {
    kNone = 0,
    kDirectBlk,
    kShortPad,
    kMicroWin,
    kSmallWin,
    kQuadCopy,
    kAlignedRing,
    kBalancedOvl,
    kPhasedPack,
    kGenericPath
};

struct DispatchSpec {
    RouteKind kind = RouteKind::kNone;
    uint32_t grid = 1;
    int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    int64_t d0 = 0;
    uint64_t u0 = 0, u1 = 0, u2 = 0, u3 = 0;
};

struct SolveContext {
    int64_t rows;
    int64_t seq_l;
    int64_t patch_d;
    int64_t stride;
    int64_t max_aiv;
    int64_t num_p;
    int64_t row_out;
    int64_t z_words;
    int64_t m_bytes;
    int64_t z_bytes;
    int64_t io_b;
};

namespace detail {

inline int64_t SafeDiv(int64_t num, int64_t den) {
    if (den == 0) {
        return 0;
    }
    return num / den;
}

inline int64_t SafeMod(int64_t num, int64_t den) {
    if (den == 0) {
        return 0;
    }
    return num % den;
}

inline int64_t CeilDiv(int64_t num, int64_t den) {
    if (den == 0 || den < 0) {
        return 0;
    }
    return (num + den - 1) / den;
}

inline uint32_t CalcRecip32(int64_t num_p) {
    if (num_p <= 0) {
        return 0U;
    }
    uint64_t den = static_cast<uint64_t>(num_p);
    if (den == 0ULL) {
        return 0U;
    }
    return static_cast<uint32_t>((1ULL << 32) / den) + 1U;
}

inline int64_t EuclidGcd(int64_t x, int64_t y) {
    while (y != 0) {
        int64_t r = x % y;
        x = y;
        y = r;
    }
    return (x > 0) ? x : 1;
}

inline uint64_t EncodeShape(int64_t l, int64_t p, int64_t d, int64_t s) {
    return static_cast<uint64_t>(l & 0xFFFFULL)
         | (static_cast<uint64_t>(p & 0xFFFFULL) << 16)
         | (static_cast<uint64_t>(d & 0xFFFFULL) << 32)
         | (static_cast<uint64_t>(s & 0xFFFFULL) << 48);
}

inline void MakePhaseBits(int64_t d, int64_t period, int64_t count, uint64_t& lo, uint64_t& hi) {
    __uint128_t bits = 0;
    __uint128_t seg = (d >= 128) ? ~static_cast<__uint128_t>(0)
                                 : ((static_cast<__uint128_t>(1) << d) - 1);
    for (int64_t k = 0; k < count; ++k) {
        int64_t sh = k * period;
        if (sh < 128) {
            bits |= (seg << sh);
        }
    }
    lo = static_cast<uint64_t>(bits);
    hi = static_cast<uint64_t>(bits >> 64);
}

inline bool TryBalancedOvl(const SolveContext& ctx, DispatchSpec& sp) {
    const bool budget_ok = (ctx.io_b <= 8388608LL) && (ctx.rows < ctx.max_aiv * 4);
    const bool count_ok = (ctx.num_p >= 16) && (ctx.m_bytes <= 0xFFFFFFFLL);
    if (!budget_ok || !count_ok) {
        return false;
    }
    const int64_t unit_p = SafeDiv(512, EuclidGcd(ctx.patch_d * 4, 512));
    if (unit_p > 4095 || SafeMod(ctx.m_bytes, unit_p) != 0) {
        return false;
    }
    const int64_t tot_u = SafeDiv(ctx.m_bytes, unit_p);
    if (tot_u < ctx.max_aiv * 2) {
        return false;
    }
    const int64_t max_u = CeilDiv(tot_u, ctx.max_aiv);
    const int64_t wave_p = ((max_u + 1) >> 1) * unit_p;
    const bool wave_lim = (wave_p <= 2 * ctx.num_p) && (wave_p <= 2040);
    const bool ub_lim = ((wave_p * ctx.stride + 4 * ctx.patch_d + 32) <= 4096) &&
                        ((wave_p * ctx.patch_d) <= 8192);
    if (!wave_lim || !ub_lim) {
        return false;
    }
    const uint32_t inv_np = CalcRecip32(ctx.num_p);
    sp.kind = RouteKind::kBalancedOvl;
    sp.grid = static_cast<uint32_t>((ctx.max_aiv + 1) >> 1);
    sp.u0 = EncodeShape(ctx.seq_l, ctx.num_p, ctx.patch_d, ctx.stride);
    sp.u1 = static_cast<uint64_t>(ctx.max_aiv & 0xFFULL)
          | (static_cast<uint64_t>(unit_p & 0xFFFULL) << 8)
          | (static_cast<uint64_t>(SafeMod(tot_u, ctx.max_aiv) & 0xFFFULL) << 20)
          | (static_cast<uint64_t>(SafeDiv(tot_u, ctx.max_aiv) & 0xFFFFFULL) << 32);
    sp.u2 = static_cast<uint64_t>(ctx.m_bytes & 0xFFFFFFFFULL)
          | (static_cast<uint64_t>(inv_np) << 32);
    return true;
}

inline int64_t FitRingGroup(const SolveContext& ctx, int64_t st, int64_t w) {
    int64_t g = (st == 4 && ctx.rows >= w * 16) ? 8 : 255;
    const int64_t gi = SafeDiv(48000, st * ctx.seq_l);
    const int64_t go = SafeDiv(48000, st * ctx.row_out);
    if (gi < g) {
        g = gi;
    }
    if (go < g) {
        g = go;
    }
    if (g > 255) {
        g = 255;
    }
    while (g >= 1) {
        const int64_t os = (((g * ctx.row_out * 4) + 31) & ~31) + 64;
        const int64_t is = (((g * ctx.seq_l * 4) + 31) & ~31) + 64;
        if ((((st * os) + 63) & ~63) + st * is <= 195584 && os >= 128) {
            break;
        }
        --g;
    }
    return g;
}

inline bool SelectRingParams(
    const SolveContext& ctx, int64_t w, int64_t& chosen_s, int64_t& chosen_g, int64_t& chosen_ah) {
    for (int64_t st = 4; st >= 2; st -= 2) {
        const int64_t g = FitRingGroup(ctx, st, w);
        if (g < 1) {
            continue;
        }
        const int64_t fw = SafeDiv(ctx.rows, w * g);
        const int64_t rm = ctx.rows - fw * w * g;
        if (fw <= 0xFFFFFLL && SafeDiv(rm, w) <= 255) {
            chosen_s = st;
            chosen_g = g;
            chosen_ah = (st == 4) ? 3 : 1;
            return true;
        }
    }
    return false;
}

inline bool TryAlignedRing(const SolveContext& ctx, DispatchSpec& sp) {
    if ((ctx.seq_l >> 3) > 255 || (ctx.row_out >> 3) > 255) {
        return false;
    }
    const int64_t w = ctx.max_aiv;
    int64_t chosen_s = 0;
    int64_t chosen_g = 0;
    int64_t chosen_ah = 1;
    if (!SelectRingParams(ctx, w, chosen_s, chosen_g, chosen_ah)) {
        return false;
    }
    const int64_t fw = SafeDiv(ctx.rows, w * chosen_g);
    const int64_t rm = ctx.rows - fw * w * chosen_g;
    sp.kind = RouteKind::kAlignedRing;
    sp.grid = static_cast<uint32_t>((w + 1) >> 1);
    sp.d0 = ctx.rows;
    sp.u0 = EncodeShape(ctx.seq_l, ctx.num_p, ctx.patch_d, ctx.stride);
    sp.u1 = static_cast<uint64_t>(w & 0xFFULL)
          | (static_cast<uint64_t>(chosen_g & 0xFFFULL) << 8)
          | (static_cast<uint64_t>(chosen_s & 0xFULL) << 20)
          | (static_cast<uint64_t>(chosen_ah & 0xFULL) << 24)
          | (static_cast<uint64_t>(fw & 0xFFFFFULL) << 28)
          | (static_cast<uint64_t>(SafeDiv(rm, w) & 0xFFULL) << 48)
          | (static_cast<uint64_t>(SafeMod(rm, w) & 0xFFULL) << 56);
    return true;
}

inline int64_t ComputePhasedStep(const SolveContext& ctx, int64_t w) {
    const int64_t r_al = SafeDiv(512, EuclidGcd(ctx.row_out * 4, 512));
    const int64_t raw_step = CeilDiv(ctx.rows, w);
    int64_t r_step = raw_step;
    if (r_al <= 64) {
        const int64_t aligned = CeilDiv(raw_step, r_al) * r_al;
        if (aligned <= raw_step + r_al) {
            r_step = aligned;
        }
    }
    return r_step;
}

inline bool CheckPhasedUb(const SolveContext& ctx, int64_t p_each, int64_t r_step) {
    const int64_t r0_hi = (r_step + 1) >> 1;
    const bool buf_ok = (r0_hi * ctx.seq_l <= 6144) &&
                        (r0_hi * p_each * ctx.patch_d <= 5120) &&
                        (r0_hi * ctx.row_out <= 8192);
    const bool lim_ok = (r0_hi * p_each <= 2040) && (p_each <= 255) && (r_step <= 32767);
    return buf_ok && lim_ok;
}

inline void PackPhasedSpec(
    const SolveContext& ctx, int64_t n_ph, int64_t p_each, int64_t w, int64_t r_step, DispatchSpec& sp) {
    const int64_t active_w = CeilDiv(ctx.rows, r_step);
    if (active_w < w) {
        w = active_w;
    }
    const int64_t last_r = ctx.rows - (w - 1) * r_step;
    const int64_t tail_only = (w >= 2 && (r_step - last_r) >= 2 && ctx.m_bytes <= 13312) ? 1 : 0;
    uint64_t mlo = 0;
    uint64_t mhi = 0;
    MakePhaseBits(ctx.patch_d, n_ph * ctx.stride, p_each, mlo, mhi);
    sp.kind = RouteKind::kPhasedPack;
    sp.grid = static_cast<uint32_t>((w + 1) >> 1);
    sp.u0 = EncodeShape(ctx.seq_l, ctx.num_p, ctx.patch_d, ctx.stride);
    sp.u1 = static_cast<uint64_t>(tail_only & 1ULL)
          | (static_cast<uint64_t>(w & 0x7FULL) << 1)
          | (static_cast<uint64_t>(ctx.rows & 0xFFFFFFULL) << 8)
          | (static_cast<uint64_t>(r_step & 0x7FFFULL) << 32)
          | (static_cast<uint64_t>(p_each & 0xFFULL) << 47)
          | (static_cast<uint64_t>(n_ph & 0x3ULL) << 55);
    sp.u2 = mlo;
    sp.u3 = mhi;
}

inline bool TryPhasedPack(const SolveContext& ctx, DispatchSpec& sp) {
    const bool base_ok = ((ctx.patch_d & 7) == 0) && (ctx.stride < ctx.patch_d) && (ctx.seq_l <= 128);
    const bool range_ok = (ctx.rows <= 0xFFFFFFLL) && (ctx.m_bytes <= 0xFFFFFFFFLL);
    if (!base_ok || !range_ok) {
        return false;
    }
    const int64_t n_ph = CeilDiv(ctx.patch_d, ctx.stride);
    const int64_t d_blk = ctx.patch_d >> 3;
    const bool phase_ok = (n_ph >= 2) && (n_ph <= 3) && (SafeMod(ctx.num_p, n_ph) == 0);
    const bool blk_ok = ((n_ph * d_blk) <= 31) && (ctx.stride * (n_ph - 1) < 64);
    if (!phase_ok || !blk_ok) {
        return false;
    }
    const int64_t p_each = SafeDiv(ctx.num_p, n_ph);
    const int64_t w = (ctx.io_b <= 524288LL && ctx.max_aiv >= 10) ? 10 : ctx.max_aiv;
    const int64_t r_step = ComputePhasedStep(ctx, w);
    if (!CheckPhasedUb(ctx, p_each, r_step)) {
        return false;
    }
    PackPhasedSpec(ctx, n_ph, p_each, w, r_step, sp);
    return true;
}

}  // namespace detail
}  // namespace peo_planner

#endif  // PEO_TILING_ROUTES_H_
