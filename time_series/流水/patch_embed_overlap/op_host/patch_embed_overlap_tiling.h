/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PATCH_EMBED_OVERLAP_TILING_H_
#define PATCH_EMBED_OVERLAP_TILING_H_

#include <cstdint>
#include "peo_tiling_routes.h"

struct PatchEmbedOverlapTiling
{
    uint32_t kind;
    int32_t i0;
    int32_t i1;
    int32_t i2;
    int32_t i3;
    int64_t d0;
    uint64_t u0;
    uint64_t u1;
    uint64_t u2;
    uint64_t u3;
};

namespace peo_planner {

class KernelPlanner {
public:
    static inline int64_t euclid_gcd(int64_t x, int64_t y) {
        return detail::EuclidGcd(x, y);
    }

    static inline uint64_t encode_shape(int64_t l, int64_t p, int64_t d, int64_t s) {
        return detail::EncodeShape(l, p, d, s);
    }

    static inline void make_phase_bits(int64_t d, int64_t period, int64_t count, uint64_t& lo, uint64_t& hi) {
        detail::MakePhaseBits(d, period, count, lo, hi);
    }

    static inline DispatchSpec solve(
        int64_t B, int64_t C, int64_t L, int64_t D, int64_t stride,
        int64_t avail_cores, const char* pad) {
        const int64_t rows = B * C;
        const int64_t max_aiv = (avail_cores > 20) ? 20 : ((avail_cores > 0) ? avail_cores : 1);
        if (L < D) {
            return solve_short_seq(rows, L, D, stride, max_aiv, pad);
        }

        const SolveContext ctx = make_context(rows, L, D, stride, max_aiv);
        DispatchSpec sp;
        if (try_divisible(ctx, sp)) {
            return sp;
        }
        if (is_aligned_candidate(ctx)) {
            if (detail::TryBalancedOvl(ctx, sp) || detail::TryAlignedRing(ctx, sp)) {
                return sp;
            }
        }
        if (try_small_or_micro(ctx, sp) || detail::TryPhasedPack(ctx, sp)) {
            return sp;
        }
        return solve_generic(ctx);
    }

private:
    static inline SolveContext make_context(
        int64_t rows, int64_t L, int64_t D, int64_t stride, int64_t max_aiv) {
        const int64_t num_p = detail::SafeDiv(L - D, stride) + 1;
        const int64_t row_out = num_p * D;
        const int64_t z_words = rows * row_out;
        const int64_t m_bytes = rows * num_p;
        const int64_t z_bytes = z_words * 4;
        const int64_t io_b = rows * (L + row_out) * 4 + m_bytes;
        return SolveContext{rows, L, D, stride, max_aiv, num_p, row_out, z_words, m_bytes, z_bytes, io_b};
    }

    static inline DispatchSpec solve_short_seq(
        int64_t rows, int64_t L, int64_t D, int64_t stride, int64_t max_aiv, const char* pad) {
        DispatchSpec sp;
        const int32_t last_mode = (pad != nullptr && pad[0] == 'l') ? 1 : 0;
        if (rows == 1 && D <= 64) {
            sp.kind = RouteKind::kShortPad;
            sp.grid = 1;
            sp.i0 = static_cast<int32_t>(L);
            sp.i1 = static_cast<int32_t>(D);
            sp.i2 = last_mode;
            return sp;
        }
        int64_t w = (rows < max_aiv) ? rows : max_aiv;
        if (w < 1) {
            w = 1;
        }
        sp.kind = RouteKind::kGenericPath;
        sp.grid = static_cast<uint32_t>((w + 1) >> 1);
        sp.d0 = rows;
        sp.u0 = static_cast<uint64_t>(static_cast<uint32_t>(L))
              | (static_cast<uint64_t>(static_cast<uint32_t>(D)) << 32);
        sp.u1 = 1ULL | (static_cast<uint64_t>(stride & 0xFFFFFFULL) << 24)
              | (static_cast<uint64_t>(w & 0xFFFULL) << 48)
              | (1ULL << 60) | (static_cast<uint64_t>(last_mode & 1) << 62);
        sp.u2 = static_cast<uint64_t>(detail::SafeDiv(rows, w))
              | (static_cast<uint64_t>(detail::SafeMod(rows, w)) << 32);
        return sp;
    }

    static inline bool try_divisible(const SolveContext& ctx, DispatchSpec& sp) {
        if (ctx.stride != ctx.patch_d || detail::SafeMod(ctx.seq_l, ctx.patch_d) != 0) {
            return false;
        }
        const int64_t blks = ctx.z_words >> 3;
        const bool base_ok = ((ctx.z_words & 7) == 0) && (ctx.m_bytes > 0) && (ctx.m_bytes <= 256);
        if (base_ok && ctx.z_words <= 2048) {
            sp.kind = RouteKind::kDirectBlk;
            sp.grid = 1;
            sp.i0 = static_cast<int32_t>(blks);
            sp.i1 = static_cast<int32_t>(ctx.m_bytes);
            return true;
        }
        const bool quad_ok = base_ok && (ctx.z_words <= 16384) && (ctx.max_aiv >= 4) && (blks >= 16);
        if (quad_ok) {
            sp.kind = RouteKind::kQuadCopy;
            sp.grid = 2;
            sp.i0 = static_cast<int32_t>(blks / 4);
            sp.i1 = static_cast<int32_t>(blks % 4);
            sp.i2 = static_cast<int32_t>(ctx.m_bytes);
            return true;
        }
        int64_t w = (blks > 0 && ctx.max_aiv > blks) ? blks : ctx.max_aiv;
        if (w < 1) {
            w = 1;
        }
        sp.kind = RouteKind::kGenericPath;
        sp.grid = static_cast<uint32_t>((w + 1) >> 1);
        sp.d0 = ctx.z_words;
        sp.u0 = static_cast<uint64_t>(ctx.m_bytes);
        sp.u1 = (static_cast<uint64_t>(w & 0xFFFULL) << 48) | (2ULL << 60);
        sp.u2 = static_cast<uint64_t>(detail::SafeDiv(blks, w) & 0xFFFFFFFFULL)
              | (static_cast<uint64_t>(detail::SafeMod(blks, w) & 0xFFFFFFFFULL) << 32);
        return true;
    }

    static inline bool is_aligned_candidate(const SolveContext& ctx) {
        const bool mult8 = (((ctx.seq_l | ctx.patch_d | ctx.stride) & 7) == 0);
        const bool blk_ok = ((ctx.patch_d >> 3) <= 31) && ((ctx.stride >> 3) <= 31);
        return mult8 && blk_ok && (ctx.seq_l <= 8192) && (ctx.row_out <= 16384);
    }

    static inline bool try_small_or_micro(const SolveContext& ctx, DispatchSpec& sp) {
        const bool size_ok = (ctx.rows <= 4095) && (ctx.m_bytes <= 256) && (ctx.z_bytes <= 12288);
        const bool dim_ok = (ctx.seq_l <= 8191) && (ctx.num_p <= 8191) &&
                            (ctx.patch_d <= 1023) && (ctx.stride <= 1023);
        if (!size_ok || !dim_ok || (ctx.patch_d & 1) != 0) {
            return false;
        }
        const int32_t ds_pack = static_cast<int32_t>(ctx.patch_d & 0xFFFF)
                              | (static_cast<int32_t>(ctx.stride & 0xFFFF) << 16);
        const int64_t half_r = (ctx.rows + 1) >> 1;
        const bool is_micro = (ctx.z_words <= 64) && (ctx.rows * ctx.seq_l <= 1024);
        const bool is_small = ((ctx.row_out & 7) == 0) &&
                              (half_r * ctx.seq_l <= 4096) && (half_r * ctx.row_out <= 4096);
        if (!is_micro && !is_small) {
            return false;
        }
        sp.kind = is_micro ? RouteKind::kMicroWin : RouteKind::kSmallWin;
        sp.grid = 1;
        sp.i0 = static_cast<int32_t>(ctx.rows);
        sp.i1 = static_cast<int32_t>(ctx.seq_l);
        sp.i2 = static_cast<int32_t>(ctx.num_p);
        sp.i3 = ds_pack;
        return true;
    }

    static inline DispatchSpec solve_generic(const SolveContext& ctx) {
        DispatchSpec sp;
        int64_t w = (ctx.rows < ctx.max_aiv) ? ctx.rows : ctx.max_aiv;
        if (w < 1) {
            w = 1;
        }
        sp.kind = RouteKind::kGenericPath;
        sp.grid = static_cast<uint32_t>((w + 1) >> 1);
        sp.d0 = ctx.rows;
        sp.u0 = static_cast<uint64_t>(static_cast<uint32_t>(ctx.seq_l))
              | (static_cast<uint64_t>(static_cast<uint32_t>(ctx.patch_d)) << 32);
        sp.u1 = static_cast<uint64_t>(ctx.num_p & 0xFFFFFFULL)
              | (static_cast<uint64_t>(ctx.stride & 0xFFFFFFULL) << 24)
              | (static_cast<uint64_t>(w & 0xFFFULL) << 48);
        sp.u2 = static_cast<uint64_t>(detail::SafeDiv(ctx.rows, w))
              | (static_cast<uint64_t>(detail::SafeMod(ctx.rows, w)) << 32);
        return sp;
    }
};

}  // namespace peo_planner

namespace peo_host_plan
{
inline bool MulOverflows(int64_t a, int64_t b)
{
    if (a <= 0 || b <= 0)
    {
        return true;
    }
    int64_t prod = 0;
    return __builtin_mul_overflow(a, b, &prod);
}

inline bool ComputePatchCount(int64_t seqLen, int64_t patchLen, int64_t stride, int64_t& outP)
{
    if (seqLen <= 0 || patchLen <= 0 || stride <= 0)
    {
        return false;
    }
    if (seqLen < patchLen)
    {
        outP = 1;
        return true;
    }
    outP = peo_planner::detail::SafeDiv(seqLen - patchLen, stride) + 1;
    return true;
}

inline bool ValidatePlanArgs(int64_t batch, int64_t channels, int64_t seqLen, int64_t patchLen,
                             int64_t stride, int64_t padMode, int64_t availCores)
{
    const bool shapeValid = (batch > 0) && (channels > 0) && (seqLen > 0);
    const bool cfgValid = (patchLen > 0) && (stride > 0) && (availCores > 0);
    const bool padValid = (padMode == 0) || (padMode == 1);
    return shapeValid && cfgValid && padValid;
}

inline bool BuildPlan(int64_t batch, int64_t channels, int64_t seqLen, int64_t patchLen, int64_t stride,
                      int64_t padMode, int64_t availCores, PatchEmbedOverlapTiling& tiling, uint32_t& blockDim)
{
    if (!ValidatePlanArgs(batch, channels, seqLen, patchLen, stride, padMode, availCores))
    {
        return false;
    }
    if (MulOverflows(batch, channels))
    {
        return false;
    }
    const int64_t rows = batch * channels;
    int64_t numP = 0;
    if (!ComputePatchCount(seqLen, patchLen, stride, numP) || MulOverflows(numP, patchLen))
    {
        return false;
    }
    const int64_t rowOut = numP * patchLen;
    if (MulOverflows(rows, rowOut))
    {
        return false;
    }
    const char* padStr = (padMode == 1) ? "last" : "zero";
    const peo_planner::DispatchSpec sp =
        peo_planner::KernelPlanner::solve(batch, channels, seqLen, patchLen, stride, availCores, padStr);
    tiling.kind = static_cast<uint32_t>(sp.kind);
    tiling.i0 = sp.i0;
    tiling.i1 = sp.i1;
    tiling.i2 = sp.i2;
    tiling.i3 = sp.i3;
    tiling.d0 = sp.d0;
    tiling.u0 = sp.u0;
    tiling.u1 = sp.u1;
    tiling.u2 = sp.u2;
    tiling.u3 = sp.u3;
    blockDim = sp.grid > 0U ? sp.grid : 1U;
    return true;
}
}  // namespace peo_host_plan

#endif  // PATCH_EMBED_OVERLAP_TILING_H_
