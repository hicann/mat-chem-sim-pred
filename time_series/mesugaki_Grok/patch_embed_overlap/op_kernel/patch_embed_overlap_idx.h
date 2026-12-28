/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "patch_embed_overlap_common.h"

namespace patch_v3 {

#if !defined(__DAV_C220_CUBE__)

template <uint32_t UB_IDX>
static __aicore__ __attribute__((always_inline)) inline void BuildIdxD8P64Row0Vadds(uint32_t P, uint32_t S) {
    __ubuf__ uint64_t* p64 = PeoUb<uint64_t, UB_IDX>();
    __ubuf__ int32_t* dst = PeoUb<int32_t, UB_IDX>();
    p64[0] = 0ULL | (4ULL << 32);
    p64[1] = 8ULL | (12ULL << 32);
    p64[2] = 16ULL | (20ULL << 32);
    p64[3] = 24ULL | (28ULL << 32);
    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);

    int32_t s4 = static_cast<int32_t>(S << 2);
    if (P > 1u) {
        set_vector_mask(0ULL, 0xFFULL);
        uint32_t lim = (P < 8u) ? P : 8u;
        int32_t delta = s4;
        for (uint32_t p = 1u; p < lim; ++p) {
            vadds(dst + (p << 3), dst, delta, 1, 1, 1, 8, 8);
            delta += s4;
        }
        pipe_barrier(PIPE_V);
    }
    if (P > 8u) {
        uint32_t full8 = P & ~7u;
        uint32_t rem8 = P & 7u;
        int32_t s8 = s4 << 3;
        int32_t delta = s8;
        if (full8 > 8u) {
            set_vector_mask(0ULL, ~0ULL);
            for (uint32_t p = 8u; p < full8; p += 8u) {
                vadds(dst + (p << 3), dst, delta, 1, 1, 1, 8, 8);
                delta += s8;
            }
        }
        if (rem8 > 0u) {
            set_vector_mask(0ULL, (1ULL << (rem8 << 3)) - 1ULL);
            vadds(dst + (full8 << 3), dst, delta, 1, 1, 1, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }
}

template <uint32_t UB_IDX>
static __aicore__ __attribute__((always_inline)) inline void PeoSeedIdxD8Row0(uint32_t D) {
    __ubuf__ uint64_t* p64 = PeoUb<uint64_t, UB_IDX>();
    __ubuf__ int32_t* dst = PeoUb<int32_t, UB_IDX>();
    uint32_t seed_d = (D <= 64u) ? D : 64u;
    for (uint64_t i = 0ULL; i < static_cast<uint64_t>(seed_d >> 1); ++i) {
        uint64_t lo = (i << 1) << 2;
        uint64_t hi = ((i << 1) + 1ULL) << 2;
        p64[i] = lo | (hi << 32);
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);
    if (D <= 64u) {
        return;
    }
    uint32_t full64 = D >> 6;
    uint32_t rem64 = D & 63u;
    set_vector_mask(0ULL, ~0ULL);
    for (uint32_t g = 1u; g < full64; ++g) {
        vadds(dst + (g << 6), dst, static_cast<int32_t>(g << 8), 1, 1, 1, 8, 8);
    }
    if (rem64 > 0u) {
        uint32_t off = full64 << 6;
        set_vector_mask(0ULL, (1ULL << rem64) - 1ULL);
        vadds(dst + off, dst, static_cast<int32_t>(off << 2), 1, 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void PeoExpandIdxRadix4(
    __ubuf__ int32_t* dst, uint32_t count, uint32_t elem_stride, uint32_t delta_step) {
    uint32_t cur = 1u;
    while (cur < count) {
        for (uint32_t m = 1u; m < 4u && cur * m < count; ++m) {
            uint32_t dst_i = cur * m;
            uint32_t take = count - dst_i;
            if (take > cur) {
                take = cur;
            }
            VaddsI32Disjoint(dst + dst_i * elem_stride, dst,
                             static_cast<int32_t>(dst_i * delta_step) << 2, take * elem_stride);
        }
        pipe_barrier(PIPE_V);
        cur <<= 2;
    }
}

template <uint32_t UB_IDX>
static __aicore__ __attribute__((always_inline)) inline void BuildIdxD8Vadds(
    uint32_t K, uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    PeoSeedIdxD8Row0<UB_IDX>(D);
    __ubuf__ int32_t* dst = PeoUb<int32_t, UB_IDX>();
    PeoExpandIdxRadix4(dst, P, D, S);
    PeoExpandIdxRadix4(dst, K, P * D, L);
}

static __aicore__ __attribute__((always_inline)) inline void PeoIotaVaddsRange(
    __ubuf__ int32_t* dst, uint32_t lim, uint32_t start_off, uint32_t step) {
    for (uint32_t off = start_off; off < lim; off += step) {
        uint32_t take = lim - off;
        if (take > step) {
            take = step;
        }
        vadds(dst + off, dst, static_cast<int32_t>(off), static_cast<uint8_t>(take >> 6), 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <uint32_t DST_OFF>
static __aicore__ __attribute__((always_inline)) inline void BuildIotaVadds(uint32_t padN) {
    __ubuf__ uint64_t* p64 = PeoUb<uint64_t, DST_OFF>();
    p64[0] = 0ULL  | (1ULL  << 32);
    p64[1] = 2ULL  | (3ULL  << 32);
    p64[2] = 4ULL  | (5ULL  << 32);
    p64[3] = 6ULL  | (7ULL  << 32);
    p64[4] = 8ULL  | (9ULL  << 32);
    p64[5] = 10ULL | (11ULL << 32);
    p64[6] = 12ULL | (13ULL << 32);
    p64[7] = 14ULL | (15ULL << 32);
    set_flag(PIPE_S, PIPE_V, EVENT_ID5);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID5);

    __ubuf__ int32_t* dst = PeoUb<int32_t, DST_OFF>();
    set_vector_mask(0ULL, 0xFFFFULL);
    vadds(dst + 16u, dst, 16, 1, 1, 1, 8, 8);
    vadds(dst + 32u, dst, 32, 1, 1, 1, 8, 8);
    vadds(dst + 48u, dst, 48, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (padN <= 64u) {
        return;
    }
    set_vector_mask(0ULL, ~0ULL);
    PeoIotaVaddsRange(dst, (padN < 512u) ? padN : 512u, 64u, 64u);
    if (padN <= 512u) {
        return;
    }
    PeoIotaVaddsRange(dst, (padN < 4096u) ? padN : 4096u, 512u, 512u);
    if (padN <= 4096u) {
        return;
    }
    PeoIotaVaddsRange(dst, padN, 4096u, 4096u);
}

template <uint32_t UB_TMP, uint32_t UB_OUT>
static __aicore__ __attribute__((always_inline)) inline void PeoIdxDivFloorF32(
    __ubuf__ float* src, float inv_div, uint8_t reps) {
    vmuls(PeoUb<float, UB_TMP>(), src, inv_div, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32z(PeoUb<int32_t, UB_OUT>(), PeoUb<float, UB_TMP>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_s322f32r(PeoUb<float, UB_OUT>(), PeoUb<int32_t, UB_OUT>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

template <uint32_t UB_IDX, uint32_t T0_OFF, uint32_t T1_OFF>
static __aicore__ __attribute__((always_inline)) inline void BuildIdxGeneralPipeV(
    uint32_t K, uint32_t L, uint32_t P, uint32_t D, uint32_t S, float invPD, float invD) {
    uint32_t PD = P * D;
    uint32_t padN = (K * PD + 63u) & ~63u;
    if ((D & 7u) == 0u) {
        BuildIdxD8Vadds<UB_IDX>(K, L, P, D, S);
        return;
    }

    BuildIotaVadds<T0_OFF>(padN);
    uint8_t reps = static_cast<uint8_t>(padN >> 6);
    set_vector_mask(0ULL, ~0ULL);
    vconv_s322f32r(PeoUb<float, T1_OFF>(), PeoUb<int32_t, T0_OFF>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);

    if (K > 1u) {
        PeoIdxDivFloorF32<UB_IDX, T0_OFF>(PeoUb<float, T1_OFF>(), invPD, reps);
        vmuls(PeoUb<float, UB_IDX>(), PeoUb<float, T0_OFF>(), -U32ToF32(PD), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(PeoUb<float, T1_OFF>(), PeoUb<float, T1_OFF>(), PeoUb<float, UB_IDX>(), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    PeoIdxDivFloorF32<UB_IDX, UB_IDX>(PeoUb<float, T1_OFF>(), invD, reps);
    float diff_sd = static_cast<float>(static_cast<int32_t>(S) - static_cast<int32_t>(D));
    vmuls(PeoUb<float, UB_IDX>(), PeoUb<float, UB_IDX>(), diff_sd, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(PeoUb<float, T1_OFF>(), PeoUb<float, T1_OFF>(), PeoUb<float, UB_IDX>(), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    if (K > 1u) {
        vmuls(PeoUb<float, T0_OFF>(), PeoUb<float, T0_OFF>(), U32ToF32(L), reps, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(PeoUb<float, T1_OFF>(), PeoUb<float, T1_OFF>(), PeoUb<float, T0_OFF>(), reps, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }

    vconv_f322s32r(PeoUb<int32_t, T0_OFF>(), PeoUb<float, T1_OFF>(), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vshl(PeoUb<uint32_t, UB_IDX>(), PeoUb<uint32_t, T0_OFF>(), 2u, reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void PeoWriteIdxPairs(
    __ubuf__ uint64_t* idx64, uint32_t& wpos, uint32_t base_b, uint32_t D) {
    uint32_t v = base_b;
    for (uint32_t d = 0u; d < D; d += 2u, v += 8u) {
        idx64[wpos++] = static_cast<uint64_t>(v) | (static_cast<uint64_t>(v + 4u) << 32);
    }
}

static __aicore__ __attribute__((always_inline)) inline void PeoWriteIdxSingles(
    __ubuf__ uint32_t* idx, uint32_t& pos, uint32_t base_b, uint32_t D) {
    uint32_t v = base_b;
    for (uint32_t d = 0u; d < D; ++d, v += 4u) {
        idx[pos++] = v;
    }
}

template <uint32_t UB_IDX>
static __aicore__ __attribute__((always_inline)) inline void PeoFillTinyRowIdx(
    uint32_t P, uint32_t D, uint32_t S) {
    uint32_t s4 = S << 2;
    uint32_t p_base = 0u;
    if ((D & 1u) == 0u) {
        __ubuf__ uint64_t* idx64 = PeoUb<uint64_t, UB_IDX>();
        uint32_t wpos = 0u;
        for (uint32_t p = 0u; p < P; ++p, p_base += s4) {
            PeoWriteIdxPairs(idx64, wpos, p_base, D);
        }
    } else {
        __ubuf__ uint32_t* idx = PeoUb<uint32_t, UB_IDX>();
        uint32_t pos = 0u;
        for (uint32_t p = 0u; p < P; ++p, p_base += s4) {
            PeoWriteIdxSingles(idx, pos, p_base, D);
        }
    }
}

template <uint32_t UB_IDX>
static __aicore__ __attribute__((always_inline)) inline void PeoFillMicroIdxEven(
    uint32_t R, uint32_t l4, uint32_t P, uint32_t D, uint32_t s4) {
    __ubuf__ uint64_t* idx64 = PeoUb<uint64_t, UB_IDX>();
    uint32_t wpos = 0u;
    uint32_t rbase = 0u;
    for (uint32_t r = 0u; r < R; ++r, rbase += l4) {
        uint32_t pbase = rbase;
        for (uint32_t p = 0u; p < P; ++p, pbase += s4) {
            PeoWriteIdxPairs(idx64, wpos, pbase, D);
        }
    }
}

template <uint32_t UB_IDX>
static __aicore__ __attribute__((always_inline)) inline void PeoFillMicroIdxOdd(
    uint32_t R, uint32_t l4, uint32_t P, uint32_t D, uint32_t s4) {
    __ubuf__ uint32_t* idx = PeoUb<uint32_t, UB_IDX>();
    uint32_t pos = 0u;
    uint32_t rbase = 0u;
    for (uint32_t r = 0u; r < R; ++r, rbase += l4) {
        uint32_t pbase = rbase;
        for (uint32_t p = 0u; p < P; ++p, pbase += s4) {
            PeoWriteIdxSingles(idx, pos, pbase, D);
        }
    }
}

template <uint32_t UB_IDX>
static __aicore__ __attribute__((always_inline)) inline void PeoFillTinyMicroIdx(
    uint32_t R, uint32_t L, uint32_t P, uint32_t D, uint32_t S) {
    uint32_t l4 = L << 2;
    uint32_t s4 = S << 2;
    if ((D & 1u) == 0u) {
        PeoFillMicroIdxEven<UB_IDX>(R, l4, P, D, s4);
    } else {
        PeoFillMicroIdxOdd<UB_IDX>(R, l4, P, D, s4);
    }
}

#endif  // !defined(__DAV_C220_CUBE__)

}  // namespace patch_v3
