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

#include "revin_norm_common.h"

namespace revin_v9 {

struct RvTinyDmaLayout {
    uint32_t x, cln, cntl, y, sum, cnt, mu, var, sd, inv, den, one, zero, g, b, mupk, sdpk, pmask, cmp, mask;
};

static constexpr RvTinyDmaLayout TINY_L2_LO = {
    0x0000u, 0x0300u, 0x0600u, 0x0900u, 0x0C00u, 0x0D00u, 0x0E00u, 0x0F00u,
    0x1000u, 0x1100u, 0x1200u, 0x1300u, 0x1400u, 0x1500u, 0x1600u, 0x1700u,
    0x1800u, 0x1900u, 0x1A00u, 0x1B00u
};

static constexpr RvTinyDmaLayout TINY_L34_LO = {
    0x0000u, 0x0500u, 0x0A00u, 0x0F00u, 0x1400u, 0x1500u, 0x1800u, 0x1900u,
    0x1A00u, 0x1B00u, 0x1C00u, 0x1D00u, 0x1E00u, 0x1F00u, 0x2000u, 0x2100u,
    0x2200u, 0x2300u, 0x2400u, 0x2500u
};

static constexpr RvTinyDmaLayout TINY_PACK_LO = {
    0x0000u, 0x1100u, 0x2200u, 0x3300u, 0x4400u, 0x4500u, 0x4600u, 0x4700u,
    0x4800u, 0x4900u, 0x4A00u, 0x4B00u, 0x4C00u, 0x4D00u, 0x4E00u, 0x4F00u,
    0x5000u, 0x5100u, 0x5200u, 0x5300u
};

__aicore__ inline void RunTinyL2Scalar1Raw(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR sdout, float eps) {
    constexpr uint32_t UB_X = 0x0000u;
    constexpr uint32_t UB_Y = 0x0100u;
    constexpr uint32_t UB_MU = 0x0200u;
    constexpr uint32_t UB_SD = 0x0300u;
    RvLoadF32(UB_X, reinterpret_cast<__gm__ float*>(x), 2u);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    __ubuf__ float* xp = RvUb<float, UB_X>();
    __ubuf__ float* yp = RvUb<float, UB_Y>();
    __ubuf__ float* mp = RvUb<float, UB_MU>();
    __ubuf__ float* sp = RvUb<float, UB_SD>();
    float v0 = xp[0], v1 = xp[1];
    bool ok0 = (v0 == v0);
    bool ok1 = (v1 == v1);
    if (__builtin_expect(ok0 && ok1, 1)) {
        float mu = (v0 + v1) * 0.5f;
        float d0 = v0 - mu, d1 = v1 - mu;
        float a0 = d0 >= 0.0f ? d0 : -d0;
        float a1 = d1 >= 0.0f ? d1 : -d1;
        float sd = 0.5f * (a0 + a1);
        float inv = (sd == 0.0f) ? 0.0f : (1.0f / (sd + eps));
        mp[0] = mu; sp[0] = sd; yp[0] = d0 * inv; yp[1] = d1 * inv;
    } else if (ok0) {
        mp[0] = v0; sp[0] = 0.0f; yp[0] = 0.0f; yp[1] = v1;
    } else if (ok1) {
        mp[0] = v1; sp[0] = 0.0f; yp[0] = v0; yp[1] = 0.0f;
    } else {
        mp[0] = v0; sp[0] = v0; yp[0] = v0; yp[1] = v1;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
    RvStoreF32(reinterpret_cast<__gm__ float*>(y), UB_Y, 2u);
    RvStoreF32(reinterpret_cast<__gm__ float*>(mean), UB_MU, 1u);
    RvStoreF32(reinterpret_cast<__gm__ float*>(sdout), UB_SD, 1u);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvTinyDmaLoadAndClean(
    const RvTinyDmaLayout& lo, GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, uint32_t nRows, uint32_t C, uint8_t reps) {
    uint32_t cBytes = C << 2;
    copy_gm_to_ubuf_align_b32(RvUbAt<float>(lo.x), reinterpret_cast<__gm__ float*>(x),
                              0, static_cast<uint16_t>(nRows), cBytes, 0, 0, 0, 0);
    if constexpr (AFF) {
        copy_gm_to_ubuf_align_b32(RvUbAt<float>(lo.g), reinterpret_cast<__gm__ float*>(gamma), 0, 1, cBytes, 0, 0, 0, 0);
        copy_gm_to_ubuf_align_b32(RvUbAt<float>(lo.b), reinterpret_cast<__gm__ float*>(beta), 0, 1, cBytes, 0, 0, 0, 0);
    } else {
        (void)gamma;
        (void)beta;
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    uint32_t pat32 = ((1u << C) - 1u) * 0x01010101u;
    vector_dup(RvUbAt<float>(lo.one), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUbAt<float>(lo.zero), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUbAt<uint32_t>(lo.cmp), lo.mask, 1, 1, 1, 8, 0);
    vector_dup(RvUbAt<uint32_t>(lo.pmask), pat32, 1, 1, 1, 8, 8);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    set_cmpmask(RvUbAt<uint32_t>(lo.cmp));
    vcmpv_eq(RvUbAt<uint8_t>(lo.mask), RvUbAt<float>(lo.x), RvUbAt<float>(lo.x), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUbAt<float>(lo.cln), RvUbAt<float>(lo.x), RvUbAt<float>(lo.zero), reps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    vsel(RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.one), RvUbAt<float>(lo.zero), reps, 1, 1, 1, 8, 0, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
}

template <bool AFF, bool BARRIER_BEFORE_AFF>
static __aicore__ __attribute__((always_inline)) inline void RvTinyDmaStoreStatsPrepAff(
    const RvTinyDmaLayout& lo, GM_ADDR mean, GM_ADDR sdout, uint32_t B, uint32_t bc) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(B << 3));
    vreducev2(RvUbAt<uint32_t>(lo.mupk), RvUbAt<uint32_t>(lo.mu), RvUbAt<uint32_t>(lo.pmask), 1, 1, 0, 8, 0);
    vreducev2(RvUbAt<uint32_t>(lo.sdpk), RvUbAt<uint32_t>(lo.sd), RvUbAt<uint32_t>(lo.pmask), 1, 1, 0, 8, 0);
    RvResetMask();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    RvStoreF32(reinterpret_cast<__gm__ float*>(mean), lo.mupk, bc);
    RvStoreF32(reinterpret_cast<__gm__ float*>(sdout), lo.sdpk, bc);
    if constexpr (BARRIER_BEFORE_AFF) {
        pipe_barrier(PIPE_V);
    }
    if constexpr (AFF) {
        vmul(RvUbAt<float>(lo.inv), RvUbAt<float>(lo.inv), RvUbAt<float>(lo.g), 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvTinyDmaFinishStoreY(
    const RvTinyDmaLayout& lo, GM_ADDR y, uint32_t nRows, uint32_t C, uint8_t reps) {
    if constexpr (AFF) {
        vadd(RvUbAt<float>(lo.x), RvUbAt<float>(lo.x), RvUbAt<float>(lo.b), reps, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(nRows << 3));
    vreducev2(RvUbAt<uint32_t>(lo.y), RvUbAt<uint32_t>(lo.x), RvUbAt<uint32_t>(lo.pmask), 1, 1, 0, 8, 0);
    RvResetMask();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RvStoreF32(reinterpret_cast<__gm__ float*>(y), lo.y, nRows * C);
}

static __aicore__ __attribute__((always_inline)) inline void RvTinyL2ComputeSdInv(uint8_t reps, float eps) {
    const RvTinyDmaLayout& lo = TINY_L2_LO;
    vabs(RvUbAt<float>(lo.cln), RvUbAt<float>(lo.x), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.zero), reps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vadd(RvUbAt<float>(lo.sum), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln + 32u), 1, 1, 2, 2, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(RvUbAt<float>(lo.sd), RvUbAt<float>(lo.sum), 0.5f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(RvUbAt<float>(lo.sd), RvUbAt<float>(lo.sd), RvUbAt<float>(lo.var), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vadds(RvUbAt<float>(lo.den), RvUbAt<float>(lo.sd), eps, 1, 1, 1, 8, 8);
    vcmp_eq(RvUbAt<float>(lo.sd), RvUbAt<float>(lo.zero), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    if (__builtin_expect(eps <= 0.0f, 0)) {
        vsel(RvUbAt<float>(lo.den), RvUbAt<float>(lo.one), RvUbAt<float>(lo.den), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
        pipe_barrier(PIPE_V);
    }
    vdiv(RvUbAt<float>(lo.inv), RvUbAt<float>(lo.one), RvUbAt<float>(lo.den), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUbAt<float>(lo.inv), RvUbAt<float>(lo.zero), RvUbAt<float>(lo.inv), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
}

template <bool AFF>
__aicore__ inline void RunTinyL2DmaRaw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                       GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    RvResetMask();
    uint32_t B = static_cast<uint32_t>(blc >> 32);
    uint32_t C = static_cast<uint32_t>(blc & 0xFFFFu);
    uint32_t nRows = B << 1;
    uint32_t bc = B * C;
    uint8_t reps = static_cast<uint8_t>((nRows + 7u) >> 3);
    const RvTinyDmaLayout& lo = TINY_L2_LO;

    RvTinyDmaLoadAndClean<AFF>(lo, x, gamma, beta, nRows, C, reps);
    vadd(RvUbAt<float>(lo.sum), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln + 32u), 1, 1, 2, 2, 8, 8, 8);
    vadd(RvUbAt<float>(lo.cnt), RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.cntl + 32u), 1, 1, 2, 2, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vdiv(RvUbAt<float>(lo.mu), RvUbAt<float>(lo.sum), RvUbAt<float>(lo.cnt), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vsub(RvUbAt<float>(lo.x), RvUbAt<float>(lo.x), RvUbAt<float>(lo.mu), 1, 2, 2, 1, 8, 8, 8);
    vsub(RvUbAt<float>(lo.x + 32u), RvUbAt<float>(lo.x + 32u), RvUbAt<float>(lo.mu), 1, 2, 2, 1, 8, 8, 8);
    vsub(RvUbAt<float>(lo.var), RvUbAt<float>(lo.mu), RvUbAt<float>(lo.mu), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    RvTinyL2ComputeSdInv(reps, eps);
    RvTinyDmaStoreStatsPrepAff<AFF, true>(lo, mean, sdout, B, bc);
    vmul(RvUbAt<float>(lo.x), RvUbAt<float>(lo.x), RvUbAt<float>(lo.inv), 1, 2, 2, 1, 8, 8, 8);
    vmul(RvUbAt<float>(lo.x + 32u), RvUbAt<float>(lo.x + 32u), RvUbAt<float>(lo.inv), 1, 2, 2, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RvTinyDmaFinishStoreY<AFF>(lo, y, nRows, C, reps);
}

static __aicore__ __attribute__((always_inline)) inline void RvTinyL34ReduceSum(
    uint32_t L, bool withCnt) {
    const RvTinyDmaLayout& lo = TINY_L34_LO;
    constexpr uint32_t UB_T0 = 0x1600u;
    constexpr uint32_t UB_T1 = 0x1700u;
    if (L == 3u) {
        vadd(RvUbAt<float>(lo.sum), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln + 32u), 1, 1, 3, 3, 8, 8, 8);
        if (withCnt) {
            vadd(RvUbAt<float>(lo.cnt), RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.cntl + 32u), 1, 1, 3, 3, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        vadd(RvUbAt<float>(lo.sum), RvUbAt<float>(lo.sum), RvUbAt<float>(lo.cln + 64u), 1, 1, 1, 3, 8, 8, 8);
        if (withCnt) {
            vadd(RvUbAt<float>(lo.cnt), RvUbAt<float>(lo.cnt), RvUbAt<float>(lo.cntl + 64u), 1, 1, 1, 3, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        return;
    }
    vadd(RvUbAt<float>(lo.sum), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln + 32u), 1, 1, 4, 4, 8, 8, 8);
    vadd(RvUb<float, UB_T0>(), RvUbAt<float>(lo.cln + 64u), RvUbAt<float>(lo.cln + 96u), 1, 1, 4, 4, 8, 8, 8);
    if (withCnt) {
        vadd(RvUbAt<float>(lo.cnt), RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.cntl + 32u), 1, 1, 4, 4, 8, 8, 8);
        vadd(RvUb<float, UB_T1>(), RvUbAt<float>(lo.cntl + 64u), RvUbAt<float>(lo.cntl + 96u), 1, 1, 4, 4, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vadd(RvUbAt<float>(lo.sum), RvUbAt<float>(lo.sum), RvUb<float, UB_T0>(), 1, 1, 1, 1, 8, 8, 8);
    if (withCnt) {
        vadd(RvUbAt<float>(lo.cnt), RvUbAt<float>(lo.cnt), RvUb<float, UB_T1>(), 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

template <bool AFF>
__aicore__ inline void RunTinyL34DmaRaw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                        GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    RvResetMask();
    uint32_t B = static_cast<uint32_t>(blc >> 32);
    uint32_t L = static_cast<uint32_t>((blc >> 16) & 0xFFFFu);
    uint32_t C = static_cast<uint32_t>(blc & 0xFFFFu);
    uint32_t nRows = B * L;
    uint32_t bc = B * C;
    uint8_t reps = static_cast<uint8_t>((nRows + 7u) >> 3);
    uint8_t uL = static_cast<uint8_t>(L);
    const RvTinyDmaLayout& lo = TINY_L34_LO;

    RvTinyDmaLoadAndClean<AFF>(lo, x, gamma, beta, nRows, C, reps);
    RvTinyL34ReduceSum(L, true);
    vdiv(RvUbAt<float>(lo.den), RvUbAt<float>(lo.one), RvUbAt<float>(lo.cnt), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUbAt<float>(lo.mu), RvUbAt<float>(lo.sum), RvUbAt<float>(lo.den), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vsub(RvUbAt<float>(lo.x), RvUbAt<float>(lo.x), RvUbAt<float>(lo.mu), 1, uL, uL, 1, 8, 8, 8);
    vsub(RvUbAt<float>(lo.x + 32u), RvUbAt<float>(lo.x + 32u), RvUbAt<float>(lo.mu), 1, uL, uL, 1, 8, 8, 8);
    vsub(RvUbAt<float>(lo.x + 64u), RvUbAt<float>(lo.x + 64u), RvUbAt<float>(lo.mu), 1, uL, uL, 1, 8, 8, 8);
    if (L == 4u) {
        vsub(RvUbAt<float>(lo.x + 96u), RvUbAt<float>(lo.x + 96u), RvUbAt<float>(lo.mu), 1, 4, 4, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vmul(RvUbAt<float>(lo.cln), RvUbAt<float>(lo.x), RvUbAt<float>(lo.x), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.zero), reps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);

    RvTinyL34ReduceSum(L, false);
    vmul(RvUbAt<float>(lo.var), RvUbAt<float>(lo.sum), RvUbAt<float>(lo.den), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RvComputeSdInv64(lo.sd, lo.inv, lo.var, lo.den, lo.one, lo.zero, eps);
    RvTinyDmaStoreStatsPrepAff<AFF, false>(lo, mean, sdout, B, bc);

    vmul(RvUbAt<float>(lo.x), RvUbAt<float>(lo.x), RvUbAt<float>(lo.inv), 1, uL, uL, 1, 8, 8, 8);
    vmul(RvUbAt<float>(lo.x + 32u), RvUbAt<float>(lo.x + 32u), RvUbAt<float>(lo.inv), 1, uL, uL, 1, 8, 8, 8);
    vmul(RvUbAt<float>(lo.x + 64u), RvUbAt<float>(lo.x + 64u), RvUbAt<float>(lo.inv), 1, uL, uL, 1, 8, 8, 8);
    if (L == 4u) {
        vmul(RvUbAt<float>(lo.x + 96u), RvUbAt<float>(lo.x + 96u), RvUbAt<float>(lo.inv), 1, 4, 4, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    RvTinyDmaFinishStoreY<AFF>(lo, y, nRows, C, reps);
}

static __aicore__ __attribute__((always_inline)) inline void RvTinyPackFold(
    uint8_t uB, uint8_t uL, bool gt8, uint64_t mHi, uint64_t m4, bool withCnt) {
    const RvTinyDmaLayout& lo = TINY_PACK_LO;
    if (gt8) {
        set_vector_mask(0ULL, mHi);
        vadd(RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln + 256u), uB, 1, 1, 1, uL, uL, uL);
        if (withCnt) {
            vadd(RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.cntl + 256u), uB, 1, 1, 1, uL, uL, uL);
        }
        pipe_barrier(PIPE_V);
    }
    set_vector_mask(0ULL, m4);
    vadd(RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln + 128u), uB, 1, 1, 1, uL, uL, uL);
    if (withCnt) {
        vadd(RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.cntl + 128u), uB, 1, 1, 1, uL, uL, uL);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vadd(RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln + 64u), uB, 1, 1, 1, uL, uL, uL);
    if (withCnt) {
        vadd(RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.cntl + 64u), uB, 1, 1, 1, uL, uL, uL);
    }
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFULL);
    vadd(RvUbAt<float>(lo.sum), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln + 32u), uB, 1, 1, 1, 1, uL, uL);
    if (withCnt) {
        vadd(RvUbAt<float>(lo.cnt), RvUbAt<float>(lo.cntl), RvUbAt<float>(lo.cntl + 32u), uB, 1, 1, 1, 1, uL, uL);
    }
    RvResetMask();
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvTinyPackSubAndSq(
    uint8_t uB, uint8_t uL, uint8_t reps, bool gt8, uint64_t mLo, uint64_t mHi) {
    const RvTinyDmaLayout& lo = TINY_PACK_LO;
    set_vector_mask(0ULL, mLo);
    vsub(RvUbAt<float>(lo.x), RvUbAt<float>(lo.x), RvUbAt<float>(lo.mu), uB, 1, 1, 0, uL, uL, 1);
    if (gt8) {
        set_vector_mask(0ULL, mHi);
        vsub(RvUbAt<float>(lo.x + 256u), RvUbAt<float>(lo.x + 256u), RvUbAt<float>(lo.mu), uB, 1, 1, 0, uL, uL, 1);
    }
    RvResetMask();
    pipe_barrier(PIPE_V);
    vmul(RvUbAt<float>(lo.cln), RvUbAt<float>(lo.x), RvUbAt<float>(lo.x), reps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUbAt<float>(lo.cln), RvUbAt<float>(lo.cln), RvUbAt<float>(lo.zero), reps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
}

template <bool AFF>
__aicore__ inline void RunTinyDmaPackRaw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                         GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    RvResetMask();
    uint32_t B = static_cast<uint32_t>(blc >> 32);
    uint32_t L = static_cast<uint32_t>((blc >> 16) & 0xFFFFu);
    uint32_t C = static_cast<uint32_t>(blc & 0xFFFFu);
    uint32_t nRows = B * L;
    uint32_t bc = B * C;
    uint8_t uB = static_cast<uint8_t>(B);
    uint8_t uL = static_cast<uint8_t>(L);
    uint8_t reps = static_cast<uint8_t>((nRows + 7u) >> 3);
    bool gt8 = (L > 8u);
    uint64_t mLo = (L >= 8u) ? static_cast<uint64_t>(-1) : ((1ULL << (L << 3)) - 1ULL);
    uint64_t mHi = gt8 ? ((L == 16u) ? static_cast<uint64_t>(-1) : ((1ULL << ((L - 8u) << 3)) - 1ULL)) : 0ULL;
    uint64_t m4 = gt8 ? 0xFFFFFFFFULL : ((1ULL << ((L - 4u) << 3)) - 1ULL);
    const RvTinyDmaLayout& lo = TINY_PACK_LO;

    RvTinyDmaLoadAndClean<AFF>(lo, x, gamma, beta, nRows, C, reps);
    RvTinyPackFold(uB, uL, gt8, mHi, m4, true);
    vdiv(RvUbAt<float>(lo.den), RvUbAt<float>(lo.one), RvUbAt<float>(lo.cnt), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUbAt<float>(lo.mu), RvUbAt<float>(lo.sum), RvUbAt<float>(lo.den), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    RvTinyPackSubAndSq(uB, uL, reps, gt8, mLo, mHi);
    RvTinyPackFold(uB, uL, gt8, mHi, m4, false);
    vmul(RvUbAt<float>(lo.var), RvUbAt<float>(lo.sum), RvUbAt<float>(lo.den), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RvComputeSdInv64(lo.sd, lo.inv, lo.var, lo.den, lo.one, lo.zero, eps);
    RvTinyDmaStoreStatsPrepAff<AFF, false>(lo, mean, sdout, B, bc);

    set_vector_mask(0ULL, mLo);
    vmul(RvUbAt<float>(lo.x), RvUbAt<float>(lo.x), RvUbAt<float>(lo.inv), uB, 1, 1, 0, uL, uL, 1);
    if (gt8) {
        set_vector_mask(0ULL, mHi);
        vmul(RvUbAt<float>(lo.x + 256u), RvUbAt<float>(lo.x + 256u), RvUbAt<float>(lo.inv), uB, 1, 1, 0, uL, uL, 1);
    }
    RvResetMask();
    pipe_barrier(PIPE_V);
    RvTinyDmaFinishStoreY<AFF>(lo, y, nRows, C, reps);
}

}  // namespace revin_v9
