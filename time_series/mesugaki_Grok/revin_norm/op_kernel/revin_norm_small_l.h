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

namespace small_l_ub {
constexpr uint32_t UB_X = 0x00000u;
constexpr uint32_t UB_CLN = 0x04100u;
constexpr uint32_t UB_CNTL = 0x08200u;
constexpr uint32_t UB_SUM = 0x0C300u;
constexpr uint32_t UB_CNT = 0x0D400u;
constexpr uint32_t UB_MU = 0x0E500u;
constexpr uint32_t UB_VAR = 0x0F600u;
constexpr uint32_t UB_SD = 0x10700u;
constexpr uint32_t UB_INV = 0x11800u;
constexpr uint32_t UB_DEN = 0x12900u;
constexpr uint32_t UB_ICNT = 0x13A00u;
constexpr uint32_t UB_ONE = 0x14B00u;
constexpr uint32_t UB_ZERO = 0x14C00u;
constexpr uint32_t UB_NAN = 0x14D00u;
constexpr uint32_t UB_G = 0x14E00u;
constexpr uint32_t UB_B = 0x14F00u;
constexpr uint32_t UB_CMP = 0x15000u;
constexpr uint32_t UB_CMPZ = 0x15100u;
constexpr uint32_t UB_MK = 0x15200u;
constexpr uint32_t UB_MKZ = 0x15400u;
}  // namespace small_l_ub

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvSmallLInitConst(
    GM_ADDR gamma, GM_ADDR beta, uint32_t C) {
    using namespace small_l_ub;
    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_ZERO>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, UB_NAN>(), 0x7FC00000u, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, UB_CMP>(), UB_MK, 1, 1, 1, 8, 0);
    vector_dup(RvUb<uint32_t, UB_CMPZ>(), UB_MKZ, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    if constexpr (AFF) {
        RvLoadF32(UB_G, reinterpret_cast<__gm__ float*>(gamma), C);
        RvLoadF32(UB_B, reinterpret_cast<__gm__ float*>(beta), C);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    } else {
        (void)gamma;
        (void)beta;
        (void)C;
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvSmallLComputeMean(
    uint8_t uRows, uint8_t uNb, uint32_t L, uint8_t lStride) {
    using namespace small_l_ub;
    vcmpv_eq(RvUb<uint8_t, UB_MK>(), RvUb<float, UB_X>(), RvUb<float, UB_X>(), uRows, 1, 1, 1, 8, 8, 8);
    set_cmpmask(RvUb<uint32_t, UB_CMP>());
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_CLN>(), RvUb<float, UB_X>(), RvUb<float, UB_ZERO>(), uRows, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    vsel(RvUb<float, UB_CNTL>(), RvUb<float, UB_ONE>(), RvUb<float, UB_ZERO>(), uRows, 1, 1, 1, 8, 0, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);

    vadds(RvUb<float, UB_SUM>(), RvUb<float, UB_CLN>(), 0.0f, uNb, 1, 1, 8, lStride);
    vadds(RvUb<float, UB_CNT>(), RvUb<float, UB_CNTL>(), 0.0f, uNb, 1, 1, 8, lStride);
    pipe_barrier(PIPE_V);
    for (uint32_t t = 1u; t < L; ++t) {
        vadd(RvUb<float, UB_SUM>(), RvUb<float, UB_SUM>(), RvUbAt<float>(UB_CLN + (t << 8)), uNb, 1, 1, 1, 8, 8, lStride);
        vadd(RvUb<float, UB_CNT>(), RvUb<float, UB_CNT>(), RvUbAt<float>(UB_CNTL + (t << 8)), uNb, 1, 1, 1, 8, 8, lStride);
        pipe_barrier(PIPE_V);
    }

    vcmpv_eq(RvUb<uint8_t, UB_MKZ>(), RvUb<float, UB_CNT>(), RvUb<float, UB_ZERO>(), uNb, 1, 1, 1, 8, 8, 0);
    set_cmpmask(RvUb<uint32_t, UB_CMPZ>());
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_DEN>(), RvUb<float, UB_ONE>(), RvUb<float, UB_CNT>(), uNb, 1, 1, 1, 8, 0, 8, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, UB_ICNT>(), RvUb<float, UB_ONE>(), RvUb<float, UB_DEN>(), uNb, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_MU>(), RvUb<float, UB_SUM>(), RvUb<float, UB_ICNT>(), uNb, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_MU>(), RvUb<float, UB_NAN>(), RvUb<float, UB_MU>(), uNb, 1, 1, 1, 8, 0, 8, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvSmallLComputeStdInv(
    uint8_t uRows, uint8_t uNb, uint32_t L, uint8_t lStride, float eps) {
    using namespace small_l_ub;
    for (uint32_t t = 0u; t < L; ++t) {
        vsub(RvUbAt<float>(UB_X + (t << 8)), RvUbAt<float>(UB_X + (t << 8)),
             RvUb<float, UB_MU>(), uNb, 1, 1, 1, lStride, lStride, 8);
    }
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_CLN>(), RvUb<float, UB_X>(), RvUb<float, UB_X>(), uRows, 1, 1, 1, 8, 8, 8);
    set_cmpmask(RvUb<uint32_t, UB_CMP>());
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_CLN>(), RvUb<float, UB_CLN>(), RvUb<float, UB_ZERO>(), uRows, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);

    vadds(RvUb<float, UB_SUM>(), RvUb<float, UB_CLN>(), 0.0f, uNb, 1, 1, 8, lStride);
    pipe_barrier(PIPE_V);
    for (uint32_t t = 1u; t < L; ++t) {
        vadd(RvUb<float, UB_SUM>(), RvUb<float, UB_SUM>(), RvUbAt<float>(UB_CLN + (t << 8)), uNb, 1, 1, 1, 8, 8, lStride);
        pipe_barrier(PIPE_V);
    }
    vmul(RvUb<float, UB_VAR>(), RvUb<float, UB_SUM>(), RvUb<float, UB_ICNT>(), uNb, 1, 1, 1, 8, 8, 8);
    set_cmpmask(RvUb<uint32_t, UB_CMPZ>());
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_VAR>(), RvUb<float, UB_NAN>(), RvUb<float, UB_VAR>(), uNb, 1, 1, 1, 8, 0, 8, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vsqrt(RvUb<float, UB_SD>(), RvUb<float, UB_VAR>(), uNb, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(RvUb<float, UB_DEN>(), RvUb<float, UB_SD>(), eps, uNb, 1, 1, 8, 8);
    vcmpv_eq(RvUb<uint8_t, UB_MKZ>(), RvUb<float, UB_SD>(), RvUb<float, UB_ZERO>(), uNb, 1, 1, 1, 8, 8, 0);
    set_cmpmask(RvUb<uint32_t, UB_CMPZ>());
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, UB_INV>(), RvUb<float, UB_ONE>(), RvUb<float, UB_DEN>(), uNb, 1, 1, 1, 8, 0, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_INV>(), RvUb<float, UB_ZERO>(), RvUb<float, UB_INV>(), uNb, 1, 1, 1, 8, 0, 8, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvSmallLNormStore(
    __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm, uint64_t bIdx, uint64_t lc,
    uint32_t L, uint32_t C, uint32_t nRows, uint8_t uRows, uint8_t uNb,
    uint8_t lStride, uint32_t cBytes, uint32_t dstGap) {
    using namespace small_l_ub;
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    if constexpr (AFF) {
        vmul(RvUb<float, UB_INV>(), RvUb<float, UB_INV>(), RvUb<float, UB_G>(), uNb, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }
    for (uint32_t t = 0u; t < L; ++t) {
        vmul(RvUbAt<float>(UB_X + (t << 8)), RvUbAt<float>(UB_X + (t << 8)),
             RvUb<float, UB_INV>(), uNb, 1, 1, 1, lStride, lStride, 8);
    }
    pipe_barrier(PIPE_V);
    if constexpr (AFF) {
        vadd(RvUb<float, UB_X>(), RvUb<float, UB_X>(), RvUb<float, UB_B>(), uRows, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm_align_b32(mGm + bIdx * C, RvUb<float, UB_MU>(), 0, uNb, cBytes, 0, 0, static_cast<uint16_t>(dstGap), 0);
    copy_ubuf_to_gm_align_b32(sGm + bIdx * C, RvUb<float, UB_SD>(), 0, uNb, cBytes, 0, 0, static_cast<uint16_t>(dstGap), 0);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm_align_b32(yGm + bIdx * lc, RvUb<float, UB_X>(), 0, static_cast<uint16_t>(nRows),
                              cBytes, 0, 0, static_cast<uint16_t>(dstGap), 0);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvSmallLRunTile(
    __gm__ float* xGm, __gm__ float* yGm, __gm__ float* mGm, __gm__ float* sGm,
    uint64_t bIdx, uint64_t lc, uint32_t nb, uint32_t L, uint32_t C,
    uint8_t lStride, uint32_t cBytes, uint32_t dstGap, float eps) {
    using namespace small_l_ub;
    uint32_t nRows = nb * L;
    uint8_t uRows = static_cast<uint8_t>(nRows);
    uint8_t uNb = static_cast<uint8_t>(nb);
    copy_gm_to_ubuf_align_b32(RvUb<float, UB_X>(), xGm + bIdx * lc, 0,
                              static_cast<uint16_t>(nRows), cBytes, 0, 0, 0, static_cast<uint16_t>(dstGap));
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    RvSmallLComputeMean(uRows, uNb, L, lStride);
    RvSmallLComputeStdInv(uRows, uNb, L, lStride, eps);
    RvSmallLNormStore<AFF>(yGm, mGm, sGm, bIdx, lc, L, C, nRows, uRows, uNb, lStride, cBytes, dstGap);
}

template <bool AFF>
__aicore__ inline void RunSmallLRaw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                    GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps,
                                    uint32_t cacheMode) {
    RvResetMask();
    x = RvAlterReadNC(x, cacheMode);
    y = RvAlterWriteNC(y, cacheMode);

    uint32_t B = static_cast<uint32_t>(blc >> 32);
    uint32_t L = static_cast<uint32_t>((blc >> 16) & 0xFFFFu);
    uint32_t C = static_cast<uint32_t>(blc & 0xFFFFu);
    uint32_t bStart = 0u, myB = 0u;
    if (!RvSplitBatchRange(B, bStart, myB)) {
        return;
    }

    uint32_t btMax = (L > 0u) ? (64u / L) : 1u;
    if (btMax < 1u) btMax = 1u;
    if (btMax > 16u) btMax = 16u;
    uint32_t cBytes = C << 2;
    uint32_t dstGap = 8u - ((C + 7u) >> 3);
    RvSmallLInitConst<AFF>(gamma, beta, C);

    __gm__ float* xGm = reinterpret_cast<__gm__ float*>(x);
    __gm__ float* yGm = reinterpret_cast<__gm__ float*>(y);
    __gm__ float* mGm = reinterpret_cast<__gm__ float*>(mean);
    __gm__ float* sGm = reinterpret_cast<__gm__ float*>(sdout);
    uint64_t lc = static_cast<uint64_t>(L) * C;
    uint8_t lStride = static_cast<uint8_t>(L << 3);

    for (uint32_t bOff = 0u; bOff < myB; bOff += btMax) {
        uint32_t nb = (myB - bOff > btMax) ? btMax : (myB - bOff);
        if (bOff > 0u) {
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
        }
        RvSmallLRunTile<AFF>(xGm, yGm, mGm, sGm, static_cast<uint64_t>(bStart + bOff),
                             lc, nb, L, C, lStride, cBytes, dstGap, eps);
    }
}

}  // namespace revin_v9
