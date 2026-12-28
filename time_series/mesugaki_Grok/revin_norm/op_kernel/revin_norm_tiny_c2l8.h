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

namespace tiny_c2l8_ub {
constexpr uint32_t UB_X = 0x0000u;
constexpr uint32_t UB_Y = 0x0300u;
constexpr uint32_t UB_C = 0x0600u;
constexpr uint32_t UB_CLN = 0x0900u;
constexpr uint32_t UB_CNTL = 0x0C00u;
constexpr uint32_t UB_MUB = 0x0F00u;
constexpr uint32_t UB_T0 = 0x1100u;
constexpr uint32_t UB_SUM = 0x1300u;
constexpr uint32_t UB_CNT = 0x1400u;
constexpr uint32_t UB_MU = 0x1500u;
constexpr uint32_t UB_MU8 = 0x1600u;
constexpr uint32_t UB_VAR = 0x1700u;
constexpr uint32_t UB_SD = 0x1800u;
constexpr uint32_t UB_SD8 = 0x1900u;
constexpr uint32_t UB_INV = 0x1A00u;
constexpr uint32_t UB_INV8 = 0x1B00u;
constexpr uint32_t UB_DEN = 0x1C00u;
constexpr uint32_t UB_ONE = 0x1D00u;
constexpr uint32_t UB_ZERO = 0x1E00u;
constexpr uint32_t UB_MUPK = 0x1F00u;
constexpr uint32_t UB_SDPK = 0x2000u;
constexpr uint32_t UB_MEVEN = 0x2100u;
constexpr uint32_t UB_MODD = 0x2200u;
constexpr uint32_t UB_M03 = 0x2300u;
constexpr uint32_t UB_CMP = 0x2400u;
constexpr uint32_t UB_CMPE = 0x2500u;
constexpr uint32_t UB_MASK = 0x2600u;
constexpr uint32_t UB_GB8 = 0x2700u;
constexpr uint32_t UB_BB8 = 0x2800u;
}  // namespace tiny_c2l8_ub

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvTinyC2L8LoadDeinterleave(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, uint32_t total, uint32_t chOff) {
    using namespace tiny_c2l8_ub;
    RvLoadF32(UB_X, reinterpret_cast<__gm__ float*>(x), total);
    if constexpr (AFF) {
        RvLoadF32(UB_GB8, reinterpret_cast<__gm__ float*>(gamma), 2u);
        RvLoadF32(UB_BB8, reinterpret_cast<__gm__ float*>(beta), 2u);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    } else {
        (void)gamma;
        (void)beta;
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    vector_dup(RvUb<float, UB_ONE>(), 1.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_ZERO>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, UB_MEVEN>(), 0x55555555u, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, UB_MODD>(), 0xAAAAAAAAu, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, UB_M03>(), 0x03030303u, 1, 1, 1, 8, 8);
    vector_dup(RvUb<uint32_t, UB_CMP>(), UB_MASK, 1, 1, 1, 8, 0);
    vector_dup(RvUb<uint32_t, UB_CMPE>(), UB_MEVEN, 1, 1, 1, 8, 0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(total));
    vreducev2(RvUb<uint32_t, UB_C>(), RvUb<uint32_t, UB_X>(), RvUb<uint32_t, UB_MEVEN>(), 1, 1, 0, 8, 0);
    vreducev2(RvUbAt<uint32_t>(UB_C + chOff), RvUb<uint32_t, UB_X>(), RvUb<uint32_t, UB_MODD>(), 1, 1, 0, 8, 0);
    RvResetMask();
    set_cmpmask(RvUb<uint32_t, UB_CMP>());
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvTinyC2L8ComputeStats(
    uint8_t chReps, uint8_t bReps, float eps) {
    using namespace tiny_c2l8_ub;
    vcmpv_eq(RvUb<uint8_t, UB_MASK>(), RvUb<float, UB_C>(), RvUb<float, UB_C>(), chReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_CLN>(), RvUb<float, UB_C>(), RvUb<float, UB_ZERO>(), chReps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    vsel(RvUb<float, UB_CNTL>(), RvUb<float, UB_ONE>(), RvUb<float, UB_ZERO>(), chReps, 1, 1, 1, 8, 0, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);

    vcgadd(RvUb<float, UB_SUM>(), RvUb<float, UB_CLN>(), chReps, 1, 1, 8);
    vcgadd(RvUb<float, UB_CNT>(), RvUb<float, UB_CNTL>(), chReps, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, UB_DEN>(), RvUb<float, UB_ONE>(), RvUb<float, UB_CNT>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_MU>(), RvUb<float, UB_SUM>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);

    vbrcb(RvUb<uint32_t, UB_MUB>(), RvUb<uint32_t, UB_MU>(), 1, 8, bReps);
    pipe_barrier(PIPE_V);
    vsub(RvUb<float, UB_CLN>(), RvUb<float, UB_C>(), RvUb<float, UB_MUB>(), chReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_CLN>(), RvUb<float, UB_CLN>(), RvUb<float, UB_CLN>(), chReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_CLN>(), RvUb<float, UB_CLN>(), RvUb<float, UB_ZERO>(), chReps, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);
    vcgadd(RvUb<float, UB_SUM>(), RvUb<float, UB_CLN>(), chReps, 1, 1, 8);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_VAR>(), RvUb<float, UB_SUM>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    RvComputeSdInv64(UB_SD, UB_INV, UB_VAR, UB_DEN, UB_ONE, UB_ZERO, eps);
}

template <bool AFF>
static __aicore__ __attribute__((always_inline)) inline void RvTinyC2L8NormStore(
    GM_ADDR y, GM_ADDR mean, GM_ADDR sdout, uint32_t B, uint32_t total, uint32_t bc,
    uint8_t bReps, uint32_t c1BlkOff, uint8_t totReps) {
    using namespace tiny_c2l8_ub;
    uint8_t uB = static_cast<uint8_t>(B);
    vbrcb(RvUb<uint32_t, UB_T0>(), RvUb<uint32_t, UB_SD>(), 1, 8, bReps);
    vbrcb(RvUb<uint32_t, UB_CLN>(), RvUb<uint32_t, UB_INV>(), 1, 8, bReps);
    set_cmpmask(RvUb<uint32_t, UB_CMPE>());
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_MU8>(), RvUb<float, UB_MUB>(), RvUbAt<float>(UB_MUB + c1BlkOff), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_TENSOR);
    vsel(RvUb<float, UB_SD8>(), RvUb<float, UB_T0>(), RvUbAt<float>(UB_T0 + c1BlkOff), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_TENSOR);
    vsel(RvUb<float, UB_INV8>(), RvUb<float, UB_CLN>(), RvUbAt<float>(UB_CLN + c1BlkOff), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_TENSOR);
    pipe_barrier(PIPE_V);

    if constexpr (AFF) {
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
        RvReplicatePow2C8(UB_GB8, 2u);
        RvReplicatePow2C8(UB_BB8, 2u);
        set_flag(PIPE_S, PIPE_V, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
        vmul(RvUb<float, UB_INV8>(), RvUb<float, UB_INV8>(), RvUb<float, UB_GB8>(), 1, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }

    set_vector_mask(0ULL, 0xFFFFULL);
    vsub(RvUb<float, UB_Y>(), RvUb<float, UB_X>(), RvUb<float, UB_MU8>(), uB, 1, 1, 0, 2, 2, 1);
    pipe_barrier(PIPE_V);
    vmul(RvUb<float, UB_Y>(), RvUb<float, UB_Y>(), RvUb<float, UB_INV8>(), uB, 1, 1, 0, 2, 2, 1);
    RvResetMask();
    pipe_barrier(PIPE_V);
    if constexpr (AFF) {
        vadd(RvUb<float, UB_Y>(), RvUb<float, UB_Y>(), RvUb<float, UB_BB8>(), totReps, 1, 1, 0, 8, 8, 0);
        pipe_barrier(PIPE_V);
    }

    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(B << 3));
    vreducev2(RvUb<uint32_t, UB_MUPK>(), RvUb<uint32_t, UB_MU8>(), RvUb<uint32_t, UB_M03>(), 1, 1, 0, 8, 0);
    vreducev2(RvUb<uint32_t, UB_SDPK>(), RvUb<uint32_t, UB_SD8>(), RvUb<uint32_t, UB_M03>(), 1, 1, 0, 8, 0);
    RvResetMask();
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    RvStoreF32(reinterpret_cast<__gm__ float*>(y), UB_Y, total);
    RvStoreF32(reinterpret_cast<__gm__ float*>(mean), UB_MUPK, bc);
    RvStoreF32(reinterpret_cast<__gm__ float*>(sdout), UB_SDPK, bc);
}

template <bool AFF>
__aicore__ inline void RunTinyC2L8Raw(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y,
                                      GM_ADDR mean, GM_ADDR sdout, uint64_t blc, float eps) {
    RvResetMask();
    uint32_t B = static_cast<uint32_t>(blc >> 32);
    uint32_t total = B << 4;
    uint32_t bc = B << 1;
    uint32_t chOff = (B <= 4u) ? 128u : 256u;
    uint8_t chReps = (B <= 4u) ? 1u : 2u;
    uint8_t totReps = static_cast<uint8_t>((total + 63u) >> 6);

    RvTinyC2L8LoadDeinterleave<AFF>(x, gamma, beta, total, chOff);
    RvTinyC2L8ComputeStats(chReps, chReps, eps);
    RvTinyC2L8NormStore<AFF>(y, mean, sdout, B, total, bc, chReps, chOff, totReps);
}

}  // namespace revin_v9
