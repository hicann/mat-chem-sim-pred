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

namespace lsplit_c64_ub {
constexpr uint32_t C = 64u;
constexpr uint32_t SLOT_FLOATS = 192u;
constexpr uint32_t UB_X = 0x00000u;
constexpr uint32_t UB_FA = 0x1A100u;
constexpr uint32_t UB_SQ0 = 0x1A100u;
constexpr uint32_t UB_SQ1 = 0x1E200u;
constexpr uint32_t UB_SM0 = 0x22300u;
constexpr uint32_t UB_SM1 = 0x26500u;
constexpr uint32_t UB_TQ = 0x2A600u;
constexpr uint32_t UB_SLOT = 0x2E600u;
constexpr uint32_t UB_LSUM = UB_SLOT;
constexpr uint32_t UB_LM2 = UB_SLOT + 256u;
constexpr uint32_t UB_LN = UB_SLOT + 512u;
constexpr uint32_t UB_GVAR = 0x2EA00u;
constexpr uint32_t UB_GMU = 0x2EB00u;
constexpr uint32_t UB_GSD = 0x2EC00u;
constexpr uint32_t UB_DEN = 0x2ED00u;
constexpr uint32_t UB_ONE = 0x2EE00u;
constexpr uint32_t UB_GINV = 0x2EF00u;
constexpr uint32_t UB_ZERO = 0x2F000u;
constexpr uint32_t UB_FL = 0x2F100u;
constexpr uint32_t UB_T0 = 0x2F200u;
constexpr uint32_t UB_BRAW = 0x2F300u;
constexpr uint32_t UB_T1 = 0x2F400u;
constexpr uint32_t UB_GRAW = 0x2F500u;
constexpr uint32_t UB_CHK = 0x2F600u;
constexpr uint32_t UB_LM = 0x2F700u;
constexpr uint32_t UB_CMP = 0x2F800u;
constexpr uint32_t UB_MASK = 0x2F900u;
}  // namespace lsplit_c64_ub

static __aicore__ __attribute__((always_inline)) inline void RvLSplitColdPass1SumCnt(uint32_t myL) {
    using namespace lsplit_c64_ub;
    vector_dup(RvUb<uint32_t, UB_CMP>(), UB_MASK, 1, 1, 1, 8, 0);
    vector_dup(RvUb<float, UB_LSUM>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_LN>(), 0.0f, 1, 1, 1, 8, 8);
    vector_dup(RvUb<float, UB_LM2>(), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_cmpmask(RvUb<uint32_t, UB_CMP>());
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0u; r < myL; ++r) {
        uint32_t rOff = UB_X + (r << 8);
        vcmpv_eq(RvUb<uint8_t, UB_MASK>(), RvUbAt<float>(rOff), RvUbAt<float>(rOff), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(RvUb<float, UB_FA>(), RvUbAt<float>(rOff), RvUb<float, UB_ZERO>(), 1, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
        vsel(RvUb<float, UB_FA + 256u>(), RvUb<float, UB_ONE>(), RvUb<float, UB_ZERO>(), 1, 1, 1, 1, 8, 0, 0, REVIN_VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_LSUM>(), RvUb<float, UB_LSUM>(), RvUb<float, UB_FA>(), 1, 1, 1, 1, 8, 8, 8);
        vadd(RvUb<float, UB_LN>(), RvUb<float, UB_LN>(), RvUb<float, UB_FA + 256u>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vcmp_eq(RvUb<float, UB_LN>(), RvUb<float, UB_ZERO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_DEN>(), RvUb<float, UB_ONE>(), RvUb<float, UB_LN>(), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);
    vdiv(RvUb<float, UB_LM>(), RvUb<float, UB_LSUM>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    vcmp_eq(RvUb<float, UB_LN>(), RvUb<float, UB_ZERO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_LM>(), RvUb<float, UB_ZERO>(), RvUb<float, UB_LM>(), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvLSplitColdPass2Refine(uint32_t myL) {
    using namespace lsplit_c64_ub;
    vector_dup(RvUb<float, UB_LSUM>(), 0.0f, 1, 1, 1, 8, 8);
    set_cmpmask(RvUb<uint32_t, UB_CMP>());
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0u; r < myL; ++r) {
        uint32_t rOff = UB_X + (r << 8);
        vcmpv_eq(RvUb<uint8_t, UB_MASK>(), RvUbAt<float>(rOff), RvUbAt<float>(rOff), 1, 1, 1, 1, 8, 8, 8);
        vsub(RvUb<float, UB_FA>(), RvUbAt<float>(rOff), RvUb<float, UB_LM>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(RvUb<float, UB_FA>(), RvUb<float, UB_FA>(), RvUb<float, UB_ZERO>(), 1, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_LSUM>(), RvUb<float, UB_LSUM>(), RvUb<float, UB_FA>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vdiv(RvUb<float, UB_LSUM>(), RvUb<float, UB_LSUM>(), RvUb<float, UB_DEN>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(RvUb<float, UB_LM>(), RvUb<float, UB_LM>(), RvUb<float, UB_LSUM>(), 1, 1, 1, 1, 8, 8, 8);
    vcmp_eq(RvUb<float, UB_LN>(), RvUb<float, UB_ZERO>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsel(RvUb<float, UB_LM>(), RvUb<float, UB_ZERO>(), RvUb<float, UB_LM>(), 1, 1, 1, 1, 8, 8, 8, REVIN_VSEL_SPR);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RvLSplitColdPass3M2(uint32_t myL) {
    using namespace lsplit_c64_ub;
    vadds(RvUb<float, UB_LSUM>(), RvUb<float, UB_LM>(), 0.0f, 1, 1, 1, 8, 8);
    set_cmpmask(RvUb<uint32_t, UB_CMP>());
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0u; r < myL; ++r) {
        uint32_t rOff = UB_X + (r << 8);
        vcmpv_eq(RvUb<uint8_t, UB_MASK>(), RvUbAt<float>(rOff), RvUbAt<float>(rOff), 1, 1, 1, 1, 8, 8, 8);
        vsub(RvUb<float, UB_FA>(), RvUbAt<float>(rOff), RvUb<float, UB_LM>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vmul(RvUb<float, UB_FA>(), RvUb<float, UB_FA>(), RvUb<float, UB_FA>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vsel(RvUb<float, UB_FA>(), RvUb<float, UB_FA>(), RvUb<float, UB_ZERO>(), 1, 1, 1, 1, 8, 8, 0, REVIN_VSEL_TENSOR);
        pipe_barrier(PIPE_V);
        vadd(RvUb<float, UB_LM2>(), RvUb<float, UB_LM2>(), RvUb<float, UB_FA>(), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vadds(RvUb<float, UB_LN>(), RvUb<float, UB_LN>(), 1.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(RvUb<float, UB_LN>(), RvUb<float, UB_ZERO>(), RvUb<float, UB_LN>(), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void ColdLSplitC64Phase1Inline(uint32_t myL) {
#ifndef __DAV_C220_CUBE__
    RvResetMask();
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    RvLSplitColdPass1SumCnt(myL);
    RvLSplitColdPass2Refine(myL);
    RvLSplitColdPass3M2(myL);
#else
    (void)myL;
#endif
}

static __aicore__ __attribute__((always_inline)) inline void RvLSplitChanSumWeight(
    __ubuf__ float* fa, uint32_t K, uint32_t c, float& gN, float& sumW) {
    gN = 0.0f;
    sumW = 0.0f;
    for (uint32_t i = 0u; i < K; ++i) {
        uint32_t base = i * 192u + c;
        float a = fa[base], nRaw = fa[base + 128u];
        float ni = (nRaw > 0.0f) ? nRaw : -(nRaw + 1.0f);
        float mui = (nRaw > 0.0f) ? (a / ni) : a;
        gN += ni;
        if (ni > 0.0f) {
            sumW += ni * mui;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void RvLSplitChanRefineAndM2(
    __ubuf__ float* fa, uint32_t K, uint32_t c, float gN, float mu0, float& gMu, float& gM2) {
    float dSum = 0.0f;
    for (uint32_t i = 0u; i < K; ++i) {
        uint32_t base = i * 192u + c;
        float a = fa[base], nRaw = fa[base + 128u];
        float ni = (nRaw > 0.0f) ? nRaw : -(nRaw + 1.0f);
        if (ni > 0.0f) {
            float mui = (nRaw > 0.0f) ? (a / ni) : a;
            dSum += ni * (mui - mu0);
        }
    }
    gMu = mu0 + dSum / gN;
    gM2 = 0.0f;
    for (uint32_t i = 0u; i < K; ++i) {
        uint32_t base = i * 192u + c;
        float a = fa[base], b = fa[base + 64u], nRaw = fa[base + 128u];
        float ni = (nRaw > 0.0f) ? nRaw : -(nRaw + 1.0f);
        if (ni > 0.0f) {
            float mui = (nRaw > 0.0f) ? (a / ni) : a;
            float m2i = (nRaw > 0.0f) ? (b - a * mui) : b;
            if (m2i < 0.0f) m2i = 0.0f;
            float d = mui - gMu;
            gM2 += m2i + ni * d * d;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void ColdLSplitC64ChanMergeInline(uint32_t K, float eps) {
#ifndef __DAV_C220_CUBE__
    using namespace lsplit_c64_ub;
    RvResetMask();
    set_flag(PIPE_V, PIPE_S, EVENT_ID3);
    wait_flag(PIPE_V, PIPE_S, EVENT_ID3);
    __ubuf__ float* fa = RvUb<float, UB_FA>();
    __ubuf__ float* mp = RvUb<float, UB_GMU>();
    __ubuf__ float* vp = RvUb<float, UB_GVAR>();
    union { uint32_t u; float f; } qn;
    qn.u = 0x7FC00000u;
    for (uint32_t c = 0u; c < 64u; ++c) {
        float gN = 0.0f, sumW = 0.0f;
        RvLSplitChanSumWeight(fa, K, c, gN, sumW);
        if (gN == 0.0f) {
            mp[c] = qn.f;
            vp[c] = qn.f;
        } else {
            float gMu = 0.0f, gM2 = 0.0f;
            RvLSplitChanRefineAndM2(fa, K, c, gN, sumW / gN, gMu, gM2);
            mp[c] = gMu;
            vp[c] = gM2 / gN;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID3);
    RvComputeSdInv64(UB_GSD, UB_GINV, UB_GVAR, UB_DEN, UB_ONE, UB_ZERO, eps);
#else
    (void)K; (void)eps;
#endif
}

}  // namespace revin_v9
