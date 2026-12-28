/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SW_HOV32K_H
#define QIJI_SW_HOV32K_H

#include "kunit_sw_common.h"

namespace qiji_sw_dev {

#ifdef __DAV_C220_VEC__

struct SwHov32kPlan {
    int64_t lane;
    int64_t vtot;
    int64_t mySeg;
    int64_t loR;
    int64_t wEl;
    bool isLit;
};

__aicore__ inline SwHov32kPlan SwHov32kBuildPlan(
    int64_t vid, int64_t vtot, uint64_t segCfg, uint64_t rcpVal)
{
    const int64_t qSeg = static_cast<int64_t>(segCfg & 0xFFFFFFFFULL);
    const int64_t nLit = static_cast<int64_t>((segCfg >> 32) & 0xFFFFULL);
    const int64_t wEl = static_cast<int64_t>(segCfg >> 48);
    const int64_t loR = (rcpVal != 0ULL)
        ? static_cast<int64_t>((static_cast<uint64_t>(vid * nLit) * rcpVal) >> 32)
        : vid;
    const int64_t hiR = (rcpVal != 0ULL)
        ? static_cast<int64_t>((static_cast<uint64_t>((vid + 1) * nLit) * rcpVal) >> 32)
        : (vid + 1);
    const bool isLit = (hiR > loR);
    const int64_t nHvy = vtot - nLit;
    const int64_t lane = (rcpVal == 0ULL) ? vid : (isLit ? (nHvy + loR) : (vid - loR));
    SwHov32kPlan plan{};
    plan.lane = lane;
    plan.vtot = vtot;
    plan.mySeg = isLit ? qSeg : (qSeg + 1);
    plan.loR = loR;
    plan.wEl = wEl;
    plan.isLit = isLit;
    return plan;
}

__aicore__ inline void SwHov32kPrimeAndFirst(
    __gm__ float* gx, __gm__ float* gy, __ubuf__ float* bf[3],
    const SwHov32kPlan& pl, int64_t numWin)
{
    constexpr int64_t segElem = 8192;
    copy_gm_to_ubuf(bf[0], gx + pl.lane * segElem, 0, 1, 1024, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (pl.mySeg > 1) {
        copy_gm_to_ubuf(bf[1], gx + (pl.lane + pl.vtot) * segElem, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    }
    if (pl.mySeg > 2) {
        copy_gm_to_ubuf(bf[2], gx + (pl.lane + 2 * pl.vtot) * segElem, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    if (pl.lane > 0) {
        copy_ubuf_to_gm(gy + (2 * pl.lane - 1) * segElem, bf[0], 0, 1, 1024, 0, 0);
    }
    if (pl.lane < numWin) {
        copy_ubuf_to_gm(gy + (2 * pl.lane) * segElem, bf[0], 0, 1, 1024, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
}

__aicore__ inline void SwHov32kRingStep(
    __gm__ float* gx, __gm__ float* gy,
    __ubuf__ float* bf[3], __ubuf__ int32_t* bi[3],
    const SwHov32kPlan& pl, int64_t numWin,
    int64_t k, int64_t& fk, int32_t& cs, int32_t& ps)
{
    constexpr int64_t segElem = 8192;
    const event_t ce = SwEventBySlot(cs);
    const int64_t sg = pl.lane + k * pl.vtot;
    if (fk < pl.mySeg && fk <= k + 2) {
        const event_t pe = SwEventBySlot(ps);
        wait_flag(PIPE_MTE3, PIPE_MTE2, pe);
        copy_gm_to_ubuf(bf[ps], gx + (pl.lane + fk * pl.vtot) * segElem, 0, 1, 1024, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, pe);
        ++fk;
        ps = (ps == 2) ? 0 : (ps + 1);
    }
    wait_flag(PIPE_MTE2, PIPE_V, ce);
    if (sg < numWin) {
        int32_t zeroBias = 0;
        vadds(bi[cs] + 8192, bi[cs], zeroBias, 128, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, ce);
        wait_flag(PIPE_V, PIPE_MTE3, ce);
        copy_ubuf_to_gm(gy + (2 * sg - 1) * segElem, bf[cs], 0, 1, 2048, 0, 0);
    } else {
        set_flag(PIPE_V, PIPE_MTE3, ce);
        wait_flag(PIPE_V, PIPE_MTE3, ce);
        copy_ubuf_to_gm(gy + (2 * numWin - 1) * segElem, bf[cs], 0, 1, 1024, 0, 0);
    }
    set_flag(PIPE_MTE3, PIPE_MTE2, ce);
    cs = (cs == 2) ? 0 : (cs + 1);
}

__aicore__ inline void SwHov32kEmitIndices(
    __gm__ int32_t* gi, const SwHov32kPlan& pl, uint64_t idxCfg)
{
    const int64_t iq = static_cast<int64_t>(idxCfg & 0xFFFFFFFFULL);
    const int64_t ir = static_cast<int64_t>(idxCfg >> 32);
    const int64_t w0 = pl.loR * iq + (pl.loR < ir ? pl.loR : ir);
    const int64_t wcnt = iq + (pl.loR < ir ? 1 : 0);
    if (wcnt <= 0 || pl.wEl <= 0) {
        return;
    }
    set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID1);
    __ubuf__ int32_t* pUb = reinterpret_cast<__ubuf__ int32_t*>(0);
    __ubuf__ int32_t* eUb = reinterpret_cast<__ubuf__ int32_t*>(16384);
    SwFillIotaM64(pUb, 0, static_cast<int32_t>(pl.wEl));
    pipe_barrier(PIPE_V);
    const int64_t hstep = pl.wEl >> 1;
    const uint8_t vrep = static_cast<uint8_t>(pl.wEl >> 6);
    const int64_t cap = 45056LL / pl.wEl;
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    for (int64_t ow = 0; ow < wcnt; ) {
        const int64_t grp = (wcnt - ow < cap) ? (wcnt - ow) : cap;
        for (int64_t j = 0; j < grp; ++j) {
            int32_t baseOff = static_cast<int32_t>((w0 + ow + j) * hstep);
            vadds(eUb + j * pl.wEl, pUb, baseOff, vrep, 1, 1, 8, 8);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm(
            gi + (w0 + ow) * pl.wEl, eUb, 0, 1, static_cast<uint16_t>((grp * pl.wEl) >> 3), 0, 0);
        ow += grp;
        if (ow < wcnt) {
            set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
            wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        }
    }
}

__aicore__ inline void SwRunHov32k3s(
    __gm__ float* gx, __gm__ float* gy, __gm__ int32_t* gi,
    int64_t activeAiv, int64_t numWin, uint64_t segCfg, uint64_t idxCfg, uint64_t rcpVal)
{
    const int64_t vid = SwLinearAivIdx();
    if (activeAiv <= 0 || vid >= activeAiv) {
        return;
    }
    const SwHov32kPlan pl = SwHov32kBuildPlan(vid, activeAiv, segCfg, rcpVal);
    if (pl.mySeg <= 0) {
        return;
    }
    __ubuf__ float* bf[3] = {
        reinterpret_cast<__ubuf__ float*>(0),
        reinterpret_cast<__ubuf__ float*>(65536),
        reinterpret_cast<__ubuf__ float*>(131072)
    };
    __ubuf__ int32_t* bi[3] = {
        reinterpret_cast<__ubuf__ int32_t*>(0),
        reinterpret_cast<__ubuf__ int32_t*>(65536),
        reinterpret_cast<__ubuf__ int32_t*>(131072)
    };
    SwHov32kPrimeAndFirst(gx, gy, bf, pl, numWin);
    set_mask_norm();
    set_vector_mask(0ULL, ~0ULL);
    int64_t fk = (pl.mySeg < 3) ? pl.mySeg : 3;
    int32_t cs = 1;
    int32_t ps = 0;
    for (int64_t k = 1; k < pl.mySeg; ++k) {
        SwHov32kRingStep(gx, gy, bf, bi, pl, numWin, k, fk, cs, ps);
    }
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (pl.mySeg > 1) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
    if (pl.mySeg > 2) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }
    if (pl.isLit) {
        SwHov32kEmitIndices(gi, pl, idxCfg);
    }
}

#endif

}

#endif
