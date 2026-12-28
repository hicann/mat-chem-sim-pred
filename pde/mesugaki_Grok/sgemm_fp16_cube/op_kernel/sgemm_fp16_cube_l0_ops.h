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

#include "sgemm_fp16_cube_types.h"

namespace sgemm_v10 {

__aicore__ __attribute__((always_inline)) inline void LoadL1ToL0A(
    __ca__ half* l0a, __cbuf__ half* l1a,
    uint32_t curTm, uint32_t curTk, uint32_t l1TotalTk, uint32_t kSubOffBlks, bool ta)
{
    uint32_t mBlks = curTm >> 4;
    uint32_t kBlks = curTk >> 4;
    if (!ta) {
        __cbuf__ half* srcBase = l1a + kSubOffBlks * curTm * 16u;
        for (uint32_t m = 0u; m < mBlks; ++m) {
            load_cbuf_to_ca(
                l0a + m * curTk * 16u, srcBase + m * 256u, 0,
                static_cast<uint8_t>(kBlks), static_cast<uint16_t>(mBlks), 0, false);
        }
        return;
    }
    uint32_t totKBlks = l1TotalTk >> 4;
    if (kBlks == totKBlks && kSubOffBlks == 0u) {
        load_cbuf_to_ca(l0a, l1a, 0, static_cast<uint8_t>(mBlks * kBlks), 1, 0, true);
        return;
    }
    for (uint32_t m = 0u; m < mBlks; ++m) {
        load_cbuf_to_ca(
            l0a + m * curTk * 16u, l1a + (m * totKBlks + kSubOffBlks) * 256u, 0,
            static_cast<uint8_t>(kBlks), 1, 0, true);
    }
}

__aicore__ __attribute__((always_inline)) inline void LoadL1ToL0B(
    __cb__ half* l0b, __cbuf__ half* l1b,
    uint32_t curTk, uint32_t curTn, uint32_t l1TotalTk, uint32_t l1TotalTn,
    uint32_t kSubOffBlks, uint32_t nSubOffBlks, bool tb)
{
    uint32_t kBlks = curTk >> 4;
    uint32_t nBlks = curTn >> 4;
    uint32_t totKBlks = l1TotalTk >> 4;
    uint32_t totNBlks = l1TotalTn >> 4;
    if (!tb) {
        __cbuf__ half* srcBase = l1b + nSubOffBlks * totKBlks * 256u;
        for (uint32_t k = 0u; k < kBlks; ++k) {
            load_cbuf_to_cb(
                l0b + k * curTn * 16u, srcBase + (kSubOffBlks + k) * 256u, 0,
                static_cast<uint8_t>(nBlks), static_cast<uint16_t>(totKBlks), 0, true);
        }
        return;
    }
    if (nBlks == totNBlks && nSubOffBlks == 0u) {
        load_cbuf_to_cb(
            l0b, l1b + kSubOffBlks * totNBlks * 256u, 0,
            static_cast<uint8_t>(kBlks * nBlks), 1, 0, false);
        return;
    }
    for (uint32_t k = 0u; k < kBlks; ++k) {
        load_cbuf_to_cb(
            l0b + k * curTn * 16u, l1b + ((kSubOffBlks + k) * totNBlks + nSubOffBlks) * 256u, 0,
            static_cast<uint8_t>(nBlks), 1, 0, false);
    }
}

static __aicore__ __attribute__((always_inline)) inline void LoadL0AFast(
    __ca__ half* dst, __cbuf__ half* src, uint32_t mr, uint32_t kBlks, uint32_t kOffBlk)
{
    uint32_t mb = mr >> 4;
    for (uint32_t m = 0u; m < mb; ++m) {
        load_cbuf_to_ca(
            dst + m * kBlks * 256u, src + (kOffBlk * mb + m) * 256u, 0,
            static_cast<uint8_t>(kBlks), static_cast<uint16_t>(mb), 0, false);
    }
}

static __aicore__ __attribute__((always_inline)) inline void LoadL0BFast(
    __cb__ half* dst, __cbuf__ half* src, uint32_t kBlks, uint32_t nBlks,
    uint32_t l1KBlks, uint32_t kOffBlk, uint32_t nOffBlk)
{
    for (uint32_t k = 0u; k < kBlks; ++k) {
        load_cbuf_to_cb(
            dst + k * nBlks * 256u, src + (nOffBlk * l1KBlks + kOffBlk + k) * 256u, 0,
            static_cast<uint8_t>(nBlks), static_cast<uint16_t>(l1KBlks), 0, true);
    }
}

static __aicore__ __attribute__((always_inline)) inline void LoadGmToL1Nd2Nz(
    __cbuf__ half* dst, const __gm__ half* src,
    uint16_t nVal, uint16_t dVal, uint16_t ld, uint16_t c0)
{
    copy_gm_to_cbuf_multi_nd2nz_b16(dst, const_cast<__gm__ half*>(src), 0, 1, nVal, dVal, 0, ld, c0, 1, 0);
}

static __aicore__ __attribute__((always_inline)) inline void LoadGmPairToL1Nd2Nz(
    __cbuf__ half* dstH, __cbuf__ half* dstL, const __gm__ half* srcH, const __gm__ half* srcL,
    uint16_t nVal, uint16_t dVal, uint16_t ld, uint16_t c0)
{
    LoadGmToL1Nd2Nz(dstH, srcH, nVal, dVal, ld, c0);
    LoadGmToL1Nd2Nz(dstL, srcL, nVal, dVal, ld, c0);
}

static __aicore__ __attribute__((always_inline)) inline void LoadGmToL1Direct(
    __cbuf__ half* dst, const __gm__ half* src, uint16_t bursts)
{
    copy_gm_to_cbuf(
        reinterpret_cast<__cbuf__ void*>(dst),
        reinterpret_cast<__gm__ void*>(const_cast<__gm__ half*>(src)),
        static_cast<int8_t>(0), static_cast<uint16_t>(1), bursts,
        static_cast<uint16_t>(0), static_cast<uint16_t>(0), static_cast<pad_t>(0));
}

static __aicore__ __attribute__((always_inline)) inline void LoadGmPairToL1Direct(
    __cbuf__ half* dstH, __cbuf__ half* dstL,
    const __gm__ half* srcH, const __gm__ half* srcL, uint16_t bursts)
{
    LoadGmToL1Direct(dstH, srcH, bursts);
    LoadGmToL1Direct(dstL, srcL, bursts);
}

static __aicore__ __attribute__((always_inline)) inline void CubeDekker3Mad(
    __cc__ float* l0c, __ca__ half* aHi, __ca__ half* aLo, __cb__ half* bHi, __cb__ half* bLo,
    uint16_t tm, uint16_t tk, uint16_t tn, bool initC, bool needBar)
{
    mad(l0c, aHi, bLo, tm, tk, tn, 0, false, false, initC);
    if (needBar) {
        pipe_barrier(PIPE_M);
    }
    mad(l0c, aLo, bHi, tm, tk, tn, 0, false, false, false);
    if (needBar) {
        pipe_barrier(PIPE_M);
    }
    mad(l0c, aHi, bHi, tm, tk, tn, 0, false, false, false);
    if (needBar) {
        pipe_barrier(PIPE_M);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CubeDekker3MadHiFirst(
    __cc__ float* l0c, __ca__ half* aHi, __ca__ half* aLo, __cb__ half* bHi, __cb__ half* bLo,
    uint16_t tm, uint16_t tk, uint16_t tn, bool initC, bool needBar)
{
    mad(l0c, aHi, bHi, tm, tk, tn, 0, false, false, initC);
    if (needBar) {
        pipe_barrier(PIPE_M);
    }
    mad(l0c, aHi, bLo, tm, tk, tn, 0, false, false, false);
    if (needBar) {
        pipe_barrier(PIPE_M);
    }
    mad(l0c, aLo, bHi, tm, tk, tn, 0, false, false, false);
    if (needBar) {
        pipe_barrier(PIPE_M);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CubeDekker2CrossMad(
    __cc__ float* l0c, __ca__ half* aHi, __ca__ half* aLo, __cb__ half* bHi, __cb__ half* bLo,
    uint16_t tm, uint16_t tk, uint16_t tn, bool leadBar, bool midBar, bool trailBar)
{
    if (leadBar) {
        pipe_barrier(PIPE_M);
    }
    mad(l0c, aHi, bLo, tm, tk, tn, 0, false, false, false);
    if (midBar) {
        pipe_barrier(PIPE_M);
    }
    mad(l0c, aLo, bHi, tm, tk, tn, 0, false, false, false);
    if (trailBar) {
        pipe_barrier(PIPE_M);
    }
}

static __aicore__ __attribute__((always_inline)) inline void CubeFlushL0cToGm(
    __gm__ float* dst, __cc__ float* l0c, uint32_t mr, uint32_t nr, uint32_t ld, uint32_t curTm, event_t ev)
{
    set_flag(PIPE_M, PIPE_FIX, ev);
    wait_flag(PIPE_M, PIPE_FIX, ev);
    copy_matrix_cc_to_gm(
        dst, l0c, 0, static_cast<uint16_t>(nr), static_cast<uint16_t>(mr),
        ld, static_cast<uint16_t>(curTm), 0, QuantMode_t::NoQuant, 0, false, true);
}

}  // namespace sgemm_v10
