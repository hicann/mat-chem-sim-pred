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

#include "cgtp_common.h"

namespace cg_v19 {

#if defined(__DAV_C220_CUBE__)

static __attribute__((always_inline)) __aicore__ inline void LoadGmToL1Nz(
    __cbuf__ float* l1Dst, const __gm__ float* gmSrc,
    uint32_t rows, uint32_t cols, uint32_t srcStride, uint32_t rowsP16) {
    copy_gm_to_cbuf_multi_nd2nz_b32s(
        l1Dst, const_cast<__gm__ float*>(gmSrc),
        0, 1,
        static_cast<uint16_t>(rows),
        static_cast<uint16_t>(cols),
        0,
        static_cast<uint16_t>(srcStride),
        static_cast<uint16_t>(rowsP16),
        1, 1);
}

static __attribute__((always_inline)) __aicore__ inline void WaitDev03(uint32_t id) {
    if (id == 0U)      wait_flag_dev(0);
    else if (id == 1U) wait_flag_dev(1);
    else if (id == 2U) wait_flag_dev(2);
    else               wait_flag_dev(3);
}

static __attribute__((always_inline)) __aicore__ inline void SyncFix69(uint32_t id) {
    if (id == 0U)      ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x2, 6));
    else if (id == 1U) ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x2, 7));
    else if (id == 2U) ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x2, 8));
    else               ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x2, 9));
}

struct CubeAicCtx {
    __gm__ uint8_t* ws;
    __gm__ float* outGm;
    __cbuf__ float* l1A[2];
    __ca__ float* l0a;
    __cb__ float* l0bHi;
    __cc__ float* l0c[2];
    uint32_t cRowStart;
    uint32_t cRows;
    uint32_t numTiles;
    uint32_t kcP8;
    uint32_t ncP16;
    uint32_t width;
};

template <uint32_t Slot, event_t EvMte, event_t EvNxt, event_t EvFix>
static __attribute__((always_inline)) __aicore__ inline void CubeAicRunTile(
    const CubeAicCtx& ctx, uint32_t t, uint32_t r0, uint32_t mr, uint32_t mrP16) {
    constexpr uint32_t nxtSlot = Slot ^ 1U;

    wait_flag(PIPE_MTE2, PIPE_MTE1, EvMte);
    if (t >= 1U) wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    set_fmatrix(mrP16 | (1U << 16));
    img2colv2_cbuf_to_ca(ctx.l0a, ctx.l1A[Slot], static_cast<uint16_t>(ctx.kcP8), static_cast<uint16_t>(mrP16),
                         0, 0, 1, 1, 1, 1, 1, 1, false, false, false, false, static_cast<uint16_t>(ctx.kcP8));
    set_flag(PIPE_MTE1, PIPE_MTE2, EvMte);
    set_flag(PIPE_MTE1, PIPE_M, EvMte);
    wait_flag(PIPE_MTE1, PIPE_M, EvMte);
    if (t >= 2U) wait_flag(PIPE_FIX, PIPE_M, EvFix);
    mad(ctx.l0c[Slot], ctx.l0a, ctx.l0bHi, static_cast<uint16_t>(mrP16),
        static_cast<uint16_t>(ctx.kcP8), static_cast<uint16_t>(ctx.ncP16), 0, false, false, true);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    set_flag(PIPE_M, PIPE_FIX, EvFix);
    wait_flag(PIPE_M, PIPE_FIX, EvFix);
    copy_matrix_cc_to_gm(ctx.outGm + static_cast<uint64_t>(r0) * ctx.width, ctx.l0c[Slot], 0,
                         static_cast<uint16_t>(ctx.width), static_cast<uint16_t>(mr),
                         ctx.width, static_cast<uint16_t>(mrP16),
                         0, QuantMode_t::NoQuant, 0, false, true);
    SyncFix69(t & 3U);
    set_flag(PIPE_FIX, PIPE_M, EvFix);

    if (t + 1U < ctx.numTiles) {
        uint32_t nt = t + 1U;
        uint32_t r0N = ctx.cRowStart + (nt << 8);
        uint32_t mrN = (ctx.cRowStart + ctx.cRows - r0N < 256U) ? (ctx.cRowStart + ctx.cRows - r0N) : 256U;
        uint32_t mrNP16 = Align16(mrN);
        WaitDev03(nt & 3U);
        if (t >= 1U) wait_flag(PIPE_MTE1, PIPE_MTE2, EvNxt);
        LoadGmToL1Nz(ctx.l1A[nxtSlot], reinterpret_cast<const __gm__ float*>(ctx.ws + ((nt & 3U) << 16)),
                     mrN, ctx.kcP8, ctx.kcP8, mrNP16);
        set_flag(PIPE_MTE2, PIPE_MTE1, EvNxt);
    }
}

static __attribute__((always_inline)) __aicore__ inline void CubeAicExecuteLoop(const CubeAicCtx& ctx) {
    uint32_t mr0 = (ctx.cRows < 256U) ? ctx.cRows : 256U;
    WaitDev03(0U);
    LoadGmToL1Nz(ctx.l1A[0], reinterpret_cast<const __gm__ float*>(ctx.ws), mr0, ctx.kcP8, ctx.kcP8, Align16(mr0));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);

    for (uint32_t t = 0U; t < ctx.numTiles; ++t) {
        uint32_t r0 = ctx.cRowStart + (t << 8);
        uint32_t mr = (ctx.cRowStart + ctx.cRows - r0 < 256U) ? (ctx.cRowStart + ctx.cRows - r0) : 256U;
        uint32_t mrP16 = Align16(mr);
        if ((t & 1U) == 0U) {
            CubeAicRunTile<0U, EVENT_ID0, EVENT_ID1, EVENT_ID2>(ctx, t, r0, mr, mrP16);
        } else {
            CubeAicRunTile<1U, EVENT_ID1, EVENT_ID0, EVENT_ID3>(ctx, t, r0, mr, mrP16);
        }
    }
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
    if (ctx.numTiles >= 2U) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID3);
    }
}

static __attribute__((always_inline)) __aicore__ inline void CubeAicLoadL0B(
    const CubeAicCtx& ctx, const __gm__ float* wsGlobW) {
    __cbuf__ float* l1BHi = reinterpret_cast<__cbuf__ float*>(0x00000);
    LoadGmToL1Nz(l1BHi, wsGlobW, ctx.ncP16, ctx.kcP8, 64U, ctx.ncP16);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    load_cbuf_to_cb(ctx.l0bHi, l1BHi, 0, static_cast<uint8_t>((ctx.kcP8 >> 3) * (ctx.ncP16 >> 4)), 1, 0, 0, 0, inc);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
}

static __attribute__((always_inline)) __aicore__ inline void RunCubeMixAic(
    GM_ADDR out, GM_ADDR wsBase, const Params& p) {
    if (p.rows == 0U || p.paths == 0U) return;
    uint32_t cid = static_cast<uint32_t>(get_block_idx());
    uint32_t numClusters = static_cast<uint32_t>(get_block_num());
    uint32_t baseRows = p.rows / numClusters, rem = p.rows % numClusters;
    uint32_t cRowStart = cid * baseRows + (cid < rem ? cid : rem);
    uint32_t cRows = baseRows + (cid < rem ? 1U : 0U);
    if (cRows == 0U) return;

    set_nd_para(1ULL);
    set_atomic_none();
    __gm__ uint8_t* wsAll = reinterpret_cast<__gm__ uint8_t*>(wsBase);
    __gm__ uint8_t* wsP0Base = wsAll + static_cast<uint64_t>(numClusters) * CLUSTER_WS_BYTES +
                               static_cast<uint64_t>(numClusters * 2U) *
                               (static_cast<uint64_t>(AIV_META_BYTES) + static_cast<uint64_t>(AIV_ROW_BYTES));
    const __gm__ float* wsGlobW  = reinterpret_cast<const __gm__ float*>(wsP0Base + 0x0000U);
    const __gm__ float* wsGlobOk = reinterpret_cast<const __gm__ float*>(wsP0Base + 0x6000U);

    CubeAicCtx ctx;
    ctx.ws = wsAll + static_cast<uint64_t>(cid) * CLUSTER_WS_BYTES;
    ctx.outGm = reinterpret_cast<__gm__ float*>(out);
    ctx.l1A[0] = reinterpret_cast<__cbuf__ float*>(0x04000);
    ctx.l1A[1] = reinterpret_cast<__cbuf__ float*>(0x14000);
    ctx.l0a = reinterpret_cast<__ca__ float*>(0x00000);
    ctx.l0bHi = reinterpret_cast<__cb__ float*>(0x00000);
    ctx.l0c[0] = reinterpret_cast<__cc__ float*>(0x00000);
    ctx.l0c[1] = reinterpret_cast<__cc__ float*>(0x08000);
    ctx.cRowStart = cRowStart; ctx.cRows = cRows; ctx.numTiles = (cRows + 255U) >> 8;
    ctx.kcP8 = Align16(p.ca * 8U); ctx.ncP16 = Align16(p.width); ctx.width = p.width;

    wait_flag_dev(4);
    dcci(const_cast<__gm__ float*>(wsGlobOk), cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    if (wsGlobOk[0] == 0.0f) return;
    CubeAicLoadL0B(ctx, wsGlobW);
    if (ctx.numTiles > 0U) CubeAicExecuteLoop(ctx);
    pipe_barrier(PIPE_ALL);
}

#endif  // __DAV_C220_CUBE__

}  // namespace cg_v19
