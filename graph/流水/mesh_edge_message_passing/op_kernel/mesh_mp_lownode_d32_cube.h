/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_LOWNODE_D32_CUBE_H
#define MESH_MP_LOWNODE_D32_CUBE_H

#include "mesh_mp_aiv_utils.h"
#include "mesh_mp_lownode_d32_aiv.h"

namespace mesh_mp_aiv {

#ifdef __DAV_C220_CUBE__

struct Ln32Tile {
    int32_t pos;
    int32_t cnt;
    int32_t cp16;
    int32_t sb;
};

struct Ln32CubeBufs {
    __cbuf__ float* l1_wt;
    __cbuf__ float* l1_p0;
    __cbuf__ float* l1_p1;
    __cb__ float* l0_wt;
    __ca__ float* l0_p0;
    __ca__ float* l0_p1;
    __cc__ float* l0_r0;
    __cc__ float* l0_r1;
};

__aicore__ __attribute__((always_inline)) inline Ln32Tile ln32_get_tile(
    int32_t idx, int32_t s0_lo, int32_t s0_hi, int32_t s1_lo, int32_t s1_hi)
{
    int32_t k = idx >> 1;
    int32_t sb = idx & 1;
    int32_t lo = (sb == 0) ? s0_lo : s1_lo;
    int32_t hi = (sb == 0) ? s0_hi : s1_hi;
    int32_t pos = lo + (k << 8);
    int32_t cnt = (pos < hi) ? ((pos + 256 <= hi) ? 256 : (hi - pos)) : 0;
    int32_t cp16 = (cnt + 15) & ~15;
    Ln32Tile t = {pos, cnt, cp16, sb};
    return t;
}

__aicore__ __attribute__((always_inline)) inline void ln32_cube_prefetch_next(
    const Ln32CubeBufs& cb, GM_ADDR gm_ea, int32_t start_j, int32_t nSlots,
    int32_t s0_lo, int32_t s0_hi, int32_t s1_lo, int32_t s1_hi, int32_t ns, uint32_t bmask)
{
    Ln32Tile np = {0, 0, 0, 0};
    for (int32_t j = start_j; j < nSlots; ++j) {
        np = ln32_get_tile(j, s0_lo, s0_hi, s1_lo, s1_hi);
        if (np.cnt > 0) {
            break;
        }
    }
    if (np.cnt <= 0) {
        return;
    }
    if (bmask & (1u << ns)) {
        if (ns == 0) {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        } else {
            wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        }
    }
    __cbuf__ float* nx = (ns == 0) ? cb.l1_p0 : cb.l1_p1;
    copy_gm_to_cbuf_multi_nd2nz_b32s(nx, (__gm__ float*)gm_ea + (int64_t)np.pos * 32,
                                     0, 1, (uint16_t)np.cnt, 32, 0, 32, (uint16_t)np.cp16, 1, 0);
    if (ns == 0) {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    } else {
        set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID1);
    }
}

template <event_t EV>
__aicore__ __attribute__((always_inline)) inline void ln32_cube_exec_ev(
    __gm__ float* dst_gm, __cbuf__ float* x1, __ca__ float* a0, __cc__ float* c0,
    __cb__ float* l0_wt, int32_t cnt, int32_t cp16, bool reused)
{
    if (reused) {
        wait_flag(PIPE_M, PIPE_MTE1, EV);
        wait_flag(PIPE_FIX, PIPE_M, EV);
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, EV);
    f32_load_l0a(a0, x1, (uint32_t)cp16, 32);
    set_flag(PIPE_MTE1, PIPE_MTE2, EV);
    set_flag(PIPE_MTE1, PIPE_M, EV);
    wait_flag(PIPE_MTE1, PIPE_M, EV);
    mad(c0, a0, l0_wt, (uint16_t)cp16, 32, 32, 0, false, 0, true);
    set_flag(PIPE_M, PIPE_MTE1, EV);
    set_flag(PIPE_M, PIPE_FIX, EV);
    wait_flag(PIPE_M, PIPE_FIX, EV);
    copy_matrix_cc_to_gm(dst_gm, c0, 0, 32, (uint16_t)cnt, 32, (uint16_t)cp16,
                         0, QuantMode_t::NoQuant, 0, 0, 1);
    set_flag(PIPE_FIX, PIPE_M, EV);
}

__aicore__ __attribute__((always_inline)) inline void ln32_cube_drain(uint32_t bmask)
{
    if (bmask & 1u) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    }
    if (bmask & 2u) {
        wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID1);
        wait_flag(PIPE_FIX, PIPE_M, EVENT_ID1);
    }
    pipe_barrier(PIPE_ALL);
}

__aicore__ __attribute__((always_inline)) inline void ln32_cube_init_wt_first(
    const Ln32CubeBufs& cb, GM_ADDR gm_ea, GM_ADDR gm_We, int32_t nSlots,
    int32_t s0_lo, int32_t s0_hi, int32_t s1_lo, int32_t s1_hi)
{
    copy_gm_to_cbuf_multi_nd2nz_b32s(cb.l1_wt, (__gm__ float*)gm_We + 2048,
                                     0, 1, 32, 32, 0, 32, 32, 1, 0);
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    for (int32_t i = 0; i < nSlots; ++i) {
        Ln32Tile t = ln32_get_tile(i, s0_lo, s0_hi, s1_lo, s1_hi);
        if (t.cnt > 0) {
            copy_gm_to_cbuf_multi_nd2nz_b32s(cb.l1_p0, (__gm__ float*)gm_ea + (int64_t)t.pos * 32,
                                             0, 1, (uint16_t)t.cnt, 32, 0, 32, (uint16_t)t.cp16, 1, 0);
            set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
            break;
        }
    }
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID2);
    img2colv2_cbuf_to_cb(cb.l0_wt, cb.l1_wt, 32, 32, 0, 0, 1, 1, 1, 1, 1, 1,
                         false, false, false, true, 32);
    pipe_barrier(PIPE_M);
}

__aicore__ __attribute__((always_inline)) inline void ln32_cube_run(
    GM_ADDR gm_ea, GM_ADDR gm_We, GM_ADDR gm_eout,
    int32_t s0_lo, int32_t s0_hi, int32_t s1_lo, int32_t s1_hi)
{
    AscendC::SetHF32Mode(false);
    set_fmatrix_b(32ULL | (1ULL << 16));
    Ln32CubeBufs cb = {
        (__cbuf__ float*)0u, (__cbuf__ float*)16384u, (__cbuf__ float*)65536u,
        (__cb__ float*)0u, (__ca__ float*)0u, (__ca__ float*)32768u,
        (__cc__ float*)0u, (__cc__ float*)32768u
    };
    int32_t m0 = (s0_hi - s0_lo + 255) >> 8;
    int32_t m1 = (s1_hi - s1_lo + 255) >> 8;
    int32_t nSlots = ((m0 > m1) ? m0 : m1) * 2;
    ln32_cube_init_wt_first(cb, gm_ea, gm_We, nSlots, s0_lo, s0_hi, s1_lo, s1_hi);
    int32_t slot = 0;
    uint32_t bmask = 0u;
    for (int32_t i = 0; i < nSlots; ++i) {
        Ln32Tile t = ln32_get_tile(i, s0_lo, s0_hi, s1_lo, s1_hi);
        if (t.cnt == 0) {
            continue;
        }
        int32_t ns = 1 - slot;
        ln32_cube_prefetch_next(cb, gm_ea, i + 1, nSlots, s0_lo, s0_hi, s1_lo, s1_hi, ns, bmask);
        __gm__ float* dst_gm = (__gm__ float*)gm_eout + (int64_t)t.pos * 32;
        bool reused = (bmask & (1u << slot)) != 0u;
        if (slot == 0) {
            ln32_cube_exec_ev<EVENT_ID0>(dst_gm, cb.l1_p0, cb.l0_p0, cb.l0_r0, cb.l0_wt, t.cnt, t.cp16, reused);
        } else {
            ln32_cube_exec_ev<EVENT_ID1>(dst_gm, cb.l1_p1, cb.l0_p1, cb.l0_r1, cb.l0_wt, t.cnt, t.cp16, reused);
        }
        bmask |= (1u << slot);
        slot = ns;
        if (t.sb == 0) {
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(12);
        } else {
            AscendC::CrossCoreSetFlag<0x2, PIPE_FIX>(13);
        }
    }
    ln32_cube_drain(bmask);
}

#endif

template <int32_t ACT>
MESH_ALIGN_4K
__aicore__ inline void k_mesh_lownode_d32_cube(
    GM_ADDR gm_node, GM_ADDR gm_ei, GM_ADDR gm_ea,
    GM_ADDR gm_We, GM_ADDR gm_be, GM_ADDR gm_Wn, GM_ADDR gm_bn,
    GM_ADDR gm_nout, GM_ADDR gm_eout,
    int32_t N, int32_t E, int32_t res)
{
    int32_t blk = (int32_t)get_block_idx();
    int32_t n_aic = (int32_t)get_block_num();
    int32_t n_aiv = n_aic * 2;
    int32_t g8 = E >> 3;
    int32_t s0_lo = safe_div_i32(g8 * (blk * 2), n_aiv) << 3;
    int32_t s0_hi = safe_div_i32(g8 * (blk * 2 + 1), n_aiv) << 3;
    int32_t s1_lo = s0_hi;
    int32_t s1_hi = safe_div_i32(g8 * (blk * 2 + 2), n_aiv) << 3;

    if ASCEND_IS_AIC {
#ifdef __DAV_C220_CUBE__
        ln32_cube_run(gm_ea, gm_We, gm_eout, s0_lo, s0_hi, s1_lo, s1_hi);
#endif
        return;
    }
    if ASCEND_IS_AIV {
#ifdef __DAV_C220_VEC__
        ln32_aiv_run<ACT>(gm_node, gm_ei, gm_We, gm_be, gm_Wn, gm_bn, gm_nout, gm_eout,
                          N, E, res, blk, n_aiv, s0_lo, s0_hi, s1_lo, s1_hi);
#endif
    }
}

}  // namespace mesh_mp_aiv

#endif  // MESH_MP_LOWNODE_D32_CUBE_H
