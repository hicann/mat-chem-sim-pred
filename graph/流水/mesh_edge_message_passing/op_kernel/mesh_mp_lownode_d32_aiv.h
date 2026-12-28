/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_LOWNODE_D32_AIV_H
#define MESH_MP_LOWNODE_D32_AIV_H

#include "mesh_mp_lownode_d32_aiv_part1.h"

namespace mesh_mp_aiv {

#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_finalize_acc128(
    const Ln32AivBufs& b, int32_t d0_val)
{
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    #pragma clang loop unroll(disable)
    for (int32_t nr = 64; nr >= 2; nr >>= 1) {
        vadd(b.u_msk, b.u_msk, b.u_msk + nr * 32, (uint8_t)(nr >> 1), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    set_mask_len(32);
    vadd(b.u_csum + (d0_val << 5), b.u_msk, b.u_msk + 32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

template <int32_t ACT>
__aicore__ __attribute__((always_inline)) inline void ln32_aiv_edge_loop(
    const Ln32AivBufs& b, Ln32AivState& st, __gm__ float* geo)
{
    int32_t eb_slot = 0;
    for (int32_t off = 0; off < st.e_cnt; off += 256) {
        int32_t len = (off + 256 <= st.e_cnt) ? 256 : (st.e_cnt - off);
        __ubuf__ float* cur_e = (eb_slot == 0) ? b.u_ebuf0 : b.u_ebuf1;
        ln32_aiv_edge_gather_load(b, st, geo, cur_e, off, len, eb_slot);
        ls_vact32_t<ACT>(cur_e, b.u_aff, b.u_wrk, len);
        bool defer_store = st.use_mid_pref && ((st.vid == 0 && off == 0) || (off == 256));
        if (!defer_store) {
            set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
            copy_ubuf_to_gm(geo + (int64_t)(st.e_lo + off) * 32, cur_e, 0, 1,
                            (uint16_t)((len * 32) >> 3), 0, 0);
            if (eb_slot == 0) {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
            } else {
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            }
            st.eb_used[eb_slot] = true;
        }
        eb_slot ^= 1;
        pipe_barrier(PIPE_V);
        set_mask_norm();
        set_vector_mask(0, ~0ULL);
        if (st.single_dst) {
            ln32_aiv_accum_single_dst(b, st, cur_e, len);
        } else {
            set_mask_len(32);
            uint32_t seen = 0u;
            ln32_aiv_scatter_add_32(b.u_csum, cur_e, b.u_dst_idx + off, len, seen);
            pipe_barrier(PIPE_V);
        }
    }
    if (st.acc128_used) {
        ln32_aiv_finalize_acc128(b, st.d0_val);
    }
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_mid_pref_sync(
    const Ln32AivBufs& b, Ln32AivState& st, __gm__ float* geo, int32_t len1)
{
    AscendC::CrossCoreWaitFlag(11);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(geo + (int64_t)st.vid * 64, b.u_csum, 0, 1, 8, 0, 0);
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(10);
    if (len1 > 0) {
        copy_ubuf_to_gm(geo + (int64_t)(st.e_lo + 256) * 32, b.u_ebuf1, 0, 1,
                        (uint16_t)((len1 * 32) >> 3), 0, 0);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        st.eb_used[1] = true;
    }
    AscendC::CrossCoreWaitFlag(10);
    __ubuf__ float* u_pref = b.u_aff + 2048;
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vmuls(u_pref, b.u_csum, 0.5f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (st.vid > 0) {
        copy_gm_to_ubuf(b.u_aff, geo, 0, 1, (uint16_t)(st.vid * 8), 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
        int32_t rem = st.vid;
        while (rem > 1) {
            int32_t h = rem >> 1;
            vadd(b.u_aff, b.u_aff, b.u_aff + h * 64, (uint8_t)h, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            if (rem & 1) {
                vadd(b.u_aff, b.u_aff, b.u_aff + (rem - 1) * 64, 1, 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
            rem = h;
        }
        vadd(u_pref, u_pref, b.u_aff, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_mid_pref_single(
    const Ln32AivBufs& b, int32_t d0_val, int32_t len0, int32_t len1)
{
    __ubuf__ float* u_pref = b.u_aff + 2048;
    __ubuf__ float* u_base_pair = b.u_aff + 2112;
    set_mask_len(32);
    vadds(u_base_pair, u_pref + (d0_val << 5), 0.0f, 1, 1, 1, 8, 8);
    vadds(u_base_pair + 32, u_pref + (d0_val << 5), 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vadds(b.u_msk, u_base_pair, 0.0f, 16, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    for (int32_t idx = 0; idx < len0; idx += 32) {
        int32_t c = (idx + 32 <= len0) ? 32 : (len0 - idx);
        vadd(b.u_msk, b.u_msk, b.u_ebuf0 + idx * 32, (uint8_t)(c >> 1), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    for (int32_t idx = 0; idx < len1; idx += 32) {
        int32_t c = (idx + 32 <= len1) ? 32 : (len1 - idx);
        vadd(b.u_msk, b.u_msk, b.u_ebuf1 + idx * 32, (uint8_t)(c >> 1), 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    vsub(b.u_msk, b.u_msk, u_base_pair, 16, 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    vadd(b.u_msk, b.u_msk, b.u_msk + 512, 8, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b.u_msk, b.u_msk, b.u_msk + 256, 4, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b.u_msk, b.u_msk, b.u_msk + 128, 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(b.u_msk, b.u_msk, b.u_msk + 64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_len(32);
    vadd(b.u_csum + (d0_val << 5), b.u_msk, b.u_msk + 32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_mid_pref_multi(
    const Ln32AivBufs& b, int32_t len0, int32_t len1)
{
    __ubuf__ float* u_pref = b.u_aff + 2048;
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vadds(b.u_wrk, u_pref, 0.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_len(32);
    uint32_t seen = 0u;
    ln32_aiv_scatter_add_32(b.u_wrk, b.u_ebuf0, b.u_dst_idx, len0, seen);
    ln32_aiv_scatter_add_32(b.u_wrk, b.u_ebuf1, b.u_dst_idx + 256, len1, seen);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vsub(b.u_csum, b.u_wrk, u_pref, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_atomic_publish(
    const Ln32AivBufs& b, const Ln32AivState& st,
    GM_ADDR gm_Wn, GM_ADDR gm_bn, __gm__ float* gno)
{
    if (st.eb_used[0]) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
    if (st.eb_used[1]) {
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
    }
    if (st.vid == 0) {
        set_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID2);
        copy_gm_to_ubuf(b.u_wnn, const_cast<__gm__ float*>((__gm__ const float*)gm_Wn), 0, 1, 256, 0, 0);
        copy_gm_to_ubuf(b.u_bnv, const_cast<__gm__ float*>((__gm__ const float*)gm_bn), 0, 1, 4, 0, 0);
        set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    }
    AscendC::CrossCoreWaitFlag(14);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    pipe_barrier(PIPE_MTE3);
    set_atomic_f32();
    set_atomic_add();
    if (st.single_dst) {
        copy_ubuf_to_gm(gno + (int64_t)(st.d0_val << 5), b.u_csum + (st.d0_val << 5), 0, 1, 4, 0, 0);
    } else {
        copy_ubuf_to_gm(gno, b.u_csum, 0, 1, (uint16_t)(st.N * 4), 0, 0);
    }
    pipe_barrier(PIPE_MTE3);
    set_atomic_none();
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(15);
    AscendC::CrossCoreWaitFlag(15);
}

template <int32_t ACT>
__aicore__ __attribute__((always_inline)) inline void ln32_aiv_vid0_node_out(
    const Ln32AivBufs& b, const Ln32AivState& st, __gm__ float* gno, __gm__ float* geo)
{
    if (st.use_mid_pref) {
        int32_t len0 = (st.e_cnt <= 256) ? st.e_cnt : 256;
        copy_ubuf_to_gm(geo, b.u_ebuf0, 0, 1, (uint16_t)((len0 * 32) >> 3), 0, 0);
    }
    copy_gm_to_ubuf(b.u_tot, gno, 0, 1, (uint16_t)(st.N * 4), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    ln32_aiv_brcb_32(b.u_aff, b.u_nd, st.N);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    #pragma clang loop unroll(disable)
    for (int32_t n = 0; n < st.N; ++n) {
        vmul(b.u_msk + n * 1024, b.u_aff + n * 1024, b.u_wnn, 16, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    ln32_aiv_brcb_32(b.u_aff, b.u_tot, st.N);
    pipe_barrier(PIPE_V);
    #pragma clang loop unroll(disable)
    for (int32_t n = 0; n < st.N; ++n) {
        vmul(b.u_wrk + n * 1024, b.u_aff + n * 1024, b.u_wng, 16, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    ln32_aiv_reduce_dual_1024(b.u_out, b.u_tot, b.u_msk, b.u_wrk, st.N);
    vadd(b.u_out, b.u_out, b.u_bnv, (uint8_t)st.N, 1, 1, 1, 4, 4, 0);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vadd(b.u_out, b.u_out, b.u_tot, st.n64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    ls_vact32_t<ACT>(b.u_out, b.u_aff, b.u_wrk, st.N);
    if (st.res) {
        pipe_barrier(PIPE_V);
        set_mask_norm();
        set_vector_mask(0, ~0ULL);
        vadd(b.u_out, b.u_out, b.u_nd, st.n64, 1, 1, 1, 8, 8, 8);
    }
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(gno, b.u_out, 0, 1, (uint16_t)(st.N * 4), 0, 0);
}

template <int32_t ACT>
__aicore__ __attribute__((always_inline)) inline void ln32_aiv_run(
    GM_ADDR gm_node, GM_ADDR gm_ei, GM_ADDR gm_We, GM_ADDR gm_be,
    GM_ADDR gm_Wn, GM_ADDR gm_bn, GM_ADDR gm_nout, GM_ADDR gm_eout,
    int32_t N, int32_t E, int32_t res, int32_t blk, int32_t n_aiv,
    int32_t s0_lo, int32_t s0_hi, int32_t s1_lo, int32_t s1_hi)
{
    set_atomic_none();
    int32_t g8 = E >> 3;
    int32_t sub = (int32_t)get_subblockid();
    int32_t e_lo = (sub == 0) ? s0_lo : s1_lo;
    int32_t e_hi = (sub == 0) ? s0_hi : s1_hi;
    int32_t e_cnt = e_hi - e_lo;
    int32_t max_e_aiv = safe_div_i32(g8 + n_aiv - 1, n_aiv) << 3;
    int32_t min_e_aiv = safe_div_i32(g8, n_aiv) << 3;
    bool use_mid_pref = (N == 2 && n_aiv <= 32 && max_e_aiv <= 512 && min_e_aiv >= 4 * n_aiv);
    Ln32AivState st = {
        N, E, res, sub, blk * 2 + sub, e_lo, e_cnt, use_mid_pref,
        (uint8_t)((N + 1) >> 1), (uint8_t)((e_cnt + 63) >> 6), 0, true, false, {false, false}
    };
    Ln32AivBufs b = ln32_aiv_init_bufs();
    auto* gno = (__gm__ float*)gm_nout;
    auto* geo = (__gm__ float*)gm_eout;
    ln32_aiv_init_and_loads(b, st, gm_node, gm_ei, gm_We, gm_be, gm_nout);
    ln32_aiv_precompute_nd(b, st);
    ln32_aiv_edge_loop<ACT>(b, st, geo);
    if (st.use_mid_pref) {
        int32_t len0 = (st.e_cnt <= 256) ? st.e_cnt : 256;
        int32_t len1 = st.e_cnt - len0;
        ln32_aiv_mid_pref_sync(b, st, geo, len1);
        if (st.single_dst) {
            ln32_aiv_mid_pref_single(b, st.d0_val, len0, len1);
        } else {
            ln32_aiv_mid_pref_multi(b, len0, len1);
        }
    }
    ln32_aiv_atomic_publish(b, st, gm_Wn, gm_bn, gno);
    if (st.vid == 0) {
        ln32_aiv_vid0_node_out<ACT>(b, st, gno, geo);
    }
}

#endif

}  // namespace mesh_mp_aiv

#endif  // MESH_MP_LOWNODE_D32_AIV_H
