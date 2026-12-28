/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MESH_MP_LOWNODE_D32_AIV_PART1_H
#define MESH_MP_LOWNODE_D32_AIV_PART1_H

#include "mesh_mp_aiv_utils.h"

namespace mesh_mp_aiv {

#ifdef __DAV_C220_VEC__

struct Ln32AivBufs {
    __ubuf__ float* u_nd;
    __ubuf__ float* u_bias;
    __ubuf__ float* u_ps;
    __ubuf__ float* u_pd;
    __ubuf__ float* u_csum;
    __ubuf__ float* u_out;
    __ubuf__ float* u_tot;
    __ubuf__ float* u_bnv;
    __ubuf__ float* u_b0;
    __ubuf__ float* u_ws;
    __ubuf__ float* u_wd;
    __ubuf__ float* u_ebuf0;
    __ubuf__ float* u_ebuf1;
    __ubuf__ float* u_aff;
    __ubuf__ float* u_msk;
    __ubuf__ float* u_wrk;
    __ubuf__ int32_t* u_si;
    __ubuf__ int32_t* u_dst_idx;
    __ubuf__ uint32_t* u_soff;
    __ubuf__ uint32_t* u_doff;
    __ubuf__ float* u_dst_flt;
    __ubuf__ uint64_t* u_eqm;
    __ubuf__ float* u_wnn;
    __ubuf__ float* u_wng;
};

struct Ln32AivState {
    int32_t N;
    int32_t E;
    int32_t res;
    int32_t sub;
    int32_t vid;
    int32_t e_lo;
    int32_t e_cnt;
    bool use_mid_pref;
    uint8_t n64;
    uint8_t nrep_i;
    int32_t d0_val;
    bool single_dst;
    bool acc128_used;
    bool eb_used[2];
};

__aicore__ __attribute__((always_inline)) inline Ln32AivBufs ln32_aiv_init_bufs()
{
    Ln32AivBufs b = {
        (__ubuf__ float*)0, (__ubuf__ float*)1024, (__ubuf__ float*)1280,
        (__ubuf__ float*)2304, (__ubuf__ float*)3328, (__ubuf__ float*)4352,
        (__ubuf__ float*)5376, (__ubuf__ float*)6400, (__ubuf__ float*)6656,
        (__ubuf__ float*)7168, (__ubuf__ float*)11264, (__ubuf__ float*)16384,
        (__ubuf__ float*)49152, (__ubuf__ float*)81920, (__ubuf__ float*)114688,
        (__ubuf__ float*)147456, (__ubuf__ int32_t*)180224, (__ubuf__ int32_t*)182528,
        (__ubuf__ uint32_t*)184832, (__ubuf__ uint32_t*)187136, (__ubuf__ float*)189440,
        (__ubuf__ uint64_t*)191744, (__ubuf__ float*)49152, (__ubuf__ float*)53248
    };
    return b;
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_brcb_32(
    __ubuf__ float* u_aff, const __ubuf__ float* src, int32_t N)
{
    for (int32_t sh = 0; sh < 32; sh += 8) {
        vbrcb((__ubuf__ uint32_t*)(u_aff + sh), (__ubuf__ uint32_t*)src, 4, 32, (uint8_t)(N * 4));
    }
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_reduce_dual_1024(
    __ubuf__ float* dst0, __ubuf__ float* dst1,
    __ubuf__ float* u_msk, __ubuf__ float* u_wrk, int32_t N)
{
    #pragma clang loop unroll(disable)
    for (int32_t st = 512; st >= 64; st >>= 1) {
        uint8_t rr = (uint8_t)(st >> 6);
        #pragma clang loop unroll(disable)
        for (int32_t n = 0; n < N; ++n) {
            vadd(u_msk + n * 1024, u_msk + n * 1024, u_msk + n * 1024 + st, rr, 1, 1, 1, 8, 8, 8);
            vadd(u_wrk + n * 1024, u_wrk + n * 1024, u_wrk + n * 1024 + st, rr, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
    }
    set_mask_len(32);
    #pragma clang loop unroll(disable)
    for (int32_t n = 0; n < N; ++n) {
        vadd(dst0 + n * 32, u_msk + n * 1024, u_msk + n * 1024 + 32, 1, 1, 1, 1, 8, 8, 8);
        vadd(dst1 + n * 32, u_wrk + n * 1024, u_wrk + n * 1024 + 32, 1, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_scatter_add_32(
    __ubuf__ float* dst_buf, const __ubuf__ float* src_buf,
    const __ubuf__ int32_t* idx_buf, int32_t len, uint32_t& seen)
{
    #pragma clang loop unroll(disable)
    for (int32_t i = 0; i < len; ++i) {
        int32_t d = idx_buf[i];
        if (seen & (1u << d)) {
            pipe_barrier(PIPE_V);
            seen = 0u;
        }
        vadd(dst_buf + (d << 5), dst_buf + (d << 5),
             const_cast<__ubuf__ float*>(src_buf + i * 32), 1, 1, 1, 1, 8, 8, 8);
        seen |= (1u << d);
    }
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_init_and_loads(
    const Ln32AivBufs& b, Ln32AivState& st,
    GM_ADDR gm_node, GM_ADDR gm_ei, GM_ADDR gm_We, GM_ADDR gm_be, GM_ADDR gm_nout)
{
    auto* gn = (__gm__ const float*)gm_node;
    auto* gei = (__gm__ const int32_t*)gm_ei;
    auto* gWe = (__gm__ const float*)gm_We;
    auto* gbe = (__gm__ const float*)gm_be;
    auto* gno = (__gm__ float*)gm_nout;
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vector_dup(b.u_csum, 0.0f, st.n64, 1, 1, 8, 8);
    if (st.vid == 0) {
        vector_dup(b.u_tot, 0.0f, st.n64, 1, 1, 8, 8);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm(gno, b.u_tot, 0, 1, (uint16_t)(st.N * 4), 0, 0);
    }
    AscendC::CrossCoreSetFlag<0x0, PIPE_MTE3>(14);
    copy_gm_to_ubuf(b.u_nd, const_cast<__gm__ float*>(gn), 0, 1, (uint16_t)(st.N * 4), 0, 0);
    copy_gm_to_ubuf(b.u_bias, const_cast<__gm__ float*>(gbe), 0, 1, 4, 0, 0);
    copy_gm_to_ubuf(b.u_si, const_cast<__gm__ int32_t*>(gei + st.e_lo), 0, 1,
                    (uint16_t)(st.e_cnt >> 3), 0, 0);
    copy_gm_to_ubuf(b.u_dst_idx, const_cast<__gm__ int32_t*>(gei + st.E + st.e_lo), 0, 1,
                    (uint16_t)(st.e_cnt >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    copy_gm_to_ubuf(b.u_ws, const_cast<__gm__ float*>(gWe), 0, 1, 256, 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    vconv_s322f32(b.u_wrk, b.u_si, st.nrep_i, 1, 1, 8, 8);
    vconv_s322f32(b.u_dst_flt, b.u_dst_idx, st.nrep_i, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(b.u_wrk, b.u_wrk, 128.0f, st.nrep_i, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32r((__ubuf__ int32_t*)b.u_soff, b.u_wrk, st.nrep_i, 1, 1, 8, 8);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    st.d0_val = b.u_dst_idx[0];
    vcmpvs_eq((__ubuf__ uint8_t*)b.u_eqm, b.u_dst_flt, (float)st.d0_val, st.nrep_i, 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID0);
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_precompute_nd(
    const Ln32AivBufs& b, Ln32AivState& st)
{
    ln32_aiv_brcb_32(b.u_aff, b.u_nd, st.N);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    pipe_barrier(PIPE_V);
    set_mask_norm();
    set_vector_mask(0, ~0ULL);
    #pragma clang loop unroll(disable)
    for (int32_t n = 0; n < st.N; ++n) {
        vmul(b.u_msk + n * 1024, b.u_aff + n * 1024, b.u_ws, 16, 1, 1, 1, 8, 8, 8);
        vmul(b.u_wrk + n * 1024, b.u_aff + n * 1024, b.u_wd, 16, 1, 1, 1, 8, 8, 8);
    }
    pipe_barrier(PIPE_V);
    ln32_aiv_reduce_dual_1024(b.u_ps, b.u_pd, b.u_msk, b.u_wrk, st.N);
    vadd(b.u_pd, b.u_pd, b.u_bias, (uint8_t)st.N, 1, 1, 1, 4, 4, 0);
    pipe_barrier(PIPE_V);

    wait_flag(PIPE_V, PIPE_S, EVENT_ID0);
    st.single_dst = true;
    int32_t nw = (st.e_cnt + 63) >> 6;
    for (int32_t w = 0; w < nw; ++w) {
        int32_t rem = st.e_cnt - (w << 6);
        uint64_t msk = (rem >= 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
        if ((b.u_eqm[w] & msk) != msk) {
            st.single_dst = false;
            break;
        }
    }
    if (st.single_dst) {
        set_mask_len(32);
        vadds(b.u_b0, b.u_pd + st.d0_val * 32, 0.0f, 1, 1, 1, 8, 8);
        vadds(b.u_b0 + 32, b.u_pd + st.d0_val * 32, 0.0f, 1, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    } else {
        set_mask_norm();
        set_vector_mask(0, ~0ULL);
        vmuls(b.u_wrk, b.u_dst_flt, 128.0f, st.nrep_i, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vconv_f322s32r((__ubuf__ int32_t*)b.u_doff, b.u_wrk, st.nrep_i, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
    }
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_reduce_small_tile(
    const Ln32AivBufs& b, __ubuf__ float* cur_e, int32_t len, int32_t d0_val)
{
    int32_t hf = len >> 1;
    vadd(b.u_aff, cur_e, cur_e + hf * 32, (uint8_t)(hf >> 1), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    int32_t nr = hf;
    while (nr > 1) {
        int32_t h2 = nr >> 1;
        int32_t rf = (h2 * 32) >> 6;
        if (rf > 0) {
            set_vector_mask(0, ~0ULL);
            vadd(b.u_aff, b.u_aff, b.u_aff + h2 * 32, (uint8_t)rf, 1, 1, 1, 8, 8, 8);
        }
        if (h2 & 1) {
            int32_t o32 = rf * 64;
            set_vector_mask(0, (1ULL << 32) - 1ULL);
            vadd(b.u_aff + o32, b.u_aff + o32, b.u_aff + h2 * 32 + o32, 1, 1, 1, 1, 8, 8, 8);
        }
        pipe_barrier(PIPE_V);
        if (nr & 1) {
            set_vector_mask(0, (1ULL << 32) - 1ULL);
            vadd(b.u_aff, b.u_aff, b.u_aff + (nr - 1) * 32, 1, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        nr = h2;
    }
    set_vector_mask(0, (1ULL << 32) - 1ULL);
    vadd(b.u_csum + (d0_val << 5), b.u_csum + (d0_val << 5), b.u_aff, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_accum_single_dst(
    const Ln32AivBufs& b, Ln32AivState& st, __ubuf__ float* cur_e, int32_t len)
{
    if (!st.acc128_used && len == 256) {
        vadd(b.u_msk, cur_e, cur_e + 4096, 64, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        st.acc128_used = true;
        return;
    }
    if (st.acc128_used) {
        if (len >= 128) {
            vadd(b.u_msk, b.u_msk, cur_e, 64, 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
            int32_t rem = len - 128;
            if (rem > 0) {
                vadd(b.u_msk, b.u_msk, cur_e + 4096, (uint8_t)(rem >> 1), 1, 1, 1, 8, 8, 8);
                pipe_barrier(PIPE_V);
            }
        } else {
            vadd(b.u_msk, b.u_msk, cur_e, (uint8_t)(len >> 1), 1, 1, 1, 8, 8, 8);
            pipe_barrier(PIPE_V);
        }
        return;
    }
    ln32_aiv_reduce_small_tile(b, cur_e, len, st.d0_val);
}

__aicore__ __attribute__((always_inline)) inline void ln32_aiv_edge_gather_load(
    const Ln32AivBufs& b, Ln32AivState& st, __gm__ float* geo,
    __ubuf__ float* cur_e, int32_t off, int32_t len, int32_t eb_slot)
{
    int32_t nel = len * 32;
    uint8_t r64 = (uint8_t)(nel >> 6);
    vgather_rows_f32(b.u_aff, b.u_ps, b.u_soff + off, len, 32);
    if (st.single_dst) {
        pipe_barrier(PIPE_V);
        set_mask_norm();
        set_vector_mask(0, ~0ULL);
        vadd(b.u_aff, b.u_aff, b.u_b0, r64, 1, 1, 1, 8, 8, 0);
        pipe_barrier(PIPE_V);
    } else {
        vgather_rows_f32(b.u_wrk, b.u_pd, b.u_doff + off, len, 32);
        pipe_barrier(PIPE_V);
        set_mask_norm();
        set_vector_mask(0, ~0ULL);
        vadd(b.u_aff, b.u_aff, b.u_wrk, r64, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
    }
    if (st.sub == 0) {
        AscendC::CrossCoreWaitFlag(12);
    } else {
        AscendC::CrossCoreWaitFlag(13);
    }
    if (st.eb_used[eb_slot]) {
        if (eb_slot == 0) {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        } else {
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        }
    }
    copy_gm_to_ubuf(cur_e, geo + (int64_t)(st.e_lo + off) * 32, 0, 1, (uint16_t)(nel >> 3), 0, 0);
    if (st.use_mid_pref && off == 0) {
        AscendC::CrossCoreSetFlag<0x0, PIPE_MTE2>(11);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    vadd(cur_e, cur_e, b.u_aff, r64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
}

#endif

}  // namespace mesh_mp_aiv

#endif  // MESH_MP_LOWNODE_D32_AIV_PART1_H
