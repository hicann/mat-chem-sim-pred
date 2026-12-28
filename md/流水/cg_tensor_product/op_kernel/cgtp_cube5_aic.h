/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_CUBE5_AIC_H_
#define CGTP_CUBE5_AIC_H_

#include "cgtp_common.h"

namespace cgtp_v4_ns {

#ifdef __DAV_C220_CUBE__

struct AicCubeBuffers {
    __cbuf__ half* l1_b[3];
    __cbuf__ half* l1_a_hi[2];
    __cbuf__ half* l1_a_lo[2];
    __ca__ half*   l0a_hi;
    __ca__ half*   l0a_lo;
    __cb__ half*   l0b[3];
    __cc__ float*  l0c[2];

    __aicore__ inline void bind() {
        l1_b[0]    = reinterpret_cast<__cbuf__ half*>(0ULL);
        l1_b[1]    = reinterpret_cast<__cbuf__ half*>(8192ULL);
        l1_b[2]    = reinterpret_cast<__cbuf__ half*>(16384ULL);
        l1_a_hi[0] = reinterpret_cast<__cbuf__ half*>(24576ULL);
        l1_a_hi[1] = reinterpret_cast<__cbuf__ half*>(57344ULL);
        l1_a_lo[0] = reinterpret_cast<__cbuf__ half*>(90112ULL);
        l1_a_lo[1] = reinterpret_cast<__cbuf__ half*>(122880ULL);
        l0a_hi     = reinterpret_cast<__ca__ half*>(0ULL);
        l0a_lo     = reinterpret_cast<__ca__ half*>(32768ULL);
        l0b[0]     = reinterpret_cast<__cb__ half*>(0ULL);
        l0b[1]     = reinterpret_cast<__cb__ half*>(8192ULL);
        l0b[2]     = reinterpret_cast<__cb__ half*>(16384ULL);
        l0c[0]     = reinterpret_cast<__cc__ float*>(0ULL);
        l0c[1]     = reinterpret_cast<__cc__ float*>(65536ULL);
    }
};

static __aicore__ __attribute__((always_inline)) inline void aic_load_b_planes(
    const AicCubeBuffers& cb, const CubeSlotPtrs& sp, int32_t K16, int32_t W16)
{
    __gm__ half* gm_b[3] = { sp.b_hi, sp.b_lo, sp.b_2 };
    const uint16_t n_val = static_cast<uint16_t>(W16);
    const uint16_t d_val = static_cast<uint16_t>(K16);
    const uint8_t b_fracts = static_cast<uint8_t>((K16 >> 4) * (W16 >> 4));
    #pragma unroll
    for (int32_t p = 0; p < 3; ++p) {
        copy_gm_to_cbuf_multi_nd2nz_b16(cb.l1_b[p], const_cast<__gm__ half*>(gm_b[p]),
                                        0, 1, n_val, d_val, 0, d_val, n_val, 1, 0);
    }
    pipe_sync<PIPE_MTE2, PIPE_MTE1, EVENT_ID2>();
    #pragma unroll
    for (int32_t p = 0; p < 3; ++p) {
        load_cbuf_to_cb(cb.l0b[p], cb.l1_b[p], 0, b_fracts, 1, 0, 0, false, inc);
    }
    pipe_sync<PIPE_MTE1, PIPE_M, EVENT_ID2>();
}

static __aicore__ __attribute__((always_inline)) inline void aic_prefetch_a_slot(
    const AicCubeBuffers& cb, const CubeSlotPtrs& sp,
    int32_t slot, int32_t m_rows, uint16_t d_val, uint16_t k16_u16, uint16_t mat_stride, bool signal_free)
{
    const uint16_t n_sub = (m_rows > 128) ? 2u : 1u;
    const event_t ev = static_cast<event_t>(slot);
    CrossCoreWaitFlag(slot);
    wait_flag(PIPE_MTE1, PIPE_MTE2, ev);
    copy_gm_to_cbuf_multi_nd2nz_b16(cb.l1_a_hi[slot], const_cast<__gm__ half*>(sp.a_hi[slot]),
                                    0, n_sub, d_val, 128u, mat_stride, 128u, k16_u16, 1u, mat_stride);
    copy_gm_to_cbuf_multi_nd2nz_b16(cb.l1_a_lo[slot], const_cast<__gm__ half*>(sp.a_lo[slot]),
                                    0, n_sub, d_val, 128u, mat_stride, 128u, k16_u16, 1u, mat_stride);
    if (signal_free) {
        CrossCoreSetFlag<0x2, PIPE_MTE2>(2 + slot);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, ev);
}

static __aicore__ __attribute__((always_inline)) inline void aic_execute_5mad(
    const AicCubeBuffers& cb, int32_t slot, uint16_t m_cur, uint16_t k16, uint16_t w16,
    bool reuse_l0c, bool need_m_bar)
{
    const uint8_t init_uf = reuse_l0c ? 2u : 0u;
    __cc__ float* dst = cb.l0c[slot];
    mad(dst, cb.l0a_hi, cb.l0b[0], m_cur, k16, w16, init_uf, false, false, true);
    if (need_m_bar) pipe_barrier(PIPE_M);
    mad(dst, cb.l0a_hi, cb.l0b[1], m_cur, k16, w16, 0u, false, false, false);
    if (need_m_bar) pipe_barrier(PIPE_M);
    mad(dst, cb.l0a_hi, cb.l0b[2], m_cur, k16, w16, 0u, false, false, false);
    if (need_m_bar) pipe_barrier(PIPE_M);
    mad(dst, cb.l0a_lo, cb.l0b[0], m_cur, k16, w16, 0u, false, false, false);
    if (need_m_bar) pipe_barrier(PIPE_M);
    mad(dst, cb.l0a_lo, cb.l0b[1], m_cur, k16, w16, 3u, false, false, false);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void aic_process_tile(
    const GemmDesc& d, const AicCubeBuffers& cb, const CubeSlotPtrs& sp,
    int32_t K16, int32_t W16, int64_t tile_start, int64_t tile_cnt, int64_t ti)
{
    const int32_t s = static_cast<int32_t>(ti & 1);
    const event_t es = static_cast<event_t>(s);
    const int64_t m0 = (tile_start + ti) * CubeWsMap::kTileRows;
    const int64_t rem = d.BN - m0;
    const int32_t m_cur = static_cast<int32_t>((rem < CubeWsMap::kTileRows) ? rem : CubeWsMap::kTileRows);
    const int32_t m16 = ceil16(m_cur);
    const uint16_t n_sub = (m_cur > 128) ? 2u : 1u;
    const uint8_t a_fracts = static_cast<uint8_t>((n_sub * 8) * (K16 >> 4));

    wait_flag(PIPE_MTE2, PIPE_MTE1, es);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    load_cbuf_to_ca(cb.l0a_hi, cb.l1_a_hi[s], 0, a_fracts, 1, 0, 0, true, inc);
    load_cbuf_to_ca(cb.l0a_lo, cb.l1_a_lo[s], 0, a_fracts, 1, 0, 0, true, inc);
    set_flag(PIPE_MTE1, PIPE_MTE2, es);
    set_flag(PIPE_MTE1, PIPE_M, es);
    wait_flag(PIPE_MTE1, PIPE_M, es);

    const bool need_m_bar = ((m16 >> 4) * (W16 >> 4) < 10);
    const uint16_t k16_u16 = static_cast<uint16_t>(K16);
    aic_execute_5mad(cb, s, static_cast<uint16_t>(m_cur), k16_u16, static_cast<uint16_t>(W16), ti >= 2, need_m_bar);

    copy_matrix_cc_to_gm(d.out + m0 * d.width, cb.l0c[s], 0,
                         static_cast<uint16_t>(d.width), static_cast<uint16_t>(m_cur),
                         static_cast<uint16_t>(d.width), static_cast<uint16_t>(m16),
                         3, QuantMode_t::NoQuant, 0, false, true);
    CrossCoreSetFlag<0x2, PIPE_FIX>(4 + static_cast<int32_t>(ti % 3));

    if (ti + 1 < tile_cnt) {
        const int64_t next_m0 = (tile_start + ti + 1) * CubeWsMap::kTileRows;
        const int64_t nrem = d.BN - next_m0;
        const int32_t next_m = static_cast<int32_t>((nrem < CubeWsMap::kTileRows) ? nrem : CubeWsMap::kTileRows);
        const uint16_t d_val = (ti == 0) ? k16_u16 : static_cast<uint16_t>(d.K);
        const uint16_t mat_stride = static_cast<uint16_t>(K16 * 128);
        aic_prefetch_a_slot(cb, sp, 1 - s, next_m, d_val, k16_u16, mat_stride, ti + 3 < tile_cnt);
    }
}

__aicore__ inline void run_cube5_aic(
    const GemmDesc& d, const CubeSlotPtrs& sp,
    int32_t K16, int32_t W16, int64_t tile_start, int64_t tile_cnt)
{
    if (tile_cnt <= 0) {
        all_fence();
        return;
    }
    CrossCoreWaitFlag(7);
    CrossCoreSetFlag<0x2, PIPE_MTE2>(7);
    dcci(sp.meta, SINGLE_CACHE_LINE, CACHELINE_OUT);
    if (sp.meta[0] != 0) {
        all_fence();
        return;
    }

    set_padding(0);
    set_atomic_none();
    set_nd_para(0x1ULL);

    AicCubeBuffers cb;
    cb.bind();
    aic_load_b_planes(cb, sp, K16, W16);

    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);

    const uint16_t k16_u16 = static_cast<uint16_t>(K16);
    const uint16_t mat_stride = static_cast<uint16_t>(K16 * 128);
    const int64_t m0 = tile_start * CubeWsMap::kTileRows;
    const int64_t rem0 = d.BN - m0;
    const int32_t m_cur0 = static_cast<int32_t>((rem0 < CubeWsMap::kTileRows) ? rem0 : CubeWsMap::kTileRows);
    aic_prefetch_a_slot(cb, sp, 0, m_cur0, k16_u16, k16_u16, mat_stride, tile_cnt > 2);

    for (int64_t ti = 0; ti < tile_cnt; ++ti) {
        aic_process_tile(d, cb, sp, K16, W16, tile_start, tile_cnt, ti);
    }

    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID1);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    all_fence();
}

#endif // __DAV_C220_CUBE__

} // namespace cgtp_v4_ns

#endif  // CGTP_CUBE5_AIC_H_
