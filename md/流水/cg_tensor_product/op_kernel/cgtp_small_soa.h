/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_SMALL_SOA_H_
#define CGTP_SMALL_SOA_H_

#include "cgtp_common.h"

#ifdef __DAV_C220_VEC__
__aicore__ inline void soa_issue_dma(
    __gm__ const float* a, __gm__ const float* b, __gm__ const float* W,
    int32_t BN, int32_t w1, int32_t w2, int32_t tot_w,
    __ubuf__ float* ua_raw, __ubuf__ float* ua_c, __ubuf__ float* ub_raw, __ubuf__ float* uw)
{
    if (w1 == 1) {
        copy_gm_to_ubuf(ua_c, const_cast<__gm__ float*>(a), 0, 1, static_cast<uint16_t>((BN + 7) >> 3), 0, 0);
    } else {
        copy_gm_to_ubuf_align_b32(ua_raw, const_cast<__gm__ float*>(a), 0, static_cast<uint16_t>(BN),
                                  static_cast<uint32_t>(w1 * 4), 0, 0, 0u, 0u);
    }
    copy_gm_to_ubuf_align_b32(ub_raw, const_cast<__gm__ float*>(b), 0, static_cast<uint16_t>(BN),
                              static_cast<uint32_t>(w2 * 4), 0, 0, 0u, 0u);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    copy_gm_to_ubuf(uw, const_cast<__gm__ float*>(W), 0, 1, static_cast<uint16_t>((tot_w + 7) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
}

__aicore__ inline void soa_setup_va_regs(
    int32_t w1, int32_t width, __ubuf__ uint32_t* u_msk,
    __ubuf__ float* ua_raw, __ubuf__ float* ub_raw, __ubuf__ float* ua_c, __ubuf__ float* ub_c,
    __ubuf__ float* u_out, __ubuf__ float* u_tr, __ubuf__ float* u_trsh)
{
    uint64_t sva[16], dva[16];
    #pragma unroll
    for (int32_t i = 0; i < 8; ++i) {
        sva[i]         = reinterpret_cast<uint64_t>(ua_raw + i * 8);
        sva[8 + i]     = reinterpret_cast<uint64_t>(ub_raw + i * 8);
        dva[2 * i]     = reinterpret_cast<uint64_t>((w1 == 1) ? (u_trsh + i * 64) : (ua_c + i * 64));
        dva[2 * i + 1] = reinterpret_cast<uint64_t>(ub_c + i * 64);
    }
    set_va_reg_sb(VA0, dva); set_va_reg_sb(VA1, dva + 8);
    set_va_reg_sb(VA2, sva); set_va_reg_sb(VA3, sva + 8);

    if (width > 1) {
        if (width < 8) cgtp_v4_ns::init_lane_mask(u_msk, width, 8);
        uint64_t sva_o[16], dva_o[16];
        #pragma unroll
        for (int32_t i = 0; i < 8; ++i) {
            sva_o[i]         = reinterpret_cast<uint64_t>(u_out + i * 64);
            sva_o[8 + i]     = reinterpret_cast<uint64_t>(u_out + i * 64);
            dva_o[2 * i]     = reinterpret_cast<uint64_t>(u_tr + i * 8);
            dva_o[2 * i + 1] = reinterpret_cast<uint64_t>(u_trsh + i * 8);
        }
        set_va_reg_sb(VA4, dva_o); set_va_reg_sb(VA5, dva_o + 8);
        set_va_reg_sb(VA6, sva_o); set_va_reg_sb(VA7, sva_o + 8);
    }
}

__aicore__ inline void soa_contract(
    int32_t w1, int32_t w2, uint8_t q8, uint8_t k_rep,
    __ubuf__ float* ua_c, __ubuf__ float* ub_c, __ubuf__ float* uM,
    __ubuf__ float* u_t, __ubuf__ float* u_out)
{
    if (w1 == 1) {
        vmul(u_out, ub_c, uM, q8, 1, 1, 0, 8, 0, k_rep);
        pipe_barrier(PIPE_V);
        for (int32_t m2 = 1; m2 < w2; ++m2) {
            vmla(u_out, ub_c + m2 * 64, uM + m2 * 8, q8, 1, 1, 0, 8, 0, k_rep);
            pipe_barrier(PIPE_V);
        }
        vmul(u_out, u_out, ua_c, q8, 1, 1, 1, 8, 8, 0);
        return;
    }
    for (int32_t m1 = 0; m1 < w1; ++m1) {
        vmul(u_t + m1 * 16 * 64, ub_c, uM + (m1 * w2) * 8, q8, 1, 1, 0, 8, 0, k_rep);
    }
    pipe_barrier(PIPE_V);
    for (int32_t m2 = 1; m2 < w2; ++m2) {
        for (int32_t m1 = 0; m1 < w1; ++m1) {
            vmla(u_t + m1 * 16 * 64, ub_c + m2 * 64, uM + (m1 * w2 + m2) * 8, q8, 1, 1, 0, 8, 0, k_rep);
        }
        pipe_barrier(PIPE_V);
    }
    for (int32_t m1 = 0; m1 < w1; ++m1) {
        vmul(u_t + m1 * 16 * 64, u_t + m1 * 16 * 64, ua_c + m1 * 64, q8, 1, 1, 1, 8, 8, 0);
    }
    pipe_barrier(PIPE_V);
    vadd(u_out, u_t, u_t + 16 * 64, q8, 1, 1, 1, 8, 8, 8);
    if (w1 == 3) {
        pipe_barrier(PIPE_V);
        vadd(u_out, u_out, u_t + 32 * 64, q8, 1, 1, 1, 8, 8, 8);
    }
}

__aicore__ inline void soa_store_output(
    __gm__ float* out, int32_t BN, int32_t P, int32_t width, uint8_t vn_rep,
    __ubuf__ float* u_out, __ubuf__ float* u_tr, __ubuf__ float* u_pk, __ubuf__ uint32_t* u_msk)
{
    if (width == 1) {
        if (P > 1) {
            pipe_barrier(PIPE_V);
            for (int32_t p = 1; p < P; ++p) {
                vadd(u_out, u_out, u_out + p * 64, 1, 1, 1, 1, 8, 8, 8);
                if (p + 1 < P) pipe_barrier(PIPE_V);
            }
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        cgtp_v4_ns::write_out_vec(out, u_out, BN);
        return;
    }
    pipe_barrier(PIPE_V);
    scatter_vnchwconv_b32(VA4, VA6, vn_rep, (vn_rep > 1) ? 8u : 0u, (vn_rep > 1) ? 1u : 0u);
    if (width == 8) {
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        cgtp_v4_ns::write_out_vec(out, u_tr, BN * 8);
    } else {
        pipe_barrier(PIPE_V);
        set_vector_mask(-1ULL, -1ULL);
        vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(u_pk), reinterpret_cast<__ubuf__ uint32_t*>(u_tr),
                  u_msk, vn_rep, 1, 0, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        cgtp_v4_ns::write_out_vec(out, u_pk, BN * width);
    }
}
#endif

// Kernel 4: Unified Slim Small SOA
__aicore__ inline void k_v16_soa(
    __gm__ const float* a, __gm__ const float* b, __gm__ const float* W,
    __gm__ float* out, int32_t BN, uint64_t shape_bits)
{
#ifdef __DAV_C220_VEC__
    if (get_subblockid() != 0) return;
    const int32_t w1       = static_cast<int32_t>(shape_bits & 0x3FULL);
    const int32_t w2       = static_cast<int32_t>((shape_bits >> 6) & 0x3FULL);
    const int32_t lo       = static_cast<int32_t>((shape_bits >> 12) & 0xFFFULL);
    const int32_t width    = static_cast<int32_t>((shape_bits >> 24) & 0xFFFFULL);
    const int32_t P        = static_cast<int32_t>((shape_bits >> 40) & 0xFFFFULL);
    const int32_t K        = w1 * w2;
    const int32_t w_stride = lo * K;
    const int32_t tot_w    = P * w_stride;
    const uint8_t vn_rep   = static_cast<uint8_t>((BN + 7) >> 3);

    __ubuf__ uint32_t* u_msk  = reinterpret_cast<__ubuf__ uint32_t*>(256ULL);
    __ubuf__ float*    ua_raw = reinterpret_cast<__ubuf__ float*>(512ULL);
    __ubuf__ float*    ub_raw = reinterpret_cast<__ubuf__ float*>(1536ULL);
    __ubuf__ float*    uw     = reinterpret_cast<__ubuf__ float*>(2560ULL);
    __ubuf__ float*    ua_c   = reinterpret_cast<__ubuf__ float*>(4608ULL);
    __ubuf__ float*    ub_c   = reinterpret_cast<__ubuf__ float*>(6656ULL);
    __ubuf__ float*    u_t    = reinterpret_cast<__ubuf__ float*>(8704ULL);
    __ubuf__ float*    u_out  = reinterpret_cast<__ubuf__ float*>(20992ULL);
    __ubuf__ float*    u_tr   = reinterpret_cast<__ubuf__ float*>(25088ULL);
    __ubuf__ float*    u_trsh = reinterpret_cast<__ubuf__ float*>(27136ULL);
    __ubuf__ float*    u_pk   = reinterpret_cast<__ubuf__ float*>(29184ULL);
    __ubuf__ float*    uM     = reinterpret_cast<__ubuf__ float*>(31232ULL);

    soa_issue_dma(a, b, W, BN, w1, w2, tot_w, ua_raw, ua_c, ub_raw, uw);
    soa_setup_va_regs(w1, width, u_msk, ua_raw, ub_raw, ua_c, ub_c, u_out, u_tr, u_trsh);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID1);
    scatter_vnchwconv_b32(VA0, VA2, vn_rep, (vn_rep > 1) ? 1u : 0u, (vn_rep > 1) ? 8u : 0u);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    set_vector_mask(-1ULL, -1ULL);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(uM), reinterpret_cast<__ubuf__ uint32_t*>(uw),
          1, 8, static_cast<uint8_t>((tot_w + 7) >> 3));
    pipe_barrier(PIPE_V);

    set_vector_mask(0ULL, (1ULL << BN) - 1ULL);
    const uint8_t q8 = static_cast<uint8_t>((width == 1) ? P : width);
    const uint8_t k_rep = static_cast<uint8_t>((width == 1) ? w_stride : K);
    soa_contract(w1, w2, q8, k_rep, ua_c, ub_c, uM, u_t, u_out);
    soa_store_output(out, BN, P, width, vn_rep, u_out, u_tr, u_pk, u_msk);
#endif
}

#endif  // CGTP_SMALL_SOA_H_
