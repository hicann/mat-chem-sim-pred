/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_EFT_CORE_H
#define QIJI_NL_KUNIT_EFT_CORE_H

#include "kunit_nl_exact_dist.h"
#include "kunit_nl_vec_eft.h"

namespace qiji_nl_pbc {

__aicore__ inline void build_slab_index_seqs(
    __ubuf__ uint32_t* c_idx, __ubuf__ uint32_t* off_seq,
    __ubuf__ float* neg_seq, int32_t pad_n) {
    for (int32_t j = 0; j < pad_n; ++j) {
        c_idx[j] = nl_u32(j);
        off_seq[j] = nl_u32(j * 12);
        neg_seq[j] = -static_cast<float>(j);
    }
}

__aicore__ NL_SEC_HOT void micro_nondiag_wrap_vec(
    __ubuf__ float* v_dx, __ubuf__ float* v_dy, __ubuf__ float* v_dz,
    __ubuf__ float* v_tx, __ubuf__ float* v_ty, __ubuf__ float* v_tz,
    const float* L, const float* inv, uint8_t vrep) {
    VectorAlu alu;
    PipeSync sync;
    alu.scale(v_tx, v_dx, inv[0], vrep);
    alu.scale(v_ty, v_dx, inv[1], vrep);
    alu.scale(v_tz, v_dx, inv[2], vrep);
    sync.barrier<PIPE_V>();
    alu.axpy(v_tx, v_dy, inv[3], vrep);
    alu.axpy(v_ty, v_dy, inv[4], vrep);
    alu.axpy(v_tz, v_dy, inv[5], vrep);
    sync.barrier<PIPE_V>();
    alu.axpy(v_tx, v_dz, inv[6], vrep);
    alu.axpy(v_ty, v_dz, inv[7], vrep);
    alu.axpy(v_tz, v_dz, inv[8], vrep);
    sync.barrier<PIPE_V>();
    alu.rint_f(v_tx, v_tx, vrep);
    alu.rint_f(v_ty, v_ty, vrep);
    alu.rint_f(v_tz, v_tz, vrep);
    sync.barrier<PIPE_V>();
    alu.axpy(v_dx, v_tx, -L[0], vrep);
    alu.axpy(v_dy, v_tx, -L[1], vrep);
    alu.axpy(v_dz, v_tx, -L[2], vrep);
    sync.barrier<PIPE_V>();
    alu.axpy(v_dx, v_ty, -L[3], vrep);
    alu.axpy(v_dy, v_ty, -L[4], vrep);
    alu.axpy(v_dz, v_ty, -L[5], vrep);
    sync.barrier<PIPE_V>();
    alu.axpy(v_dx, v_tz, -L[6], vrep);
    alu.axpy(v_dy, v_tz, -L[7], vrep);
    alu.axpy(v_dz, v_tz, -L[8], vrep);
    sync.barrier<PIPE_V>();
}

__aicore__ inline void vec_pbc_d2_row(
    __ubuf__ float* v_d2, __ubuf__ float* v_dx, __ubuf__ float* v_dy, __ubuf__ float* v_dz,
    __ubuf__ float* v_tx, __ubuf__ float* v_ty, __ubuf__ float* v_tz,
    __ubuf__ float* neg_px, __ubuf__ float* neg_py, __ubuf__ float* neg_pz,
    float pix, float piy, float piz, const float* L, const float* inv,
    bool is_diag, uint8_t vrep) {
    VectorAlu alu;
    PipeSync sync;
    alu.mask_full();
    alu.bias(v_dx, neg_px, pix, vrep);
    alu.bias(v_dy, neg_py, piy, vrep);
    alu.bias(v_dz, neg_pz, piz, vrep);
    sync.barrier<PIPE_V>();
    if (is_diag) {
        alu.scale(v_tx, v_dx, inv[0], vrep);
        alu.scale(v_ty, v_dy, inv[4], vrep);
        alu.scale(v_tz, v_dz, inv[8], vrep);
        sync.barrier<PIPE_V>();
        alu.rint_f(v_tx, v_tx, vrep);
        alu.rint_f(v_ty, v_ty, vrep);
        alu.rint_f(v_tz, v_tz, vrep);
        sync.barrier<PIPE_V>();
        alu.axpy(v_dx, v_tx, -L[0], vrep);
        alu.axpy(v_dy, v_ty, -L[4], vrep);
        alu.axpy(v_dz, v_tz, -L[8], vrep);
        sync.barrier<PIPE_V>();
    } else {
        micro_nondiag_wrap_vec(v_dx, v_dy, v_dz, v_tx, v_ty, v_tz, L, inv, vrep);
    }
    alu.mul(v_dx, v_dx, v_dx, vrep);
    alu.mul(v_dy, v_dy, v_dy, vrep);
    alu.mul(v_dz, v_dz, v_dz, vrep);
    sync.barrier<PIPE_V>();
    alu.add(v_d2, v_dx, v_dy, vrep);
    sync.barrier<PIPE_V>();
    alu.add(v_d2, v_d2, v_dz, vrep);
    sync.barrier<PIPE_V>();
}

__aicore__ inline void resolve_exact_ties_soa(
    int32_t cnt, int32_t K, int32_t row_i,
    __ubuf__ const float* px, __ubuf__ const float* py, __ubuf__ const float* pz,
    const float* L, const float* inv, bool is_diag,
    float rc2_h, float rc2_l, float* bestD, int32_t* bestJ, int32_t& out_cnt) {
    float pix = px[row_i];
    float piy = py[row_i];
    float piz = pz[row_i];
    int32_t kept = 0;
    float tmpD[NlLimits::kTopKLimit];
    int32_t tmpJ[NlLimits::kTopKLimit];
    int32_t limit = (cnt < NlLimits::kTopKLimit) ? cnt : nl_i32(NlLimits::kTopKLimit);
    for (int32_t t = 0; t < limit; ++t) {
        int32_t j = bestJ[t];
        float d_exact = 0.0f;
        if (eval_exact_pair_dist(pix, piy, piz, px[j], py[j], pz[j],
            L, inv, is_diag, rc2_h, rc2_l, d_exact)) {
            insert_candidate_topk(d_exact, j, K, tmpD, tmpJ, kept);
        }
    }
    for (int32_t t = 0; t < kept; ++t) {
        bestD[t] = tmpD[t];
        bestJ[t] = tmpJ[t];
    }
    out_cnt = kept;
}

__aicore__ inline void deinterleave_pos_soa(
    __ubuf__ float* ub_pos, __ubuf__ float* px, __ubuf__ float* py, __ubuf__ float* pz,
    __ubuf__ float* neg_px, __ubuf__ float* neg_py, __ubuf__ float* neg_pz,
    __ubuf__ uint32_t* ub_off3, int32_t n_atoms) {
    VectorAlu alu;
    PipeSync sync;
    for (int32_t k = 0; k < 64; ++k) {
        ub_off3[k] = nl_u32(k * 12);
    }
    sync.handoff<PIPE_S, PIPE_V, EVENT_ID0>();
    int32_t n_pad = (n_atoms + 63) & ~63;
    alu.mask_full();
    for (int32_t t0 = 0; t0 < n_pad; t0 += 64) {
        uint32_t bx = nl_u32(reinterpret_cast<uint64_t>(ub_pos + t0 * 3 + 0));
        uint32_t by = nl_u32(reinterpret_cast<uint64_t>(ub_pos + t0 * 3 + 1));
        uint32_t bz = nl_u32(reinterpret_cast<uint64_t>(ub_pos + t0 * 3 + 2));
        alu.gather_u32(ub_ptr<uint32_t>(px + t0), ub_off3, bx, 8, 1);
        alu.gather_u32(ub_ptr<uint32_t>(py + t0), ub_off3, by, 8, 1);
        alu.gather_u32(ub_ptr<uint32_t>(pz + t0), ub_off3, bz, 8, 1);
    }
    sync.barrier<PIPE_V>();
    uint8_t vrep = nl_u8(n_pad >> 6);
    alu.scale(neg_px, px, -1.0f, vrep);
    alu.scale(neg_py, py, -1.0f, vrep);
    alu.scale(neg_pz, pz, -1.0f, vrep);
    sync.barrier<PIPE_V>();
}

__aicore__ inline void compute_box_margins(
    const float* L, float max_p, float r_cut, bool is_diag,
    float& rc_hi, float& rc_lo, float& tie_tol, bool& need_ds) {
    float max_L = 0.0f;
    for (int t = 0; t < 9; ++t) {
        float a = nl_abs_f32(L[t]);
        if (a > max_L) {
            max_L = a;
        }
    }
    float rc2 = r_cut * r_cut;
    float dvec_err = 3.0f * 1.1920929e-7f * (max_p + max_L + 1.0f);
    float d2_margin = 1.0e-4f * rc2;
    if (4.0f * r_cut * dvec_err > d2_margin) {
        d2_margin = 4.0f * r_cut * dvec_err;
    }
    rc_hi = rc2 + d2_margin;
    rc_lo = rc2 - d2_margin;
    if (rc_lo < 0.0f) {
        rc_lo = 0.0f;
    }
    float rc_scale = (r_cut > 1.0f) ? r_cut : 1.0f;
    tie_tol = 4.0e-6f * rc_scale;
    if (4.0f * dvec_err > tie_tol) {
        tie_tol = 4.0f * dvec_err;
    }
    need_ds = (!is_diag) || (max_p > 64.0f) || (dvec_err > 2.0e-5f * rc_scale);
}

struct NlBoxGeomState {
    float L[9];
    float inv[9];
    float inv_l[9];
    bool is_diag;
    bool need_ds;
    float rc_hi;
    float rc_lo;
    float rc2_h;
    float rc2_l;
    float tie_tol;
};

__aicore__ inline float nl_scan_max_abs_soa(
    __ubuf__ const float* px, __ubuf__ const float* py,
    __ubuf__ const float* pz, int32_t count) {
    float max_p = 0.0f;
    for (int32_t j = 0; j < count; ++j) {
        float ax = nl_abs_f32(px[j]);
        float ay = nl_abs_f32(py[j]);
        float az = nl_abs_f32(pz[j]);
        if (ax > max_p) {
            max_p = ax;
        }
        if (ay > max_p) {
            max_p = ay;
        }
        if (az > max_p) {
            max_p = az;
        }
    }
    return max_p;
}

__aicore__ inline void nl_pack_row_slots(
    int32_t cnt, int32_t Ki, const float* bestD, const int32_t* bestJ,
    __ubuf__ int32_t* out_idx, __ubuf__ float* out_dst) {
    float inf_v = nl_inf_f32();
    for (int32_t k = 0; k < cnt; ++k) {
        out_idx[k] = bestJ[k];
        out_dst[k] = bestD[k];
    }
    for (int32_t k = cnt; k < Ki; ++k) {
        out_idx[k] = -1;
        out_dst[k] = inf_v;
    }
}

__aicore__ inline void nl_store_single_row(
    const NlDispatchArgs& args, int64_t gid, int32_t cnt,
    const float* bestD, const int32_t* bestJ,
    __ubuf__ int32_t* out_num, __ubuf__ float* out_dst, __ubuf__ int32_t* out_idx) {
    PipeSync sync;
    int32_t Ki = nl_i32(args.top_k);
    out_num[0] = cnt;
    nl_pack_row_slots(cnt, Ki, bestD, bestJ, out_idx, out_dst);
    sync.handoff<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    uint32_t kbytes = nl_u32(Ki * 4);
    dma_write_b32_aligned(args.idx + gid * args.top_k, out_idx, kbytes);
    dma_write_b32_aligned(args.dist + gid * args.top_k, out_dst, kbytes);
    dma_write_b32_aligned(args.num + gid, out_num, 4u);
    sync.handoff<PIPE_MTE3, PIPE_S, EVENT_ID0>();
}

}

#endif
