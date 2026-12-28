/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_MICRO_COMMON_H
#define QIJI_NL_KUNIT_MICRO_COMMON_H

#include "kunit_nl_eft_core.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

using MicroBatchState = NlBoxGeomState;

__aicore__ inline void micro_load_batch_geometry(
    __gm__ const float* pos_b, __gm__ const float* box_b,
    int32_t Ni, float r_cut, MicroBatchState& st) {
    PipeSync sync;
    __ubuf__ float* ub_box = ub_ptr<float>(MicroUb::kBoxOff);
    __ubuf__ float* ub_pos = ub_ptr<float>(MicroUb::kPosOff);
    dma_read_b32_aligned(ub_box, box_b, 36u);
    dma_read_b32_aligned(ub_pos, pos_b, nl_u32(Ni * 12));
    sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    for (int t = 0; t < 9; ++t) {
        st.L[t] = ub_box[t];
    }
    st.is_diag = PeriodicMath::invert_box_ds(st.L, st.inv, st.inv_l);
    __ubuf__ float* px = ub_ptr<float>(MicroUb::kWorkOff);
    __ubuf__ float* py = px + 64;
    __ubuf__ float* pz = px + 128;
    __ubuf__ float* neg_px = px + 192;
    __ubuf__ float* neg_py = px + 256;
    __ubuf__ float* neg_pz = px + 320;
    for (int32_t j = 0; j < Ni; ++j) {
        float xv = ub_pos[j * 3 + 0];
        float yv = ub_pos[j * 3 + 1];
        float zv = ub_pos[j * 3 + 2];
        px[j] = xv;
        py[j] = yv;
        pz[j] = zv;
        neg_px[j] = -xv;
        neg_py[j] = -yv;
        neg_pz[j] = -zv;
    }
    float max_p = nl_scan_max_abs_soa(px, py, pz, Ni);
    PeriodicMath::two_sqr(r_cut, st.rc2_h, st.rc2_l);
    compute_box_margins(st.L, max_p, r_cut, st.is_diag, st.rc_hi, st.rc_lo, st.tie_tol, st.need_ds);
    sync.handoff<PIPE_S, PIPE_V, EVENT_ID0>();
}

__aicore__ inline void micro_select_row_candidates(
    int32_t row_i, int32_t Ni, int32_t Ki, const MicroBatchState& st,
    __ubuf__ float* v_d2, float* bestD, int32_t* bestJ, int32_t& cnt) {
    __ubuf__ float* px = ub_ptr<float>(MicroUb::kWorkOff);
    __ubuf__ float* py = px + 64;
    __ubuf__ float* pz = px + 128;
    float pix = px[row_i];
    float piy = py[row_i];
    float piz = pz[row_i];
    cnt = 0;
    for (int32_t j = 0; j < Ni; ++j) {
        if (j == row_i) {
            continue;
        }
        float d2 = v_d2[j];
        if (d2 >= st.rc_hi) {
            continue;
        }
        if (st.need_ds || d2 >= st.rc_lo) {
            float d_ex = 0.0f;
            if (eval_exact_pair_dist(pix, piy, piz, px[j], py[j], pz[j],
                st.L, st.inv, st.is_diag, st.rc2_h, st.rc2_l, d_ex)) {
                insert_candidate_topk(d_ex, j, Ki, bestD, bestJ, cnt);
            }
        } else {
            float dd = (d2 > 0.0f) ? (d2 * PeriodicMath::rsqrt_newton(d2)) : 0.0f;
            insert_candidate_topk(dd, j, Ki, bestD, bestJ, cnt);
        }
    }
    if (!st.need_ds && cnt > 1 && detect_near_tie(bestD, cnt, st.tie_tol)) {
        resolve_exact_ties_soa(cnt, Ki, row_i, px, py, pz,
            st.L, st.inv, st.is_diag, st.rc2_h, st.rc2_l, bestD, bestJ, cnt);
    }
}

__aicore__ inline void micro_eval_row_range(
    const NlDispatchArgs& args, int64_t b, int32_t row_lo, int32_t row_hi,
    const MicroBatchState& st) {
    PipeSync sync;
    int32_t Ni = nl_i32(args.num_atoms);
    int32_t Ki = nl_i32(args.top_k);
    int32_t n_rows = row_hi - row_lo;
    if (n_rows <= 0) {
        return;
    }
    __ubuf__ float* px = ub_ptr<float>(MicroUb::kWorkOff);
    __ubuf__ int32_t* out_num = ub_ptr<int32_t>(MicroUb::kOutNum);
    __ubuf__ float* out_dst = ub_ptr<float>(MicroUb::kOutDist);
    __ubuf__ int32_t* out_idx = ub_ptr<int32_t>(MicroUb::kOutIdx);
    float bestD[NlLimits::kTopKLimit];
    int32_t bestJ[NlLimits::kTopKLimit];
    for (int32_t r = 0; r < n_rows; ++r) {
        int32_t i = row_lo + r;
        vec_pbc_d2_row(px + 384, px + 448, px + 512, px + 576, px + 640, px + 704, px + 768,
            px + 192, px + 256, px + 320, px[i], px[64 + i], px[128 + i], st.L, st.inv, st.is_diag, 1);
        sync.handoff<PIPE_V, PIPE_S, EVENT_ID0>();
        int32_t cnt = 0;
        micro_select_row_candidates(i, Ni, Ki, st, px + 384, bestD, bestJ, cnt);
        out_num[r] = cnt;
        nl_pack_row_slots(cnt, Ki, bestD, bestJ, out_idx + r * Ki, out_dst + r * Ki);
    }
    sync.handoff<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    int64_t row_base = b * args.num_atoms + nl_i64(row_lo);
    uint32_t kbytes = nl_u32(n_rows * Ki * 4);
    dma_write_b32_aligned(args.idx + row_base * args.top_k, out_idx, kbytes);
    dma_write_b32_aligned(args.dist + row_base * args.top_k, out_dst, kbytes);
    dma_write_b32_aligned(args.num + row_base, out_num, nl_u32(n_rows * 4));
    sync.handoff<PIPE_MTE3, PIPE_S, EVENT_ID0>();
}

#endif

}

#endif
