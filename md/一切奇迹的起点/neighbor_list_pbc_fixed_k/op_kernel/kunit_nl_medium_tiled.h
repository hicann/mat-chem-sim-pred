/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_MEDIUM_TILED_H
#define QIJI_NL_KUNIT_MEDIUM_TILED_H

#include "kunit_nl_eft_core.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

using MediumBatchCtx = NlBoxGeomState;

__aicore__ inline void medium_load_batch(
    __gm__ const float* pos_b, __gm__ const float* box_b,
    int32_t Ni, float r_cut, MediumBatchCtx& ctx) {
    PipeSync sync;
    __ubuf__ float* ub_box = ub_ptr<float>(MediumTiledUb::kBoxOff);
    __ubuf__ float* ub_pos = ub_ptr<float>(MediumTiledUb::kPosOff);
    dma_read_b32_aligned(ub_box, box_b, 36u);
    dma_read_b32_aligned(ub_pos, pos_b, nl_u32(Ni * 12));
    sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    for (int t = 0; t < 9; ++t) {
        ctx.L[t] = ub_box[t];
    }
    ctx.is_diag = PeriodicMath::invert_box_ds(ctx.L, ctx.inv, ctx.inv_l);
    __ubuf__ float* px = ub_ptr<float>(MediumTiledUb::kSoaOff);
    __ubuf__ float* py = px + 2048;
    __ubuf__ float* pz = px + 4096;
    __ubuf__ uint32_t* ub_off3 = ub_ptr<uint32_t>(MediumTiledUb::kBoxOff + 256);
    deinterleave_pos_soa(ub_pos, px, py, pz, px + 6144, px + 8192, px + 10240, ub_off3, Ni);
    sync.handoff<PIPE_V, PIPE_S, EVENT_ID0>();
    float max_p = nl_scan_max_abs_soa(px, py, pz, Ni);
    PeriodicMath::two_sqr(r_cut, ctx.rc2_h, ctx.rc2_l);
    compute_box_margins(ctx.L, max_p, r_cut, ctx.is_diag, ctx.rc_hi, ctx.rc_lo, ctx.tie_tol, ctx.need_ds);
}

__aicore__ inline void medium_scan_chunk_hits(
    int32_t row_i, int32_t j0, int32_t chunk_n, int32_t Ki, uint8_t rep,
    const MediumBatchCtx& ctx, __ubuf__ float* ws, __ubuf__ uint64_t* mask_out,
    float* bestD, int32_t* bestJ, int32_t& cnt) {
    __ubuf__ float* px = ub_ptr<float>(MediumTiledUb::kSoaOff);
    __ubuf__ float* py = px + 2048;
    __ubuf__ float* pz = px + 4096;
    int32_t S = nl_i32(rep) * 64;
    __ubuf__ float* d_out = ws;
    __ubuf__ float* d2_buf = ws + S;
    float pix = px[row_i];
    float piy = py[row_i];
    float piz = pz[row_i];
    for (uint8_t r = 0; r < rep; ++r) {
        uint64_t m = mask_out[r];
        int32_t base_l = nl_i32(r) * 64;
        while (m != 0ULL) {
            int32_t lane = base_l + ctz64_fast(m);
            m &= (m - 1ULL);
            if (lane >= chunk_n) {
                break;
            }
            int32_t j = j0 + lane;
            if (j == row_i) {
                continue;
            }
            float d2v = d2_buf[lane];
            if (ctx.need_ds || d2v >= ctx.rc_lo) {
                float d_ex = 0.0f;
                if (eval_exact_pair_dist(pix, piy, piz, px[j], py[j], pz[j],
                    ctx.L, ctx.inv, ctx.is_diag, ctx.rc2_h, ctx.rc2_l, d_ex)) {
                    insert_candidate_topk(d_ex, j, Ki, bestD, bestJ, cnt);
                }
            } else {
                insert_candidate_topk(d_out[lane], j, Ki, bestD, bestJ, cnt);
            }
        }
    }
}

__aicore__ inline void medium_eval_atom(
    int32_t row_i, int32_t Ni, int32_t Ki, const MediumBatchCtx& ctx,
    float* bestD, int32_t* bestJ, int32_t& cnt) {
    __ubuf__ float* px = ub_ptr<float>(MediumTiledUb::kSoaOff);
    __ubuf__ float* py = px + 2048;
    __ubuf__ float* pz = px + 4096;
    __ubuf__ float* neg_px = px + 6144;
    __ubuf__ float* neg_py = px + 8192;
    __ubuf__ float* neg_pz = px + 10240;
    __ubuf__ float* ws = ub_ptr<float>(MediumTiledUb::kWorkOff);
    __ubuf__ uint64_t* mask_out = ub_ptr<uint64_t>(MediumTiledUb::kWorkOff + 16384);
    cnt = 0;
    for (int32_t j0 = 0; j0 < Ni; j0 += 256) {
        int32_t rem = Ni - j0;
        int32_t chunk_n = (rem > 256) ? 256 : rem;
        uint8_t rep = nl_u8((chunk_n + 63) >> 6);
        bool any = sterbenz_batch_eval_1vsN(ws, mask_out,
            px[row_i], py[row_i], pz[row_i],
            px + j0, py + j0, pz + j0,
            neg_px + j0, neg_py + j0, neg_pz + j0,
            ctx.L, ctx.inv, ctx.is_diag, ctx.rc_hi, rep, !ctx.need_ds);
        if (any) {
            medium_scan_chunk_hits(row_i, j0, chunk_n, Ki, rep, ctx, ws, mask_out, bestD, bestJ, cnt);
        }
    }
    if (!ctx.need_ds && cnt > 1 && detect_near_tie(bestD, cnt, ctx.tie_tol)) {
        resolve_exact_ties_soa(cnt, Ki, row_i, px, py, pz,
            ctx.L, ctx.inv, ctx.is_diag, ctx.rc2_h, ctx.rc2_l, bestD, bestJ, cnt);
    }
}

__aicore__ NL_SEC_COLD inline void run_medium_tiled_scan(const NlDispatchArgs& args) {
    int64_t bid = nl_i64(get_block_idx()) * 2 + nl_i64(get_subblockid());
    int64_t bnum = nl_i64(get_block_num()) * 2;
    if (bnum <= 0 || args.num_atoms <= 0) {
        return;
    }
    int32_t Ni = nl_i32(args.num_atoms);
    int32_t Ki = nl_i32(args.top_k);
    int64_t tot = args.num_batches * args.num_atoms;
    int64_t cur_b = -1;
    MediumBatchCtx ctx;
    __ubuf__ int32_t* out_idx = ub_ptr<int32_t>(MediumTiledUb::kIdxOff);
    __ubuf__ float* out_dst = ub_ptr<float>(MediumTiledUb::kDistOff);
    __ubuf__ int32_t* out_num = ub_ptr<int32_t>(MediumTiledUb::kNumOff);
    float bestD[NlLimits::kTopKLimit];
    int32_t bestJ[NlLimits::kTopKLimit];
    for (int64_t gid = bid; gid < tot; gid += bnum) {
        int64_t b = gid / args.num_atoms;
        int32_t row_i = nl_i32(gid - b * args.num_atoms);
        if (b != cur_b) {
            medium_load_batch(args.pos + b * args.num_atoms * 3, args.box + b * 9, Ni, args.r_cut, ctx);
            cur_b = b;
        }
        int32_t cnt = 0;
        medium_eval_atom(row_i, Ni, Ki, ctx, bestD, bestJ, cnt);
        nl_store_single_row(args, gid, cnt, bestD, bestJ, out_num, out_dst, out_idx);
    }
}

#else

__aicore__ inline void run_medium_tiled_scan(const NlDispatchArgs& args) {
    (void)args;
}

#endif

}

#endif
