/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_BATCH_SLAB_H
#define QIJI_NL_KUNIT_BATCH_SLAB_H

#include "kunit_nl_direct_tile.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

__aicore__ inline void slab_flush_block(
    const NlDispatchArgs& args, int64_t b, int32_t r0, int32_t n_rows) {
    PipeSync sync;
    __ubuf__ int32_t* out_num = ub_ptr<int32_t>(DirectTileUb::kOutNum);
    __ubuf__ float* out_dst = ub_ptr<float>(DirectTileUb::kOutDist);
    __ubuf__ int32_t* out_idx = ub_ptr<int32_t>(DirectTileUb::kOutIdx);
    sync.handoff<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    int64_t base_row = b * args.num_atoms + nl_i64(r0);
    uint32_t kbytes = nl_u32(n_rows * nl_i32(args.top_k) * 4);
    dma_write_b32_aligned(args.idx + base_row * args.top_k, out_idx, kbytes);
    dma_write_b32_aligned(args.dist + base_row * args.top_k, out_dst, kbytes);
    dma_write_b32_aligned(args.num + base_row, out_num, nl_u32(n_rows * 4));
    sync.handoff<PIPE_MTE3, PIPE_S, EVENT_ID0>();
}

__aicore__ inline void slab_process_row_slice(
    const NlDispatchArgs& args, int64_t b, int32_t r0, int32_t r1,
    const DirectTileCtx& ctx) {
    int32_t Ni = nl_i32(args.num_atoms);
    int32_t Ki = nl_i32(args.top_k);
    __ubuf__ int32_t* out_num = ub_ptr<int32_t>(DirectTileUb::kOutNum);
    __ubuf__ float* out_dst = ub_ptr<float>(DirectTileUb::kOutDist);
    __ubuf__ int32_t* out_idx = ub_ptr<int32_t>(DirectTileUb::kOutIdx);
    float inf_v = nl_inf_f32();
    float bestD[NlLimits::kTopKLimit];
    int32_t bestJ[NlLimits::kTopKLimit];
    int32_t slab_cap = (Ki <= 64) ? 16 : 8;
    for (int32_t s0 = r0; s0 < r1; s0 += slab_cap) {
        int32_t s1 = s0 + slab_cap;
        if (s1 > r1) {
            s1 = r1;
        }
        int32_t n_rows = s1 - s0;
        for (int32_t t = 0; t < n_rows; ++t) {
            int32_t cnt = 0;
            direct_eval_one_row(s0 + t, Ni, Ki, ctx, bestD, bestJ, cnt);
            out_num[t] = cnt;
            int32_t base_k = t * Ki;
            for (int32_t k = 0; k < cnt; ++k) {
                out_idx[base_k + k] = bestJ[k];
                out_dst[base_k + k] = bestD[k];
            }
            for (int32_t k = cnt; k < Ki; ++k) {
                out_idx[base_k + k] = -1;
                out_dst[base_k + k] = inf_v;
            }
        }
        slab_flush_block(args, b, s0, n_rows);
    }
}

__aicore__ NL_SEC_SLAB inline void run_batch_slab_vector(const NlDispatchArgs& args) {
    int32_t wid = nl_i32(get_block_idx()) * 2 + nl_i32(get_subblockid());
    int32_t wnum = nl_i32(get_block_num()) * 2;
    if (wnum <= 0 || args.num_batches <= 0 || args.num_atoms <= 0) {
        return;
    }
    int32_t Bi = nl_i32(args.num_batches);
    int32_t Ni = nl_i32(args.num_atoms);
    int32_t per_b_w = wnum / Bi;
    DirectTileCtx ctx;
    if (per_b_w >= 1) {
        int32_t my_b = wid / per_b_w;
        if (my_b >= Bi) {
            return;
        }
        int32_t sub_w = wid - my_b * per_b_w;
        int32_t per_r = (Ni + per_b_w - 1) / per_b_w;
        int32_t r0 = sub_w * per_r;
        int32_t r1 = r0 + per_r;
        if (r1 > Ni) {
            r1 = Ni;
        }
        if (r0 < r1) {
            direct_load_batch(args.pos + nl_i64(my_b) * args.num_atoms * 3,
                args.box + nl_i64(my_b) * 9, Ni, args.r_cut, ctx);
            slab_process_row_slice(args, nl_i64(my_b), r0, r1, ctx);
        }
        return;
    }
    for (int32_t b = wid; b < Bi; b += wnum) {
        direct_load_batch(args.pos + nl_i64(b) * args.num_atoms * 3,
            args.box + nl_i64(b) * 9, Ni, args.r_cut, ctx);
        slab_process_row_slice(args, nl_i64(b), 0, Ni, ctx);
    }
}

#else

__aicore__ inline void run_batch_slab_vector(const NlDispatchArgs& args) {
    (void)args;
}

#endif

}

#endif
