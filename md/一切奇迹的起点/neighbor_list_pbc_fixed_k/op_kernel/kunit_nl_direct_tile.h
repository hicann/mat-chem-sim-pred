/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_DIRECT_TILE_H
#define QIJI_NL_KUNIT_DIRECT_TILE_H

#include "kunit_nl_eft_core.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

struct DirectTileUb {
    static constexpr uint64_t kBoxOff = 0;
    static constexpr uint64_t kPosOff = 256;
    static constexpr uint64_t kOff3 = 2048;
    static constexpr uint64_t kPx = 4096;
    static constexpr uint64_t kPy = 4608;
    static constexpr uint64_t kPz = 5120;
    static constexpr uint64_t kNegPx = 5632;
    static constexpr uint64_t kNegPy = 6144;
    static constexpr uint64_t kNegPz = 6656;
    static constexpr uint64_t kVecWork = 8192;
    static constexpr uint64_t kMaskOff = 16384;
    static constexpr uint64_t kSortKey = 17408;
    static constexpr uint64_t kSortIdx = 18432;
    static constexpr uint64_t kPropA = 20480;
    static constexpr uint64_t kPropB = 24576;
    static constexpr uint64_t kOutNum = 32768;
    static constexpr uint64_t kOutDist = 33280;
    static constexpr uint64_t kOutIdx = 49664;
};

using DirectTileCtx = NlBoxGeomState;

__aicore__ inline void direct_load_batch(
    __gm__ const float* pos_b, __gm__ const float* box_b,
    int32_t Ni, float r_cut, DirectTileCtx& ctx) {
    PipeSync sync;
    __ubuf__ float* ub_box = ub_ptr<float>(DirectTileUb::kBoxOff);
    __ubuf__ float* ub_pos = ub_ptr<float>(DirectTileUb::kPosOff);
    dma_read_b32_aligned(ub_box, box_b, 36u);
    dma_read_b32_aligned(ub_pos, pos_b, nl_u32(Ni * 12));
    sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    for (int t = 0; t < 9; ++t) {
        ctx.L[t] = ub_box[t];
    }
    ctx.is_diag = PeriodicMath::invert_box_ds(ctx.L, ctx.inv, ctx.inv_l);
    __ubuf__ float* px = ub_ptr<float>(DirectTileUb::kPx);
    __ubuf__ float* py = ub_ptr<float>(DirectTileUb::kPy);
    __ubuf__ float* pz = ub_ptr<float>(DirectTileUb::kPz);
    deinterleave_pos_soa(ub_pos, px, py, pz,
        ub_ptr<float>(DirectTileUb::kNegPx), ub_ptr<float>(DirectTileUb::kNegPy),
        ub_ptr<float>(DirectTileUb::kNegPz), ub_ptr<uint32_t>(DirectTileUb::kOff3), Ni);
    sync.handoff<PIPE_V, PIPE_S, EVENT_ID0>();
    float max_p = nl_scan_max_abs_soa(px, py, pz, Ni);
    PeriodicMath::two_sqr(r_cut, ctx.rc2_h, ctx.rc2_l);
    compute_box_margins(ctx.L, max_p, r_cut, ctx.is_diag, ctx.rc_hi, ctx.rc_lo, ctx.tie_tol, ctx.need_ds);
}

__aicore__ inline int32_t direct_pack_bitsort_inputs(
    __ubuf__ float* v_d2, __ubuf__ uint64_t* ub_mask, int32_t Ni, int32_t row_i) {
    __ubuf__ float* skey = ub_ptr<float>(DirectTileUb::kSortKey);
    __ubuf__ uint32_t* sidx = ub_ptr<uint32_t>(DirectTileUb::kSortIdx);
    int32_t tot = 0;
    for (int32_t j = 0; j < Ni; ++j) {
        if (j == row_i) {
            continue;
        }
        uint64_t bit = (j < 64) ? ((ub_mask[0] >> j) & 1ULL) : ((ub_mask[1] >> (j - 64)) & 1ULL);
        if (bit != 0ULL) {
            skey[tot] = -v_d2[j];
            sidx[tot] = nl_u32(j);
            ++tot;
        }
    }
    int32_t pad32 = (tot + 31) & ~31;
    for (int32_t t = tot; t < pad32; ++t) {
        skey[t] = -1.0e38f;
        sidx[t] = 0x7FFFFFFFu;
    }
    return tot;
}

__aicore__ inline void direct_hw_bitsort_128(
    __ubuf__ float* v_d2, __ubuf__ uint64_t* ub_mask,
    int32_t Ni, int32_t row_i, int32_t Ki,
    float* bestD, int32_t* bestJ, int32_t& out_cnt) {
    VectorAlu alu;
    PipeSync sync;
    int32_t tot = direct_pack_bitsort_inputs(v_d2, ub_mask, Ni, row_i);
    if (tot == 0) {
        out_cnt = 0;
        return;
    }
    int32_t pad32 = (tot + 31) & ~31;
    __ubuf__ float* propA = ub_ptr<float>(DirectTileUb::kPropA);
    __ubuf__ float* propB = ub_ptr<float>(DirectTileUb::kPropB);
    sync.handoff<PIPE_S, PIPE_V, EVENT_ID0>();
    uint8_t nblk = nl_u8(pad32 >> 5);
    alu.mask_full();
    alu.bitsort(propA, ub_ptr<float>(DirectTileUb::kSortKey),
        ub_ptr<uint32_t>(DirectTileUb::kSortIdx), nblk);
    sync.barrier<PIPE_V>();
    __ubuf__ float* sorted = propA;
    if (nblk > 1) {
        __ubuf__ float* srcs[4] = {propA, propA, propA, propA};
        uint16_t lens[4] = {0, 0, 0, 0};
        uint8_t vbit = 0;
        for (uint8_t w = 0; w < nblk && w < 4; ++w) {
            srcs[w] = propA + nl_i32(w) * 64;
            lens[w] = 32;
            vbit = nl_u8(vbit | nl_u8(1u << w));
        }
        alu.merge4(propB, srcs, mrgsort_len_word(lens[0], lens[1], lens[2], lens[3]),
            mrgsort_cfg_word(1, vbit));
        sync.barrier<PIPE_V>();
        sorted = propB;
    }
    sync.handoff<PIPE_V, PIPE_S, EVENT_ID0>();
    int32_t take = (tot < Ki) ? tot : Ki;
    __ubuf__ uint32_t* pair_u = ub_ptr<uint32_t>(sorted);
    for (int32_t k = 0; k < take; ++k) {
        float d2 = -sorted[k * 2];
        bestD[k] = (d2 > 0.0f) ? (d2 * PeriodicMath::rsqrt_newton(d2)) : 0.0f;
        bestJ[k] = nl_i32(pair_u[k * 2 + 1]);
    }
    out_cnt = take;
}

__aicore__ inline bool direct_has_boundary_hit(
    __ubuf__ float* v_d2, __ubuf__ uint64_t* ub_mask,
    int32_t Ni, int32_t row_i, uint8_t vrep, float rc_lo) {
    for (int32_t w = 0; w < nl_i32(vrep); ++w) {
        uint64_t m = ub_mask[w];
        while (m != 0ULL) {
            int32_t j = w * 64 + ctz64_fast(m);
            m &= (m - 1ULL);
            if (j < Ni && j != row_i && v_d2[j] >= rc_lo) {
                return true;
            }
        }
    }
    return false;
}

__aicore__ inline void direct_eval_ds_mask(
    int32_t row_i, int32_t Ni, int32_t Ki, uint8_t vrep,
    const DirectTileCtx& ctx, __ubuf__ uint64_t* ub_mask,
    float* bestD, int32_t* bestJ, int32_t& cnt) {
    __ubuf__ float* px = ub_ptr<float>(DirectTileUb::kPx);
    __ubuf__ float* py = ub_ptr<float>(DirectTileUb::kPy);
    __ubuf__ float* pz = ub_ptr<float>(DirectTileUb::kPz);
    cnt = 0;
    float pix = px[row_i];
    float piy = py[row_i];
    float piz = pz[row_i];
    for (int32_t w = 0; w < nl_i32(vrep); ++w) {
        uint64_t m = ub_mask[w];
        while (m != 0ULL) {
            int32_t j = w * 64 + ctz64_fast(m);
            m &= (m - 1ULL);
            if (j >= Ni || j == row_i) {
                continue;
            }
            float d_ex = 0.0f;
            if (eval_exact_pair_dist(pix, piy, piz, px[j], py[j], pz[j],
                ctx.L, ctx.inv, ctx.is_diag, ctx.rc2_h, ctx.rc2_l, d_ex)) {
                insert_candidate_topk(d_ex, j, Ki, bestD, bestJ, cnt);
            }
        }
    }
}

__aicore__ inline void direct_eval_one_row(
    int32_t row_i, int32_t Ni, int32_t Ki, const DirectTileCtx& ctx,
    float* bestD, int32_t* bestJ, int32_t& cnt) {
    VectorAlu alu;
    PipeSync sync;
    uint8_t vrep = (Ni > 64) ? 2 : 1;
    __ubuf__ float* px = ub_ptr<float>(DirectTileUb::kPx);
    __ubuf__ float* py = ub_ptr<float>(DirectTileUb::kPy);
    __ubuf__ float* pz = ub_ptr<float>(DirectTileUb::kPz);
    __ubuf__ float* v_d2 = ub_ptr<float>(DirectTileUb::kVecWork);
    __ubuf__ uint64_t* ub_mask = ub_ptr<uint64_t>(DirectTileUb::kMaskOff);
    vec_pbc_d2_row(v_d2, v_d2 + 128, v_d2 + 256, v_d2 + 384, v_d2 + 512, v_d2 + 640, v_d2 + 768,
        ub_ptr<float>(DirectTileUb::kNegPx), ub_ptr<float>(DirectTileUb::kNegPy),
        ub_ptr<float>(DirectTileUb::kNegPz), px[row_i], py[row_i], pz[row_i],
        ctx.L, ctx.inv, ctx.is_diag, vrep);
    alu.cmp_lt(ub_ptr<uint8_t>(ub_mask), v_d2, ctx.rc_hi, vrep);
    sync.handoff<PIPE_V, PIPE_S, EVENT_ID0>();
    uint64_t any = ub_mask[0] | ((vrep > 1) ? ub_mask[1] : 0ULL);
    if (any == 0ULL) {
        cnt = 0;
        return;
    }
    bool need_exact = ctx.need_ds || direct_has_boundary_hit(v_d2, ub_mask, Ni, row_i, vrep, ctx.rc_lo);
    if (!need_exact) {
        direct_hw_bitsort_128(v_d2, ub_mask, Ni, row_i, Ki, bestD, bestJ, cnt);
        if (cnt > 1 && detect_near_tie(bestD, cnt, ctx.tie_tol)) {
            resolve_exact_ties_soa(cnt, Ki, row_i, px, py, pz,
                ctx.L, ctx.inv, ctx.is_diag, ctx.rc2_h, ctx.rc2_l, bestD, bestJ, cnt);
        }
        return;
    }
    direct_eval_ds_mask(row_i, Ni, Ki, vrep, ctx, ub_mask, bestD, bestJ, cnt);
}

__aicore__ NL_SEC_HOT inline void run_direct_compact_tile(const NlDispatchArgs& args) {
    int32_t wid = nl_i32(get_block_idx()) * 2 + nl_i32(get_subblockid());
    int32_t wnum = nl_i32(get_block_num()) * 2;
    if (wnum <= 0 || args.num_atoms <= 0) {
        return;
    }
    int32_t Ni = nl_i32(args.num_atoms);
    int32_t Ki = nl_i32(args.top_k);
    int64_t total_rows = args.num_batches * args.num_atoms;
    int64_t cur_b = -1;
    DirectTileCtx ctx;
    __ubuf__ int32_t* out_num = ub_ptr<int32_t>(DirectTileUb::kOutNum);
    __ubuf__ float* out_dst = ub_ptr<float>(DirectTileUb::kOutDist);
    __ubuf__ int32_t* out_idx = ub_ptr<int32_t>(DirectTileUb::kOutIdx);
    float bestD[NlLimits::kTopKLimit];
    int32_t bestJ[NlLimits::kTopKLimit];
    for (int64_t gid = nl_i64(wid); gid < total_rows; gid += nl_i64(wnum)) {
        int64_t b = gid / args.num_atoms;
        int32_t row_i = nl_i32(gid - b * args.num_atoms);
        if (b != cur_b) {
            direct_load_batch(args.pos + b * args.num_atoms * 3, args.box + b * 9, Ni, args.r_cut, ctx);
            cur_b = b;
        }
        int32_t cnt = 0;
        direct_eval_one_row(row_i, Ni, Ki, ctx, bestD, bestJ, cnt);
        nl_store_single_row(args, gid, cnt, bestD, bestJ, out_num, out_dst, out_idx);
    }
}

#else

__aicore__ inline void run_direct_compact_tile(const NlDispatchArgs& args) {
    (void)args;
}

#endif

}

#endif
