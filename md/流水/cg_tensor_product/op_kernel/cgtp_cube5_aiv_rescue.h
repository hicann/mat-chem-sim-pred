/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CGTP_CUBE5_AIV_RESCUE_H_
#define CGTP_CUBE5_AIV_RESCUE_H_

#include "cgtp_cube5_aic.h"
#include "cgtp_cube5_aiv_phase1.h"
#include "cgtp_cube5_aiv_phase2.h"
#include "cgtp_cube5_aiv_scan.h"
#include "cgtp_cube5_aiv_sched.h"
#include "cgtp_rescue_batch.h"

namespace cgtp_v4_ns {

#ifdef __DAV_C220_VEC__

struct P4UniqueMeta {
    int32_t uniq_ch[16];
    int32_t pack_off[16];
    int32_t uo_np[16];
    int32_t uo_mo[16];
    int32_t uo_ap[16];
    int32_t uo_p0[16];
    int32_t uo_ps[16];
    int32_t uo_poff[16];
    int32_t n_uniq;
    int32_t pack_tot;
};

static __aicore__ __attribute__((always_inline)) inline int32_t aiv_p4_decode_totals(
    int32_t width, const __ubuf__ int16_t* sum_cnt, int32_t* tot_ch, int32_t* ch_chunks)
{
    int32_t tot_chunks = 0;
    const __ubuf__ uint64_t* s64 = ub_cptr<uint64_t>(sum_cnt);
    for (int32_t o = 0; o < width; o += 4) {
        const uint64_t q = s64[o >> 2];
        for (int32_t t = 0; t < 4 && o + t < width; ++t) {
            const int32_t v = static_cast<int32_t>((q >> (t * 16)) & 0xFFFFULL);
            tot_ch[o + t] = v;
            ch_chunks[o + t] = (v + 63) >> 6;
            tot_chunks += ch_chunks[o + t];
        }
    }
    return tot_chunks;
}

static __aicore__ __attribute__((always_inline)) inline void aiv_p4_collect_unique_channels(
    const RescueAssign& asgn, const int32_t* tot_ch, P4UniqueMeta& um)
{
    um.n_uniq = 0;
    um.pack_tot = 0;
    for (int32_t ci = 0; ci < asgn.n_chunks; ++ci) {
        const int32_t o = asgn.ch[ci];
        bool seen = false;
        for (int32_t k = 0; k < um.n_uniq; ++k) {
            if (um.uniq_ch[k] == o) { seen = true; break; }
        }
        if (!seen && um.n_uniq < 16) {
            um.pack_off[um.n_uniq] = um.pack_tot;
            um.pack_tot += ceil8(tot_ch[o] + 8);
            um.uniq_ch[um.n_uniq++] = o;
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline void aiv_p4_build_pack_masks(
    const P4UniqueMeta& um, const __ubuf__ int16_t* all_cnt, int32_t n_aiv, int32_t n_rep,
    __ubuf__ uint64_t* msk_arr)
{
    for (int32_t k = 0; k < um.n_uniq; ++k) {
        const int32_t o = um.uniq_ch[k];
        __ubuf__ uint64_t* mk = msk_arr + k * 64;
        for (int32_t r = 0; r < n_rep; ++r) {
            const int32_t a0 = r * 4;
            uint64_t m = 0ULL;
            for (int32_t s4 = 0; s4 < 4 && a0 + s4 < n_aiv; ++s4) {
                const int32_t c = static_cast<int32_t>(all_cnt[(a0 + s4) * 32 + o]);
                m |= (((1ULL << c) - 1ULL) << (s4 * 16));
            }
            mk[r * 4] = m;
        }
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void aiv_p4_load_and_pack_rows(
    const CubeSlotPtrs& sp, P4UniqueMeta& um, const __ubuf__ int16_t* all_cnt,
    int32_t n_aiv, __ubuf__ int32_t* packed_rows, __ubuf__ int16_t* plist_ub)
{
    constexpr int32_t kCapPerCh = 16;
    __ubuf__ int32_t*  meta_arr = ub_ptr<int32_t>(1280ULL);
    __ubuf__ uint64_t* msk_arr  = ub_ptr<uint64_t>(7424ULL);
    __ubuf__ int32_t*  raw_rows = ub_ptr<int32_t>(49152ULL);
    const int32_t n_rep = (n_aiv + 3) >> 2;
    const int32_t row_stride = n_rep * 64;
    const uint16_t row_blks = static_cast<uint16_t>((n_aiv * kCapPerCh) >> 3);

    for (int32_t k = 0; k < um.n_uniq; ++k) {
        copy_gm_to_ubuf(meta_arr + k * 64,
                        reinterpret_cast<__gm__ int32_t*>(sp.stage_w + um.uniq_ch[k] * 256 + 128), 0, 1, 5, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
    for (int32_t k = 0; k < um.n_uniq; ++k) {
        copy_gm_to_ubuf(raw_rows + k * row_stride,
                        sp.rescue_rows + static_cast<int64_t>(um.uniq_ch[k]) * n_aiv * kCapPerCh, 0, 1, row_blks, 0, 0);
    }
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    aiv_p4_build_pack_masks(um, all_cnt, n_aiv, n_rep, msk_arr);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    set_vector_mask(-1ULL, -1ULL);
    for (int32_t k = 0; k < um.n_uniq; ++k) {
        vreducev2(ub_ptr<uint32_t>(packed_rows + um.pack_off[k]),
                  ub_ptr<uint32_t>(raw_rows + k * row_stride),
                  ub_ptr<uint32_t>(msk_arr + k * 64), static_cast<uint8_t>(n_rep), 1, 0, 8, 1);
    }
    set_flag(PIPE_V, PIPE_S, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);

    int32_t plist_cur = 0;
    for (int32_t k = 0; k < um.n_uniq; ++k) {
        __ubuf__ int32_t* om = meta_arr + k * 64;
        um.uo_np[k] = om[1]; um.uo_mo[k] = om[2]; um.uo_ap[k] = om[3];
        um.uo_p0[k] = om[4]; um.uo_ps[k] = om[5]; um.uo_poff[k] = plist_cur;
        if (!um.uo_ap[k] && um.uo_np[k] > 0 && plist_cur + um.uo_np[k] <= 256) {
            const __ubuf__ int16_t* src_p = ub_cptr<int16_t>(om + 8);
            for (int32_t j = 0; j < um.uo_np[k]; ++j) plist_ub[plist_cur + j] = src_p[j];
            plist_cur += um.uo_np[k];
        }
    }
}

static __aicore__ __attribute__((always_inline)) inline int32_t aiv_p4_find_uniq(
    const P4UniqueMeta& um, int32_t ch)
{
    for (int32_t k = 0; k < um.n_uniq; ++k) {
        if (um.uniq_ch[k] == ch) return k;
    }
    return 0;
}

static __aicore__ __attribute__((always_inline)) inline RescueChanSpec aiv_p4_make_chan_spec(
    const RescueAssign& asgn, const P4UniqueMeta& um, int32_t ci, int32_t uk,
    __ubuf__ int16_t* plist_ub, __ubuf__ int32_t* packed_rows)
{
    return { asgn.ch[ci], um.uo_mo[uk], um.uo_np[uk], um.uo_ap[uk], um.uo_p0[uk], um.uo_ps[uk],
             asgn.len[ci], plist_ub + um.uo_poff[uk], packed_rows + um.pack_off[uk] + asgn.st[ci] };
}

static __aicore__ __attribute__((always_inline)) inline void aiv_p4_dispatch_rescue_jobs(
    const GemmDesc& d, const RescueAssign& asgn, const P4UniqueMeta& um,
    __ubuf__ int16_t* plist_ub, __ubuf__ int32_t* packed_rows)
{
    wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
    bool defer_ev6 = (um.n_uniq <= 3);
    if (!defer_ev6) wait_flag(PIPE_V, PIPE_S, EVENT_ID2);

    bool ran_dual = false;
    if (asgn.dual_pair && asgn.n_chunks == 2) {
        const int32_t uk0 = aiv_p4_find_uniq(um, asgn.ch[0]);
        const int32_t uk1 = aiv_p4_find_uniq(um, asgn.ch[1]);
        if (um.uo_np[uk0] > 0 && um.uo_np[uk1] > 0 && um.uo_np[uk0] <= 30 && um.uo_np[uk1] <= 30) {
            RescueBatchSpec job;
            job.n_ch = 2;
            job.wait_v_to_s = defer_ev6;
            defer_ev6 = false;
            job.ch[0] = aiv_p4_make_chan_spec(asgn, um, 0, uk0, plist_ub, packed_rows);
            job.ch[1] = aiv_p4_make_chan_spec(asgn, um, 1, uk1, plist_ub, packed_rows);
            execute_rescue_batch(d, job);
            ran_dual = true;
        }
    }
    if (!ran_dual) {
        for (int32_t ci = 0; ci < asgn.n_chunks; ++ci) {
            const int32_t uk = aiv_p4_find_uniq(um, asgn.ch[ci]);
            if (um.uo_np[uk] <= 0) continue;
            RescueBatchSpec job;
            job.n_ch = 1;
            job.wait_v_to_s = defer_ev6;
            defer_ev6 = false;
            job.ch[0] = aiv_p4_make_chan_spec(asgn, um, ci, uk, plist_ub, packed_rows);
            execute_rescue_batch(d, job);
            if (ci + 1 < asgn.n_chunks) all_fence();
        }
    }
    if (defer_ev6) wait_flag(PIPE_V, PIPE_S, EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline bool aiv_p4_try_fast_rescue(
    const GemmDesc& d, const CubeSlotPtrs& sp, ScanCtx& ctx, int32_t vid, int32_t n_aiv)
{
    aiv_p4_bin_and_publish(d, sp, ctx, vid, n_aiv);
    aiv_p4_build_gather_tables(d, n_aiv);

    __ubuf__ int16_t* all_cnt = ub_ptr<int16_t>(16384ULL);
    __ubuf__ int16_t* sum_cnt = ub_ptr<int16_t>(24576ULL);
    if (!aiv_p4_reduce_global_counts(sp, n_aiv, all_cnt, sum_cnt)) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        return false;
    }

    int32_t tot_ch[32];
    int32_t ch_chunks[32];
    const int32_t tot_chunks = aiv_p4_decode_totals(d.width, sum_cnt, tot_ch, ch_chunks);
    if (tot_chunks == 0) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        return true;
    }

    RescueAssign asgn;
    aiv_schedule_rescue_chunks(tot_ch, ch_chunks, d.width, vid, n_aiv, tot_chunks, asgn);
    P4UniqueMeta um;
    aiv_p4_collect_unique_channels(asgn, tot_ch, um);
    if (asgn.n_chunks == 0) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        return true;
    }
    if (um.pack_tot > 1728) {
        wait_flag(PIPE_S, PIPE_V, EVENT_ID1);
        return false;
    }

    __ubuf__ int16_t* plist_ub = ub_ptr<int16_t>(0ULL);
    aiv_p4_load_and_pack_rows(sp, um, all_cnt, n_aiv, ctx.cand_rows, plist_ub);
    aiv_p4_dispatch_rescue_jobs(d, asgn, um, plist_ub, ctx.cand_rows);
    return true;
}

static __aicore__ __attribute__((always_inline)) inline void aiv_phase4_distributed_rescue(
    const GemmDesc& d, const CubeSlotPtrs& sp, ScanCtx& ctx,
    int32_t vid, int32_t n_aiv, int32_t p_cap, bool can_fast_rescue)
{
    bool handled = false;
    if (can_fast_rescue) {
        handled = aiv_p4_try_fast_rescue(d, sp, ctx, vid, n_aiv);
    }
    if (!handled && ctx.n_cand > 0) {
        cold_rescue_scalar_fallback(d, p_cap, ctx.n_cand, ctx.cand_rows, ctx.cand_cols);
    }
    all_fence();
}

__aicore__ inline void run_cube5_aiv(
    const GemmDesc& d, const CubeSlotPtrs& sp,
    int32_t K16, int32_t W16, int32_t blk_id, int32_t blk_cnt,
    int64_t tot_tiles, int64_t tile_start, int64_t tile_cnt)
{
    set_mask_norm();
    set_vector_mask(-1ULL, -1ULL);
    const int32_t sb_id = static_cast<int32_t>(get_subblockid());
    const int32_t vid   = blk_id * 2 + sb_id;
    const int32_t n_aiv = blk_cnt * 2;
    const int32_t p_cap = (d.P <= 256) ? d.P : 256;

    __ubuf__ int32_t* p_ub   = ub_ptr<int32_t>(0ULL);
    __ubuf__ int16_t* hit_p  = ub_ptr<int16_t>(6144ULL);
    __ubuf__ int16_t* hit_mo = ub_ptr<int16_t>(6656ULL);
    int32_t hit_cnt = 0;

    const bool paths_valid = aiv_parse_paths_and_filter(d, vid, p_cap, p_ub, hit_p, hit_mo, hit_cnt);
    if (paths_valid) {
        aiv_phase1_merge_weights(d, sp, W16, vid, n_aiv, sb_id, tile_start, tile_cnt, p_ub, hit_p, hit_mo, hit_cnt);
    }
    if (tile_cnt <= 0) {
        all_fence();
        return;
    }
    if (sb_id == 0) {
        aiv_phase2_quantize_b(d, sp, K16, W16, paths_valid);
    }
    CrossCoreSetFlag<0x2, PIPE_MTE3>(7);
    CrossCoreWaitFlag(7);

    ScanCtx ctx;
    bool fast_rescue_ok = false;
    if (!aiv_phase3_stream_ab_scan(d, sp, K16, sb_id, tile_start, tile_cnt, ctx, fast_rescue_ok)) {
        return;
    }
    const bool dims_ok = (d.width <= 31) && (n_aiv <= 64) && (tot_tiles >= blk_cnt) && (d.P <= 256);
    aiv_phase4_distributed_rescue(d, sp, ctx, vid, n_aiv, p_cap, fast_rescue_ok && dims_ok);
}

#endif // __DAV_C220_VEC__

__aicore__ inline void run_cube5_pipeline(
    __gm__ const float* a, __gm__ const float* b, __gm__ const float* W,
    __gm__ const int32_t* path, __gm__ float* out, __gm__ uint8_t* ws,
    int64_t BN, const PackedDims& pd)
{
    GemmDesc d;
    d.a = a; d.b = b; d.W = W; d.path = path; d.out = out;
    d.BN = BN; d.w1 = pd.w1; d.w2 = pd.w2; d.K = pd.w1 * pd.w2;
    d.P = pd.P; d.lo = pd.lo; d.width = pd.width; d.w_stride = pd.lo * d.K;

    const int32_t K16 = ceil16(d.K);
    const int32_t W16 = ceil16(d.width);
    const int32_t blk_id  = static_cast<int32_t>(get_block_idx());
    const int32_t blk_cnt = static_cast<int32_t>(get_block_num());
    const int64_t tot_tiles  = ceil_div_i64(BN, CubeWsMap::kTileRows);
    const int64_t tile_start = safe_div_i64(static_cast<int64_t>(blk_id) * tot_tiles, static_cast<int64_t>(blk_cnt));
    const int64_t tile_end   = safe_div_i64(static_cast<int64_t>(blk_id + 1) * tot_tiles,
                                            static_cast<int64_t>(blk_cnt));
    const int64_t tile_cnt   = (tile_end > tile_start) ? (tile_end - tile_start) : 0;

    CubeSlotPtrs sp;
    sp.bind(ws, blk_id, blk_cnt);

#ifdef __DAV_C220_CUBE__
    run_cube5_aic(d, sp, K16, W16, tile_start, tile_cnt);
#endif
#ifdef __DAV_C220_VEC__
    run_cube5_aiv(d, sp, K16, W16, blk_id, blk_cnt, tot_tiles, tile_start, tile_cnt);
#endif
}

} // namespace cgtp_v4_ns

#endif  // CGTP_CUBE5_AIV_RESCUE_H_
