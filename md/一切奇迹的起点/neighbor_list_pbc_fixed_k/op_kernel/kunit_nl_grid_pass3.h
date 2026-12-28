/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_GRID_PASS3_H
#define QIJI_NL_KUNIT_GRID_PASS3_H

#include "kunit_nl_grid_layout.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

struct GridPass3Ub {
    static constexpr uint64_t kCsTmp = 0;
    static constexpr uint64_t kCtrX = 1024;
    static constexpr uint64_t kCtrY = 3072;
    static constexpr uint64_t kCtrZ = 5120;
    static constexpr uint64_t kCtrId = 7168;
    static constexpr uint64_t kCandX = 10240;
    static constexpr uint64_t kCandY = 12288;
    static constexpr uint64_t kCandZ = 14336;
    static constexpr uint64_t kCandId = 16384;
    static constexpr uint64_t kNegX = 18432;
    static constexpr uint64_t kNegY = 20480;
    static constexpr uint64_t kNegZ = 22528;
    static constexpr uint64_t kVecWs = 24576;
    static constexpr uint64_t kMask = 57344;
    static constexpr uint64_t kOutNum = 61440;
    static constexpr uint64_t kOutDist = 62464;
    static constexpr uint64_t kOutIdx = 64512;
};

__aicore__ inline void grid_read_cell_span(
    const NlGridWorkspace& gw, int32_t cid, int32_t& lo, int32_t& hi) {
    PipeSync sync;
    __ubuf__ int32_t* cs = ub_ptr<int32_t>(GridPass3Ub::kCsTmp);
    dma_read_b32_aligned(cs, gw.gm_cstart + cid, 8u);
    sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    lo = cs[0];
    hi = cs[1];
}

__aicore__ inline void grid_emit_atom_result(
    const NlDispatchArgs& args, int64_t b, int32_t orig_i, int32_t cnt,
    const float* bestD, const int32_t* bestJ) {
    int64_t row = b * args.num_atoms + nl_i64(orig_i);
    nl_store_single_row(args, row, cnt, bestD, bestJ,
        ub_ptr<int32_t>(GridPass3Ub::kOutNum),
        ub_ptr<float>(GridPass3Ub::kOutDist),
        ub_ptr<int32_t>(GridPass3Ub::kOutIdx));
}

__aicore__ inline void grid_eval_pool_for_atom(
    float pix, float piy, float piz, int32_t orig_i, int32_t m_cand, int32_t Ki,
    const NlGridDims& gd, float* bestD, int32_t* bestJ, int32_t& cnt) {
    if (m_cand <= 0) {
        return;
    }
    __ubuf__ float* cx = ub_ptr<float>(GridPass3Ub::kCandX);
    __ubuf__ float* cy = ub_ptr<float>(GridPass3Ub::kCandY);
    __ubuf__ float* cz = ub_ptr<float>(GridPass3Ub::kCandZ);
    __ubuf__ int32_t* cid = ub_ptr<int32_t>(GridPass3Ub::kCandId);
    __ubuf__ float* nx = ub_ptr<float>(GridPass3Ub::kNegX);
    __ubuf__ float* ny = ub_ptr<float>(GridPass3Ub::kNegY);
    __ubuf__ float* nz = ub_ptr<float>(GridPass3Ub::kNegZ);
    __ubuf__ float* ws = ub_ptr<float>(GridPass3Ub::kVecWs);
    __ubuf__ uint64_t* mask_out = ub_ptr<uint64_t>(GridPass3Ub::kMask);
    uint8_t rep = nl_u8((m_cand + 63) >> 6);
    bool any = sterbenz_batch_eval_1vsN(ws, mask_out, pix, piy, piz,
        cx, cy, cz, nx, ny, nz, gd.L, gd.inv, gd.is_diag, gd.rc_hi, rep, !gd.need_ds);
    if (!any) {
        return;
    }
    int32_t S = nl_i32(rep) * 64;
    __ubuf__ float* d_out = ws;
    __ubuf__ float* d2_buf = ws + S;
    for (uint8_t r = 0; r < rep; ++r) {
        uint64_t m = mask_out[r];
        int32_t base_l = nl_i32(r) * 64;
        while (m != 0ULL) {
            int32_t lane = base_l + ctz64_fast(m);
            m &= (m - 1ULL);
            if (lane >= m_cand) {
                break;
            }
            int32_t jg = cid[lane];
            if (jg == orig_i) {
                continue;
            }
            float d2v = d2_buf[lane];
            if (gd.need_ds || d2v >= gd.rc_lo) {
                float d_ex = 0.0f;
                if (eval_exact_pair_dist(pix, piy, piz, cx[lane], cy[lane], cz[lane],
                    gd.L, gd.inv, gd.is_diag, gd.rc2_h, gd.rc2_l, d_ex)) {
                    insert_candidate_topk(d_ex, jg, Ki, bestD, bestJ, cnt);
                }
            } else {
                insert_candidate_topk(d_out[lane], jg, Ki, bestD, bestJ, cnt);
            }
        }
    }
}

__aicore__ inline void grid_load_cand_chunk(
    const NlGridWorkspace& gw, int32_t gm_off, int32_t take, int32_t& m_cand) {
    VectorAlu alu;
    PipeSync sync;
    __ubuf__ float* cx = ub_ptr<float>(GridPass3Ub::kCandX) + m_cand;
    __ubuf__ float* cy = ub_ptr<float>(GridPass3Ub::kCandY) + m_cand;
    __ubuf__ float* cz = ub_ptr<float>(GridPass3Ub::kCandZ) + m_cand;
    __ubuf__ int32_t* cid = ub_ptr<int32_t>(GridPass3Ub::kCandId) + m_cand;
    uint32_t bytes = nl_u32(take * 4);
    dma_read_b32_aligned(cx, gw.gm_sx + gm_off, bytes);
    dma_read_b32_aligned(cy, gw.gm_sy + gm_off, bytes);
    dma_read_b32_aligned(cz, gw.gm_sz + gm_off, bytes);
    dma_read_b32_aligned(cid, gw.gm_sid + gm_off, bytes);
    sync.handoff<PIPE_MTE2, PIPE_V, EVENT_ID0>();
    m_cand += take;
    int32_t m_pad = (m_cand + 63) & ~63;
    uint8_t rep = nl_u8(m_pad >> 6);
    alu.mask_full();
    alu.scale(ub_ptr<float>(GridPass3Ub::kNegX), ub_ptr<float>(GridPass3Ub::kCandX), -1.0f, rep);
    alu.scale(ub_ptr<float>(GridPass3Ub::kNegY), ub_ptr<float>(GridPass3Ub::kCandY), -1.0f, rep);
    alu.scale(ub_ptr<float>(GridPass3Ub::kNegZ), ub_ptr<float>(GridPass3Ub::kCandZ), -1.0f, rep);
    sync.handoff<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ inline void grid_collect_stencil_ids(
    int32_t cid, const NlGridDims& gd, int32_t* nbr_cells, int32_t& n_nbr) {
    int32_t nyz = gd.ny * gd.nz;
    if (nyz <= 0 || gd.nz <= 0) {
        n_nbr = 0;
        return;
    }
    int32_t cx = cid / nyz;
    int32_t rem = cid - cx * nyz;
    int32_t cy = rem / gd.nz;
    int32_t cz = rem - cy * gd.nz;
    int32_t bx[3];
    int32_t by[3];
    int32_t bz[3];
    int nx_b = collect_periodic_band(cx, gd.nx, bx);
    int ny_b = collect_periodic_band(cy, gd.ny, by);
    int nz_b = collect_periodic_band(cz, gd.nz, bz);
    n_nbr = 0;
    for (int ix = 0; ix < nx_b; ++ix) {
        for (int iy = 0; iy < ny_b; ++iy) {
            int32_t base = (bx[ix] * gd.ny + by[iy]) * gd.nz;
            for (int iz = 0; iz < nz_b; ++iz) {
                nbr_cells[n_nbr++] = base + bz[iz];
            }
        }
    }
}

__aicore__ inline void grid_eval_center_atom(
    const NlDispatchArgs& args, int64_t b, const NlGridWorkspace& gw,
    const NlGridDims& gd, float pix, float piy, float piz, int32_t orig_i,
    const int32_t* nbr_cells, int32_t n_nbr) {
    int32_t Ki = gw.top_k;
    float bestD[NlLimits::kTopKLimit];
    int32_t bestJ[NlLimits::kTopKLimit];
    int32_t cnt = 0;
    int32_t m_cand = 0;
    for (int32_t u = 0; u < n_nbr; ++u) {
        int32_t lo = 0;
        int32_t hi = 0;
        grid_read_cell_span(gw, nbr_cells[u], lo, hi);
        for (int32_t p = lo; p < hi; ) {
            int32_t space = NlLimits::kCellCandCap - m_cand;
            int32_t rem = hi - p;
            int32_t take = (rem < space) ? rem : space;
            if (take > 0) {
                grid_load_cand_chunk(gw, p, take, m_cand);
                p += take;
            }
            if (m_cand >= NlLimits::kCellCandCap) {
                grid_eval_pool_for_atom(pix, piy, piz, orig_i, m_cand, Ki, gd, bestD, bestJ, cnt);
                m_cand = 0;
            }
        }
    }
    if (m_cand > 0) {
        grid_eval_pool_for_atom(pix, piy, piz, orig_i, m_cand, Ki, gd, bestD, bestJ, cnt);
    }
    grid_emit_atom_result(args, b, orig_i, cnt, bestD, bestJ);
}

__aicore__ NL_SEC_GRID inline void grid_pass3_eval_cells(
    const NlDispatchArgs& args, int64_t b, const NlGridWorkspace& gw, const NlGridDims& gd) {
    PipeSync sync;
    int32_t c0 = gw.wid * gd.cells_per_part;
    int32_t c1 = c0 + gd.cells_per_part;
    if (c1 > gd.ncell) {
        c1 = gd.ncell;
    }
    __ubuf__ float* ctr_x = ub_ptr<float>(GridPass3Ub::kCtrX);
    __ubuf__ float* ctr_y = ub_ptr<float>(GridPass3Ub::kCtrY);
    __ubuf__ float* ctr_z = ub_ptr<float>(GridPass3Ub::kCtrZ);
    __ubuf__ int32_t* ctr_id = ub_ptr<int32_t>(GridPass3Ub::kCtrId);
    int32_t nbr_cells[27];
    for (int32_t cid = c0; cid < c1; ++cid) {
        int32_t clo = 0;
        int32_t chi = 0;
        grid_read_cell_span(gw, cid, clo, chi);
        if (chi <= clo) {
            continue;
        }
        int32_t n_nbr = 0;
        grid_collect_stencil_ids(cid, gd, nbr_cells, n_nbr);
        for (int32_t p0 = clo; p0 < chi; p0 += 256) {
            int32_t take = (chi - p0 > 256) ? 256 : (chi - p0);
            uint32_t bytes = nl_u32(take * 4);
            dma_read_b32_aligned(ctr_x, gw.gm_sx + p0, bytes);
            dma_read_b32_aligned(ctr_y, gw.gm_sy + p0, bytes);
            dma_read_b32_aligned(ctr_z, gw.gm_sz + p0, bytes);
            dma_read_b32_aligned(ctr_id, gw.gm_sid + p0, bytes);
            sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
            for (int32_t q = 0; q < take; ++q) {
                grid_eval_center_atom(args, b, gw, gd,
                    ctr_x[q], ctr_y[q], ctr_z[q], ctr_id[q], nbr_cells, n_nbr);
            }
        }
    }
}

#endif

}

#endif
