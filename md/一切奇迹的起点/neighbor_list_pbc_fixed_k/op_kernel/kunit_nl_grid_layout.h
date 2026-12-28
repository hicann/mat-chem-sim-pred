/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_GRID_LAYOUT_H
#define QIJI_NL_KUNIT_GRID_LAYOUT_H

#include "kunit_nl_eft_core.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

struct NlGridWorkspace {
    __gm__ int32_t* gm_pcnt;
    __gm__ float* gm_tx;
    __gm__ float* gm_ty;
    __gm__ float* gm_tz;
    __gm__ int32_t* gm_tid;
    __gm__ int32_t* gm_tcid;
    __gm__ int32_t* gm_cstart;
    __gm__ float* gm_sx;
    __gm__ float* gm_sy;
    __gm__ float* gm_sz;
    __gm__ int32_t* gm_sid;
    __gm__ float* gm_bflags;
    __gm__ int32_t* gm_pstart;
    __gm__ uint32_t* gm_defer;
    int32_t wid;
    int32_t num_workers;
    int32_t num_atoms;
    int32_t top_k;
    int32_t per_worker;
    int32_t n_chunks;
    int32_t n_aligned;
    int64_t defer_cap;
};

struct NlGridDims {
    float L[9];
    float inv[9];
    float inv_l[9];
    bool is_diag;
    bool batch_in_unit;
    bool need_ds;
    int32_t nx;
    int32_t ny;
    int32_t nz;
    int32_t ncell;
    int32_t cells_per_part;
    float max_p;
    float rc2_h;
    float rc2_l;
    float rc_hi;
    float rc_lo;
    float tie_tol;
};

__aicore__ inline bool grid_init_workspace(
    const NlDispatchArgs& args, NlGridWorkspace& gw) {
    gw.wid = nl_i32(get_block_idx()) * 2 + nl_i32(get_subblockid());
    gw.num_workers = nl_i32(get_block_num()) * 2;
    if (gw.num_workers <= 0 || args.num_atoms <= 0 || args.workspace == nullptr) {
        return false;
    }
    gw.num_atoms = nl_i32(args.num_atoms);
    gw.top_k = nl_i32(args.top_k);
    gw.n_chunks = (args.grid_chunks > 0) ? args.grid_chunks : 1;
    gw.per_worker = (gw.num_atoms + gw.num_workers - 1) / gw.num_workers;
    gw.n_aligned = ((gw.num_atoms + 31) & ~31) + 4096;
    int32_t s_tot = gw.num_workers * gw.n_chunks;
    int64_t off_pcnt = 0;
    int64_t off_tx = off_pcnt + nl_i64(s_tot) * 64;
    int64_t off_ty = off_tx + gw.n_aligned;
    int64_t off_tz = off_ty + gw.n_aligned;
    int64_t off_tid = off_tz + gw.n_aligned;
    int64_t off_tcid = off_tid + gw.n_aligned;
    int64_t off_cstart = off_tcid + gw.n_aligned;
    int64_t off_sx = off_cstart + (NlLimits::kGridHashBuckets + 32);
    int64_t off_sy = off_sx + gw.n_aligned;
    int64_t off_sz = off_sy + gw.n_aligned;
    int64_t off_sid = off_sz + gw.n_aligned;
    int64_t off_bflags = off_sid + gw.n_aligned;
    int64_t off_pstart = off_bflags + nl_i64(gw.num_workers) * 8;
    int64_t off_defer = off_pstart + 4096;
    gw.defer_cap = (nl_i64(gw.per_worker) * 2 > 2048) ? (nl_i64(gw.per_worker) * 2) : 2048;
    __gm__ uint32_t* ws = args.workspace;
    gw.gm_pcnt = reinterpret_cast<__gm__ int32_t*>(ws + off_pcnt);
    gw.gm_tx = reinterpret_cast<__gm__ float*>(ws + off_tx);
    gw.gm_ty = reinterpret_cast<__gm__ float*>(ws + off_ty);
    gw.gm_tz = reinterpret_cast<__gm__ float*>(ws + off_tz);
    gw.gm_tid = reinterpret_cast<__gm__ int32_t*>(ws + off_tid);
    gw.gm_tcid = reinterpret_cast<__gm__ int32_t*>(ws + off_tcid);
    gw.gm_cstart = reinterpret_cast<__gm__ int32_t*>(ws + off_cstart);
    gw.gm_sx = reinterpret_cast<__gm__ float*>(ws + off_sx);
    gw.gm_sy = reinterpret_cast<__gm__ float*>(ws + off_sy);
    gw.gm_sz = reinterpret_cast<__gm__ float*>(ws + off_sz);
    gw.gm_sid = reinterpret_cast<__gm__ int32_t*>(ws + off_sid);
    gw.gm_bflags = reinterpret_cast<__gm__ float*>(ws + off_bflags);
    gw.gm_pstart = reinterpret_cast<__gm__ int32_t*>(ws + off_pstart);
    gw.gm_defer = ws + off_defer + nl_i64(gw.wid) * gw.defer_cap * 3;
    return true;
}

__aicore__ inline void grid_clamp_cell_counts(int32_t& nx, int32_t& ny, int32_t& nz) {
    while (nl_i64(nx) * nl_i64(ny) * nl_i64(nz) > 32700) {
        if (nx >= ny && nx >= nz && nx > 1) {
            --nx;
        } else if (ny >= nx && ny >= nz && ny > 1) {
            --ny;
        } else if (nz > 1) {
            --nz;
        } else {
            break;
        }
    }
}

__aicore__ inline void grid_load_and_build_dims(
    __gm__ const float* box_b, float r_cut, int32_t num_workers, NlGridDims& gd) {
    PipeSync sync;
    __ubuf__ float* ub_box = ub_ptr<float>(0);
    dma_read_b32_aligned(ub_box, box_b, 36u);
    sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    for (int t = 0; t < 9; ++t) {
        gd.L[t] = ub_box[t];
    }
    gd.is_diag = PeriodicMath::invert_box_ds(gd.L, gd.inv, gd.inv_l);
    int32_t nn[3] = {1, 1, 1};
    float denom = r_cut * 1.001f;
    for (int ax = 0; ax < 3; ++ax) {
        float c0 = gd.inv[0 * 3 + ax];
        float c1 = gd.inv[1 * 3 + ax];
        float c2 = gd.inv[2 * 3 + ax];
        float norm2 = c0 * c0 + c1 * c1 + c2 * c2;
        float ha = PeriodicMath::rsqrt_newton(norm2);
        int32_t na = (denom > 0.0f) ? nl_i32(ha / denom) : 1;
        nn[ax] = (na < 1) ? 1 : na;
    }
    gd.nx = nn[0];
    gd.ny = nn[1];
    gd.nz = nn[2];
    grid_clamp_cell_counts(gd.nx, gd.ny, gd.nz);
    gd.ncell = gd.nx * gd.ny * gd.nz;
    int32_t cpp = (num_workers > 0) ? ((gd.ncell + num_workers - 1) / num_workers) : gd.ncell;
    gd.cells_per_part = (cpp < 1) ? 1 : cpp;
    PeriodicMath::two_sqr(r_cut, gd.rc2_h, gd.rc2_l);
}

__aicore__ inline void grid_reduce_batch_flags(
    const NlGridWorkspace& gw, float r_cut, NlGridDims& gd) {
    PipeSync sync;
    __ubuf__ float* ub_bf = ub_ptr<float>(176128);
    dma_read_b32_aligned(ub_bf, gw.gm_bflags, nl_u32(gw.num_workers * 32));
    sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    gd.batch_in_unit = gd.is_diag;
    gd.max_p = 0.0f;
    for (int32_t w = 0; w < gw.num_workers; ++w) {
        if (ub_bf[w * 8 + 0] < 0.5f) {
            gd.batch_in_unit = false;
        }
        if (ub_bf[w * 8 + 1] > gd.max_p) {
            gd.max_p = ub_bf[w * 8 + 1];
        }
    }
    compute_box_margins(gd.L, gd.max_p, r_cut, gd.is_diag,
        gd.rc_hi, gd.rc_lo, gd.tie_tol, gd.need_ds);
}

#endif

}

#endif
