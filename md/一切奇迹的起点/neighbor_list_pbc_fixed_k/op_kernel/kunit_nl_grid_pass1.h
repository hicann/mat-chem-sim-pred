/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_GRID_PASS1_H
#define QIJI_NL_KUNIT_GRID_PASS1_H

#include "kunit_nl_grid_layout.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

struct GridPass1Ub {
    static constexpr uint64_t kPos = 0;
    static constexpr uint64_t kPerm = 0;
    static constexpr uint64_t kId = 12288;
    static constexpr uint64_t kX = 36864;
    static constexpr uint64_t kY = 49152;
    static constexpr uint64_t kZ = 61440;
    static constexpr uint64_t kC0 = 73728;
    static constexpr uint64_t kC1 = 86016;
    static constexpr uint64_t kC2 = 98304;
    static constexpr uint64_t kTx = 110592;
    static constexpr uint64_t kTy = 122880;
    static constexpr uint64_t kTz = 135168;
    static constexpr uint64_t kTid = 147456;
    static constexpr uint64_t kTcid = 159744;
    static constexpr uint64_t kLcnt = 172032;
    static constexpr uint64_t kBflags = 172288;
    static constexpr uint64_t kOff3 = 172544;
};

__aicore__ inline void grid_p1_deinterleave(int32_t cnt_pad) {
    VectorAlu alu;
    PipeSync sync;
    __ubuf__ float* ub_pos = ub_ptr<float>(GridPass1Ub::kPos);
    __ubuf__ float* ub_x = ub_ptr<float>(GridPass1Ub::kX);
    __ubuf__ float* ub_y = ub_ptr<float>(GridPass1Ub::kY);
    __ubuf__ float* ub_z = ub_ptr<float>(GridPass1Ub::kZ);
    __ubuf__ uint32_t* ub_off3 = ub_ptr<uint32_t>(GridPass1Ub::kOff3);
    alu.mask_full();
    for (int32_t t0 = 0; t0 < cnt_pad; t0 += 256) {
        int32_t rem = cnt_pad - t0;
        uint8_t grep = nl_u8(((rem > 256) ? 256 : rem) >> 6);
        uint32_t bx = nl_u32(reinterpret_cast<uint64_t>(ub_pos + t0 * 3 + 0));
        uint32_t by = nl_u32(reinterpret_cast<uint64_t>(ub_pos + t0 * 3 + 1));
        uint32_t bz = nl_u32(reinterpret_cast<uint64_t>(ub_pos + t0 * 3 + 2));
        alu.gather_u32(ub_ptr<uint32_t>(ub_x + t0), ub_off3, bx, 8, grep);
        alu.gather_u32(ub_ptr<uint32_t>(ub_y + t0), ub_off3, by, 8, grep);
        alu.gather_u32(ub_ptr<uint32_t>(ub_z + t0), ub_off3, bz, 8, grep);
    }
    sync.barrier<PIPE_V>();
}

__aicore__ inline void grid_p1_deinterleave_and_floor(
    int32_t cnt, const NlGridDims& gd) {
    VectorAlu alu;
    PipeSync sync;
    int32_t cnt_pad = (cnt + 63) & ~63;
    grid_p1_deinterleave(cnt_pad);
    __ubuf__ float* ub_x = ub_ptr<float>(GridPass1Ub::kX);
    __ubuf__ float* ub_y = ub_ptr<float>(GridPass1Ub::kY);
    __ubuf__ float* ub_z = ub_ptr<float>(GridPass1Ub::kZ);
    __ubuf__ float* ub_tx = ub_ptr<float>(GridPass1Ub::kTx);
    __ubuf__ float* ub_ty = ub_ptr<float>(GridPass1Ub::kTy);
    __ubuf__ float* ub_tz = ub_ptr<float>(GridPass1Ub::kTz);
    uint8_t vrep = nl_u8(cnt_pad >> 6);
    float fnx = static_cast<float>(gd.nx);
    float fny = static_cast<float>(gd.ny);
    float fnz = static_cast<float>(gd.nz);
    if (gd.is_diag) {
        alu.scale(ub_tx, ub_x, fnx * gd.inv[0], vrep);
        alu.scale(ub_ty, ub_y, fny * gd.inv[4], vrep);
        alu.scale(ub_tz, ub_z, fnz * gd.inv[8], vrep);
        sync.barrier<PIPE_V>();
    } else {
        float m[9] = {
            gd.inv[0] * fnx, gd.inv[1] * fny, gd.inv[2] * fnz,
            gd.inv[3] * fnx, gd.inv[4] * fny, gd.inv[5] * fnz,
            gd.inv[6] * fnx, gd.inv[7] * fny, gd.inv[8] * fnz
        };
        sterbenz_matvec3(ub_tx, ub_ty, ub_tz, ub_x, ub_y, ub_z, m, vrep);
    }
    alu.floor_s(ub_ptr<int32_t>(GridPass1Ub::kC0), ub_tx, vrep);
    alu.floor_s(ub_ptr<int32_t>(GridPass1Ub::kC1), ub_ty, vrep);
    alu.floor_s(ub_ptr<int32_t>(GridPass1Ub::kC2), ub_tz, vrep);
    sync.handoff<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ inline int32_t wrap_cell_idx(int32_t v, int32_t n) {
    if (n <= 0) {
        return 0;
    }
    int32_t r = v % n;
    if (r < 0) {
        r += n;
    }
    return r;
}

__aicore__ inline void grid_p1_assign_cells(
    int32_t a0, int32_t cnt, const NlGridWorkspace& gw, const NlGridDims& gd,
    int32_t* lcnt, uint8_t* s_part, bool& local_in_unit, float& local_max_p) {
    __ubuf__ float* ub_x = ub_ptr<float>(GridPass1Ub::kX);
    __ubuf__ float* ub_y = ub_ptr<float>(GridPass1Ub::kY);
    __ubuf__ float* ub_z = ub_ptr<float>(GridPass1Ub::kZ);
    __ubuf__ int32_t* ub_c0 = ub_ptr<int32_t>(GridPass1Ub::kC0);
    __ubuf__ int32_t* ub_c1 = ub_ptr<int32_t>(GridPass1Ub::kC1);
    __ubuf__ int32_t* ub_c2 = ub_ptr<int32_t>(GridPass1Ub::kC2);
    __ubuf__ int32_t* ub_id = ub_ptr<int32_t>(GridPass1Ub::kId);
    __ubuf__ int32_t* ub_tcid = ub_ptr<int32_t>(GridPass1Ub::kTcid);
    int32_t cpp = (gd.cells_per_part > 0) ? gd.cells_per_part : 1;
    float chunk_max = nl_scan_max_abs_soa(ub_x, ub_y, ub_z, cnt);
    if (chunk_max > local_max_p) {
        local_max_p = chunk_max;
    }
    for (int32_t t = 0; t < cnt; ++t) {
        if (local_in_unit) {
            bool oob_x = (ub_x[t] < 0.0f) || (ub_x[t] > gd.L[0]);
            bool oob_y = (ub_y[t] < 0.0f) || (ub_y[t] > gd.L[4]);
            bool oob_z = (ub_z[t] < 0.0f) || (ub_z[t] > gd.L[8]);
            if (oob_x || oob_y || oob_z) {
                local_in_unit = false;
            }
        }
        int32_t c0 = wrap_cell_idx(ub_c0[t], gd.nx);
        int32_t c1 = wrap_cell_idx(ub_c1[t], gd.ny);
        int32_t c2 = wrap_cell_idx(ub_c2[t], gd.nz);
        int32_t cid = (c0 * gd.ny + c1) * gd.nz + c2;
        int32_t p = cid / cpp;
        if (p >= gw.num_workers) {
            p = gw.num_workers - 1;
        }
        ub_tcid[t] = cid;
        ub_id[t] = a0 + t;
        s_part[t] = nl_u8(p);
        ++lcnt[p];
    }
}

__aicore__ inline void grid_p1_bucket_chunk(
    int32_t a0, int32_t cnt, const NlGridWorkspace& gw, const NlGridDims& gd,
    bool& local_in_unit, float& local_max_p) {
    __ubuf__ uint32_t* ub_perm = ub_ptr<uint32_t>(GridPass1Ub::kPerm);
    __ubuf__ int32_t* ub_lcnt = ub_ptr<int32_t>(GridPass1Ub::kLcnt);
    int32_t lcnt[NlLimits::kMaxGridWorkers];
    int32_t loff[NlLimits::kMaxGridWorkers];
    uint8_t s_part[NlLimits::kBucketPassChunk];
    for (int32_t p = 0; p < gw.num_workers; ++p) {
        lcnt[p] = 0;
    }
    grid_p1_assign_cells(a0, cnt, gw, gd, lcnt, s_part, local_in_unit, local_max_p);
    int32_t acc = 0;
    for (int32_t p = 0; p < gw.num_workers; ++p) {
        loff[p] = acc;
        ub_lcnt[p] = acc;
        acc += lcnt[p];
    }
    ub_lcnt[gw.num_workers] = acc;
    for (int32_t t = 0; t < cnt; ++t) {
        int32_t d = loff[s_part[t]]++;
        ub_perm[d] = nl_u32(t << 2);
    }
    int32_t cnt_pad = (cnt + 63) & ~63;
    for (int32_t d = cnt; d < cnt_pad; ++d) {
        ub_perm[d] = 0u;
    }
}

__aicore__ inline void grid_p1_permute_and_store(
    int32_t a0, int32_t cnt, const NlGridWorkspace& gw) {
    VectorAlu alu;
    PipeSync sync;
    int32_t cnt_pad = (cnt + 63) & ~63;
    uint8_t vrep = nl_u8(cnt_pad >> 6);
    uint32_t cbytes = nl_u32(cnt * 4);
    __ubuf__ uint32_t* ub_perm = ub_ptr<uint32_t>(GridPass1Ub::kPerm);
    __ubuf__ float* ub_tx = ub_ptr<float>(GridPass1Ub::kTx);
    __ubuf__ float* ub_ty = ub_ptr<float>(GridPass1Ub::kTy);
    __ubuf__ float* ub_tz = ub_ptr<float>(GridPass1Ub::kTz);
    __ubuf__ int32_t* ub_tid = ub_ptr<int32_t>(GridPass1Ub::kTid);
    __ubuf__ int32_t* ub_c0 = ub_ptr<int32_t>(GridPass1Ub::kC0);
    sync.handoff<PIPE_S, PIPE_V, EVENT_ID0>();
    alu.mask_full();
    alu.gather_u32(ub_ptr<uint32_t>(ub_tx), ub_perm, nl_u32(GridPass1Ub::kX), 8, vrep);
    alu.gather_u32(ub_ptr<uint32_t>(ub_ty), ub_perm, nl_u32(GridPass1Ub::kY), 8, vrep);
    alu.gather_u32(ub_ptr<uint32_t>(ub_tz), ub_perm, nl_u32(GridPass1Ub::kZ), 8, vrep);
    alu.gather_u32(ub_ptr<uint32_t>(ub_tid), ub_perm, nl_u32(GridPass1Ub::kId), 8, vrep);
    alu.gather_u32(ub_ptr<uint32_t>(ub_c0), ub_perm, nl_u32(GridPass1Ub::kTcid), 8, vrep);
    sync.handoff<PIPE_V, PIPE_MTE3, EVENT_ID0>();
    dma_write_b32_aligned(gw.gm_tx + a0, ub_tx, cbytes);
    dma_write_b32_aligned(gw.gm_ty + a0, ub_ty, cbytes);
    dma_write_b32_aligned(gw.gm_tz + a0, ub_tz, cbytes);
    dma_write_b32_aligned(gw.gm_tid + a0, ub_tid, cbytes);
    dma_write_b32_aligned(gw.gm_tcid + a0, ub_c0, cbytes);
}

__aicore__ NL_SEC_GRID inline void grid_pass1_bucket_atoms(
    __gm__ const float* pbase, const NlGridWorkspace& gw, const NlGridDims& gd) {
    PipeSync sync;
    __ubuf__ uint32_t* ub_off3 = ub_ptr<uint32_t>(GridPass1Ub::kOff3);
    for (int32_t k = 0; k < 256; ++k) {
        ub_off3[k] = nl_u32(k * 12);
    }
    sync.handoff<PIPE_S, PIPE_V, EVENT_ID0>();
    int32_t w_lo = gw.wid * gw.per_worker;
    int32_t w_hi = w_lo + gw.per_worker;
    if (w_hi > gw.num_atoms) {
        w_hi = gw.num_atoms;
    }
    bool local_in_unit = gd.is_diag;
    float local_max_p = 0.0f;
    __ubuf__ int32_t* ub_lcnt = ub_ptr<int32_t>(GridPass1Ub::kLcnt);
    for (int32_t ck = 0; ck < gw.n_chunks; ++ck) {
        int32_t src_idx = gw.wid * gw.n_chunks + ck;
        int32_t a0 = w_lo + ck * NlLimits::kBucketPassChunk;
        int32_t a1 = a0 + NlLimits::kBucketPassChunk;
        if (a1 > w_hi) {
            a1 = w_hi;
        }
        int32_t cnt = (a1 > a0) ? (a1 - a0) : 0;
        if (cnt > 0) {
            dma_read_b32_aligned(ub_ptr<float>(GridPass1Ub::kPos),
                pbase + nl_i64(a0) * 3, nl_u32(cnt * 12));
            sync.handoff<PIPE_MTE2, PIPE_V, EVENT_ID0>();
            grid_p1_deinterleave_and_floor(cnt, gd);
            grid_p1_bucket_chunk(a0, cnt, gw, gd, local_in_unit, local_max_p);
            grid_p1_permute_and_store(a0, cnt, gw);
        } else {
            for (int32_t p = 0; p <= gw.num_workers; ++p) {
                ub_lcnt[p] = 0;
            }
            sync.handoff<PIPE_S, PIPE_MTE3, EVENT_ID0>();
        }
        dma_write_b32_aligned(gw.gm_pcnt + src_idx * 64, ub_lcnt, 256u);
        sync.handoff<PIPE_MTE3, PIPE_S, EVENT_ID0>();
    }
    __ubuf__ float* ub_bf = ub_ptr<float>(GridPass1Ub::kBflags);
    ub_bf[0] = local_in_unit ? 1.0f : 0.0f;
    ub_bf[1] = local_max_p;
    for (int t = 2; t < 8; ++t) {
        ub_bf[t] = 0.0f;
    }
    sync.handoff<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    dma_write_b32_aligned(gw.gm_bflags + gw.wid * 8, ub_bf, 32u);
    sync.handoff<PIPE_MTE3, PIPE_S, EVENT_ID0>();
}

#endif

}

#endif
