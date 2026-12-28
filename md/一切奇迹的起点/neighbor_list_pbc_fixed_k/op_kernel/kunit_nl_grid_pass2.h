/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_NL_KUNIT_GRID_PASS2_H
#define QIJI_NL_KUNIT_GRID_PASS2_H

#include "kunit_nl_grid_layout.h"

namespace qiji_nl_pbc {

#ifdef __DAV_C220_VEC__

struct GridPass2Ub {
    static constexpr uint64_t kPcnt = 0;
    static constexpr uint64_t kCcnt = 0;
    static constexpr uint64_t kCcur = 16384;
    static constexpr uint64_t kBufX = 32768;
    static constexpr uint64_t kBufY = 49152;
    static constexpr uint64_t kBufZ = 65536;
    static constexpr uint64_t kBufId = 81920;
    static constexpr uint64_t kBufCid = 98304;
    static constexpr uint64_t kOutX = 114688;
    static constexpr uint64_t kOutY = 131072;
    static constexpr uint64_t kOutZ = 147456;
    static constexpr uint64_t kOutId = 163840;
    static constexpr uint64_t kTmp1 = 180224;
};

__aicore__ inline void grid_p2_collect_sources(
    const NlGridWorkspace& gw, int32_t s_tot,
    int32_t* src_off, int32_t* src_len, int32_t& global_base, int32_t& total_m) {
    PipeSync sync;
    __ubuf__ int32_t* ub_pcnt = ub_ptr<int32_t>(GridPass2Ub::kPcnt);
    dma_read_b32_aligned(ub_pcnt, gw.gm_pcnt, nl_u32(s_tot * 64 * 4));
    sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    global_base = 0;
    total_m = 0;
    int32_t nc = (gw.n_chunks > 0) ? gw.n_chunks : 1;
    for (int32_t s = 0; s < s_tot; ++s) {
        int32_t sw = s / nc;
        int32_t sck = s - sw * nc;
        int32_t chunk_a0 = sw * gw.per_worker + sck * NlLimits::kBucketPassChunk;
        int32_t pre = ub_pcnt[s * 64 + gw.wid];
        int32_t my_len = ub_pcnt[s * 64 + gw.wid + 1] - pre;
        global_base += pre;
        src_off[s] = chunk_a0 + pre;
        src_len[s] = my_len;
        total_m += my_len;
    }
}

__aicore__ inline void grid_p2_count_cells(
    const NlGridWorkspace& gw, int32_t s_tot,
    const int32_t* src_off, const int32_t* src_len,
    int32_t c0, int32_t nc_local, int32_t global_base) {
    PipeSync sync;
    __ubuf__ int32_t* ub_ccnt = ub_ptr<int32_t>(GridPass2Ub::kCcnt);
    __ubuf__ int32_t* ub_ccur = ub_ptr<int32_t>(GridPass2Ub::kCcur);
    __ubuf__ int32_t* ub_cid = ub_ptr<int32_t>(GridPass2Ub::kBufCid);
    for (int32_t c = 0; c < nc_local; ++c) {
        ub_ccnt[c] = 0;
    }
    for (int32_t s = 0; s < s_tot; ++s) {
        int32_t sl = src_len[s];
        int32_t so = src_off[s];
        for (int32_t off = 0; off < sl; off += 4096) {
            int32_t take = (sl - off > 4096) ? 4096 : (sl - off);
            dma_read_b32_aligned(ub_cid, gw.gm_tcid + so + off, nl_u32(take * 4));
            sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
            for (int32_t t = 0; t < take; ++t) {
                int32_t lc = ub_cid[t] - c0;
                if (lc >= 0 && lc < nc_local) {
                    ub_ccnt[lc] += 1;
                }
            }
        }
    }
    int32_t acc = global_base;
    for (int32_t c = 0; c < nc_local; ++c) {
        int32_t cnt = ub_ccnt[c];
        ub_ccnt[c] = acc;
        ub_ccur[c] = acc;
        acc += cnt;
    }
    sync.handoff<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    dma_write_b32_aligned(gw.gm_cstart + c0, ub_ccnt, nl_u32(nc_local * 4));
    sync.handoff<PIPE_MTE3, PIPE_S, EVENT_ID0>();
}

__aicore__ inline void grid_p2_scatter_fast_ub(
    const NlGridWorkspace& gw, int32_t s_tot,
    const int32_t* src_off, const int32_t* src_len,
    int32_t c0, int32_t nc_local, int32_t global_base, int32_t total_m) {
    PipeSync sync;
    __ubuf__ int32_t* ub_ccur = ub_ptr<int32_t>(GridPass2Ub::kCcur);
    __ubuf__ float* bx = ub_ptr<float>(GridPass2Ub::kBufX);
    __ubuf__ float* by = ub_ptr<float>(GridPass2Ub::kBufY);
    __ubuf__ float* bz = ub_ptr<float>(GridPass2Ub::kBufZ);
    __ubuf__ int32_t* bid = ub_ptr<int32_t>(GridPass2Ub::kBufId);
    __ubuf__ int32_t* bcid = ub_ptr<int32_t>(GridPass2Ub::kBufCid);
    __ubuf__ float* ox = ub_ptr<float>(GridPass2Ub::kOutX);
    __ubuf__ float* oy = ub_ptr<float>(GridPass2Ub::kOutY);
    __ubuf__ float* oz = ub_ptr<float>(GridPass2Ub::kOutZ);
    __ubuf__ int32_t* oid = ub_ptr<int32_t>(GridPass2Ub::kOutId);
    for (int32_t s = 0; s < s_tot; ++s) {
        int32_t sl = src_len[s];
        if (sl <= 0) {
            continue;
        }
        int32_t so = src_off[s];
        uint32_t bytes = nl_u32(sl * 4);
        dma_read_b32_aligned(bx, gw.gm_tx + so, bytes);
        dma_read_b32_aligned(by, gw.gm_ty + so, bytes);
        dma_read_b32_aligned(bz, gw.gm_tz + so, bytes);
        dma_read_b32_aligned(bid, gw.gm_tid + so, bytes);
        dma_read_b32_aligned(bcid, gw.gm_tcid + so, bytes);
        sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
        for (int32_t t = 0; t < sl; ++t) {
            int32_t lc = bcid[t] - c0;
            if (lc >= 0 && lc < nc_local) {
                int32_t pos_d = ub_ccur[lc] - global_base;
                ub_ccur[lc] += 1;
                ox[pos_d] = bx[t];
                oy[pos_d] = by[t];
                oz[pos_d] = bz[t];
                oid[pos_d] = bid[t];
            }
        }
    }
    sync.handoff<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    uint32_t mbytes = nl_u32(total_m * 4);
    dma_write_b32_aligned(gw.gm_sx + global_base, ox, mbytes);
    dma_write_b32_aligned(gw.gm_sy + global_base, oy, mbytes);
    dma_write_b32_aligned(gw.gm_sz + global_base, oz, mbytes);
    dma_write_b32_aligned(gw.gm_sid + global_base, oid, mbytes);
    sync.handoff<PIPE_MTE3, PIPE_S, EVENT_ID0>();
}

__aicore__ inline void grid_p2_scatter_stream(
    const NlGridWorkspace& gw, int32_t s_tot,
    const int32_t* src_off, const int32_t* src_len,
    int32_t c0, int32_t nc_local) {
    PipeSync sync;
    __ubuf__ int32_t* ub_ccur = ub_ptr<int32_t>(GridPass2Ub::kCcur);
    __ubuf__ float* bx = ub_ptr<float>(GridPass2Ub::kBufX);
    __ubuf__ float* by = ub_ptr<float>(GridPass2Ub::kBufY);
    __ubuf__ float* bz = ub_ptr<float>(GridPass2Ub::kBufZ);
    __ubuf__ int32_t* bid = ub_ptr<int32_t>(GridPass2Ub::kBufId);
    __ubuf__ int32_t* bcid = ub_ptr<int32_t>(GridPass2Ub::kBufCid);
    __ubuf__ float* tmp = ub_ptr<float>(GridPass2Ub::kTmp1);
    __ubuf__ int32_t* tmp_i = ub_ptr<int32_t>(GridPass2Ub::kTmp1 + 32);
    for (int32_t s = 0; s < s_tot; ++s) {
        int32_t sl = src_len[s];
        int32_t so = src_off[s];
        for (int32_t off = 0; off < sl; off += 1024) {
            int32_t take = (sl - off > 1024) ? 1024 : (sl - off);
            uint32_t bytes = nl_u32(take * 4);
            dma_read_b32_aligned(bx, gw.gm_tx + so + off, bytes);
            dma_read_b32_aligned(by, gw.gm_ty + so + off, bytes);
            dma_read_b32_aligned(bz, gw.gm_tz + so + off, bytes);
            dma_read_b32_aligned(bid, gw.gm_tid + so + off, bytes);
            dma_read_b32_aligned(bcid, gw.gm_tcid + so + off, bytes);
            sync.handoff<PIPE_MTE2, PIPE_S, EVENT_ID0>();
            for (int32_t t = 0; t < take; ++t) {
                int32_t lc = bcid[t] - c0;
                if (lc < 0 || lc >= nc_local) {
                    continue;
                }
                int32_t dst = ub_ccur[lc];
                ub_ccur[lc] = dst + 1;
                tmp[0] = bx[t];
                tmp[1] = by[t];
                tmp[2] = bz[t];
                tmp_i[0] = bid[t];
                sync.handoff<PIPE_S, PIPE_MTE3, EVENT_ID0>();
                dma_write_b32_aligned(gw.gm_sx + dst, tmp + 0, 4u);
                dma_write_b32_aligned(gw.gm_sy + dst, tmp + 1, 4u);
                dma_write_b32_aligned(gw.gm_sz + dst, tmp + 2, 4u);
                dma_write_b32_aligned(gw.gm_sid + dst, tmp_i, 4u);
                sync.handoff<PIPE_MTE3, PIPE_S, EVENT_ID0>();
            }
        }
    }
}

__aicore__ NL_SEC_GRID inline void grid_pass2_scatter_csr(
    const NlGridWorkspace& gw, const NlGridDims& gd) {
    PipeSync sync;
    int32_t s_tot = gw.num_workers * gw.n_chunks;
    if (s_tot > 256) {
        s_tot = 256;
    }
    int32_t src_off[256];
    int32_t src_len[256];
    int32_t global_base = 0;
    int32_t total_m = 0;
    grid_p2_collect_sources(gw, s_tot, src_off, src_len, global_base, total_m);
    int32_t c0 = gw.wid * gd.cells_per_part;
    int32_t c1 = c0 + gd.cells_per_part;
    if (c1 > gd.ncell) {
        c1 = gd.ncell;
    }
    int32_t nc_local = (c1 > c0) ? (c1 - c0) : 0;
    if (nc_local > 0) {
        grid_p2_count_cells(gw, s_tot, src_off, src_len, c0, nc_local, global_base);
        if (total_m > 0 && total_m <= 4096) {
            grid_p2_scatter_fast_ub(gw, s_tot, src_off, src_len, c0, nc_local, global_base, total_m);
        } else if (total_m > 0) {
            grid_p2_scatter_stream(gw, s_tot, src_off, src_len, c0, nc_local);
        }
    }
    if (gw.wid == 0) {
        __ubuf__ int32_t* sent = ub_ptr<int32_t>(GridPass2Ub::kTmp1);
        sent[0] = gw.num_atoms;
        sync.handoff<PIPE_S, PIPE_MTE3, EVENT_ID0>();
        dma_write_b32_aligned(gw.gm_cstart + gd.ncell, sent, 4u);
        sync.handoff<PIPE_MTE3, PIPE_S, EVENT_ID0>();
    }
}

#endif

}

#endif
