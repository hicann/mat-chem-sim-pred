/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include "kernel_operator.h"
#ifndef PATCH_EMBED_OVERLAP_OPP
#include "patch_embed_overlap_tiling.h"
#endif

namespace peo_engine {

#ifdef __DAV_C220_VEC__

struct UbView {
    uintptr_t base;

    template <typename T>
    __aicore__ __attribute__((always_inline)) inline __ubuf__ T* at(uintptr_t delta = 0u) const {
        return reinterpret_cast<__ubuf__ T*>(base + delta);
    }
};

struct MemMover {
    __aicore__ __attribute__((always_inline)) static inline void load32(
        __ubuf__ uint32_t* ub, __gm__ const uint32_t* gm, int32_t count) {
        if ((count & 7) == 0 && (count >> 3) <= 65535) {
            copy_gm_to_ubuf(ub, gm, 0, 1, static_cast<uint16_t>(count >> 3), 0, 0);
        } else {
            copy_gm_to_ubuf_align_b32(ub, gm, 0, 1, static_cast<uint32_t>(count) * 4u, 0, 0, 0, 0);
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void store32(
        __gm__ uint32_t* gm, __ubuf__ uint32_t* ub, int32_t count) {
        if ((count & 7) == 0 && (count >> 3) <= 65535) {
            copy_ubuf_to_gm(gm, ub, 0, 1, static_cast<uint16_t>(count >> 3), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b32(gm, ub, 0, 1, static_cast<uint32_t>(count) * 4u, 0, 0, 0, 0);
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void store8(
        __gm__ uint8_t* gm, __ubuf__ uint8_t* ub, int32_t nbytes) {
        if ((nbytes & 31) == 0 && (nbytes >> 5) <= 65535) {
            copy_ubuf_to_gm(gm, ub, 0, 1, static_cast<uint16_t>(nbytes >> 5), 0, 0);
        } else {
            copy_ubuf_to_gm_align_b8(gm, ub, 0, 1, static_cast<uint32_t>(nbytes), 0, 0, 0, 0);
        }
    }
};

struct MaskEmitter {
    __aicore__ __attribute__((always_inline)) static inline int64_t div_align32(int64_t num, int32_t den) {
        if (den == 0 || den < 0) {
            return 0;
        }
        return ((num / den) + 31) & ~31LL;
    }

    __aicore__ __attribute__((always_inline)) static inline void write_small(
        __gm__ uint8_t* dst, uintptr_t ub_off, int32_t count, uint8_t byte_val, bool force_b8) {
        uint64_t fill64 = byte_val ? 0x0101010101010101ULL : 0ULL;
        __ubuf__ uint64_t* words = UbView{ub_off}.at<uint64_t>();
        int32_t nq = (count + 7) >> 3;
        int32_t idx = 0;
        while (idx < nq) {
            words[idx] = fill64;
            ++idx;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID2);
        if (force_b8) {
            copy_ubuf_to_gm_align_b8(
                dst, UbView{ub_off}.at<uint8_t>(), 0, 1, static_cast<uint32_t>(count), 0, 0, 0, 0);
        } else {
            MemMover::store8(dst, UbView{ub_off}.at<uint8_t>(), count);
        }
    }

    __aicore__ __attribute__((always_inline)) static inline void write_bulk(
        __gm__ uint8_t* dst, uintptr_t ub_off, int64_t offset, int64_t total_len,
        uint8_t byte_val, int32_t chunk_cap) {
        if (total_len <= 0) {
            return;
        }
        int32_t prep = (total_len > chunk_cap) ? chunk_cap : static_cast<int32_t>(total_len);
        int16_t dup_val = byte_val ? static_cast<int16_t>(0x0101) : static_cast<int16_t>(0);
        __ubuf__ int16_t* dst16 = UbView{ub_off}.at<int16_t>();
        int32_t aligned_h = ((prep + 31) & ~31) >> 1;

        set_mask_norm();
        int32_t blocks128 = aligned_h >> 7;
        int32_t cursor = 0;
        if (blocks128 > 0) {
            set_vector_mask(~0ULL, ~0ULL);
            while (blocks128 > 0) {
                int32_t step = (blocks128 > 255) ? 255 : blocks128;
                vector_dup(dst16 + cursor, dup_val, static_cast<uint8_t>(step), 1, 1, 8, 0);
                cursor += step * 128;
                blocks128 -= step;
            }
        }
        int32_t tail_h = aligned_h & 127;
        if (tail_h > 0) {
            uint64_t m_hi = (tail_h > 64) ? ((1ULL << (tail_h - 64)) - 1ULL) : 0ULL;
            uint64_t m_lo = (tail_h >= 64) ? ~0ULL : ((1ULL << tail_h) - 1ULL);
            set_vector_mask(m_hi, m_lo);
            vector_dup(dst16 + cursor, dup_val, 1, 1, 1, 8, 0);
        }
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID3);

        int64_t written = 0;
        while (written < total_len) {
            int64_t rem = total_len - written;
            int32_t take = (rem > chunk_cap) ? chunk_cap : static_cast<int32_t>(rem);
            MemMover::store8(dst + offset + written, UbView{ub_off}.at<uint8_t>(), take);
            written += take;
        }
    }

    __aicore__ __attribute__((always_inline)) static inline bool write_partition(
        __gm__ uint8_t* dst, uintptr_t ub_off, int64_t total_len,
        int32_t lane, int32_t first_lane, int32_t num_lanes, uint8_t byte_val, int32_t chunk_cap) {
        if (total_len <= 0 || lane < first_lane) {
            return false;
        }
        int32_t participants = num_lanes - first_lane;
        if (participants <= 0) {
            return false;
        }
        int32_t rank = lane - first_lane;

        int64_t begin_pos = 0;
        int64_t end_pos = total_len;
        if (participants > 1) {
            if ((participants & (participants - 1)) == 0) {
                int32_t shift = __builtin_ctz(static_cast<uint32_t>(participants));
                int64_t stride32 = (((total_len + participants - 1) >> shift) + 31) & ~31LL;
                begin_pos = static_cast<int64_t>(rank) * stride32;
                end_pos = begin_pos + stride32;
            } else {
                begin_pos = (rank == 0)
                    ? 0
                    : div_align32(static_cast<int64_t>(rank) * total_len, participants);
                end_pos = (rank + 1 == participants)
                    ? total_len
                    : div_align32(static_cast<int64_t>(rank + 1) * total_len, participants);
            }
        }
        if (begin_pos > total_len) {
            begin_pos = total_len;
        }
        if (end_pos > total_len) {
            end_pos = total_len;
        }
        if (end_pos <= begin_pos) {
            return false;
        }
        write_bulk(dst, ub_off, begin_pos, end_pos - begin_pos, byte_val, chunk_cap);
        return true;
    }
};

template <event_t Ev>
struct SlotSignal {
    __aicore__ __attribute__((always_inline)) static inline void mark_m2_v() { set_flag(PIPE_MTE2, PIPE_V, Ev); }
    __aicore__ __attribute__((always_inline)) static inline void await_m2_v() { wait_flag(PIPE_MTE2, PIPE_V, Ev); }
    __aicore__ __attribute__((always_inline)) static inline void mark_v_m2() { set_flag(PIPE_V, PIPE_MTE2, Ev); }
    __aicore__ __attribute__((always_inline)) static inline void await_v_m2() { wait_flag(PIPE_V, PIPE_MTE2, Ev); }
    __aicore__ __attribute__((always_inline)) static inline void mark_m3_v() { set_flag(PIPE_MTE3, PIPE_V, Ev); }
    __aicore__ __attribute__((always_inline)) static inline void await_m3_v() { wait_flag(PIPE_MTE3, PIPE_V, Ev); }
    __aicore__ __attribute__((always_inline)) static inline void sync_v_m3() {
        set_flag(PIPE_V, PIPE_MTE3, Ev);
        wait_flag(PIPE_V, PIPE_MTE3, Ev);
    }
};

__aicore__ __attribute__((always_inline)) inline void signal_m2_v(int32_t s) {
    if (s == 0) SlotSignal<EVENT_ID0>::mark_m2_v();
    else if (s == 1) SlotSignal<EVENT_ID1>::mark_m2_v();
    else if (s == 2) SlotSignal<EVENT_ID2>::mark_m2_v();
    else SlotSignal<EVENT_ID3>::mark_m2_v();
}
__aicore__ __attribute__((always_inline)) inline void wait_m2_v(int32_t s) {
    if (s == 0) SlotSignal<EVENT_ID0>::await_m2_v();
    else if (s == 1) SlotSignal<EVENT_ID1>::await_m2_v();
    else if (s == 2) SlotSignal<EVENT_ID2>::await_m2_v();
    else SlotSignal<EVENT_ID3>::await_m2_v();
}
__aicore__ __attribute__((always_inline)) inline void signal_v_m2(int32_t s) {
    if (s == 0) SlotSignal<EVENT_ID0>::mark_v_m2();
    else if (s == 1) SlotSignal<EVENT_ID1>::mark_v_m2();
    else if (s == 2) SlotSignal<EVENT_ID2>::mark_v_m2();
    else SlotSignal<EVENT_ID3>::mark_v_m2();
}
__aicore__ __attribute__((always_inline)) inline void wait_v_m2(int32_t s) {
    if (s == 0) SlotSignal<EVENT_ID0>::await_v_m2();
    else if (s == 1) SlotSignal<EVENT_ID1>::await_v_m2();
    else if (s == 2) SlotSignal<EVENT_ID2>::await_v_m2();
    else SlotSignal<EVENT_ID3>::await_v_m2();
}
__aicore__ __attribute__((always_inline)) inline void signal_m3_v(int32_t s) {
    if (s == 0) SlotSignal<EVENT_ID0>::mark_m3_v();
    else if (s == 1) SlotSignal<EVENT_ID1>::mark_m3_v();
    else if (s == 2) SlotSignal<EVENT_ID2>::mark_m3_v();
    else SlotSignal<EVENT_ID3>::mark_m3_v();
}
__aicore__ __attribute__((always_inline)) inline void wait_m3_v(int32_t s) {
    if (s == 0) SlotSignal<EVENT_ID0>::await_m3_v();
    else if (s == 1) SlotSignal<EVENT_ID1>::await_m3_v();
    else if (s == 2) SlotSignal<EVENT_ID2>::await_m3_v();
    else SlotSignal<EVENT_ID3>::await_m3_v();
}
__aicore__ __attribute__((always_inline)) inline void barrier_v_m3(int32_t s) {
    if (s == 0) SlotSignal<EVENT_ID0>::sync_v_m3();
    else if (s == 1) SlotSignal<EVENT_ID1>::sync_v_m3();
    else if (s == 2) SlotSignal<EVENT_ID2>::sync_v_m3();
    else SlotSignal<EVENT_ID3>::sync_v_m3();
}

__aicore__ __attribute__((always_inline)) inline void add_offset_vec(
    __ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t delta, int32_t count) {
    int32_t full64 = count >> 6;
    int32_t rem64 = count & 63;
    if (full64 > 0) {
        set_vector_mask(0ULL, ~0ULL);
        vadds(dst, src, delta, static_cast<uint8_t>(full64), 1, 1, 8, 8);
    }
    if (rem64 > 0) {
        int32_t tail_off = full64 * 64;
        set_vector_mask(0ULL, (1ULL << rem64) - 1ULL);
        vadds(dst + tail_off, src + tail_off, delta, 1, 1, 1, 8, 8);
    }
}

struct RowSpan {
    int32_t count;
    int32_t ub_words;
};

struct SpanBatch {
    int32_t start_patch;
    int32_t total_patches;
    int32_t span_num;
    RowSpan spans[3];
};

__aicore__ __attribute__((always_inline)) inline int32_t fetch_span_batch(
    __gm__ const uint32_t* x_gm, uintptr_t ub_base,
    int32_t seq_len, int32_t patches_per_row, int32_t patch_len, int32_t step_len,
    int32_t& row_idx, int32_t& patch_idx, int32_t target_patches, int32_t global_start, SpanBatch& out) {
    out.start_patch = global_start;
    out.total_patches = target_patches;
    out.span_num = 0;

    int32_t left = target_patches;
    int32_t ub_cur = 0;
    while (left > 0 && out.span_num < 3) {
        int32_t avail = patches_per_row - patch_idx;
        int32_t take = (avail < left) ? avail : left;
        int32_t need_words = (take - 1) * step_len + patch_len;
        copy_gm_to_ubuf(
            UbView{ub_base}.at<uint32_t>(static_cast<uintptr_t>(ub_cur) * 4u),
            x_gm + static_cast<int64_t>(row_idx) * seq_len + static_cast<int64_t>(patch_idx) * step_len,
            0, 1, static_cast<uint16_t>(need_words >> 3), 0, 0);
        out.spans[out.span_num].count = take;
        out.spans[out.span_num].ub_words = ub_cur;
        out.span_num += 1;

        ub_cur += ((need_words + 7) & ~7);
        patch_idx += take;
        if (patch_idx == patches_per_row) {
            row_idx += 1;
            patch_idx = 0;
        }
        left -= take;
    }
    return global_start + target_patches;
}

__aicore__ __attribute__((always_inline)) inline void copy_aligned_patches(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* src,
    int32_t num_patches, int32_t patch_len, int32_t step_len) {
    int32_t d_blk = patch_len >> 3;
    int32_t s_blk = step_len >> 3;
    uint8_t db = static_cast<uint8_t>(d_blk);
    uint8_t sb = static_cast<uint8_t>(s_blk);
    uint8_t drs = static_cast<uint8_t>(d_blk << 3);
    uint8_t srs = static_cast<uint8_t>(s_blk << 3);

    int32_t groups8 = num_patches >> 3;
    int32_t rem8 = num_patches & 7;
    if (groups8 > 0) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t rep = static_cast<uint8_t>(groups8);
        if (d_blk == 4 && s_blk == 2) {
            vcopy(dst,      src,      rep, 4, 2, 32, 16);
            vcopy(dst + 8,  src + 8,  rep, 4, 2, 32, 16);
            vcopy(dst + 16, src + 16, rep, 4, 2, 32, 16);
            vcopy(dst + 24, src + 24, rep, 4, 2, 32, 16);
        } else {
            for (int32_t blk = 0; blk < d_blk; ++blk) {
                vcopy(dst + blk * 8, src + blk * 8, rep, db, sb, drs, srs);
            }
        }
    }
    if (rem8 > 0) {
        set_vector_mask(0ULL, (1ULL << (rem8 * 8)) - 1ULL);
        int32_t done_p = groups8 * 8;
        __ubuf__ uint32_t* td = dst + done_p * patch_len;
        __ubuf__ uint32_t* ts = src + done_p * step_len;
        for (int32_t blk = 0; blk < d_blk; ++blk) {
            vcopy(td + blk * 8, ts + blk * 8, 1, db, sb, 0, 0);
        }
    }
}

struct PhaseMaskGen {
    __ubuf__ uint64_t* ph0;
    __ubuf__ uint64_t* ph1;
    __ubuf__ uint64_t* ph2;
    int32_t sh1, rs1, sh2, rs2;
    int32_t num_phases;
    int32_t out_idx;
    uint64_t prev_word;

    __aicore__ __attribute__((always_inline)) inline void emit(uint64_t w) {
        ph0[out_idx] = w;
        ph1[out_idx] = (w << sh1) | (prev_word >> rs1);
        if (num_phases == 3) {
            ph2[out_idx] = (w << sh2) | (prev_word >> rs2);
        }
        prev_word = w;
        out_idx += 1;
    }

    __aicore__ __attribute__((always_inline)) inline void build_pair_wide(
        int32_t nrows, int32_t seq_len, uint64_t lo, uint64_t hi,
        uint64_t& acc, int32_t& bit_pos, int32_t& r) {
        int32_t hi_span = seq_len - 64;
        int32_t two_rem = seq_len * 2 - 192;
        if (two_rem < 0 || two_rem >= 64) {
            return;
        }
        uint64_t lo_s1 = lo >> 1;
        uint64_t hi_s1 = hi >> 1;
        uint64_t p0 = lo;
        uint64_t p1 = hi | (lo << hi_span);
        uint64_t p2 = (lo_s1 >> (63 - hi_span)) | (hi << hi_span);
        uint64_t p3 = hi_s1 >> (63 - hi_span);
        uint64_t p0s = p0 >> 1;
        uint64_t p1s = p1 >> 1;
        uint64_t p2s = p2 >> 1;
        uint64_t p3s = p3 >> 1;
        while (r + 1 < nrows) {
            int32_t inv = 63 - bit_pos;
            emit(acc | (p0 << bit_pos));
            emit((p0s >> inv) | (p1 << bit_pos));
            emit((p1s >> inv) | (p2 << bit_pos));
            uint64_t tail = (p2s >> inv) | (p3 << bit_pos);
            int32_t next_bp = bit_pos + two_rem;
            if (next_bp >= 64) {
                emit(tail);
                acc = p3s >> inv;
                bit_pos = next_bp - 64;
            } else {
                acc = tail;
                bit_pos = next_bp;
            }
            r += 2;
        }
    }

    __aicore__ __attribute__((always_inline)) inline void build_single_row(
        int32_t seq_len, uint64_t lo, uint64_t hi, uint64_t& acc, int32_t& bit_pos) {
        uint64_t lo_s1 = lo >> 1;
        uint64_t hi_s1 = hi >> 1;
        if (seq_len > 64) {
            emit(acc | (lo << bit_pos));
            int32_t inv = 63 - bit_pos;
            uint64_t hi_part = (lo_s1 >> inv) | (hi << bit_pos);
            int32_t next_bp = bit_pos + (seq_len - 64);
            if (next_bp >= 64) {
                emit(hi_part);
                acc = hi_s1 >> inv;
                bit_pos = next_bp - 64;
            } else {
                acc = hi_part;
                bit_pos = next_bp;
            }
            return;
        }
        acc |= (lo << bit_pos);
        int32_t next_bp = bit_pos + seq_len;
        if (next_bp >= 64) {
            emit(acc);
            acc = lo_s1 >> (63 - bit_pos);
            bit_pos = next_bp - 64;
        } else {
            bit_pos = next_bp;
        }
    }

    __aicore__ __attribute__((always_inline)) inline void build(
        int32_t nrows, int32_t seq_len, uint64_t lo, uint64_t hi) {
        uint64_t acc = 0ULL;
        int32_t bit_pos = 0;
        int32_t r = 0;
        if (seq_len > 64 && num_phases == 3) {
            build_pair_wide(nrows, seq_len, lo, hi, acc, bit_pos, r);
        }
        while (r < nrows) {
            build_single_row(seq_len, lo, hi, acc, bit_pos);
            ++r;
        }
        if (bit_pos > 0) {
            emit(acc);
        }
        ph0[out_idx] = 0ULL;
        ph1[out_idx] = prev_word >> rs1;
        if (num_phases == 3) {
            ph2[out_idx] = prev_word >> rs2;
        }
    }
};

__aicore__ __attribute__((always_inline)) inline void build_small_seed_idx(
    __ubuf__ uint64_t* idx64, int32_t seed, int32_t patch_d, int32_t step_b) {
    int32_t pairs = patch_d >> 1;
    int32_t wpos = 0;
    uint64_t pbase = 0ULL;
    for (int32_t p = 0; p < seed; ++p) {
        uint64_t c = pbase;
        for (int32_t k = 0; k < pairs; ++k) {
            idx64[wpos++] = c | ((c + 4ULL) << 32);
            c += 8ULL;
        }
        pbase += static_cast<uint64_t>(step_b);
    }
}

__aicore__ __attribute__((always_inline)) inline void prep_small_mask(int32_t total_m) {
    __ubuf__ uint64_t* m64 = UbView{66048u}.at<uint64_t>();
    int32_t nq = (total_m + 7) >> 3;
    for (int32_t k = 0; k < nq; ++k) {
        m64[k] = 0x0101010101010101ULL;
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
}

__aicore__ __attribute__((always_inline)) inline void expand_small_idx(
    __ubuf__ int32_t* idx_ub, int32_t seed, int32_t num_p, int32_t patch_d, int32_t step_b) {
    int32_t ready = seed;
    while (ready < num_p) {
        int32_t add_p = num_p - ready;
        if (add_p > ready) {
            add_p = ready;
        }
        add_offset_vec(idx_ub + ready * patch_d, idx_ub, ready * step_b, add_p * patch_d);
        pipe_barrier(PIPE_V);
        ready += add_p;
    }
}

__aicore__ __attribute__((always_inline)) inline void run_small_gather(
    __ubuf__ uint32_t* z_ub, __ubuf__ uint32_t* idx32, int32_t r_cnt, int32_t row_out, int32_t seq_l) {
    int32_t rep64 = row_out >> 6;
    int32_t rem64 = row_out & 63;
    uint32_t row_b = static_cast<uint32_t>(seq_l * 4);
    if (rep64 > 0) {
        set_vector_mask(0ULL, ~0ULL);
        for (int32_t r = 0; r < r_cnt; ++r) {
            vgather(z_ub + r * row_out, idx32, static_cast<uint32_t>(r) * row_b, 8, static_cast<uint8_t>(rep64));
        }
    }
    if (rem64 > 0) {
        set_vector_mask(0ULL, (1ULL << rem64) - 1ULL);
        int32_t tail_o = rep64 * 64;
        for (int32_t r = 0; r < r_cnt; ++r) {
            vgather(z_ub + r * row_out + tail_o, idx32 + tail_o, static_cast<uint32_t>(r) * row_b, 8, 1);
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void run_small_win_worker(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, int32_t r_beg, int32_t r_cnt,
    int32_t seq_l, int32_t num_p, int32_t patch_d, int32_t step_s, int32_t total_m, bool do_mask) {
    int32_t row_out = num_p * patch_d;
    __ubuf__ uint32_t* x_ub = UbView{0u}.at<uint32_t>();
    __ubuf__ uint32_t* z_ub = UbView{16512u}.at<uint32_t>();
    __ubuf__ int32_t* idx_ub = UbView{33024u}.at<int32_t>();
    MemMover::load32(x_ub, reinterpret_cast<__gm__ const uint32_t*>(x) + r_beg * seq_l, r_cnt * seq_l);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    int32_t step_b = step_s * 4;
    int32_t seed = (row_out <= 64 || num_p <= 8) ? num_p : (((patch_d & 3) == 0) ? 4 : 8);
    if (seed > num_p) {
        seed = num_p;
    }
    build_small_seed_idx(UbView{33024u}.at<uint64_t>(), seed, patch_d, step_b);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    if (do_mask) {
        prep_small_mask(total_m);
    }
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    set_mask_norm();
    expand_small_idx(idx_ub, seed, num_p, patch_d, step_b);

    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    run_small_gather(z_ub, UbView{33024u}.at<uint32_t>(), r_cnt, row_out, seq_l);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(
        reinterpret_cast<__gm__ uint32_t*>(z) + r_beg * row_out, z_ub,
        0, 1, static_cast<uint16_t>((r_cnt * row_out) >> 3), 0, 0);
    if (do_mask) {
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID3);
        copy_ubuf_to_gm_align_b8(
            reinterpret_cast<__gm__ uint8_t*>(pad_mask), UbView{66048u}.at<uint8_t>(),
            0, 1, static_cast<uint32_t>(total_m), 0, 0, 0, 0);
    }
}

struct RingState {
    int32_t seq_l, num_p, patch_d, step_s;
    int32_t nw, grp, stages, ahead, waves, tail_q, tail_r;
    int32_t lane, my_rem, n_iters, row_out;
    int64_t wave_stride, rem_row;
    uintptr_t out_slot_b, in_region, in_slot_b, mask_ub;
    int32_t mask_slot, mask_cap, mod_mask;
    uint16_t in_blk_full, out_blk_full, in_blk_tail, out_blk_tail;
};

__aicore__ __attribute__((always_inline)) inline void decode_ring_meta(
    uint64_t shape_meta, uint64_t pipe_meta, int32_t lane, RingState& st) {
    st.seq_l = static_cast<int32_t>(shape_meta & 0xFFFFULL);
    st.num_p = static_cast<int32_t>((shape_meta >> 16) & 0xFFFFULL);
    st.patch_d = static_cast<int32_t>((shape_meta >> 32) & 0xFFFFULL);
    st.step_s = static_cast<int32_t>((shape_meta >> 48) & 0xFFFFULL);

    st.nw = static_cast<int32_t>(pipe_meta & 0xFFULL);
    st.grp = static_cast<int32_t>((pipe_meta >> 8) & 0xFFFULL);
    st.stages = static_cast<int32_t>((pipe_meta >> 20) & 0xFULL);
    st.ahead = static_cast<int32_t>((pipe_meta >> 24) & 0xFULL);
    st.waves = static_cast<int32_t>((pipe_meta >> 28) & 0xFFFFFULL);
    st.tail_q = static_cast<int32_t>((pipe_meta >> 48) & 0xFFULL);
    st.tail_r = static_cast<int32_t>((pipe_meta >> 56) & 0xFFULL);
    st.lane = lane;
}

__aicore__ __attribute__((always_inline)) inline void init_ring_layout(RingState& st) {
    st.wave_stride = static_cast<int64_t>(st.nw) * st.grp;
    st.my_rem = st.tail_q + ((st.lane < st.tail_r) ? 1 : 0);
    st.n_iters = st.waves + ((st.my_rem > 0) ? 1 : 0);
    int64_t rem_extra = (st.lane < st.tail_r) ? st.lane : st.tail_r;
    st.rem_row = static_cast<int64_t>(st.waves) * st.wave_stride
               + static_cast<int64_t>(st.lane) * st.tail_q + rem_extra;
    st.row_out = st.num_p * st.patch_d;

    st.out_slot_b = static_cast<uintptr_t>(((st.grp * st.row_out * 4) + 31) & ~31) + 64u;
    st.in_region = static_cast<uintptr_t>(((st.stages * static_cast<int32_t>(st.out_slot_b)) + 63) & ~63);
    st.in_slot_b = static_cast<uintptr_t>(((st.grp * st.seq_l * 4) + 31) & ~31) + 64u;

    st.mask_slot = st.stages - 1;
    st.mod_mask = st.stages - 1;
    st.mask_ub = static_cast<uintptr_t>(st.mask_slot) * st.out_slot_b;
    int32_t cap = static_cast<int32_t>(st.out_slot_b - 64u);
    if (cap > 16384) {
        cap = 16384;
    }
    cap &= ~31;
    if (cap < 32) {
        cap = 32;
    }
    st.mask_cap = cap;

    st.in_blk_full = static_cast<uint16_t>((st.grp * st.seq_l) >> 3);
    st.out_blk_full = static_cast<uint16_t>((st.grp * st.row_out) >> 3);
    st.in_blk_tail = static_cast<uint16_t>((st.my_rem * st.seq_l) >> 3);
    st.out_blk_tail = static_cast<uint16_t>((st.my_rem * st.row_out) >> 3);
}

__aicore__ __attribute__((always_inline)) inline void preload_ring_inputs(
    __gm__ const uint32_t* xg, const RingState& st, int64_t& fetch_row) {
    int32_t preload = (st.ahead < st.n_iters) ? st.ahead : st.n_iters;
    for (int32_t s = 0; s < preload; ++s) {
        bool is_full = (s < st.waves);
        copy_gm_to_ubuf(
            UbView{st.in_region + static_cast<uintptr_t>(s) * st.in_slot_b}.at<uint32_t>(),
            xg + (is_full ? fetch_row : st.rem_row) * st.seq_l,
            0, 1, is_full ? st.in_blk_full : st.in_blk_tail, 0, 0);
        signal_m2_v(s);
        fetch_row += st.wave_stride;
    }
}

__aicore__ __attribute__((always_inline)) inline void ring_prefetch_next(
    __gm__ const uint32_t* xg, const RingState& st, int32_t it, int32_t cur_slot, int64_t& fetch_row) {
    int32_t nxt = it + st.ahead;
    if (nxt >= st.n_iters) {
        return;
    }
    int32_t nxt_slot = (cur_slot + st.ahead) & st.mod_mask;
    if (nxt >= st.stages) {
        wait_v_m2(nxt_slot);
    }
    bool nf = (nxt < st.waves);
    copy_gm_to_ubuf(
        UbView{st.in_region + static_cast<uintptr_t>(nxt_slot) * st.in_slot_b}.at<uint32_t>(),
        xg + (nf ? fetch_row : st.rem_row) * st.seq_l,
        0, 1, nf ? st.in_blk_full : st.in_blk_tail, 0, 0);
    signal_m2_v(nxt_slot);
    fetch_row += st.wave_stride;
}

__aicore__ __attribute__((always_inline)) inline void ring_vcopy_octs(
    __ubuf__ uint32_t* dst_u, __ubuf__ uint32_t* src_u, const RingState& st, uint8_t rep) {
    int32_t p_oct = st.num_p >> 3;
    if (p_oct <= 0) {
        return;
    }
    int32_t d_blk = st.patch_d >> 3;
    int32_t s_blk = st.step_s >> 3;
    uint8_t db = static_cast<uint8_t>(d_blk);
    uint8_t sb = static_cast<uint8_t>(s_blk);
    uint8_t drs = static_cast<uint8_t>(st.row_out >> 3);
    uint8_t srs = static_cast<uint8_t>(st.seq_l >> 3);

    set_vector_mask(0ULL, ~0ULL);
    __ubuf__ uint32_t* dp = dst_u;
    __ubuf__ uint32_t* sp = src_u;
    if (d_blk == 2 && s_blk == 1) {
        for (int32_t g = 0; g < p_oct; ++g) {
            vcopy(dp,     sp,     rep, 2, 1, drs, srs);
            vcopy(dp + 8, sp + 8, rep, 2, 1, drs, srs);
            dp += 128;
            sp += 64;
        }
        return;
    }
    for (int32_t g = 0; g < p_oct; ++g) {
        for (int32_t b = 0; b < d_blk; ++b) {
            vcopy(dp + b * 8, sp + b * 8, rep, db, sb, drs, srs);
        }
        dp += st.patch_d * 8;
        sp += st.step_s * 8;
    }
}

__aicore__ __attribute__((always_inline)) inline void ring_vcopy_tail(
    __ubuf__ uint32_t* dst_u, __ubuf__ uint32_t* src_u, const RingState& st, uint8_t rep) {
    int32_t p_rem = st.num_p & 7;
    if (p_rem <= 0) {
        return;
    }
    int32_t p_oct = st.num_p >> 3;
    int32_t d_blk = st.patch_d >> 3;
    uint8_t db = static_cast<uint8_t>(d_blk);
    uint8_t sb = static_cast<uint8_t>(st.step_s >> 3);
    uint8_t drs = static_cast<uint8_t>(st.row_out >> 3);
    uint8_t srs = static_cast<uint8_t>(st.seq_l >> 3);
    int32_t tail_doff = (p_oct * 8) * st.patch_d;
    int32_t tail_soff = (p_oct * 8) * st.step_s;

    if (p_rem == 1 && d_blk == 2) {
        set_vector_mask(0ULL, 0xFFFFULL);
        vcopy(dst_u + tail_doff, src_u + tail_soff, rep, 1, 1, drs, srs);
        return;
    }
    set_vector_mask(0ULL, (1ULL << (p_rem * 8)) - 1ULL);
    for (int32_t b = 0; b < d_blk; ++b) {
        vcopy(dst_u + tail_doff + b * 8, src_u + tail_soff + b * 8, rep, db, sb, drs, srs);
    }
}

__aicore__ __attribute__((always_inline)) inline void ring_process_iter(
    __gm__ const uint32_t* xg, __gm__ uint32_t* zg, const RingState& st,
    bool wrote_mask, int32_t it, int32_t cur_slot, int64_t& fetch_row, int64_t run_row) {
    ring_prefetch_next(xg, st, it, cur_slot, fetch_row);
    wait_m2_v(cur_slot);
    if (it >= st.stages || (wrote_mask && it == st.mask_slot)) {
        wait_m3_v(cur_slot);
    }
    bool cf = (it < st.waves);
    int64_t out_row = cf ? run_row : st.rem_row;
    uint8_t rep = static_cast<uint8_t>(cf ? st.grp : st.my_rem);
    uint16_t ob = cf ? st.out_blk_full : st.out_blk_tail;
    __ubuf__ uint32_t* src_u = UbView{st.in_region + static_cast<uintptr_t>(cur_slot) * st.in_slot_b}.at<uint32_t>();
    __ubuf__ uint32_t* dst_u = UbView{static_cast<uintptr_t>(cur_slot) * st.out_slot_b}.at<uint32_t>();

    ring_vcopy_octs(dst_u, src_u, st, rep);
    ring_vcopy_tail(dst_u, src_u, st, rep);

    if (it + st.stages < st.n_iters) {
        signal_v_m2(cur_slot);
    }
    barrier_v_m3(cur_slot);
    copy_ubuf_to_gm(zg + out_row * st.row_out, dst_u, 0, 1, ob, 0, 0);
    if (it + st.stages < st.n_iters) {
        signal_m3_v(cur_slot);
    }
}

struct BalancedCfg {
    int32_t seq_l, num_p, patch_d, step_s;
    int32_t nw, u_size, u_rem, u_base;
    int64_t tot_m;
    uint32_t inv_np;
};

__aicore__ __attribute__((always_inline)) inline void decode_balanced_cfg(
    uint64_t shape_meta, uint64_t unit_meta, uint64_t mask_recip, BalancedCfg& cfg) {
    cfg.seq_l = static_cast<int32_t>(shape_meta & 0xFFFFULL);
    cfg.num_p = static_cast<int32_t>((shape_meta >> 16) & 0xFFFFULL);
    cfg.patch_d = static_cast<int32_t>((shape_meta >> 32) & 0xFFFFULL);
    cfg.step_s = static_cast<int32_t>((shape_meta >> 48) & 0xFFFFULL);

    cfg.nw = static_cast<int32_t>(unit_meta & 0xFFULL);
    cfg.u_size = static_cast<int32_t>((unit_meta >> 8) & 0xFFFULL);
    cfg.u_rem = static_cast<int32_t>((unit_meta >> 20) & 0xFFFULL);
    cfg.u_base = static_cast<int32_t>((unit_meta >> 32) & 0xFFFFFULL);
    cfg.tot_m = static_cast<int64_t>(mask_recip & 0xFFFFFFFFULL);
    cfg.inv_np = static_cast<uint32_t>(mask_recip >> 32);
}

__aicore__ __attribute__((always_inline)) inline void fetch_balanced_waves(
    __gm__ const uint32_t* xg, const BalancedCfg& cfg, int32_t p_lo,
    int32_t wave0_p, int32_t wave1_p, SpanBatch& batch0, SpanBatch& batch1) {
    int32_t cur_r = static_cast<int32_t>((static_cast<uint64_t>(p_lo) * cfg.inv_np) >> 32);
    while (cur_r > 0 && cur_r * cfg.num_p > p_lo) {
        --cur_r;
    }
    int32_t cur_p = p_lo - cur_r * cfg.num_p;
    while (cur_p >= cfg.num_p) {
        ++cur_r;
        cur_p -= cfg.num_p;
    }
    int32_t mid_p = fetch_span_batch(
        xg, 65792u, cfg.seq_l, cfg.num_p, cfg.patch_d, cfg.step_s, cur_r, cur_p, wave0_p, p_lo, batch0);
    SlotSignal<EVENT_ID0>::mark_m2_v();
    if (wave1_p > 0) {
        fetch_span_batch(
            xg, 82304u, cfg.seq_l, cfg.num_p, cfg.patch_d, cfg.step_s, cur_r, cur_p, wave1_p, mid_p, batch1);
        SlotSignal<EVENT_ID1>::mark_m2_v();
    }
}

__aicore__ __attribute__((always_inline)) inline void run_balanced_wave(
    __gm__ uint32_t* zg, int32_t wv, const SpanBatch& b, int32_t patch_d, int32_t step_s) {
    if (wv == 0) {
        SlotSignal<EVENT_ID0>::await_m2_v();
    } else {
        SlotSignal<EVENT_ID1>::await_m2_v();
    }
    uintptr_t in_base = (wv == 0) ? 65792u : 82304u;
    __ubuf__ uint32_t* out_ub = UbView{(wv == 0) ? 0u : 32896u}.at<uint32_t>();

    int32_t out_p = 0;
    #pragma clang loop unroll(disable)
    for (int32_t k = 0; k < b.span_num; ++k) {
        copy_aligned_patches(
            out_ub + out_p * patch_d,
            UbView{in_base}.at<uint32_t>(static_cast<uintptr_t>(b.spans[k].ub_words) * 4u),
            b.spans[k].count, patch_d, step_s);
        out_p += b.spans[k].count;
    }
    if (wv == 0) {
        SlotSignal<EVENT_ID0>::sync_v_m3();
    } else {
        SlotSignal<EVENT_ID1>::sync_v_m3();
    }
    copy_ubuf_to_gm(
        zg + static_cast<int64_t>(b.start_patch) * patch_d, out_ub,
        0, 1, static_cast<uint16_t>((b.total_patches * patch_d) >> 3), 0, 0);
}

struct PhasedCfg {
    int32_t seq_l, num_p, patch_d, step_s;
    bool tail_only;
    int32_t nw, r_step, p_each, n_ph;
    int64_t rows;
};

__aicore__ __attribute__((always_inline)) inline void decode_phased_cfg(
    uint64_t shape_meta, uint64_t phase_meta, PhasedCfg& cfg) {
    cfg.seq_l = static_cast<int32_t>(shape_meta & 0xFFFFULL);
    cfg.num_p = static_cast<int32_t>((shape_meta >> 16) & 0xFFFFULL);
    cfg.patch_d = static_cast<int32_t>((shape_meta >> 32) & 0xFFFFULL);
    cfg.step_s = static_cast<int32_t>((shape_meta >> 48) & 0xFFFFULL);

    cfg.tail_only = ((phase_meta & 1ULL) != 0ULL);
    cfg.nw = static_cast<int32_t>((phase_meta >> 1) & 0x7FULL);
    cfg.rows = static_cast<int64_t>((phase_meta >> 8) & 0xFFFFFFULL);
    cfg.r_step = static_cast<int32_t>((phase_meta >> 32) & 0x7FFFULL);
    cfg.p_each = static_cast<int32_t>((phase_meta >> 47) & 0xFFULL);
    cfg.n_ph = static_cast<int32_t>((phase_meta >> 55) & 0x3ULL);
}

__aicore__ __attribute__((always_inline)) inline void phased_interleave_d1_p3(
    __ubuf__ uint32_t* out_ub, int32_t octs, int32_t rem) {
    if (octs > 0) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t rep = static_cast<uint8_t>(octs);
        vcopy(out_ub,      UbView{114688u}.at<uint32_t>(), rep, 3, 1, 24, 8);
        vcopy(out_ub + 8,  UbView{135168u}.at<uint32_t>(), rep, 3, 1, 24, 8);
        vcopy(out_ub + 16, UbView{155648u}.at<uint32_t>(), rep, 3, 1, 24, 8);
    }
    if (rem > 0) {
        set_vector_mask(0ULL, (1ULL << (rem * 8)) - 1ULL);
        int32_t so = octs * 64;
        int32_t doff = so * 3;
        vcopy(out_ub + doff,      UbView{114688u}.at<uint32_t>() + so, 1, 3, 1, 0, 0);
        vcopy(out_ub + doff + 8,  UbView{135168u}.at<uint32_t>() + so, 1, 3, 1, 0, 0);
        vcopy(out_ub + doff + 16, UbView{155648u}.at<uint32_t>() + so, 1, 3, 1, 0, 0);
    }
}

__aicore__ __attribute__((always_inline)) inline void phased_interleave_general(
    __ubuf__ uint32_t* out_ub, int32_t octs, int32_t rem,
    int32_t n_ph, int32_t d_blk, int32_t patch_d) {
    uint8_t db = static_cast<uint8_t>(n_ph * d_blk);
    uint8_t sb = static_cast<uint8_t>(d_blk);
    uint8_t drs = static_cast<uint8_t>((n_ph * d_blk) << 3);
    uint8_t srs = static_cast<uint8_t>(d_blk << 3);
    if (octs > 0) {
        set_vector_mask(0ULL, ~0ULL);
        uint8_t rep = static_cast<uint8_t>(octs);
        for (int32_t ph = 0; ph < n_ph; ++ph) {
            uintptr_t ph_off = 114688u + static_cast<uintptr_t>(ph) * 20480u;
            __ubuf__ uint32_t* sp = UbView{ph_off}.at<uint32_t>();
            for (int32_t b = 0; b < d_blk; ++b) {
                vcopy(out_ub + (ph * d_blk + b) * 8, sp + b * 8, rep, db, sb, drs, srs);
            }
        }
    }
    if (rem > 0) {
        set_vector_mask(0ULL, (1ULL << (rem * 8)) - 1ULL);
        int32_t so = (octs * 8) * patch_d;
        int32_t doff = so * n_ph;
        for (int32_t ph = 0; ph < n_ph; ++ph) {
            uintptr_t ph_off = 114688u + static_cast<uintptr_t>(ph) * 20480u;
            __ubuf__ uint32_t* sp = UbView{ph_off}.at<uint32_t>() + so;
            for (int32_t b = 0; b < d_blk; ++b) {
                vcopy(out_ub + doff + (ph * d_blk + b) * 8, sp + b * 8, 1, db, sb, 0, 0);
            }
        }
    }
}

__aicore__ __attribute__((always_inline)) inline void phased_run_wave(
    __gm__ uint32_t* zg, const PhasedCfg& cfg, int32_t wv, int32_t nr, int64_t r_cur) {
    if (wv == 0) {
        SlotSignal<EVENT_ID0>::await_m2_v();
    } else {
        SlotSignal<EVENT_ID1>::await_m2_v();
    }
    uintptr_t in_ub = (wv == 0) ? 0u : 24576u;
    __ubuf__ uint32_t* out_ub = UbView{(wv == 0) ? 49152u : 81920u}.at<uint32_t>();

    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(nr * cfg.seq_l));
    vreducev2(
        UbView{114688u}.at<uint32_t>(), UbView{in_ub}.at<uint32_t>(), UbView{176128u}.at<uint32_t>(), 1, 1, 0, 8, 0);
    vreducev2(
        UbView{135168u}.at<uint32_t>(), UbView{in_ub}.at<uint32_t>(), UbView{178176u}.at<uint32_t>(), 1, 1, 0, 8, 0);
    if (cfg.n_ph == 3) {
        vreducev2(
            UbView{155648u}.at<uint32_t>(), UbView{in_ub}.at<uint32_t>(),
            UbView{180224u}.at<uint32_t>(), 1, 1, 0, 8, 0);
    }
    pipe_barrier(PIPE_V);

    int32_t total_pp = nr * cfg.p_each;
    int32_t octs = total_pp >> 3;
    int32_t rem = total_pp & 7;
    int32_t d_blk = cfg.patch_d >> 3;
    set_mask_norm();
    if (d_blk == 1 && cfg.n_ph == 3) {
        phased_interleave_d1_p3(out_ub, octs, rem);
    } else {
        phased_interleave_general(out_ub, octs, rem, cfg.n_ph, d_blk, cfg.patch_d);
    }
    if (wv == 0) {
        SlotSignal<EVENT_ID0>::sync_v_m3();
    } else {
        SlotSignal<EVENT_ID1>::sync_v_m3();
    }
    int32_t row_out = cfg.num_p * cfg.patch_d;
    copy_ubuf_to_gm(
        zg + r_cur * row_out, out_ub, 0, 1, static_cast<uint16_t>((nr * row_out) >> 3), 0, 0);
}

__aicore__ __attribute__((always_inline)) inline void phased_process_rows(
    __gm__ const uint32_t* xg, __gm__ uint32_t* zg, const PhasedCfg& cfg,
    int64_t r_beg, int32_t w0_r, int32_t w1_r, uint64_t mask_lo, uint64_t mask_hi) {
    MemMover::load32(UbView{0u}.at<uint32_t>(), xg + r_beg * cfg.seq_l, w0_r * cfg.seq_l);
    SlotSignal<EVENT_ID0>::mark_m2_v();
    if (w1_r > 0) {
        MemMover::load32(UbView{24576u}.at<uint32_t>(), xg + (r_beg + w0_r) * cfg.seq_l, w1_r * cfg.seq_l);
        SlotSignal<EVENT_ID1>::mark_m2_v();
    }
    int32_t sh2 = (cfg.n_ph == 3) ? (cfg.step_s * 2) : 1;
    PhaseMaskGen gen{
        UbView{176128u}.at<uint64_t>(),
        UbView{178176u}.at<uint64_t>(),
        UbView{180224u}.at<uint64_t>(),
        cfg.step_s, 64 - cfg.step_s, sh2, 64 - sh2, cfg.n_ph, 0, 0ULL
    };
    gen.build(w0_r, cfg.seq_l, mask_lo, mask_hi);
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);

    int32_t waves = (w1_r > 0) ? 2 : 1;
    #pragma clang loop unroll(disable)
    for (int32_t wv = 0; wv < waves; ++wv) {
        int32_t nr = (wv == 0) ? w0_r : w1_r;
        int64_t r_cur = (wv == 0) ? r_beg : (r_beg + w0_r);
        phased_run_wave(zg, cfg, wv, nr, r_cur);
    }
}

__aicore__ __attribute__((always_inline)) inline void generic_copy_blocks(
    __gm__ const uint32_t* xg, __gm__ uint32_t* zg,
    int64_t primary_dim, uint64_t split_word, int32_t lane, int32_t nw) {
    int64_t qb = static_cast<int64_t>(split_word & 0xFFFFFFFFULL);
    int64_t rb = static_cast<int64_t>(split_word >> 32);
    int64_t b0 = static_cast<int64_t>(lane) * qb + ((lane < rb) ? lane : rb);
    int64_t bc = qb + ((lane < rb) ? 1 : 0);
    int64_t w0 = b0 * 8;
    int64_t wc = (lane + 1 == nw) ? (primary_dim - w0) : (bc * 8);
    for (int64_t off = 0; off < wc; off += 8192) {
        int32_t take = ((wc - off) > 8192) ? 8192 : static_cast<int32_t>(wc - off);
        MemMover::load32(UbView{0u}.at<uint32_t>(), xg + w0 + off, take);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        MemMover::store32(zg + w0 + off, UbView{0u}.at<uint32_t>(), take);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1);
    }
}

__aicore__ __attribute__((always_inline)) inline void generic_short_pad(
    __gm__ const uint32_t* xg, __gm__ uint32_t* zg,
    int64_t r0, int64_t rc, int32_t seq_l, int32_t patch_d, int32_t is_last) {
    __ubuf__ uint32_t* x_ub = UbView{0u}.at<uint32_t>();
    __ubuf__ uint32_t* z_ub = UbView{32896u}.at<uint32_t>();
    for (int64_t r = r0; r < r0 + rc; ++r) {
        uint32_t fill_val = 0u;
        for (int32_t off = 0; off < seq_l; off += 8192) {
            int32_t take = ((seq_l - off) > 8192) ? 8192 : (seq_l - off);
            MemMover::load32(x_ub, xg + r * seq_l + off, take);
            set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            if (is_last != 0 && off + take == seq_l) {
                set_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID1);
                fill_val = x_ub[take - 1];
            }
            wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
            MemMover::store32(zg + r * patch_d + off, x_ub, take);
            set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
        }
        set_mask_norm();
        set_vector_mask(0ULL, ~0ULL);
        vector_dup(z_ub, fill_val, 128, 1, 1, 8, 0);
        set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
        for (int32_t off = seq_l; off < patch_d; off += 8192) {
            int32_t take = ((patch_d - off) > 8192) ? 8192 : (patch_d - off);
            MemMover::store32(zg + r * patch_d + off, z_ub, take);
        }
        set_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID3);
    }
}

__aicore__ __attribute__((always_inline)) inline void generic_extract_patches(
    __gm__ const uint32_t* xg, __gm__ uint32_t* zg,
    int64_t r0, int64_t rc, int32_t seq_l, int32_t num_p, int32_t patch_d, int32_t step_s) {
    __ubuf__ uint32_t* x_ub = UbView{0u}.at<uint32_t>();
    for (int64_t r = r0; r < r0 + rc; ++r) {
        for (int32_t p = 0; p < num_p; ++p) {
            int64_t x_off = r * seq_l + static_cast<int64_t>(p) * step_s;
            int64_t z_off = (r * num_p + p) * patch_d;
            for (int32_t off = 0; off < patch_d; off += 8192) {
                int32_t take = ((patch_d - off) > 8192) ? 8192 : (patch_d - off);
                MemMover::load32(x_ub, xg + x_off + off, take);
                set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
                MemMover::store32(zg + z_off + off, x_ub, take);
                set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
                wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID2);
            }
        }
    }
}

#endif
}  // namespace peo_engine

namespace {

// ----------------------------------------------------------------------------
// Page-0 Small/Medium COMDAT Kernels (Direct scalar args, ZERO bit-unpacking)
// ----------------------------------------------------------------------------

// 1. Direct Identity Copy (C01/C04/C10/C15): 1sb MTE2-window copy + branchless align_b8 mask
__aicore__ inline void ls_direct_blk(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, int32_t blks32, int32_t mask_bytes) {
#ifdef __DAV_C220_VEC__
    using namespace peo_engine;
    if (get_subblockid() != 0) {
        return;
    }
    __ubuf__ uint32_t* buf = UbView{0u}.at<uint32_t>();
    copy_gm_to_ubuf(buf, reinterpret_cast<__gm__ const uint32_t*>(x), 0, 1, static_cast<uint16_t>(blks32), 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    MaskEmitter::write_small(reinterpret_cast<__gm__ uint8_t*>(pad_mask), 8192u, mask_bytes, 1u, true);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ uint32_t*>(z), buf, 0, 1, static_cast<uint16_t>(blks32), 0, 0);
#endif
}

// 2. Short Sequence Pad (C05/C06/C09): sb=1 writes 1B mask, sb=0 uses hardware rightPadding for zero-pad
__aicore__ inline void ls_short_pad(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, int32_t seq_l, int32_t patch_d, int32_t is_last) {
#ifdef __DAV_C220_VEC__
    using namespace peo_engine;
    if (get_subblockid() != 0) {
        *UbView{32u}.at<uint64_t>() = 0ULL;
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0);
        copy_ubuf_to_gm_align_b8(
            reinterpret_cast<__gm__ uint8_t*>(pad_mask), UbView{32u}.at<uint8_t>(), 0, 1, 1, 0, 0, 0, 0);
        return;
    }
    __ubuf__ uint32_t* buf = UbView{0u}.at<uint32_t>();
    int32_t gap = patch_d - seq_l;
    if (is_last == 0 && gap <= 7) {
        set_mov_pad_val(0u);
        copy_gm_to_ubuf_align_b32(
            buf, reinterpret_cast<__gm__ const uint32_t*>(x), 0, 1,
            static_cast<uint32_t>(seq_l) * 4u, 0, static_cast<uint8_t>(gap), 0, 0);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    } else {
        copy_gm_to_ubuf_align_b32(
            buf, reinterpret_cast<__gm__ const uint32_t*>(x), 0, 1,
            static_cast<uint32_t>(seq_l) * 4u, 0, 0, 0, 0);
        set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
        uint32_t pad_word = (is_last != 0) ? buf[seq_l - 1] : 0u;
        for (int32_t i = seq_l; i < patch_d; ++i) {
            buf[i] = pad_word;
        }
        set_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
        wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID1);
    }
    MemMover::store32(reinterpret_cast<__gm__ uint32_t*>(z), buf, patch_d);
#endif
}

// 3. Micro Gather (C02/C03): sb=1 writes mask, sb=0 runs paired-index vgather
__aicore__ inline void ls_micro_win(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask,
    int32_t nrows, int32_t seq_l, int32_t num_p, int32_t d_and_s) {
#ifdef __DAV_C220_VEC__
    using namespace peo_engine;
    if (get_subblockid() != 0) {
        MaskEmitter::write_small(reinterpret_cast<__gm__ uint8_t*>(pad_mask), 32u, nrows * num_p, 1u, true);
        return;
    }
    int32_t patch_d = d_and_s & 0xFFFF;
    int32_t step_s = d_and_s >> 16;
    __ubuf__ uint32_t* x_ub = UbView{0u}.at<uint32_t>();
    __ubuf__ uint32_t* z_ub = UbView{4224u}.at<uint32_t>();
    __ubuf__ uint64_t* i_ub = UbView{8448u}.at<uint64_t>();

    int32_t total_out = nrows * num_p * patch_d;
    MemMover::load32(x_ub, reinterpret_cast<__gm__ const uint32_t*>(x), nrows * seq_l);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    int32_t pos = 0;
    int32_t pairs = patch_d >> 1;
    uint64_t row_bytes = static_cast<uint64_t>(seq_l) * 4ULL;
    uint64_t step_bytes = static_cast<uint64_t>(step_s) * 4ULL;
    uint64_t r_off = 0ULL;
    for (int32_t r = 0; r < nrows; ++r) {
        uint64_t p_off = r_off;
        for (int32_t p = 0; p < num_p; ++p) {
            uint64_t cur = p_off;
            for (int32_t k = 0; k < pairs; ++k) {
                i_ub[pos++] = cur | ((cur + 4ULL) << 32);
                cur += 8ULL;
            }
            p_off += step_bytes;
        }
        r_off += row_bytes;
    }
    set_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_S, PIPE_V, EVENT_ID2);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);

    set_mask_norm();
    set_vector_mask(0ULL, (total_out == 64) ? ~0ULL : ((1ULL << total_out) - 1ULL));
    vgather(z_ub, UbView{8448u}.at<uint32_t>(), 0u, 8, 1);
    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
    MemMover::store32(reinterpret_cast<__gm__ uint32_t*>(z), z_ub, total_out);
#endif
}

// 4. Small Multi-Row Gather (aligned to 2KB -> ZERO 2KB I-Cache crossing!)
__aicore__ inline void ls_small_win(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask,
    int32_t nrows, int32_t seq_l, int32_t num_p, int32_t d_and_s) {
#ifdef __DAV_C220_VEC__
    using namespace peo_engine;
    int32_t patch_d = d_and_s & 0xFFFF;
    int32_t step_s = d_and_s >> 16;
    int32_t lane = static_cast<int32_t>(get_subblockid());
    int32_t row_out = num_p * patch_d;
    int32_t total_m = nrows * num_p;
    bool single_worker = (nrows <= 4 && nrows * seq_l <= 4096 && nrows * row_out <= 4096);

    if (single_worker && lane != 0) {
        if (total_m > 0) {
            MaskEmitter::write_small(reinterpret_cast<__gm__ uint8_t*>(pad_mask), 32u, total_m, 1u, true);
        }
        return;
    }
    int32_t mid_r = (nrows + 1) >> 1;
    int32_t r_beg = single_worker ? 0 : ((lane == 0) ? 0 : mid_r);
    int32_t r_cnt = single_worker ? nrows : ((lane == 0) ? mid_r : (nrows - mid_r));
    if (r_cnt <= 0) {
        return;
    }
    bool do_mask = (!single_worker && lane == 1 && total_m > 0);
    run_small_win_worker(x, z, pad_mask, r_beg, r_cnt, seq_l, num_p, patch_d, step_s, total_m, do_mask);
#endif
}

// 5. 4-AIV Quad Pipelined Copy (C13)
__aicore__ inline void ls_quad_copy(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask, int32_t base_blks, int32_t rem_blks, int32_t mask_bytes) {
#ifdef __DAV_C220_VEC__
    using namespace peo_engine;
    int32_t lane = static_cast<int32_t>((get_block_idx() << 1) | get_subblockid());
    int32_t b_start = lane * base_blks + ((lane < rem_blks) ? lane : rem_blks);
    int32_t b_len = base_blks + ((lane < rem_blks) ? 1 : 0);

    __gm__ const uint32_t* xg = reinterpret_cast<__gm__ const uint32_t*>(x) + static_cast<int64_t>(b_start) * 8;
    __gm__ uint32_t* zg = reinterpret_cast<__gm__ uint32_t*>(z) + static_cast<int64_t>(b_start) * 8;

    uint16_t part = static_cast<uint16_t>(b_len >> 2);
    uint16_t last = static_cast<uint16_t>(b_len - static_cast<int32_t>(part) * 3);
    int64_t stride_w = static_cast<int64_t>(part) * 8;

    copy_gm_to_ubuf(UbView{0u}.at<uint32_t>(), xg, 0, 1, part, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_gm_to_ubuf(UbView{8256u}.at<uint32_t>(), xg + stride_w, 0, 1, part, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_gm_to_ubuf(UbView{16512u}.at<uint32_t>(), xg + stride_w * 2, 0, 1, part, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    copy_gm_to_ubuf(UbView{24768u}.at<uint32_t>(), xg + stride_w * 3, 0, 1, last, 0, 0);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);

    if (lane == 3) {
        MaskEmitter::write_small(reinterpret_cast<__gm__ uint8_t*>(pad_mask), 41280u, mask_bytes, 1u, false);
    }

    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    copy_ubuf_to_gm(zg, UbView{0u}.at<uint32_t>(), 0, 1, part, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID1);
    copy_ubuf_to_gm(zg + stride_w, UbView{8256u}.at<uint32_t>(), 0, 1, part, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID2);
    copy_ubuf_to_gm(zg + stride_w * 2, UbView{16512u}.at<uint32_t>(), 0, 1, part, 0, 0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID3);
    copy_ubuf_to_gm(zg + stride_w * 3, UbView{24768u}.at<uint32_t>(), 0, 1, last, 0, 0);
#endif
}

// ----------------------------------------------------------------------------
// Large COMDAT Kernels: C11 Ring, C12 Balanced Overlap, C14 Phased Pack, Fallback
// ----------------------------------------------------------------------------

// 6. 20-AIV Cyclic Multi-Stage Ring (C11)
__aicore__ inline void ls_aligned_ring(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask,
    int64_t total_rows, uint64_t shape_meta, uint64_t pipe_meta) {
#ifdef __DAV_C220_VEC__
    using namespace peo_engine;
    int32_t lane = static_cast<int32_t>((get_block_idx() << 1) | get_subblockid());
    RingState st{};
    decode_ring_meta(shape_meta, pipe_meta, lane, st);
    if (lane >= st.nw) {
        return;
    }
    init_ring_layout(st);

    __gm__ const uint32_t* xg = reinterpret_cast<__gm__ const uint32_t*>(x);
    __gm__ uint32_t* zg = reinterpret_cast<__gm__ uint32_t*>(z);
    int64_t fetch_row = static_cast<int64_t>(lane) * st.grp;
    preload_ring_inputs(xg, st, fetch_row);

    int32_t m_start_lane = (st.tail_r > 0 && st.tail_r < st.nw) ? st.tail_r : 0;
    bool wrote_mask = MaskEmitter::write_partition(
        reinterpret_cast<__gm__ uint8_t*>(pad_mask), st.mask_ub,
        total_rows * st.num_p, lane, m_start_lane, st.nw, 1u, st.mask_cap);
    if (wrote_mask) {
        signal_m3_v(st.mask_slot);
    }
    if (st.n_iters <= 0) {
        if (wrote_mask) {
            wait_m3_v(st.mask_slot);
        }
        return;
    }

    set_mask_norm();
    int32_t cur_slot = 0;
    int64_t run_row = static_cast<int64_t>(lane) * st.grp;
    for (int32_t it = 0; it < st.n_iters; ++it) {
        ring_process_iter(xg, zg, st, wrote_mask, it, cur_slot, fetch_row, run_row);
        run_row += st.wave_stride;
        cur_slot = (cur_slot + 1) & st.mod_mask;
    }
    if (wrote_mask && st.n_iters <= st.mask_slot) {
        wait_m3_v(st.mask_slot);
    }
#endif
}

// 7. 20-AIV 512B-Aligned 2-Wave Balanced Overlap (aligned to 4KB Page!)
__aicore__ inline void ls_balanced_ovl(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask,
    uint64_t shape_meta, uint64_t unit_meta, uint64_t mask_recip) {
#ifdef __DAV_C220_VEC__
    using namespace peo_engine;
    BalancedCfg cfg{};
    decode_balanced_cfg(shape_meta, unit_meta, mask_recip, cfg);

    int32_t lane = static_cast<int32_t>((get_block_idx() << 1) | get_subblockid());
    if (lane >= cfg.nw) {
        return;
    }
    int32_t u_beg = lane * cfg.u_base + ((lane < cfg.u_rem) ? lane : cfg.u_rem);
    int32_t u_cnt = cfg.u_base + ((lane < cfg.u_rem) ? 1 : 0);
    int32_t p_lo = u_beg * cfg.u_size;
    int32_t p_cnt = u_cnt * cfg.u_size;
    int32_t first_u = u_cnt >> 1;
    int32_t wave0_p = (first_u > 0) ? (first_u * cfg.u_size) : p_cnt;
    int32_t wave1_p = p_cnt - wave0_p;

    __gm__ const uint32_t* xg = reinterpret_cast<__gm__ const uint32_t*>(x);
    __gm__ uint32_t* zg = reinterpret_cast<__gm__ uint32_t*>(z);
    SpanBatch batch0;
    SpanBatch batch1;
    if (p_cnt > 0) {
        fetch_balanced_waves(xg, cfg, p_lo, wave0_p, wave1_p, batch0, batch1);
    }

    int32_t m_start = (cfg.u_rem > 0 && cfg.u_rem < cfg.nw) ? cfg.u_rem : 0;
    MaskEmitter::write_partition(
        reinterpret_cast<__gm__ uint8_t*>(pad_mask), 165120u, cfg.tot_m, lane, m_start, cfg.nw, 1u, 4096);
    if (p_cnt <= 0) {
        return;
    }
    set_mask_norm();
    int32_t total_waves = (wave1_p > 0) ? 2 : 1;
    for (int32_t wv = 0; wv < total_waves; ++wv) {
        const SpanBatch& b = (wv == 0) ? batch0 : batch1;
        run_balanced_wave(zg, wv, b, cfg.patch_d, cfg.step_s);
    }
#endif
}

// 8. 10-AIV (<=512KB) Phased vreducev2 Compactor (C14)
__aicore__ inline void ls_phased_pack(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask,
    uint64_t shape_meta, uint64_t phase_meta, uint64_t mask_lo, uint64_t mask_hi) {
#ifdef __DAV_C220_VEC__
    using namespace peo_engine;
    PhasedCfg cfg{};
    decode_phased_cfg(shape_meta, phase_meta, cfg);

    int32_t lane = static_cast<int32_t>((get_block_idx() << 1) | get_subblockid());
    if (lane >= cfg.nw) {
        return;
    }
    int64_t r_beg = static_cast<int64_t>(lane) * cfg.r_step;
    int64_t r_end = r_beg + cfg.r_step;
    if (r_end > cfg.rows) {
        r_end = cfg.rows;
    }
    int32_t my_rows = (r_end > r_beg) ? static_cast<int32_t>(r_end - r_beg) : 0;
    int32_t w0_r = (my_rows + 1) >> 1;
    int32_t w1_r = my_rows - w0_r;

    if (w0_r > 0) {
        __gm__ const uint32_t* xg = reinterpret_cast<__gm__ const uint32_t*>(x);
        __gm__ uint32_t* zg = reinterpret_cast<__gm__ uint32_t*>(z);
        phased_process_rows(xg, zg, cfg, r_beg, w0_r, w1_r, mask_lo, mask_hi);
    }
    MaskEmitter::write_partition(
        reinterpret_cast<__gm__ uint8_t*>(pad_mask), 182272u,
        cfg.rows * cfg.num_p, lane, cfg.tail_only ? (cfg.nw - 1) : 0, cfg.nw, 1u, 13312);
#endif
}

// 9. Universal Fallback (<= 20 AIV)
__aicore__ inline void ls_generic_path(
    GM_ADDR x, GM_ADDR z, GM_ADDR pad_mask,
    int64_t primary_dim, uint64_t ld_pair, uint64_t ctrl_word, uint64_t split_word) {
#ifdef __DAV_C220_VEC__
    using namespace peo_engine;
    int32_t seq_l = static_cast<int32_t>(ld_pair & 0xFFFFFFFFULL);
    int32_t patch_d = static_cast<int32_t>(ld_pair >> 32);
    int32_t num_p = static_cast<int32_t>(ctrl_word & 0xFFFFFFULL);
    int32_t step_s = static_cast<int32_t>((ctrl_word >> 24) & 0xFFFFFFULL);
    int32_t nw = static_cast<int32_t>((ctrl_word >> 48) & 0xFFFULL);
    int32_t op_mode = static_cast<int32_t>((ctrl_word >> 60) & 0x3ULL);
    int32_t is_last = static_cast<int32_t>((ctrl_word >> 62) & 0x1ULL);

    int32_t lane = static_cast<int32_t>((get_block_idx() << 1) | get_subblockid());
    if (lane >= nw) {
        return;
    }
    __gm__ const uint32_t* xg = reinterpret_cast<__gm__ const uint32_t*>(x);
    __gm__ uint32_t* zg = reinterpret_cast<__gm__ uint32_t*>(z);

    uint64_t m_hi = static_cast<uint64_t>(static_cast<uint32_t>(patch_d)) << 32;
    uint64_t m_lo = static_cast<uint64_t>(static_cast<uint32_t>(seq_l));
    int64_t mask_len = (op_mode == 2)
        ? static_cast<int64_t>(m_hi | m_lo)
        : ((op_mode == 1) ? primary_dim : (primary_dim * num_p));
    MaskEmitter::write_partition(
        reinterpret_cast<__gm__ uint8_t*>(pad_mask), 164224u,
        mask_len, lane, 0, nw, (op_mode == 1) ? 0u : 1u, 16384);

    if (op_mode == 2) {
        generic_copy_blocks(xg, zg, primary_dim, split_word, lane, nw);
        return;
    }
    int32_t rq = static_cast<int32_t>(split_word & 0xFFFFFFFFULL);
    int32_t rr = static_cast<int32_t>(split_word >> 32);
    int64_t r0 = static_cast<int64_t>(lane) * rq + ((lane < rr) ? lane : rr);
    int64_t rc = rq + ((lane < rr) ? 1 : 0);
    if (rc <= 0) {
        return;
    }
    if (op_mode == 1) {
        generic_short_pad(xg, zg, r0, rc, seq_l, patch_d, is_last);
        return;
    }
    generic_extract_patches(xg, zg, r0, rc, seq_l, num_p, patch_d, step_s);
#endif
}
}  // namespace

namespace peo_dispatch
{
template <typename Tiling>
__aicore__ inline void Run(GM_ADDR x, GM_ADDR z, GM_ADDR padMask, const Tiling& data)
{
    switch (data.kind)
    {
        case 1U:
            ls_direct_blk(x, z, padMask, data.i0, data.i1);
            break;
        case 2U:
            ls_short_pad(x, z, padMask, data.i0, data.i1, data.i2);
            break;
        case 3U:
            ls_micro_win(x, z, padMask, data.i0, data.i1, data.i2, data.i3);
            break;
        case 4U:
            ls_small_win(x, z, padMask, data.i0, data.i1, data.i2, data.i3);
            break;
        case 5U:
            ls_quad_copy(x, z, padMask, data.i0, data.i1, data.i2);
            break;
        case 6U:
            ls_aligned_ring(x, z, padMask, data.d0, data.u0, data.u1);
            break;
        case 7U:
            ls_balanced_ovl(x, z, padMask, data.u0, data.u1, data.u2);
            break;
        case 8U:
            ls_phased_pack(x, z, padMask, data.u0, data.u1, data.u2, data.u3);
            break;
        case 9U:
            ls_generic_path(x, z, padMask, data.d0, data.u0, data.u1, data.u2);
            break;
        default:
            break;
    }
}
}  // namespace peo_dispatch

#ifndef PATCH_EMBED_OVERLAP_OPP
extern "C" __global__ __aicore__ void patch_embed_overlap_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask, PatchEmbedOverlapTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    peo_dispatch::Run(x, z, padMask, tiling);
}
#endif
