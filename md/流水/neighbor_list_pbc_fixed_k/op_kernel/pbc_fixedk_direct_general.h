/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_DIRECT_GENERAL_H_
#define PBC_FIXEDK_DIRECT_GENERAL_H_

#include "pbc_fixedk_direct_gen_fast.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void direct_gen_assign_worker(int32_t bid, int32_t bnum, int32_t bi,
                                                                               int32_t& my_b, int32_t& local_w,
                                                                               int32_t& nw_b) {
  if (bi == 1) {
    my_b = 0;
    nw_b = bnum;
    local_w = bid;
    return;
  }
  if (bi == 2 && (bnum & 1) == 0) {
    nw_b = bnum >> 1;
    my_b = (bid >= nw_b) ? 1 : 0;
    local_w = my_b ? (bid - nw_b) : bid;
    return;
  }
  const int32_t base_w = safe_div_i32(bnum, bi);
  const int32_t rem_w = bnum - base_w * bi;
  const int32_t split_bid = rem_w * (base_w + 1);
  if (bid < split_bid) {
    nw_b = base_w + 1;
    my_b = safe_div_i32(bid, nw_b);
    local_w = bid - my_b * nw_b;
  } else {
    nw_b = base_w;
    const int32_t off = bid - split_bid;
    my_b = rem_w + safe_div_i32(off, nw_b);
    local_w = off - (my_b - rem_w) * nw_b;
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t direct_div_chunks(int32_t n_chunks, int32_t nw_b) {
  if (nw_b == 8) { return n_chunks >> 3; }
  if (nw_b == 16) { return n_chunks >> 4; }
  if (nw_b == 10) { return (n_chunks * 0xCCCD) >> 19; }
  if (nw_b == 20) { return (n_chunks * 0xCCCD) >> 20; }
  return safe_div_i32(n_chunks, nw_b);
}

__aicore__ __attribute__((always_inline)) inline bool direct_gen_partition(int64_t b_dim, int64_t n_dim, int64_t k_dim,
                                                                           DirectScanRange& rng) {
  const int32_t bid = int32_t(get_block_idx()) * 2 + int32_t(get_subblockid());
  const int32_t bnum = int32_t(get_block_num()) * 2;
  const int32_t bi = int32_t(b_dim);
  const int32_t ni0 = int32_t(n_dim);
  if (bnum < bi) {
    const int64_t b_per_core = safe_div_i64(b_dim + bnum - 1, int64_t(bnum));
    rng.b0 = bid * b_per_core;
    rng.b1 = rng.b0 + b_per_core;
    if (rng.b1 > b_dim) { rng.b1 = b_dim; }
    rng.row_lo = 0;
    rng.row_hi = ni0;
    return rng.b0 < rng.b1;
  }
  int32_t my_b = 0;
  int32_t local_w = 0;
  int32_t nw_b = 0;
  direct_gen_assign_worker(bid, bnum, bi, my_b, local_w, nw_b);
  const int32_t align_r = (k_dim >= 64) ? 2 : ((k_dim >= 32) ? 4 : 1);
  const int32_t n_chunks = (k_dim >= 64) ? ((ni0 + 1) >> 1) : ((k_dim >= 32) ? ((ni0 + 3) >> 2) : ni0);
  const int32_t base_c = direct_div_chunks(n_chunks, nw_b);
  const int32_t rem_c = n_chunks - base_c * nw_b;
  const int32_t c0 = (local_w < rem_c) ? (local_w * (base_c + 1)) : (rem_c * (base_c + 1) + (local_w - rem_c) * base_c);
  const int32_t c1 = c0 + ((local_w < rem_c) ? (base_c + 1) : base_c);
  int32_t i0 = c0 * align_r;
  int32_t i1 = c1 * align_r;
  if (i1 > ni0) { i1 = ni0; }
  if (i0 >= i1) { return false; }
  rng.b0 = my_b;
  rng.b1 = my_b + 1;
  rng.row_lo = i0;
  rng.row_hi = i1;
  return true;
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_init_tables(int32_t npad, int32_t ki, uint8_t rep_n) {
  __ubuf__ uint32_t* c_idx_8x = UBU(51264);
  __ubuf__ float* s_sh1 = UBF(80256);
  __ubuf__ float* s_diff = UBF(84416);
  __ubuf__ float* cmp_neg = UBF(105728);
  __ubuf__ float* cmp_inf = UBF(105856);
  __ubuf__ float* cmp_neg1 = UBF(105984);
  __ubuf__ uint32_t* off3 = UBU(107136);
  __ubuf__ uint32_t* off1 = UBU(112640);
  for (int32_t k = 0; k < 8; ++k) { s_sh1[k] = static_cast<float>(k); }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mn();
  Alu62::ms(0xFFULL, 0ULL);
  va_bias_b(s_sh1 + 8, s_sh1, 8.0f, 1);
  Alu62::ms(0xFFFFULL, 0ULL);
  va_bias_b(s_sh1 + 16, s_sh1, 16.0f, 1);
  Alu62::ms(0xFFFFFFFFULL, 0ULL);
  va_bias_b(s_sh1 + 32, s_sh1, 32.0f, 1);
  Alu62::mf();
  const uint8_t off1_rep = (npad == 64 && ki == 32) ? 4 : 8;
  va_bias_b(s_sh1 + 64, s_sh1, 64.0f, 1);
  va_bias_b(s_sh1 + 128, s_sh1, 128.0f, 2);
  if (off1_rep > 4) { va_bias_b(s_sh1 + 256, s_sh1, 256.0f, 4); }
  va_rints(ub_as<int32_t>(c_idx_8x), s_sh1, rep_n);
  Alu62::sc(rep_n, 12.0f, s_sh1, s_diff);
  Alu62::sc(off1_rep, 4.0f, s_sh1, s_diff + 128);
  v3_dup_b(cmp_neg, -1e38f, ub_as<uint32_t>(cmp_inf), 0x7F800000u, ub_as<int32_t>(cmp_neg1), int32_t(-1), 1);
  va_rints(ub_as<int32_t>(off3), s_diff, rep_n);
  va_bias_b(s_diff + 128, s_diff + 128, 4.0f, off1_rep);
  va_rints_b(ub_as<int32_t>(off1), s_diff + 128, off1_rep);
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_diff_pair(const __ubuf__ uint64_t* pos64, int32_t i0,
                                                                           int32_t t, int32_t npad, uint8_t rep_n) {
  __ubuf__ float* px = UBF(2048);
  __ubuf__ float* py = UBF(2624);
  __ubuf__ float* pz = UBF(3200);
  __ubuf__ float* v_dx = UBF(5504);
  __ubuf__ float* v_dy = UBF(9664);
  __ubuf__ float* v_dz = UBF(13824);
  const int32_t h = ((i0 + t) * 3) >> 1;
  uint64_t w0 = pos64[h + 0];
  uint64_t w1 = pos64[h + 1];
  uint64_t w2 = pos64[h + 2];
  uint32_t u0 = uint32_t(w0) ^ 0x80000000u;
  uint32_t u1 = uint32_t(w0 >> 32) ^ 0x80000000u;
  uint32_t u2 = uint32_t(w1) ^ 0x80000000u;
  uint32_t u3 = uint32_t(w1 >> 32) ^ 0x80000000u;
  uint32_t u4 = uint32_t(w2) ^ 0x80000000u;
  uint32_t u5 = uint32_t(w2 >> 32) ^ 0x80000000u;
  float f0 = *reinterpret_cast<const float*>(&u0);
  float f1 = *reinterpret_cast<const float*>(&u1);
  float f2 = *reinterpret_cast<const float*>(&u2);
  float f3 = *reinterpret_cast<const float*>(&u3);
  float f4 = *reinterpret_cast<const float*>(&u4);
  float f5 = *reinterpret_cast<const float*>(&u5);
  v3_bias(v_dx + t * npad, px, f0, v_dy + t * npad, py, f1, v_dz + t * npad, pz, f2, rep_n);
  v3_bias(v_dx + (t + 1) * npad, px, f3, v_dy + (t + 1) * npad, py, f4, v_dz + (t + 1) * npad, pz, f5, rep_n);
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_diff_rows(int32_t i0, int32_t nt, int32_t npad,
                                                                           uint8_t rep_n) {
  __ubuf__ float* ub_pos = UBF(0);
  __ubuf__ float* px = UBF(2048);
  __ubuf__ float* py = UBF(2624);
  __ubuf__ float* pz = UBF(3200);
  __ubuf__ float* v_dx = UBF(5504);
  __ubuf__ float* v_dy = UBF(9664);
  __ubuf__ float* v_dz = UBF(13824);
  const __ubuf__ uint64_t* pos64 = ub_cas<uint64_t>(ub_pos);
  Alu62::mf();
  int32_t t = 0;
  if ((i0 & 1) != 0 && nt > 0) {
    const int32_t p3 = i0 * 3;
    v3_bias(v_dx, px, -ub_pos[p3 + 0], v_dy, py, -ub_pos[p3 + 1], v_dz, pz, -ub_pos[p3 + 2], rep_n);
    t = 1;
  }
  while (t + 1 < nt) {
    direct_gen_diff_pair(pos64, i0, t, npad, rep_n);
    t += 2;
  }
  while (t < nt) {
    const int32_t p3 = (i0 + t) * 3;
    v3_bias(v_dx + t * npad, px, -ub_pos[p3 + 0], v_dy + t * npad, py, -ub_pos[p3 + 1], v_dz + t * npad, pz,
            -ub_pos[p3 + 2], rep_n);
    ++t;
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_scalar_pack(const DirectGenCfg& cfg, int32_t nt,
                                                                             uint64_t cnt_pack, __ubuf__ int32_t* oidx,
                                                                             __ubuf__ float* odst) {
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID1>();
  for (int32_t t = 0; t < nt; ++t) {
    int32_t ct = int32_t((cnt_pack >> (t * 8)) & 0xFFULL);
    int32_t take = (ct < cfg.ki) ? ct : cfg.ki;
    __ubuf__ int32_t* ri = oidx + t * cfg.ki;
    __ubuf__ float* rd = odst + t * cfg.ki;
    __ubuf__ uint32_t* sj = s_out_j + t * cfg.npad;
    __ubuf__ float* sd = s_out_d + t * cfg.npad;
    for (int32_t k = 0; k < take; ++k) {
      ri[k] = int32_t(sj[k]);
      rd[k] = sd[k];
    }
    for (int32_t k = take; k < cfg.ki; ++k) {
      ri[k] = -1;
      rd[k] = cfg.inf_val;
    }
  }
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_pack_out(const DirectGenCfg& cfg, int32_t nt,
                                                                          uint8_t rep_t, uint8_t rep32,
                                                                          bool did_compact32, bool pc_dirty,
                                                                          uint64_t cnt_pack, __ubuf__ int32_t* oidx,
                                                                          __ubuf__ float* odst) {
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  if (did_compact32 || (cfg.ki == 64 && cfg.npad == 64)) {
    if (pc_dirty) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
    Alu62::mf();
    const uint8_t rep_co = did_compact32 ? (cfg.top64_fast ? uint8_t(nt) : rep32) : rep_t;
    va_or(ub_as<uint16_t>(oidx), ub_as<uint16_t>(s_out_j), ub_as<uint16_t>(s_out_j), rep_co);
    va_or(ub_as<uint16_t>(odst), ub_as<uint16_t>(s_out_d), ub_as<uint16_t>(s_out_d), rep_co);
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    return;
  }
  if (cfg.ki == 64 && cfg.npad == 128) {
    if (pc_dirty) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
    Alu62::mf();
    va_or_s(ub_as<uint16_t>(oidx), ub_as<uint16_t>(s_out_j), ub_as<uint16_t>(s_out_j), uint8_t(nt), 1, 1, 1, 8, 16, 16);
    va_or_s(ub_as<uint16_t>(odst), ub_as<uint16_t>(s_out_d), ub_as<uint16_t>(s_out_d), uint8_t(nt), 1, 1, 1, 8, 16, 16);
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    return;
  }
  if (cfg.ki == 32 && (cfg.npad == 128 || cfg.npad == 64)) {
    if (pc_dirty) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
    const uint8_t sstr = (cfg.npad == 128) ? 16 : 8;
    Alu62::mn();
    Alu62::ms(~0ULL, 0ULL);
    va_or_s(ub_as<uint16_t>(oidx), ub_as<uint16_t>(s_out_j), ub_as<uint16_t>(s_out_j), uint8_t(nt), 1, 1, 1, 4, sstr,
            sstr);
    va_or_s(ub_as<uint16_t>(odst), ub_as<uint16_t>(s_out_d), ub_as<uint16_t>(s_out_d), uint8_t(nt), 1, 1, 1, 4, sstr,
            sstr);
    Alu62::mf();
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    return;
  }
  direct_gen_scalar_pack(cfg, nt, cnt_pack, oidx, odst);
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_store_tile(const DirectGenCfg& cfg, int64_t b,
                                                                            int32_t i0, int32_t nt, uint8_t rep_t,
                                                                            uint8_t rep32, bool did_compact32,
                                                                            bool pc_dirty, uint64_t cnt_pack,
                                                                            int32_t& db, bool* db_in_flight,
                                                                            __gm__ int32_t* idx, __gm__ float* dist) {
  __ubuf__ float* s_out_d = UBF(71936);
  __ubuf__ uint32_t* s_out_j = UBU(76096);
  __ubuf__ int32_t* out_idx[2] = {UBI(88576), UBI(92736)};
  __ubuf__ float* out_dst[2] = {UBF(96896), UBF(101056)};
  const int32_t sl = db;
  if (db_in_flight[sl]) {
    if (sl == 0) {
      wait_p<PIPE_MTE3, PIPE_S, EVENT_ID2>();
    } else {
      wait_p<PIPE_MTE3, PIPE_S, EVENT_ID3>();
    }
    db_in_flight[sl] = false;
  }
  const int64_t ooff = (b * cfg.n_dim + i0) * cfg.k_dim;
  if ((did_compact32 || cfg.ki == cfg.npad) && cfg.single_burst) {
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    if (pc_dirty) { xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID3>(); }
    const uint16_t blks_32 = uint16_t((nt * cfg.ki) >> 3);
    gm_st_blk(idx + ooff, ub_as<int32_t>(s_out_j), 0, 1, blks_32, 0, 0);
    gm_st_blk(dist + ooff, s_out_d, 0, 1, blks_32, 0, 0);
  } else {
    direct_gen_pack_out(cfg, nt, rep_t, rep32, did_compact32, pc_dirty, cnt_pack, out_idx[sl], out_dst[sl]);
    const uint32_t obytes = uint32_t(nt * cfg.ki * 4);
    Alu62::wr(obytes, out_idx[sl], idx + ooff);
    Alu62::wr(obytes, out_dst[sl], dist + ooff);
  }
  if (!cfg.single_burst) {
    if (sl == 0) {
      sig_p<PIPE_MTE3, PIPE_S, EVENT_ID2>();
    } else {
      sig_p<PIPE_MTE3, PIPE_S, EVENT_ID3>();
    }
    db_in_flight[sl] = true;
    db = sl ^ 1;
  }
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_tile_d2(const DirectGenCfg& cfg,
                                                                         const DirectBoxInv& bx, int32_t i0, int32_t nt,
                                                                         uint8_t rep_t) {
  __ubuf__ float* v_dx = UBF(5504);
  __ubuf__ float* v_dy = UBF(9664);
  __ubuf__ float* v_dz = UBF(13824);
  __ubuf__ float* v_d2 = UBF(42944);
  if (!cfg.single_burst && !cfg.top32_fast && !cfg.top64_fast) {
    direct_self_mask_fill(i0, nt, cfg.vm0, cfg.vm1, cfg.rep_n, ub_at<uint64_t>(uint64_t(106368)));
    xfer_p<PIPE_S, PIPE_V, EVENT_ID1>();
  }
  direct_gen_diff_rows(i0, nt, cfg.npad, cfg.rep_n);
  direct_wrap_pbc(bx, v_dx, v_dy, v_dz, UBF(17984), UBF(22144), UBF(26304), rep_t);
  Alu62::m3b(rep_t, v_dx, v_dx, v_d2);
  Alu62::f3b(rep_t, v_dy, v_dy, v_d2);
  Alu62::f3b(rep_t, v_dz, v_dz, v_d2);
  va_lt(ub_as<uint8_t>(ub_at<uint64_t>(uint64_t(106112))), v_d2, cfg.rc2, rep_t);
  Alu62::sc(rep_t, -1.0f, v_d2, v_d2);
}

__aicore__ __attribute__((always_inline)) inline bool direct_gen_run_tile(const DirectGenCfg& cfg,
                                                                          const DirectBoxInv& bx, int64_t b, int32_t i0,
                                                                          int32_t row_lo, int32_t nt,
                                                                          uint64_t& cnt_pack, bool& cidx_rep,
                                                                          int32_t& db, bool* db_in_flight,
                                                                          __gm__ int32_t* idx, __gm__ float* dist,
                                                                          __gm__ int32_t* num) {
  const uint8_t rep_t = uint8_t((nt * cfg.npad) >> 6);
  const uint8_t b_rep = uint8_t(nt * (cfg.npad >> 5));
  direct_gen_tile_d2(cfg, bx, i0, nt, rep_t);
  const uint8_t rep32 = uint8_t((nt + 1) >> 1);
  bool pc_dirty = false;
  bool did_compact32 = false;
  bool num_early = false;
  if (cfg.top32_fast) {
    did_compact32 =
        direct_gen_top32_fast(cfg, b, i0, row_lo, nt, rep32, cnt_pack, cidx_rep, pc_dirty, num_early, num);
  }
  if (cfg.top64_fast) {
    did_compact32 = direct_gen_top64_fast(cfg, b, i0, row_lo, nt, cnt_pack, cidx_rep, pc_dirty, num_early, num);
  }
  if (!did_compact32) {
    direct_gen_full_sort_vec(cfg, nt, rep_t, b_rep);
    direct_gen_full_sort_ties(cfg, i0, row_lo, nt, cnt_pack, pc_dirty);
  }
  direct_gen_store_tile(cfg, b, i0, nt, rep_t, rep32, did_compact32, pc_dirty, cnt_pack, db, db_in_flight, idx, dist);
  return num_early;
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_run_batch(const DirectGenCfg& cfg,
                                                                           const DirectScanRange& rng, int64_t b,
                                                                           uint64_t& cnt_pack, bool& cidx_rep,
                                                                           int32_t& db, bool* db_in_flight,
                                                                           __gm__ const float* pos,
                                                                           __gm__ const float* box, __gm__ int32_t* idx,
                                                                           __gm__ float* dist, __gm__ int32_t* num) {
  __ubuf__ float* ub_pos = UBF(0);
  __ubuf__ float* ub_box = UBF(1536);
  __ubuf__ float* px = UBF(2048);
  __ubuf__ float* py = UBF(2624);
  __ubuf__ float* pz = UBF(3200);
  __ubuf__ int32_t* out_num = UBI(105216);
  __ubuf__ uint32_t* off3 = UBU(107136);
  if (b > rng.b0) {
    xfer_p<PIPE_V, PIPE_MTE2, EVENT_ID0>();
    xfer_p<PIPE_S, PIPE_MTE2, EVENT_ID0>();
    gm_read_a(ub_pos, pos + b * cfg.n_dim * 3, uint32_t(cfg.ni * 12));
    Alu62::rd(36u, box + b * 9, ub_box);
    sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  }
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  va_gath(ub_as<uint32_t>(px), off3, uint32_t(reinterpret_cast<uint64_t>(ub_pos + 0)), 8, cfg.rep_n);
  va_gath(ub_as<uint32_t>(py), off3, uint32_t(reinterpret_cast<uint64_t>(ub_pos + 1)), 8, cfg.rep_n);
  va_gath(ub_as<uint32_t>(pz), off3, uint32_t(reinterpret_cast<uint64_t>(ub_pos + 2)), 8, cfg.rep_n);
  Alu62::sync_v();
  wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  DirectBoxInv bx;
  direct_load_box_inv(ub_box, bx);
  for (int32_t i0 = rng.row_lo; i0 < rng.row_hi; i0 += 8) {
    const int32_t nt = (rng.row_hi - i0 > 8) ? 8 : (rng.row_hi - i0);
    if (direct_gen_run_tile(cfg, bx, b, i0, rng.row_lo, nt, cnt_pack, cidx_rep, db, db_in_flight, idx, dist, num)) {
      break;
    }
  }
  if (!((cfg.top32_fast || cfg.top64_fast) && cfg.single_burst)) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID1>();
    gm_write_a(num + b * cfg.n_dim + rng.row_lo, out_num, uint32_t((rng.row_hi - rng.row_lo) * 4));
  }
  if (b + 1 < rng.b1) { xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID1>(); }
}

__aicore__ __attribute__((always_inline)) inline void direct_gen_init_cfg(uint64_t bnk, float r_cut,
                                                                          const DirectScanRange& rng,
                                                                          DirectGenCfg& cfg) {
  cfg.b_dim = int64_t(bnk >> 32);
  cfg.n_dim = int64_t((bnk >> 16) & 0xFFFFULL);
  cfg.k_dim = int64_t(bnk & 0xFFFFULL);
  cfg.ni = int32_t(cfg.n_dim);
  cfg.ki = int32_t(cfg.k_dim);
  cfg.npad = (cfg.ni <= 64) ? 64 : 128;
  cfg.rep_n = uint8_t(cfg.npad >> 6);
  cfg.vm0 = (cfg.ni >= 64) ? ~0ULL : ((1ULL << cfg.ni) - 1ULL);
  cfg.vm1 = (cfg.ni <= 64) ? 0ULL : ((cfg.ni >= 128) ? ~0ULL : ((1ULL << (cfg.ni - 64)) - 1ULL));
  cfg.rc2 = r_cut * r_cut;
  const uint32_t inf_bits = 0x7F800000u;
  cfg.inf_val = *reinterpret_cast<const float*>(&inf_bits);
  cfg.top32_fast = (cfg.npad == 64 && cfg.ki == 32);
  cfg.top64_fast = (cfg.npad == 128 && cfg.ki == 64);
  cfg.single_burst = ((rng.row_hi - rng.row_lo) <= 8 && (rng.b1 - rng.b0) == 1);
  cfg.max_nt = ((rng.row_hi - rng.row_lo) > 8) ? 8 : (rng.row_hi - rng.row_lo);
}

__aicore__ static void direct_general_scan(__gm__ const float* pos, __gm__ const float* box, __gm__ int32_t* idx,
                                           __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk, float r_cut) {
  DirectScanRange rng;
  if (!direct_gen_partition(int64_t(bnk >> 32), int64_t((bnk >> 16) & 0xFFFFULL), int64_t(bnk & 0xFFFFULL), rng)) {
    return;
  }
  DirectGenCfg cfg;
  direct_gen_init_cfg(bnk, r_cut, rng, cfg);
  __ubuf__ float* ub_pos = UBF(0);
  __ubuf__ float* ub_box = UBF(1536);
  __ubuf__ uint32_t* c_idx_8x = UBU(51264);
  __ubuf__ uint64_t* ub_self = ub_at<uint64_t>(uint64_t(106368));
  gm_ld_b32(ub_pos, const_cast<__gm__ float*>(pos + rng.b0 * cfg.n_dim * 3), 0, 1, uint32_t(cfg.ni * 12), 0, 0, 0, 0);
  gm_ld_b32(ub_box, const_cast<__gm__ float*>(box + rng.b0 * 9), 0, 1, 36u, 0, 0, 0, 0);
  sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  direct_gen_init_tables(cfg.npad, cfg.ki, cfg.rep_n);
  bool cidx_rep = !(cfg.top32_fast || cfg.top64_fast);
  if (cidx_rep) {
    direct_replicate_cidx(c_idx_8x, cfg.max_nt, cfg.npad, cfg.rep_n);
    if (cfg.single_burst) {
      direct_self_mask_fill(rng.row_lo, cfg.max_nt, cfg.vm0, cfg.vm1, cfg.rep_n, ub_self);
      xfer_p<PIPE_S, PIPE_V, EVENT_ID1>();
    }
  }
  int32_t db = 0;
  bool db_in_flight[2] = {false, false};
  uint64_t cnt_pack = 0ULL;
  for (int64_t b = rng.b0; b < rng.b1; ++b) {
    direct_gen_run_batch(cfg, rng, b, cnt_pack, cidx_rep, db, db_in_flight, pos, box, idx, dist, num);
  }
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_DIRECT_GENERAL_H_
