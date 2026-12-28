/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDB_FLUSH_H_
#define PBC_FIXEDK_GRIDB_FLUSH_H_

#include "pbc_fixedk_gridb_ctx.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void gridb_drain_rt_lane(GridRunCtx& c, const int32_t* po,
                                                                          const int32_t* pk, int32_t q, uint32_t r0,
                                                                          uint32_t t0) {
  if ((r0 | t0) == 0u) { return; }
  const int32_t k0 = pk[q];
  int32_t chk0 = (k0 < c.ki + 1) ? k0 : (c.ki + 1);
  uint32_t t0m = (chk0 > 1) ? (t0 & uint32_t((1ULL << (chk0 - 1)) - 1ULL)) : 0u;
  if (r0 != 0u || t0m != 0u) {
    c.ub_def[c.ub_def_cnt * 3 + 0] = uint32_t(po[q]);
    c.ub_def[c.ub_def_cnt * 3 + 1] = (uint32_t(k0) << 1) | (r0 != 0u ? 1u : 0u);
    c.ub_def[c.ub_def_cnt * 3 + 2] = t0m;
    ++c.ub_def_cnt;
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_drain_rt(GridRunCtx& c) {
  if (!c.fl_rt_pend) { return; }
  wait_p<PIPE_V, PIPE_S, EVENT_ID3>();
  const int32_t* po = c.qb_ok_db[c.fl_rt_sl];
  const int32_t* pk = po + 32;
  const int32_t rgn = c.fl_rt_gn;
  const uint8_t rrep = uint8_t((rgn + 1) >> 1);
  uint64_t any_rt = (c.ub_any_rt[0] | c.ub_any_rt[1]) | (c.ub_any_rt[2] | c.ub_any_rt[3]);
  if (rrep < 16 || any_rt != 0ULL) {
    const int32_t nw_b = int32_t(rrep);
    for (int32_t w = 0; w < nw_b; ++w) {
      const uint64_t r_w = c.ub_rmask[w];
      const uint64_t t_w = c.ub_tmask[w];
      if ((r_w | t_w) != 0ULL) {
        const int32_t q0 = w << 1;
        gridb_drain_rt_lane(c, po, pk, q0, uint32_t(r_w), uint32_t(t_w));
        if (q0 + 1 < rgn) { gridb_drain_rt_lane(c, po, pk, q0 + 1, uint32_t(r_w >> 32), uint32_t(t_w >> 32)); }
      }
    }
    if (c.ub_def_cnt >= 48) {
      xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
      gm_write_a(c.gm_defer + int64_t(c.gm_def_cnt) * 3, c.ub_def, uint32_t(c.ub_def_cnt * 12));
      c.gm_def_cnt += c.ub_def_cnt;
      c.ub_def_cnt = 0;
      xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
    }
  }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID2>();
  c.fl_rt_pend = false;
}

__aicore__ __attribute__((always_inline)) inline void gridb_wait_db16v(GridRunCtx& c, int32_t sl) {
  if (!c.db16_in_flight[sl]) { return; }
  if (sl == 0) {
    wait_p<PIPE_MTE3, PIPE_V, EVENT_ID2>();
  } else {
    wait_p<PIPE_MTE3, PIPE_V, EVENT_ID3>();
  }
  c.db16_in_flight[sl] = false;
}

__aicore__ __attribute__((always_inline)) inline void gridb_drain_db16n(GridRunCtx& c) {
  if (c.db16_num_if[0]) {
    wait_p<PIPE_MTE3, PIPE_S, EVENT_ID2>();
    c.db16_num_if[0] = false;
  }
  if (c.db16_num_if[1]) {
    wait_p<PIPE_MTE3, PIPE_S, EVENT_ID3>();
    c.db16_num_if[1] = false;
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_wait_db16s(GridRunCtx& c, int32_t sl) {
  if (c.db16_num_if[sl]) {
    if (sl == 0) {
      wait_p<PIPE_MTE3, PIPE_S, EVENT_ID2>();
    } else {
      wait_p<PIPE_MTE3, PIPE_S, EVENT_ID3>();
    }
    c.db16_num_if[sl] = false;
  }
  if (c.db16_in_flight[sl]) {
    if (sl == 0) {
      wait_p<PIPE_MTE3, PIPE_V, EVENT_ID2>();
    } else {
      wait_p<PIPE_MTE3, PIPE_V, EVENT_ID3>();
    }
    xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
    c.db16_in_flight[sl] = false;
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_flush_q16_write_num(GridRunCtx& c, int32_t gn, int32_t sl) {
  __ubuf__ int32_t* on = c.out_num_16[sl];
  if (c.db16_from_helper[sl]) {
    xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
    c.db16_from_helper[sl] = false;
  } else if (c.db16_num_if[sl]) {
    if (sl == 0) {
      wait_p<PIPE_MTE3, PIPE_S, EVENT_ID2>();
    } else {
      wait_p<PIPE_MTE3, PIPE_S, EVENT_ID3>();
    }
    c.db16_num_if[sl] = false;
  }
  if (c.ki >= 32 && gn == 32) {
    for (int32_t q = 0; q < 32; q += 4) {
      on[(q + 0) * 8] = c.qb_kcnt[q + 0];
      on[(q + 1) * 8] = c.qb_kcnt[q + 1];
      on[(q + 2) * 8] = c.qb_kcnt[q + 2];
      on[(q + 3) * 8] = c.qb_kcnt[q + 3];
    }
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
    for (int32_t q = 0; q < 32; q += 4) {
      gm_st_b32(c.num_b + c.qb_orig[q + 0], on + (q + 0) * 8, 0, 1, 4u, 0, 0, 0, 0);
      gm_st_b32(c.num_b + c.qb_orig[q + 1], on + (q + 1) * 8, 0, 1, 4u, 0, 0, 0, 0);
      gm_st_b32(c.num_b + c.qb_orig[q + 2], on + (q + 2) * 8, 0, 1, 4u, 0, 0, 0, 0);
      gm_st_b32(c.num_b + c.qb_orig[q + 3], on + (q + 3) * 8, 0, 1, 4u, 0, 0, 0, 0);
    }
  } else {
    for (int32_t q = 0; q < gn; ++q) {
      int32_t k = c.qb_kcnt[q];
      on[q * 8] = (k < c.ki) ? k : c.ki;
    }
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
    for (int32_t q = 0; q < gn; ++q) { gm_st_b32(c.num_b + c.qb_orig[q], on + q * 8, 0, 1, 4u, 0, 0, 0, 0); }
  }
  if (sl == 0) {
    sig_p<PIPE_MTE3, PIPE_S, EVENT_ID2>();
  } else {
    sig_p<PIPE_MTE3, PIPE_S, EVENT_ID3>();
  }
  c.db16_num_if[sl] = true;
}

__aicore__ __attribute__((always_inline)) inline void gridb_flush_q16_vec_a(GridRunCtx& c, int32_t gn, uint8_t rep32,
                                                                            int32_t sl) {
  __ubuf__ int32_t* oi = c.out_idx_16[sl];
  __ubuf__ float* od = c.out_dst_16[sl];
  const float rel_tie_d2 = 4.7683716e-07f;
  bar_v();
  m_cnt();
  m_set(0ULL, uint64_t(gn * 32));
  va_red(ub_as<uint32_t>(c.b32_sh1), ub_as<uint32_t>(c.b32_sd), c.off1_512, 1, 1, 0, 8, 8);
  m_full();
  va_scale(c.b32_d2, c.b32_sd, -rel_tie_d2, rep32);
  va_le(ub_as<uint8_t>(c.ub_rmask), c.b32_sd, -c.rc_lo, rep32);
  va_gt(ub_as<uint8_t>(c.ub_rmask + 16), c.b32_sd, -1e36f, rep32);
  va_abs(ub_as<float>(c.b32_id), c.b32_sd, rep32);
  if (c.db16_dirty_tail[sl]) {
    va_dup(oi, int32_t(-1), 32);
    va_dup(ub_as<uint32_t>(od), 0x7F800000u, 32);
    bar_v();
    c.db16_dirty_tail[sl] = false;
  }
  if (c.slot_stride == 32) {
    va_or(ub_as<uint16_t>(oi), ub_as<uint16_t>(c.b32_si), ub_as<uint16_t>(c.b32_si), rep32);
  } else {
    m_set(0ULL, ~0ULL);
    uint8_t drep_s = (c.slot_stride == 64) ? uint8_t(8) : uint8_t(16);
    va_or_s(ub_as<uint16_t>(oi), ub_as<uint16_t>(c.b32_si), ub_as<uint16_t>(c.b32_si), uint8_t(gn), 1, 1, 1, drep_s,
            4, 4);
    m_full();
  }
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  bar_v();
  va_sub(c.b32_diff, c.b32_sd, c.b32_sh1, rep32);
  va_sqrt(ub_as<float>(c.b32_id), ub_as<float>(c.b32_id), rep32);
  m_set(0ULL, ~0ULL);
  va_and(ub_as<uint16_t>(c.ub_rmask), ub_as<uint16_t>(c.ub_rmask), ub_as<uint16_t>(c.ub_rmask + 16), 1);
  va_and(ub_as<uint16_t>(c.b32_si), ub_as<uint16_t>(c.ub_rmask + 16), ub_as<uint16_t>(c.ub_tmask + 16), 1);
  m_full();
  bar_v();
}

__aicore__ __attribute__((always_inline)) inline void gridb_flush_q16_vec_b(GridRunCtx& c, int32_t gn, uint8_t rep32,
                                                                            int32_t sl) {
  __ubuf__ float* od = c.out_dst_16[sl];
  va_sub(c.b32_diff, c.b32_diff, c.b32_d2, rep32);
  va_sel_s(c.b32_sd, ub_as<float>(c.b32_id), ub_as<uint8_t>(c.ub_rmask + 16), rep32, 1, 1, 1, 8, 8, 1, 1);
  bar_v();
  va_le(ub_as<uint8_t>(c.ub_tmask), c.b32_diff, 0.0f, rep32);
  if (c.slot_stride == 32) {
    va_or(ub_as<uint16_t>(od), ub_as<uint16_t>(c.b32_sd), ub_as<uint16_t>(c.b32_sd), rep32);
    sig_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
    m_set(0ULL, ~0ULL);
  } else {
    m_set(0ULL, ~0ULL);
    uint8_t drep_s = (c.slot_stride == 64) ? uint8_t(8) : uint8_t(16);
    va_or_s(ub_as<uint16_t>(od), ub_as<uint16_t>(c.b32_sd), ub_as<uint16_t>(c.b32_sd), uint8_t(gn), 1, 1, 1, drep_s,
            4, 4);
    sig_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  }
  bar_v();
  va_and(ub_as<uint16_t>(c.ub_tmask), ub_as<uint16_t>(c.ub_tmask), ub_as<uint16_t>(c.b32_si), 1);
  bar_v();
  va_or(ub_as<uint16_t>(c.ub_any_rt), ub_as<uint16_t>(c.ub_rmask), ub_as<uint16_t>(c.ub_tmask), 1);
  bar_v();
  m_set(0ULL, 0xFFFFFFFFULL);
  va_or(ub_as<uint16_t>(c.ub_any_rt), ub_as<uint16_t>(c.ub_any_rt), ub_as<uint16_t>(c.ub_any_rt + 8), 1);
  bar_v();
  m_set(0ULL, 0xFFFFULL);
  va_or(ub_as<uint16_t>(c.ub_any_rt), ub_as<uint16_t>(c.ub_any_rt), ub_as<uint16_t>(c.ub_any_rt + 4), 1);
  m_full();
  sig_p<PIPE_V, PIPE_S, EVENT_ID3>();
  va_dup(c.b32_d2, 1e38f, uint8_t(c.max_qb >> 1));
  va_dup(ub_as<int32_t>(c.b32_id), int32_t(-1), uint8_t(c.max_qb >> 1));
  bar_v();
}

template <typename T>
__aicore__ __attribute__((always_inline)) inline void gridb_flush_q16_store_rows(GridRunCtx& c, __gm__ T* gm_base,
                                                                                 __ubuf__ T* ub_base, int32_t gn) {
  if (c.al32_b) {
    if (c.ki == 64 && gn == 32) {
      for (int32_t q = 0; q < 32; q += 4) {
        gm_st_blk(gm_base + (int64_t(c.qb_orig[q + 0]) << 6), ub_base + (q + 0) * 64, 0, 1, 8, 0, 0);
        gm_st_blk(gm_base + (int64_t(c.qb_orig[q + 1]) << 6), ub_base + (q + 1) * 64, 0, 1, 8, 0, 0);
        gm_st_blk(gm_base + (int64_t(c.qb_orig[q + 2]) << 6), ub_base + (q + 2) * 64, 0, 1, 8, 0, 0);
        gm_st_blk(gm_base + (int64_t(c.qb_orig[q + 3]) << 6), ub_base + (q + 3) * 64, 0, 1, 8, 0, 0);
      }
    } else {
      for (int32_t q = 0; q < gn; ++q) {
        gm_st_blk(gm_base + int64_t(c.qb_orig[q]) * c.k_lim, ub_base + q * c.slot_stride, 0, 1, c.rblks_b, 0, 0);
      }
    }
  } else {
    for (int32_t q = 0; q < gn; ++q) {
      gm_write_a(gm_base + int64_t(c.qb_orig[q]) * c.k_lim, ub_base + q * c.slot_stride, c.rbytes);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_flush_q16(GridRunCtx& c) {
  if (c.qb_cnt <= 0) { return; }
  const int32_t gn = c.qb_cnt;
  const uint8_t rep32 = uint8_t((gn + 1) >> 1);
  const int32_t sl = c.db16;
  va_scale(c.b32_d2, c.b32_d2, -1.0f, rep32);
  bar_v();
  va_sort(c.b32_buf, c.b32_d2, c.b32_id, uint8_t(gn));
  bar_v();
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(c.b32_buf);
  va_red(ub_as<uint32_t>(c.b32_sd), p32, p32, uint8_t(gn), 1, 1, 8, 0);
  va_red(c.b32_si, p32, p32, uint8_t(gn), 1, 2, 8, 0);
  gridb_drain_rt(c);
  gridb_wait_db16v(c, sl);
  gridb_flush_q16_write_num(c, gn, sl);
  gridb_flush_q16_vec_a(c, gn, rep32, sl);
  gridb_flush_q16_vec_b(c, gn, rep32, sl);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  gridb_flush_q16_store_rows(c, c.idx_b, c.out_idx_16[sl], gn);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  gridb_flush_q16_store_rows(c, c.dist_b, c.out_dst_16[sl], gn);
  if (sl == 0) {
    sig_p<PIPE_MTE3, PIPE_V, EVENT_ID2>();
  } else {
    sig_p<PIPE_MTE3, PIPE_V, EVENT_ID3>();
  }
  c.db16_in_flight[sl] = true;
  c.fl_rt_pend = true;
  c.fl_rt_sl = c.qb_ok_sl;
  c.fl_rt_gn = gn;
  c.db16 = sl ^ 1;
  c.qb_ok_sl ^= 1;
  c.qb_orig = c.qb_ok_db[c.qb_ok_sl];
  c.qb_kcnt = c.qb_ok_db[c.qb_ok_sl] + 32;
  c.qb_cnt = 0;
}

__aicore__ __attribute__((always_inline)) inline void gridb_flush_q16c(GridRunCtx& c) {
  if (c.qb_cnt <= 0) { return; }
  gridb_drain_rt(c);
  gridb_drain_db16n(c);
  uint64_t bnk = (uint64_t(c.b) << 48) | (uint64_t(c.natoms) << 16) | uint64_t(c.k_lim);
  uint64_t fls = gridb_pack_fls(c);
  cell_flush_tail16(c.idx, c.dist, c.num, c.gm_defer, bnk, fls, c.rc_lo, c.qb_ok_db[c.qb_ok_sl]);
  gridb_unpack_fls(c, fls, true);
  m_full();
  va_dup(c.b32_d2, 1e38f, uint8_t(c.max_qb >> 1));
  va_dup(ub_as<int32_t>(c.b32_id), int32_t(-1), uint8_t(c.max_qb >> 1));
  bar_v();
  c.qb_cnt = 0;
}

__aicore__ __attribute__((always_inline)) inline void
gridb_slow_flush_call(GridRunCtx& c, uint32_t slow_m, int32_t base_si, uint8_t rep_c, uint64_t extra_flags,
                      float cz_sh, float st_cnt_f, const int32_t* g_pid) {
  gridb_drain_rt(c);
  gridb_drain_db16n(c);
  uint32_t dbf = gridb_pack_dbf(c);
  uint64_t bnk = (uint64_t(c.b) << 48) | (uint64_t(c.natoms) << 16) | uint64_t(c.k_lim);
  uint64_t pks = uint64_t(slow_m) | (uint64_t(uint32_t(base_si)) << 24) | (uint64_t(rep_c) << 40) | extra_flags;
  float sh_rc[8] = {0.0f, 0.0f, cz_sh, c.rc2_h, c.rc2_l, c.rc_lo, c.tie_tol, st_cnt_f};
  cell_slow_flush(c.idx, c.dist, c.num, bnk, pks, g_pid, sh_rc, dbf);
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  gridb_unpack_dbf(c, dbf);
}

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline int32_t gridb_bsearch_ps_ub(const __ubuf__ int32_t* ps_ub,
                                                                             int32_t total_pencils, int64_t pen_w,
                                                                             int64_t tgt) {
  int32_t lo = 0;
  int32_t hi = total_pencils;
  while (lo < hi) {
    int32_t mid = (lo + hi) >> 1;
    int64_t val = int64_t(ps_ub[mid]) + int64_t(mid) * pen_w;
    if (val < tgt) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo > 0) {
    int64_t v_prev = int64_t(ps_ub[lo - 1]) + int64_t(lo - 1) * pen_w;
    int64_t v_cur = int64_t(ps_ub[lo]) + int64_t(lo) * pen_w;
    if ((tgt - v_prev) < (v_cur - tgt)) { --lo; }
  }
  return lo;
}

__aicore__ __attribute__((always_inline)) inline int32_t gridb_bsearch_ps_gm(GridRunCtx& c, int32_t total_pencils,
                                                                             int64_t pen_w, int64_t tgt) {
  int32_t lo = 0;
  int32_t hi = total_pencils;
  while (lo < hi) {
    int32_t mid = (lo + hi) >> 1;
    Alu62::rd(4u, c.gm_cstart + mid * c.nz, c.ub_pcs);
    xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    int64_t val = int64_t(c.ub_pcs[0]) + int64_t(mid) * pen_w;
    if (val < tgt) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  if (lo > 0) {
    gm_read_a(c.ub_pcs + 0, c.gm_cstart + (lo - 1) * c.nz, 4u);
    Alu62::rd(4u, c.gm_cstart + lo * c.nz, c.ub_pcs + 8);
    xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    int64_t v_prev = int64_t(c.ub_pcs[0]) + int64_t(lo - 1) * pen_w;
    int64_t v_cur = int64_t(c.ub_pcs[8]) + int64_t(lo) * pen_w;
    if ((tgt - v_prev) < (v_cur - tgt)) { --lo; }
  }
  return lo;
}

__aicore__ __attribute__((always_inline)) inline void gridb_partition_pencils(GridRunCtx& c) {
  c.total_pencils = c.nx * c.ny;
  c.pcs_stride = 264;
  c.p_lo = 0;
  c.p_hi = c.total_pencils;
  if (c.nw <= 1 || c.total_pencils <= 0) { return; }
  const int64_t pen_w = safe_div_i64(c.natoms, 3 * int64_t(c.total_pencils));
  const int64_t tot_work = c.natoms + int64_t(c.total_pencils) * pen_w;
  bool ps_ok = false;
  if (c.preload_pstart) {
    wait_p<PIPE_MTE2, PIPE_S, EVENT_ID1>();
    const __ubuf__ int32_t* ps_ub = UBI(0);
    if (ps_ub[0] >= 0) {
      ps_ok = true;
      for (int side = 0; side < 2; ++side) {
        int32_t w_idx = c.wid + side;
        if (w_idx <= 0 || w_idx >= c.nw) { continue; }
        int64_t tgt = safe_div_i64(int64_t(w_idx) * tot_work, int64_t(c.nw));
        int32_t lo = gridb_bsearch_ps_ub(ps_ub, c.total_pencils, pen_w, tgt);
        if (side == 0) {
          c.p_lo = lo;
        } else {
          c.p_hi = lo;
        }
      }
    }
    xfer_p<PIPE_S, PIPE_MTE2, EVENT_ID1>();
  }
  if (!ps_ok) {
    for (int side = 0; side < 2; ++side) {
      int32_t w_idx = c.wid + side;
      if (w_idx <= 0 || w_idx >= c.nw) { continue; }
      int64_t tgt = safe_div_i64(int64_t(w_idx) * tot_work, int64_t(c.nw));
      int32_t lo = gridb_bsearch_ps_gm(c, c.total_pencils, pen_w, tgt);
      if (side == 0) {
        c.p_lo = lo;
      } else {
        c.p_hi = lo;
      }
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_init_f192_ptrs(GridRunCtx& c) {
  bool f256 = c.use_f256;
  c.f_px = UBF(0);
  c.f_py = UBF(f256 ? 9216 : 6912);
  c.f_pz = UBF(f256 ? 18432 : 13824);
  c.f_pid = UBI(f256 ? 27648 : 20736);
  c.f_ncx = UBF(f256 ? 36864 : 27648);
  c.f_ncy = UBF(f256 ? 38656 : 29440);
  c.f_ncz = UBF(f256 ? 40448 : 31232);
  c.f_cid = UBU(f256 ? 42240 : 33024);
  c.f_qx = UBF(f256 ? 44032 : 34816);
  c.f_qy = UBF(f256 ? 45056 : 35840);
  c.f_qz = UBF(f256 ? 46080 : 36864);
  c.f_d2 = UBF(f256 ? 47104 : 37952);
  c.f_vA = UBF(f256 ? 70400 : 62720);
  c.f_vB = UBF(f256 ? 93760 : 87680);
  c.f_mflat = c.ub_mask8[0];
  c.f_sflat = ub_at<uint64_t>(uint64_t(118112));
  c.f_pcs = UBI(184864);
  c.f_czh = ub_at<half>(uint64_t(190624));
}

__aicore__ __attribute__((always_inline)) inline void gridb_init_pencil_loop(GridRunCtx& c) {
  c.ring_valid = false;
  c.ring_pcx = -1;
  c.ring_pcy = -1;
  c.ring_yrow[0] = 0;
  c.ring_yrow[1] = 1;
  c.ring_yrow[2] = 2;
  c.ring_stride = 256;
  c.use_pcs_l1 = (c.nz <= 63);
  c.ub_pvm_pp[0] = ub_as<uint64_t>(c.ub_cy);
  c.ub_pvm_pp[1] = ub_as<uint64_t>(c.ub_cy) + 64;
  c.pvm_db = 0;
  c.pvm_inflight_slot = -1;
  c.pvm_pp_ready = false;
  c.pcs_u64_cnt = (c.nz + 2) >> 1;
  int32_t avg_pen = (c.total_pencils > 0) ? safe_div_i32(c.ni, c.total_pencils) : 0;
  bool dim_ok = (c.nx >= 4 && c.ny >= 4 && c.nz >= 4);
  bool cap_ok = (c.ki <= 64 && c.total_pencils > 0 && avg_pen <= 235);
  c.fast192_elig = (c.can_shift_direct && c.use_pcs_l1 && dim_ok && cap_ok);
  c.f_cap = (c.total_pencils > 0 && avg_pen <= 140) ? 192 : 256;
  c.use_f256 = (c.f_cap == 256);
  c.f_tot_u = c.use_f256 ? 2304ULL : 1728ULL;
  c.f_hrep = c.use_f256 ? uint8_t(18) : uint8_t(14);
  c.f_slot_r = c.use_f256 ? 4 : 3;
  c.inv_z_nz = static_cast<float>(c.nz) * c.inv[8];
  c.f192_valid = false;
  c.f192_pcx = -1;
  c.f192_pcy = -1;
  c.f192_yrow[0] = 0;
  c.f192_yrow[1] = 1;
  c.f192_yrow[2] = 2;
  gridb_init_f192_ptrs(c);
}

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_GRIDB_FLUSH_H_
