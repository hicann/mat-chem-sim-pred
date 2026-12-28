/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDB_F192B_H_
#define PBC_FIXEDK_GRIDB_F192B_H_

#include "pbc_fixedk_gridb_f192a.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void gridb_f192_calc_d2(GridRunCtx& c, int32_t base_si, int32_t gn,
                                                                         uint8_t rep_c, uint8_t rep_st, float cz_sh) {
  const int32_t al_si = base_si & ~7;
  const int32_t sh_si = base_si & 7;
  const uint8_t brc_rep = uint8_t((sh_si + gn + 7) >> 3);
  const uint8_t gn8 = uint8_t(gn);
  const uint8_t rep_g = uint8_t(gn * rep_c);
  Alu62::mf();
  va_brcb(ub_as<uint32_t>(c.f_qx), ub_as<uint32_t>(c.f_px + al_si), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(c.f_qy), ub_as<uint32_t>(c.f_py + al_si), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(c.f_qz), ub_as<uint32_t>(c.f_pz + al_si), 1, 8, brc_rep);
  Alu62::sync_v();
  if (cz_sh != 0.0f) { va_bias_b(c.f_qz, c.f_qz, cz_sh, brc_rep); }
  __ubuf__ float* qx_s = c.f_qx + sh_si * 8;
  __ubuf__ float* qy_s = c.f_qy + sh_si * 8;
  __ubuf__ float* qz_s = c.f_qz + sh_si * 8;
  for (uint8_t ch = 0; ch < rep_c; ++ch) {
    va_sub_s(c.f_vA + ch * 64, c.f_ncx + ch * 64, qx_s, gn8, 1, 1, 0, rep_st, 0, 1);
    va_sub_s(c.f_vB + ch * 64, c.f_ncy + ch * 64, qy_s, gn8, 1, 1, 0, rep_st, 0, 1);
  }
  Alu62::sync_v();
  Alu62::m3b(rep_g, c.f_vA, c.f_vA, c.f_d2);
  Alu62::f3(rep_g, c.f_vB, c.f_vB, c.f_d2);
  for (uint8_t ch = 0; ch < rep_c; ++ch) {
    va_sub_s(c.f_vA + ch * 64, c.f_ncz + ch * 64, qz_s, gn8, 1, 1, 0, rep_st, 0, 1);
  }
  Alu62::sync_v();
  Alu62::f3b(rep_g, c.f_vA, c.f_vA, c.f_d2);
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_push_fast_mask(GridRunCtx& c, uint32_t fast_m,
                                                                                int32_t st_cnt, int32_t m_pad,
                                                                                const int32_t* g_pid,
                                                                                const uint8_t* kc_arr, bool use_flat,
                                                                                bool use_q16c) {
  while (fast_m != 0u) {
    int32_t avail = c.max_qb - c.qb_cnt;
    int32_t pushed = 0;
    Alu62::mc();
    m_set(0ULL, uint64_t(st_cnt));
    while (fast_m != 0u && pushed < avail) {
      int32_t q = ctz32(fast_m);
      fast_m &= (fast_m - 1u);
      int32_t sl_q = c.qb_cnt + pushed;
      int32_t kc_q = int32_t(kc_arr[q]);
      if (kc_q > 0) {
        __ubuf__ uint32_t* mk_q = ub_as<uint32_t>(use_flat ? (c.f_mflat + q * 4) : c.ub_mask8[q]);
        va_red(ub_as<uint32_t>(c.b32_d2 + sl_q * 32), ub_as<uint32_t>(c.f_d2 + q * m_pad), mk_q, 1, 1, 0, 8, 8);
        va_red(c.b32_id + sl_q * 32, c.f_cid, mk_q, 1, 1, 0, 8, 8);
      }
      c.qb_orig[sl_q] = g_pid[q];
      c.qb_kcnt[sl_q] = kc_q;
      ++pushed;
    }
    Alu62::sync_v();
    Alu62::mf();
    c.qb_cnt += pushed;
    if (c.qb_cnt == c.max_qb) {
      if (use_q16c) {
        gridb_flush_q16c(c);
      } else {
        gridb_flush_q16(c);
      }
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_nosvec_group(GridRunCtx& c, int32_t base_si,
                                                                              int32_t base_self, int32_t gn,
                                                                              int32_t st_cnt, int32_t m_pad,
                                                                              uint8_t rep_c, float cz_sh,
                                                                              bool& mte2_s_pend) {
  for (int32_t q = 0; q < gn; ++q) { va_lt(ub_as<uint8_t>(c.ub_mask8[q]), c.f_d2 + q * m_pad, c.rc_hi, rep_c); }
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  if (mte2_s_pend) {
    wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    mte2_s_pend = false;
  }
  int32_t g_pid[16];
  for (int32_t q = 0; q < gn; ++q) { g_pid[q] = c.f_pid[base_si + q]; }
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
  uint32_t slow_m = 0u;
  uint32_t fast_m = 0u;
  uint8_t kc_arr[16];
  for (int32_t q = 0; q < gn; ++q) {
    int32_t sp = base_self + q;
    c.ub_mask8[q][sp >> 6] &= ~(1ULL << (sp & 63));
    int32_t kc = 0;
    for (uint8_t r = 0; r < rep_c; ++r) { kc += int32_t(popcnt64(c.ub_mask8[q][r])); }
    kc_arr[q] = uint8_t(kc);
    if (kc > 32) {
      slow_m |= (1u << q);
    } else {
      fast_m |= (1u << q);
    }
  }
  if (fast_m != 0u) {
    xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
    gridb_f192_push_fast_mask(c, fast_m, st_cnt, m_pad, g_pid, kc_arr, false, true);
  }
  if (slow_m != 0u) {
    uint64_t ef = (1ULL << 49) | (c.use_f256 ? (1ULL << 50) : 0ULL);
    gridb_slow_flush_call(c, slow_m, base_si, rep_c, ef, cz_sh, static_cast<float>(st_cnt), g_pid);
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_svec_load_pid(GridRunCtx& c, int32_t base_si,
                                                                               int32_t gn, int32_t spec_n,
                                                                               int32_t* g_pid) {
  int32_t qp = 0;
  if ((base_si & 1) != 0 && gn > 0) {
    int32_t v0 = c.f_pid[base_si];
    g_pid[0] = v0;
    if (0 < spec_n) { c.qb_orig[c.qb_cnt] = v0; }
    qp = 1;
  }
  const __ubuf__ uint64_t* pid64 = ub_cas<uint64_t>(c.f_pid + base_si + qp);
  while (qp + 1 < gn) {
    uint64_t w = pid64[0];
    pid64 += 1;
    int32_t v0 = int32_t(uint32_t(w));
    int32_t v1 = int32_t(uint32_t(w >> 32));
    g_pid[qp] = v0;
    g_pid[qp + 1] = v1;
    if (qp < spec_n) { c.qb_orig[c.qb_cnt + qp] = v0; }
    if (qp + 1 < spec_n) { c.qb_orig[c.qb_cnt + qp + 1] = v1; }
    qp += 2;
  }
  if (qp < gn) {
    int32_t v0 = c.f_pid[base_si + qp];
    g_pid[qp] = v0;
    if (qp < spec_n) { c.qb_orig[c.qb_cnt + qp] = v0; }
  }
}

__aicore__ __attribute__((always_inline)) inline uint32_t gridb_f192_svec_popcnt(GridRunCtx& c, int32_t gn,
                                                                                 int32_t spec_n, uint8_t rep_c,
                                                                                 uint8_t* kc_arr) {
  uint32_t slow_m = 0u;
  int32_t* const qbk_dst = c.qb_kcnt + c.qb_cnt;
  for (int32_t q = 0; q < gn; ++q) {
    __ubuf__ uint64_t* mq = c.f_mflat + q * 4;
    int32_t kc = int32_t(popcnt64(mq[0]));
    if (rep_c > 1) { kc += int32_t(popcnt64(mq[1])); }
    if (rep_c > 2) { kc += int32_t(popcnt64(mq[2])); }
    if (rep_c == 4) { kc += int32_t(popcnt64(mq[3])); }
    if (q < spec_n) { qbk_dst[q] = kc; }
    kc_arr[q] = uint8_t(kc);
    if (kc > 32) { slow_m |= (1u << q); }
  }
  return slow_m;
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_svec_fast_only(GridRunCtx& c, int32_t gn,
                                                                                int32_t spec_n, int32_t st_cnt,
                                                                                int32_t m_pad, const int32_t* g_pid,
                                                                                const uint8_t* kc_arr) {
  c.qb_cnt += spec_n;
  int32_t q_cur = spec_n;
  if (spec_n > 0) {
    Alu62::sync_v();
    Alu62::mf();
  }
  for (;;) {
    if (c.qb_cnt == c.max_qb) { gridb_flush_q16(c); }
    if (q_cur >= gn) { break; }
    int32_t avail = c.max_qb - c.qb_cnt;
    int32_t take = gn - q_cur;
    if (take > avail) { take = avail; }
    const int32_t qb0 = c.qb_cnt;
    Alu62::mc();
    m_set(0ULL, uint64_t(st_cnt));
    for (int32_t t = 0; t < take; ++t) {
      const int32_t q = q_cur + t;
      const int32_t sl_q = qb0 + t;
      const int32_t kc_q = int32_t(kc_arr[q]);
      if (kc_q > 0) {
        __ubuf__ uint32_t* mk_q = ub_as<uint32_t>(c.f_mflat + q * 4);
        va_red(ub_as<uint32_t>(c.b32_d2 + sl_q * 32), ub_as<uint32_t>(c.f_d2 + q * m_pad), mk_q, 1, 1, 0, 8, 8);
        va_red(c.b32_id + sl_q * 32, c.f_cid, mk_q, 1, 1, 0, 8, 8);
      }
      c.qb_orig[sl_q] = g_pid[q];
      c.qb_kcnt[sl_q] = kc_q;
    }
    Alu62::sync_v();
    Alu62::mf();
    c.qb_cnt += take;
    q_cur += take;
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_svec_mixed(GridRunCtx& c, int32_t base_si, int32_t gn,
                                                                            int32_t spec_n, int32_t st_cnt,
                                                                            int32_t m_pad, uint8_t rep_c, float cz_sh,
                                                                            uint32_t slow_m, const int32_t* g_pid,
                                                                            const uint8_t* kc_arr) {
  if (spec_n > 0) {
    Alu62::sync_v();
    if ((c.qb_cnt & 1) != 0) {
      Alu62::mn();
      Alu62::ms(0xFFFFFFFFULL, 0ULL);
      Alu62::dp(1, 1e38f, c.b32_d2 + c.qb_cnt * 32);
      va_dup(ub_as<int32_t>(c.b32_id + c.qb_cnt * 32), int32_t(-1), 1);
    }
    const int32_t cl0 = (c.qb_cnt + 1) & ~1;
    const uint8_t cl_rep = uint8_t((c.max_qb - cl0) >> 1);
    Alu62::mf();
    if (cl_rep > 0) {
      Alu62::dp(cl_rep, 1e38f, c.b32_d2 + cl0 * 32);
      va_dup(ub_as<int32_t>(c.b32_id + cl0 * 32), int32_t(-1), cl_rep);
    }
    Alu62::sync_v();
  }
  uint32_t fast_m = ((gn >= 32) ? 0xFFFFFFFFu : ((1u << gn) - 1u)) & ~slow_m;
  if (fast_m != 0u) { gridb_f192_push_fast_mask(c, fast_m, st_cnt, m_pad, g_pid, kc_arr, true, false); }
  uint64_t ef = (1ULL << 48) | (1ULL << 49) | (c.use_f256 ? (1ULL << 50) : 0ULL);
  gridb_slow_flush_call(c, slow_m, base_si, rep_c, ef, cz_sh, static_cast<float>(st_cnt), g_pid);
}

__aicore__ __attribute__((always_inline)) inline int32_t gridb_f192_svec_mask_spec(GridRunCtx& c, int32_t base_self,
                                                                                   int32_t gn, int32_t st_cnt,
                                                                                   int32_t m_pad, uint8_t rep_c) {
  const uint8_t rep_g = uint8_t(gn * rep_c);
  if (rep_c == 4) {
    va_lt(ub_as<uint8_t>(c.f_mflat), c.f_d2, c.rc_hi, rep_g);
  } else {
    for (int32_t q = 0; q < gn; ++q) { va_lt(ub_as<uint8_t>(c.f_mflat + q * 4), c.f_d2 + q * m_pad, c.rc_hi, rep_c); }
  }
  wait_p<PIPE_V, PIPE_S, EVENT_ID2>();
  for (int32_t q = 0; q < gn; ++q) {
    int32_t sp = base_self + q;
    c.f_sflat[q * 4 + (sp >> 6)] = ~(1ULL << (sp & 63));
  }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID1>();
  Alu62::sync_v();
  va_and(ub_as<uint16_t>(c.f_mflat), ub_as<uint16_t>(c.f_mflat), ub_as<uint16_t>(c.f_sflat), uint8_t((gn + 7) >> 3));
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  Alu62::sync_v();
  va_dup(ub_as<uint32_t>(c.f_sflat), 0xFFFFFFFFu, 3);
  sig_p<PIPE_V, PIPE_S, EVENT_ID2>();
  int32_t spec_n = c.max_qb - c.qb_cnt;
  if (spec_n > gn) { spec_n = gn; }
  if (spec_n > 0) {
    Alu62::mc();
    m_set(0ULL, uint64_t(st_cnt));
    for (int32_t t = 0; t < spec_n; ++t) {
      const int32_t sl_q = c.qb_cnt + t;
      __ubuf__ uint32_t* mk_q = ub_as<uint32_t>(c.f_mflat + t * 4);
      va_red(ub_as<uint32_t>(c.b32_d2 + sl_q * 32), ub_as<uint32_t>(c.f_d2 + t * m_pad), mk_q, 1, 1, 0, 8, 8);
      va_red(c.b32_id + sl_q * 32, c.f_cid, mk_q, 1, 1, 0, 8, 8);
    }
  }
  return spec_n;
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_svec_group(GridRunCtx& c, int32_t base_si,
                                                                            int32_t base_self, int32_t gn,
                                                                            int32_t st_cnt, int32_t m_pad,
                                                                            uint8_t rep_c, float cz_sh,
                                                                            bool& mte2_s_pend) {
  int32_t spec_n = gridb_f192_svec_mask_spec(c, base_self, gn, st_cnt, m_pad, rep_c);
  if (mte2_s_pend) {
    wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    mte2_s_pend = false;
  }
  int32_t g_pid[24];
  gridb_f192_svec_load_pid(c, base_si, gn, spec_n, g_pid);
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
  uint8_t kc_arr[24];
  uint32_t slow_m = gridb_f192_svec_popcnt(c, gn, spec_n, rep_c, kc_arr);
  if (slow_m == 0u) {
    gridb_f192_svec_fast_only(c, gn, spec_n, st_cnt, m_pad, g_pid, kc_arr);
  } else {
    gridb_f192_svec_mixed(c, base_si, gn, spec_n, st_cnt, m_pad, rep_c, cz_sh, slow_m, g_pid, kc_arr);
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_run_slab(GridRunCtx& c, int32_t cen_base,
                                                                          int32_t cen_lo, int32_t cen_hi,
                                                                          int32_t cen_m0, int32_t st_cnt,
                                                                          int32_t gap_lo, int32_t gap_hi, float cz_sh,
                                                                          bool& sflat_ready, bool& mte2_s_pend) {
  const int32_t m_pad = (st_cnt + 63) & ~63;
  const uint8_t rep_c = uint8_t(m_pad >> 6);
  const uint8_t rep_st = uint8_t(m_pad >> 3);
  const bool use_svec = (rep_c <= 4);
  gridb_f192_mask_pad(c, st_cnt, gap_lo, gap_hi, rep_c, use_svec, sflat_ready);
  int32_t step_b = use_svec ? (c.use_f256 ? 22 : 24) : safe_div_i32(c.use_f256 ? 5760 : 6144, m_pad);
  if (!use_svec && step_b > 16) { step_b = 16; }
  for (int32_t p0 = cen_lo; p0 < cen_hi; p0 += step_b) {
    int32_t gn = cen_hi - p0;
    if (gn > step_b) { gn = step_b; }
    int32_t base_si = cen_base + p0;
    int32_t base_self = cen_m0 + (p0 - cen_lo);
    gridb_f192_calc_d2(c, base_si, gn, rep_c, rep_st, cz_sh);
    if (!use_svec) {
      gridb_f192_nosvec_group(c, base_si, base_self, gn, st_cnt, m_pad, rep_c, cz_sh, mte2_s_pend);
    } else {
      gridb_f192_svec_group(c, base_si, base_self, gn, st_cnt, m_pad, rep_c, cz_sh, mte2_s_pend);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline bool gridb_f192_z_loop(GridRunCtx& c, const int32_t* col_sum,
                                                                        int32_t cen_sl, bool& mte2_s_pend) {
  bool all_done = true;
  bool sflat_ready = false;
  const int32_t cen_base = cen_sl * c.f_cap;
  for (int32_t cz = 0; cz < c.nz;) {
    const bool z_int = (cz >= 1 && cz <= c.nz - 2);
    int32_t z_span = z_int ? ((c.nz - 1 - cz >= 7) ? 7 : (c.nz - 1 - cz)) : 1;
    if (z_int) {
      const int32_t bsum = col_sum[cz - 1];
      while (z_span > 1 && (col_sum[cz + z_span + 1] - bsum) > 256) { --z_span; }
    }
    const int32_t cen_lo = c.f192_span[cen_sl][cz];
    const int32_t cen_hi = c.f192_span[cen_sl][cz + z_span];
    if (cen_lo >= cen_hi) {
      cz += z_span;
      continue;
    }
    int32_t st_cnt = 0;
    int32_t cen_m0 = -1;
    int32_t gap_lo = 0;
    int32_t gap_hi = 0;
    bool ok = z_int ? gridb_f192_gather_int_z(c, col_sum, cz, z_span, cen_sl, cen_lo, st_cnt, cen_m0)
                    : gridb_f192_gather_bnd_z(c, col_sum, cz, cen_sl, cen_lo, st_cnt, cen_m0, gap_lo, gap_hi);
    if (!ok) {
      all_done = false;
      break;
    }
    if (st_cnt > 0) {
      float cz_sh = (!z_int && cz == c.nz - 1) ? -c.mat_l[8] : 0.0f;
      gridb_f192_run_slab(c, cen_base, cen_lo, cen_hi, cen_m0, st_cnt, gap_lo, gap_hi, cz_sh, sflat_ready, mte2_s_pend);
    }
    cz += z_span;
  }
  if (mte2_s_pend) {
    wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    mte2_s_pend = false;
  }
  if (sflat_ready) {
    wait_p<PIPE_V, PIPE_S, EVENT_ID2>();
    sflat_ready = false;
  }
  return all_done;
}

__aicore__ __attribute__((always_inline)) inline bool gridb_try_fast192(GridRunCtx& c, int32_t p_idx) {
  const int32_t pcx = safe_div_i32(p_idx, c.ny);
  const int32_t pcy = p_idx - pcx * c.ny;
  const float sh_x[3] = {(pcx == 0 || pcx == c.nx - 1) ? -c.mat_l[0] : 0.0f, (pcx == c.nx - 1) ? -c.mat_l[0] : 0.0f,
                         0.0f};
  const float sh_y[3] = {(pcy == 0 || pcy == c.ny - 1) ? -c.mat_l[4] : 0.0f, (pcy == c.ny - 1) ? -c.mat_l[4] : 0.0f,
                         0.0f};
  bool can_slide = false;
  int32_t ay0 = 0;
  int32_t col_sum[64];
  bool fits192 = gridb_f192_load_pcs(c, pcx, pcy, can_slide, ay0, col_sum);
  const int32_t cen_sl = c.f192_yrow[1] * 3 + 1;
  if (!fits192) {
    c.f192_valid = false;
    c.ring_valid = false;
    return false;
  }
  if (c.f192_len[cen_sl] <= 0) {
    c.f192_valid = false;
    return true;
  }
  if (c.pvm_inflight_slot >= 0) {
    wait_p<PIPE_V, PIPE_S, EVENT_ID1>();
    c.pvm_inflight_slot = -1;
  }
  c.pvm_pp_ready = false;
  if (p_idx > c.p_lo) {
    xfer_p<PIPE_V, PIPE_MTE2, EVENT_ID0>();
    xfer_p<PIPE_S, PIPE_MTE2, EVENT_ID0>();
  }
  bool mte2_s_pend = false;
  if (!gridb_f192_dma_pencils(c, ay0)) {
    gridb_f192_prep_empty_czh(c, can_slide);
  } else {
    gridb_f192_prep_czh(c, pcx, pcy, can_slide, ay0, sh_x, sh_y, mte2_s_pend);
  }
  c.f192_pcx = pcx;
  c.f192_pcy = pcy;
  c.f192_valid = (pcy >= 1 && pcy <= c.ny - 2);
  if (gridb_f192_z_loop(c, col_sum, cen_sl, mte2_s_pend)) { return true; }
  if (c.qb_cnt > 0) { gridb_flush_q16c(c); }
  c.f192_valid = false;
  c.ring_valid = false;
  return false;
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_GRIDB_F192B_H_
