/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDB_F192A_H_
#define PBC_FIXEDK_GRIDB_F192A_H_

#include "pbc_fixedk_gridb_flush.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void gridb_f192_unpack_row(GridRunCtx& c, int32_t yr) {
  const int32_t sb = yr * 3;
  for (int ax = 0; ax < 3; ++ax) {
    int32_t sl = sb + ax;
    const __ubuf__ int32_t* pcs_s = c.f_pcs + sl * 64;
    const __ubuf__ uint64_t* pcs64 = ub_cas<uint64_t>(pcs_s);
    int32_t s0 = pcs_s[0];
    c.f192_ps[sl] = s0;
    int32_t z = 0;
    while (z + 1 <= c.nz) {
      uint64_t w = pcs64[z >> 1];
      c.f192_span[sl][z + 0] = int32_t(uint32_t(w)) - s0;
      c.f192_span[sl][z + 1] = int32_t(uint32_t(w >> 32)) - s0;
      z += 2;
    }
    if (z <= c.nz) { c.f192_span[sl][z] = pcs_s[z] - s0; }
    c.f192_len[sl] = c.f192_span[sl][c.nz];
  }
  for (int32_t z = 0; z <= c.nz; ++z) {
    c.f192_rsum[yr][z] = c.f192_span[sb][z] + c.f192_span[sb + 1][z] + c.f192_span[sb + 2][z];
  }
}

__aicore__ __attribute__((always_inline)) inline bool gridb_f192_load_pcs(GridRunCtx& c, int32_t pcx, int32_t pcy,
                                                                          bool& can_slide, int32_t& ay0,
                                                                          int32_t* col_sum) {
  const int32_t dcx[3] = {(pcx == 0) ? (c.nx - 1) : (pcx - 1), pcx, (pcx == c.nx - 1) ? 0 : (pcx + 1)};
  const int32_t dcy[3] = {(pcy == 0) ? (c.ny - 1) : (pcy - 1), pcy, (pcy == c.ny - 1) ? 0 : (pcy + 1)};
  bool pos_match = (pcx == c.f192_pcx && pcy == c.f192_pcy + 1);
  can_slide = (c.f192_valid && pos_match && pcy >= 2 && pcy <= c.ny - 2);
  if (!can_slide) {
    c.f192_yrow[0] = 0;
    c.f192_yrow[1] = 1;
    c.f192_yrow[2] = 2;
    ay0 = 0;
  } else {
    int32_t r0 = c.f192_yrow[0];
    c.f192_yrow[0] = c.f192_yrow[1];
    c.f192_yrow[1] = c.f192_yrow[2];
    c.f192_yrow[2] = r0;
    ay0 = 2;
  }
  const uint32_t cs_bytes = uint32_t((c.nz + 1) * 4);
  for (int ay = ay0; ay < 3; ++ay) {
    for (int ax = 0; ax < 3; ++ax) {
      int32_t sl = c.f192_yrow[ay] * 3 + ax;
      int32_t bcid = (dcx[ax] * c.ny + dcy[ay]) * c.nz;
      Alu62::rd(cs_bytes, c.gm_cstart + bcid, c.f_pcs + sl * 64);
    }
  }
  xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  for (int ay = ay0; ay < 3; ++ay) { gridb_f192_unpack_row(c, c.f192_yrow[ay]); }
  for (int32_t z = 0; z <= c.nz; ++z) {
    col_sum[z] = c.f192_rsum[0][z] + c.f192_rsum[1][z] + c.f192_rsum[2][z];
  }
  bool fits = true;
  for (int sl = 0; sl < 9; ++sl) {
    if (c.f192_len[sl] > c.f_cap) { fits = false; }
  }
  return fits;
}

__aicore__ __attribute__((always_inline)) inline bool gridb_f192_dma_pencils(GridRunCtx& c, int32_t ay0) {
  bool any_r = false;
  for (int ay = ay0; ay < 3; ++ay) {
    for (int ax = 0; ax < 3; ++ax) {
      int32_t sl = c.f192_yrow[ay] * 3 + ax;
      int32_t cl = c.f192_len[sl];
      if (cl <= 0) { continue; }
      any_r = true;
      uint32_t bytes = uint32_t(cl * 4);
      int32_t g0 = c.f192_ps[sl];
      int32_t u0 = sl * c.f_cap;
      Alu62::rd(bytes, c.gm_sx + g0, c.f_px + u0);
      Alu62::rd(bytes, c.gm_sy + g0, c.f_py + u0);
      Alu62::rd(bytes, c.gm_sz + g0, c.f_pz + u0);
      Alu62::rd(bytes, c.gm_sid + g0, c.f_pid + u0);
    }
  }
  return any_r;
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_prep_empty_czh(GridRunCtx& c, bool can_slide) {
  const int32_t sl_base = can_slide ? (c.f192_yrow[2] * 3) : 0;
  const int32_t n_slots = can_slide ? 3 : 9;
  const int32_t total_h = n_slots * c.f_cap;
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_dup(c.f_czh + sl_base * c.f_cap, static_cast<half>(1000.0f), uint8_t(total_h >> 7));
  if ((total_h & 127) != 0) {
    Alu62::ms(~0ULL, 0ULL);
    va_dup(c.f_czh + sl_base * c.f_cap + (total_h & ~127), static_cast<half>(1000.0f), 1);
  }
  Alu62::mf();
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_apply_bnd_sh(GridRunCtx& c, int32_t ay0,
                                                                              const float* sh_x, const float* sh_y) {
  for (int ay = ay0; ay < 3; ++ay) {
    for (int ax = 0; ax < 3; ++ax) {
      int32_t sl = c.f192_yrow[ay] * 3 + ax;
      int32_t cl = c.f192_len[sl];
      if (cl <= 0) { continue; }
      uint8_t vr = uint8_t((cl + 63) >> 6);
      if (sh_x[ax] != 0.0f) { va_bias(c.f_px + sl * c.f_cap, c.f_px + sl * c.f_cap, sh_x[ax], vr); }
      if (sh_y[ay] != 0.0f) { va_bias(c.f_py + sl * c.f_cap, c.f_py + sl * c.f_cap, sh_y[ay], vr); }
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_prep_czh(GridRunCtx& c, int32_t pcx, int32_t pcy,
                                                                          bool can_slide, int32_t ay0,
                                                                          const float* sh_x, const float* sh_y,
                                                                          bool& mte2_s_pend) {
  const bool has_bnd_sh = (pcx == 0 || pcx == c.nx - 1 || pcy == 0 || pcy == c.ny - 1);
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  if (!has_bnd_sh) {
    sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    mte2_s_pend = true;
  }
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  const int32_t sl_base = can_slide ? (c.f192_yrow[2] * 3) : 0;
  const int32_t n_slots = can_slide ? 3 : 9;
  const uint8_t n_rep = uint8_t(n_slots * c.f_slot_r);
  Alu62::mf();
  va_scale_b(c.f_vA, c.f_pz + sl_base * c.f_cap, c.inv_z_nz, n_rep);
  va_floors(ub_as<int32_t>(c.f_vB), c.f_vA, n_rep);
  Alu62::sync_v();
  va_maxs_ext(ub_as<int32_t>(c.f_vB), ub_as<int32_t>(c.f_vB), 0, n_rep, 1, 1, 8, 8, false, false);
  Alu62::sync_v();
  va_mins_ext(ub_as<int32_t>(c.f_vB), ub_as<int32_t>(c.f_vB), c.nz - 1, n_rep, 1, 1, 8, 8, false, false);
  Alu62::sync_v();
  va_i2f_b(c.f_vA, ub_as<int32_t>(c.f_vB), n_rep);
  for (int32_t k = 0; k < n_slots; ++k) {
    const int32_t cl = c.f192_len[sl_base + k];
    if (cl >= c.f_cap) { continue; }
    __ubuf__ float* va_k = c.f_vA + k * c.f_cap;
    int32_t blk = cl >> 6;
    const int32_t rem = cl & 63;
    if (rem > 0) {
      Alu62::mn();
      m_set(0ULL, ~((1ULL << rem) - 1ULL));
      va_dup(va_k + (blk << 6), 1000.0f, 1);
      Alu62::mf();
      ++blk;
    }
    if (blk < c.f_slot_r) { va_dup(va_k + (blk << 6), 1000.0f, uint8_t(c.f_slot_r - blk)); }
  }
  Alu62::sync_v();
  va_f2h_s(c.f_czh + sl_base * c.f_cap, c.f_vA, n_rep, 1, 1, 4, 8);
  if (has_bnd_sh) { gridb_f192_apply_bnd_sh(c, ay0, sh_x, sh_y); }
  Alu62::sync_v();
  if (has_bnd_sh) { xfer_p<PIPE_V, PIPE_S, EVENT_ID0>(); }
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_gather_band(GridRunCtx& c, float neg_m, float hw,
                                                                             int32_t dst_off, int32_t cnt, float z_sh) {
  __ubuf__ half* p_zh_tmp = ub_as<half>(c.f_vA);
  half neg_mh = static_cast<half>(neg_m);
  half hwh = static_cast<half>(hw);
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_bias_b(p_zh_tmp, c.f_czh, neg_mh, c.f_hrep);
  va_abs_b(p_zh_tmp, p_zh_tmp, c.f_hrep);
  va_lt_b(ub_as<uint8_t>(c.ub_pvm_pp[0]), p_zh_tmp, hwh, c.f_hrep);
  Alu62::mc();
  Alu62::ms(c.f_tot_u, 0ULL);
  va_red(ub_as<uint32_t>(c.f_ncx + dst_off), ub_as<uint32_t>(c.f_px), ub_as<uint32_t>(c.ub_pvm_pp[0]), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(c.f_ncy + dst_off), ub_as<uint32_t>(c.f_py), ub_as<uint32_t>(c.ub_pvm_pp[0]), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(c.f_ncz + dst_off), ub_as<uint32_t>(c.f_pz), ub_as<uint32_t>(c.ub_pvm_pp[0]), 1, 1, 0, 8, 8);
  va_red(c.f_cid + dst_off, ub_as<uint32_t>(c.f_pid), ub_as<uint32_t>(c.ub_pvm_pp[0]), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  if (z_sh != 0.0f) { va_bias_s(c.f_ncz + dst_off, c.f_ncz + dst_off, z_sh, uint8_t((cnt + 63) >> 6), 1, 1, 8, 8); }
}

__aicore__ __attribute__((always_inline)) inline bool
gridb_f192_gather_bnd_z(GridRunCtx& c, const int32_t* col_sum, int32_t cz, int32_t cen_sl, int32_t cen_lo,
                        int32_t& st_cnt, int32_t& cen_m0, int32_t& gap_lo, int32_t& gap_hi) {
  const int32_t z1_lo = (cz == 0) ? 0 : (c.nz - 2);
  const int32_t z1_hi = (cz == 0) ? 2 : c.nz;
  const int32_t z2_lo = (cz == 0) ? (c.nz - 1) : 0;
  const int32_t z2_hi = (cz == 0) ? c.nz : 1;
  const float z1_sh = (cz == 0) ? 0.0f : -c.mat_l[8];
  const float z2_sh = (cz == 0) ? -c.mat_l[8] : 0.0f;
  const int32_t st1 = col_sum[z1_hi] - col_sum[z1_lo];
  const int32_t st2 = col_sum[z2_hi] - col_sum[z2_lo];
  const int32_t st1_al = (st1 + 7) & ~7;
  if (st1_al + st2 > 448) { return false; }
  if (st1 > 0) {
    int32_t pre1 = 0;
    for (int sl = 0; sl < cen_sl; ++sl) { pre1 += (c.f192_span[sl][z1_hi] - c.f192_span[sl][z1_lo]); }
    cen_m0 = pre1 + (cen_lo - c.f192_span[cen_sl][z1_lo]);
    float neg_m1 = -0.5f * static_cast<float>(z1_lo + (z1_hi - 1));
    float hw1 = 0.5f * static_cast<float>(z1_hi - z1_lo);
    gridb_f192_gather_band(c, neg_m1, hw1, 0, st1, z1_sh);
  }
  if (st2 > 0) { gridb_f192_gather_band(c, -static_cast<float>(z2_lo), 0.5f, st1_al, st2, z2_sh); }
  Alu62::sync_v();
  gap_lo = st1;
  gap_hi = st1_al;
  st_cnt = st1_al + st2;
  return true;
}

__aicore__ __attribute__((always_inline)) inline bool gridb_f192_gather_int_z(GridRunCtx& c, const int32_t* col_sum,
                                                                              int32_t cz, int32_t z_span,
                                                                              int32_t cen_sl, int32_t cen_lo,
                                                                              int32_t& st_cnt, int32_t& cen_m0) {
  const int32_t zhi = cz + z_span + 1;
  st_cnt = col_sum[zhi] - col_sum[cz - 1];
  if (st_cnt > 448) { return false; }
  if (st_cnt > 0) {
    int32_t pre = 0;
    for (int sl = 0; sl < cen_sl; ++sl) { pre += (c.f192_span[sl][zhi] - c.f192_span[sl][cz - 1]); }
    cen_m0 = pre + (cen_lo - c.f192_span[cen_sl][cz - 1]);
    float neg_mid = -0.5f * static_cast<float>((cz - 1) + (zhi - 1));
    float half_w = 0.5f * static_cast<float>(zhi - (cz - 1));
    gridb_f192_gather_band(c, neg_mid, half_w, 0, st_cnt, 0.0f);
  }
  return true;
}

__aicore__ __attribute__((always_inline)) inline void gridb_f192_mask_pad(GridRunCtx& c, int32_t st_cnt, int32_t gap_lo,
                                                                          int32_t gap_hi, uint8_t rep_c, bool use_svec,
                                                                          bool& sflat_ready) {
  uint64_t vm[7];
  for (uint8_t r = 0; r < rep_c; ++r) {
    int32_t rem_s = st_cnt - int32_t(r) * 64;
    vm[r] = (rem_s >= 64) ? ~0ULL : (rem_s > 0 ? ((1ULL << rem_s) - 1ULL) : 0ULL);
  }
  for (int32_t gk = gap_lo; gk < gap_hi; ++gk) { vm[gk >> 6] &= ~(1ULL << (gk & 63)); }
  Alu62::mn();
  for (uint8_t r = 0; r < rep_c; ++r) {
    if (~vm[r] != 0ULL) {
      Alu62::ms(~vm[r], 0ULL);
      va_dup(c.f_ncx + int32_t(r) * 64, 1.0e10f, 1);
    }
  }
  Alu62::mf();
  if (use_svec && !sflat_ready) {
    va_dup(ub_as<uint32_t>(c.f_sflat), 0xFFFFFFFFu, 3);
    sig_p<PIPE_V, PIPE_S, EVENT_ID2>();
    sflat_ready = true;
  } else if (!use_svec && sflat_ready) {
    wait_p<PIPE_V, PIPE_S, EVENT_ID2>();
    sflat_ready = false;
  }
  Alu62::sync_v();
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_GRIDB_F192A_H_
