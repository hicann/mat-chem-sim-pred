/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDB_ZSHIFT_H_
#define PBC_FIXEDK_GRIDB_ZSHIFT_H_

#include "pbc_fixedk_gridb_zseg.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void gridb_zshift_pad_init(GridRunCtx& c, const GridZSegState& z,
                                                                            uint8_t rep_c) {
  __ubuf__ uint64_t* ub_sflat = ub_at<uint64_t>(uint64_t(118112));
  Alu62::mn();
  for (uint8_t r = 0; r < rep_c; ++r) {
    if (~z.vm[r] != 0ULL) {
      Alu62::ms(~z.vm[r], 0ULL);
      Alu62::dp(1, 1.0e10f, c.ub_ncx + int32_t(r) * 64);
    }
  }
  Alu62::mf();
  va_dup(ub_as<uint32_t>(ub_sflat), 0xFFFFFFFFu, 3);
  sig_p<PIPE_V, PIPE_S, EVENT_ID2>();
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void gridb_zshift_write_sflat(int32_t gn, int32_t base_self) {
  __ubuf__ uint64_t* ub_sflat = ub_at<uint64_t>(uint64_t(118112));
  wait_p<PIPE_V, PIPE_S, EVENT_ID2>();
  for (int32_t q = 0; q < gn; ++q) {
    int32_t sp = base_self + q;
    ub_sflat[q * 4 + (sp >> 6)] = ~(1ULL << (sp & 63));
  }
  sig_p<PIPE_S, PIPE_V, EVENT_ID1>();
}

__aicore__ __attribute__((always_inline)) inline void gridb_zshift_d2_large(GridRunCtx& c, __ubuf__ float* qx_s,
                                                                            __ubuf__ float* qy_s, __ubuf__ float* qz_s,
                                                                            int32_t gn, int32_t base_self,
                                                                            uint8_t rep_c, uint8_t rep_st,
                                                                            bool use_flat4) {
  __ubuf__ float* d2_base = UBF(46368);
  __ubuf__ float* dx_base = c.ws_fast;
  const uint8_t gn8 = uint8_t(gn);
  const uint8_t rep_g = uint8_t(gn * rep_c);
  for (uint8_t ch = 0; ch < rep_c; ++ch) {
    va_sub_s(dx_base + ch * 64, qx_s, c.ub_ncx + ch * 64, gn8, 1, 0, 1, rep_st, 1, 0);
  }
  Alu62::sync_v();
  Alu62::m3(rep_g, dx_base, dx_base, d2_base);
  if (use_flat4) { gridb_zshift_write_sflat(gn, base_self); }
  Alu62::sync_v();
  for (uint8_t ch = 0; ch < rep_c; ++ch) {
    va_sub_s(dx_base + ch * 64, qy_s, c.ub_ncy + ch * 64, gn8, 1, 0, 1, rep_st, 1, 0);
  }
  Alu62::sync_v();
  Alu62::f3b(rep_g, dx_base, dx_base, d2_base);
  for (uint8_t ch = 0; ch < rep_c; ++ch) {
    va_sub_s(dx_base + ch * 64, qz_s, c.ub_ncz + ch * 64, gn8, 1, 0, 1, rep_st, 1, 0);
  }
  Alu62::sync_v();
  Alu62::f3(rep_g, dx_base, dx_base, d2_base);
}

__aicore__ __attribute__((always_inline)) inline void gridb_zshift_d2_small(GridRunCtx& c, __ubuf__ float* qx_s,
                                                                            __ubuf__ float* qy_s, __ubuf__ float* qz_s,
                                                                            int32_t gn, int32_t base_self,
                                                                            uint8_t rep_c, uint8_t rep_st,
                                                                            bool use_flat4) {
  __ubuf__ float* d2_base = UBF(46368);
  __ubuf__ float* dx_base = c.ws_fast;
  __ubuf__ float* dy_base = dx_base + 4096;
  const uint8_t gn8 = uint8_t(gn);
  const uint8_t rep_g = uint8_t(gn * rep_c);
  for (uint8_t ch = 0; ch < rep_c; ++ch) {
    va_sub_s(dx_base + ch * 64, qx_s, c.ub_ncx + ch * 64, gn8, 1, 0, 1, rep_st, 1, 0);
    va_sub_s(dy_base + ch * 64, qy_s, c.ub_ncy + ch * 64, gn8, 1, 0, 1, rep_st, 1, 0);
  }
  Alu62::sync_v();
  Alu62::m3(rep_g, dx_base, dx_base, d2_base);
  if (use_flat4) { gridb_zshift_write_sflat(gn, base_self); }
  Alu62::sync_v();
  Alu62::f3(rep_g, dy_base, dy_base, d2_base);
  for (uint8_t ch = 0; ch < rep_c; ++ch) {
    va_sub_s(dx_base + ch * 64, qz_s, c.ub_ncz + ch * 64, gn8, 1, 0, 1, rep_st, 1, 0);
  }
  Alu62::sync_v();
  Alu62::f3(rep_g, dx_base, dx_base, d2_base);
}

__aicore__ __attribute__((always_inline)) inline void gridb_zshift_calc_d2(GridRunCtx& c, int32_t base_si,
                                                                           int32_t base_self, int32_t gn, int32_t m_pad,
                                                                           uint8_t rep_c, float cz_sh, bool use_flat4) {
  Alu62::mf();
  const int32_t al_si = base_si & ~7;
  const int32_t sh_si = base_si & 7;
  const uint8_t brc_rep = uint8_t((sh_si + gn + 7) >> 3);
  const uint8_t rep_st = uint8_t(m_pad >> 3);
  __ubuf__ float* tmp_qx = UBF(70944);
  __ubuf__ float* tmp_qy = UBF(71968);
  __ubuf__ float* tmp_qz = UBF(72992);
  va_brcb(ub_as<uint32_t>(tmp_qx), ub_as<uint32_t>(c.ub_px + al_si), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(tmp_qy), ub_as<uint32_t>(c.ub_py + al_si), 1, 8, brc_rep);
  va_brcb(ub_as<uint32_t>(tmp_qz), ub_as<uint32_t>(c.ub_pz + al_si), 1, 8, brc_rep);
  Alu62::sync_v();
  if (cz_sh != 0.0f) { va_bias_b(tmp_qz, tmp_qz, cz_sh, brc_rep); }
  __ubuf__ float* qx_s = tmp_qx + sh_si * 8;
  __ubuf__ float* qy_s = tmp_qy + sh_si * 8;
  __ubuf__ float* qz_s = tmp_qz + sh_si * 8;
  if (gn * m_pad > 4096) {
    gridb_zshift_d2_large(c, qx_s, qy_s, qz_s, gn, base_self, rep_c, rep_st, use_flat4);
  } else {
    gridb_zshift_d2_small(c, qx_s, qy_s, qz_s, gn, base_self, rep_c, rep_st, use_flat4);
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void gridb_zshift_cmp_and_pid(GridRunCtx& c, int32_t base_si,
                                                                               int32_t gn, int32_t m_pad, uint8_t rep_c,
                                                                               bool use_flat4, bool has_more,
                                                                               int32_t* g_pid) {
  __ubuf__ float* d2_base = UBF(46368);
  __ubuf__ uint64_t* ub_mflat = c.ub_mask8[0];
  __ubuf__ uint64_t* ub_sflat = ub_at<uint64_t>(uint64_t(118112));
  if (!use_flat4) {
    for (int32_t q = 0; q < gn; ++q) { va_lt(ub_as<uint8_t>(c.ub_mask8[q]), d2_base + q * m_pad, c.rc_hi, rep_c); }
    sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  } else {
    if (rep_c == 4) {
      va_lt(ub_as<uint8_t>(ub_mflat), d2_base, c.rc_hi, uint8_t(gn * rep_c));
    } else {
      for (int32_t q = 0; q < gn; ++q) { va_lt(ub_as<uint8_t>(ub_mflat + q * 4), d2_base + q * m_pad, c.rc_hi, rep_c); }
    }
    wait_p<PIPE_S, PIPE_V, EVENT_ID1>();
    Alu62::sync_v();
    va_and(ub_as<uint16_t>(ub_mflat), ub_as<uint16_t>(ub_mflat), ub_as<uint16_t>(ub_sflat), uint8_t((gn + 7) >> 3));
    sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
    if (has_more) {
      Alu62::sync_v();
      va_dup(ub_as<uint32_t>(ub_sflat), 0xFFFFFFFFu, 3);
      sig_p<PIPE_V, PIPE_S, EVENT_ID2>();
    }
  }
  int32_t qp = 0;
  if ((base_si & 1) != 0 && gn > 0) {
    g_pid[0] = c.ub_pid[base_si];
    qp = 1;
  }
  const __ubuf__ uint64_t* pid64 = ub_cas<uint64_t>(c.ub_pid + base_si + qp);
  while (qp + 1 < gn) {
    uint64_t w = pid64[0];
    pid64 += 1;
    g_pid[qp] = int32_t(uint32_t(w));
    g_pid[qp + 1] = int32_t(uint32_t(w >> 32));
    qp += 2;
  }
  if (qp < gn) { g_pid[qp] = c.ub_pid[base_si + qp]; }
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void gridb_zshift_record_kc(int32_t q, int32_t kc, uint32_t& fast_mask,
                                                                             uint32_t& slow_mask, uint64_t* kpack) {
  if (kc > 32) {
    slow_mask |= (1u << q);
    return;
  }
  fast_mask |= (1u << q);
  if (q < 8) {
    kpack[0] |= (uint64_t(kc) << (q * 6));
  } else if (q < 16) {
    kpack[1] |= (uint64_t(kc) << ((q - 8) * 6));
  } else {
    kpack[2] |= (uint64_t(kc) << ((q - 16) * 6));
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_zshift_popcnt(GridRunCtx& c, const GridZSegState& z,
                                                                          int32_t base_self, int32_t gn, uint8_t rep_c,
                                                                          bool use_flat4, uint32_t& fast_mask,
                                                                          uint32_t& slow_mask, uint64_t* kpack) {
  fast_mask = 0u;
  slow_mask = 0u;
  kpack[0] = 0ULL;
  kpack[1] = 0ULL;
  kpack[2] = 0ULL;
  if (!use_flat4) {
    for (int32_t q = 0; q < gn; ++q) {
      int32_t kc = 0;
      int32_t sp = base_self + q;
      for (uint8_t r = 0; r < rep_c; ++r) {
        uint64_t mm = c.ub_mask8[q][r] & z.vm[r];
        int32_t base = int32_t(r) * 64;
        if (sp >= base && sp < base + 64) { mm &= ~(1ULL << (sp - base)); }
        c.ub_mask8[q][r] = mm;
        kc += int32_t(popcnt64(mm));
      }
      gridb_zshift_record_kc(q, kc, fast_mask, slow_mask, kpack);
    }
    return;
  }
  __ubuf__ uint64_t* ub_mflat = c.ub_mask8[0];
  for (int32_t q = 0; q < gn; ++q) {
    __ubuf__ uint64_t* mq = ub_mflat + q * 4;
    int32_t kc = int32_t(popcnt64(mq[0]));
    if (rep_c > 1) { kc += int32_t(popcnt64(mq[1])); }
    if (rep_c > 2) { kc += int32_t(popcnt64(mq[2])); }
    if (rep_c == 4) { kc += int32_t(popcnt64(mq[3])); }
    gridb_zshift_record_kc(q, kc, fast_mask, slow_mask, kpack);
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_zshift_push_fast(GridRunCtx& c, uint32_t fast_mask,
                                                                             const uint64_t* kpack,
                                                                             const int32_t* g_pid, int32_t m_al,
                                                                             int32_t m_pad, bool use_flat4) {
  __ubuf__ float* d2_base = UBF(46368);
  __ubuf__ uint64_t* ub_mflat = c.ub_mask8[0];
  if (!use_flat4) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
  uint32_t fm = fast_mask;
  while (fm != 0u) {
    int32_t avail = c.max_qb - c.qb_cnt;
    const int32_t qb0 = c.qb_cnt;
    int32_t pushed = 0;
    Alu62::mc();
    m_set(0ULL, uint64_t(m_al));
    while (fm != 0u && pushed < avail) {
      int32_t q = ctz32(fm);
      fm &= (fm - 1u);
      const int32_t sl_q = qb0 + pushed;
      int32_t kc_q = (q < 8) ? int32_t((kpack[0] >> (q * 6)) & 63ULL)
                             : ((q < 16) ? int32_t((kpack[1] >> ((q - 8) * 6)) & 63ULL)
                                         : int32_t((kpack[2] >> ((q - 16) * 6)) & 63ULL));
      if (kc_q > 0) {
        __ubuf__ uint32_t* mk_q = ub_as<uint32_t>(use_flat4 ? (ub_mflat + q * 4) : c.ub_mask8[q]);
        va_red(ub_as<uint32_t>(c.b32_d2 + sl_q * 32), ub_as<uint32_t>(d2_base + q * m_pad), mk_q, 1, 1, 0, 8, 8);
        va_red(c.b32_id + sl_q * 32, c.ub_cid, mk_q, 1, 1, 0, 8, 8);
      }
      c.qb_orig[sl_q] = g_pid[q];
      c.qb_kcnt[sl_q] = kc_q;
      ++pushed;
    }
    Alu62::sync_v();
    Alu62::mf();
    c.qb_cnt += pushed;
    if (c.qb_cnt == c.max_qb) { gridb_flush_q16c(c); }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_zshift_run(GridRunCtx& c, const GridPencil9State& p,
                                                                       const GridZSegState& z, int32_t m_pad,
                                                                       uint8_t rep_c) {
  const float cz_sh = (z.cz == c.nz - 1) ? -c.mat_l[8] : 0.0f;
  const int32_t g_step = (m_pad <= 256) ? 24 : ((m_pad <= 384) ? 16 : ((m_pad <= 512) ? 12 : 8));
  const bool use_flat4 = (rep_c <= 4);
  if (use_flat4 && z.gi_lo < z.gi_hi) { gridb_zshift_pad_init(c, z, rep_c); }
  for (int32_t g0 = z.gi_lo; g0 < z.gi_hi; g0 += g_step) {
    int32_t gn = z.gi_hi - g0;
    if (gn > g_step) { gn = g_step; }
    int32_t base_si = g0 + p.center_pool_base;
    int32_t base_self = z.center_m0 + (g0 - z.gi_lo);
    gridb_zshift_calc_d2(c, base_si, base_self, gn, m_pad, rep_c, cz_sh, use_flat4);
    int32_t g_pid[24];
    gridb_zshift_cmp_and_pid(c, base_si, gn, m_pad, rep_c, use_flat4, (g0 + g_step < z.gi_hi), g_pid);
    uint32_t fast_mask = 0u;
    uint32_t slow_mask = 0u;
    uint64_t kpack[3];
    gridb_zshift_popcnt(c, z, base_self, gn, rep_c, use_flat4, fast_mask, slow_mask, kpack);
    if (fast_mask != 0u) { gridb_zshift_push_fast(c, fast_mask, kpack, g_pid, z.m_al, m_pad, use_flat4); }
    if (slow_mask != 0u) {
      gridb_slow_flush_call(c, slow_mask, base_si, rep_c, use_flat4 ? (1ULL << 48) : 0ULL, cz_sh, 0.0f, g_pid);
    }
  }
}

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void gridb_copy_box_pair(const GridRunCtx& c, float* dst) {
  for (int t = 0; t < 9; ++t) {
    dst[t] = c.mat_l[t];
    dst[9 + t] = c.inv[t];
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_call_general_path(GridRunCtx& c, const GridPencil9State& p,
                                                                              const GridZSegState& z, uint8_t rep_c) {
  gridb_drain_rt(c);
  gridb_drain_db16n(c);
  uint32_t dbf = gridb_pack_dbf(c);
  uint64_t bnk = (uint64_t(c.b) << 48) | (uint64_t(c.natoms) << 16) | uint64_t(c.k_lim);
  uint64_t pk = uint64_t(uint32_t(z.gi_lo) & 0xFFFFFu) | (uint64_t(uint32_t(z.gi_hi) & 0xFFFFFu) << 20) |
                (uint64_t(uint32_t(z.center_m0) & 0xFFFu) << 40) | (uint64_t(rep_c) << 52) |
                (c.is_diag ? (1ULL << 60) : 0ULL) | (c.batch_in_unit ? (1ULL << 61) : 0ULL);
  float flt_g[23];
  gridb_copy_box_pair(c, flt_g);
  flt_g[18] = c.rc_hi;
  flt_g[19] = c.rc_lo;
  flt_g[20] = c.tie_tol;
  flt_g[21] = c.rc2_h;
  flt_g[22] = c.rc2_l;
  uint64_t u64_g[13] = {bnk,     pk,      uint64_t(int64_t(p.center_pool_base)),
                        z.vm[0], z.vm[1], z.vm[2],
                        z.vm[3], z.vm[4], z.vm[5],
                        z.vm[6], z.vm[7], z.vm[8],
                        z.vm[9]};
  cell_general_path(c.idx, c.dist, c.num, flt_g, u64_g, dbf);
  gridb_unpack_dbf(c, dbf);
}

__aicore__ __attribute__((always_inline)) inline void gridb_call_dense_path(GridRunCtx& c, const GridPencil9State& p,
                                                                            const GridZSegState& z) {
  gridb_drain_rt(c);
  gridb_drain_db16n(c);
  uint32_t dbf = gridb_pack_dbf(c);
  uint64_t bnk = (uint64_t(c.b) << 48) | (uint64_t(c.natoms) << 16) | uint64_t(c.k_lim);
  uint64_t pk1 = (uint64_t(uint32_t(z.gi_lo)) << 32) | uint32_t(z.gi_hi);
  uint64_t pk2 = (uint64_t(uint32_t(p.center_pool_base)) << 32) | (uint64_t(uint32_t(p.np) & 0xFFu) << 24) |
                 (uint64_t(uint32_t(z.ndz) & 0xFFu) << 16) | (uint64_t(uint32_t(z.cz) & 0x3FFFu) << 2) |
                 (z.z_interior ? 2ULL : 0ULL) | (c.is_diag ? 1ULL : 0ULL);
  float flt_d[20];
  gridb_copy_box_pair(c, flt_d);
  flt_d[18] = c.rc2_h;
  flt_d[19] = c.rc2_l;
  int32_t i32_d[21];
  for (int t = 0; t < 9; ++t) {
    i32_d[t] = p.pool_off[t];
    i32_d[9 + t] = p.p_start[t];
  }
  i32_d[18] = z.dcz[0];
  i32_d[19] = z.dcz[1];
  i32_d[20] = z.dcz[2];
  uint64_t u64_d[3] = {bnk, pk1, pk2};
  cell_dense_path(c.idx, c.dist, c.num, flt_d, i32_d, u64_d, dbf);
  gridb_unpack_dbf(c, dbf);
}

__aicore__ __attribute__((always_inline)) inline void gridb_call_pencil_path(GridRunCtx& c, const GridPencil9State& p) {
  gridb_drain_rt(c);
  gridb_drain_db16n(c);
  uint32_t dbf = gridb_pack_dbf(c);
  uint64_t bnk = (uint64_t(c.b) << 48) | (uint64_t(c.natoms) << 16) | uint64_t(c.k_lim);
  uint64_t pk1 = (uint64_t(uint32_t(c.n_al)) << 32) | uint32_t(c.s_tot);
  uint64_t pk2 = (uint64_t(uint32_t(p.center_cid0)) << 32) | (uint64_t(uint32_t(c.ny) & 0xFFFu) << 20) |
                 (uint64_t(uint32_t(c.nz) & 0xFFFu) << 8) | (uint64_t(uint32_t(p.ndx) & 0x7u) << 4) |
                 (uint64_t(uint32_t(p.ndy) & 0x7u) << 1) | (c.is_diag ? 1ULL : 0ULL);
  uint64_t pk_dc = (uint64_t(p.dcx[0] & 0x3FF)) | (uint64_t(p.dcx[1] & 0x3FF) << 10) |
                   (uint64_t(p.dcx[2] & 0x3FF) << 20) | (uint64_t(p.dcy[0] & 0x3FF) << 30) |
                   (uint64_t(p.dcy[1] & 0x3FF) << 40) | (uint64_t(p.dcy[2] & 0x3FF) << 50);
  float flt_e[20];
  gridb_copy_box_pair(c, flt_e);
  flt_e[18] = c.rc2_h;
  flt_e[19] = c.rc2_l;
  uint64_t u64_e[4] = {bnk, pk1, pk2, pk_dc};
  cell_pencil_path(c.idx, c.dist, c.num, c.workspace, flt_e, u64_e, dbf);
  gridb_unpack_dbf(c, dbf);
}

__aicore__ __attribute__((always_inline)) inline void gridb_run_9p_zloop(GridRunCtx& c, const GridPencil9State& p) {
  for (int32_t cz = 0; cz < c.nz;) {
    GridZSegState z;
    if (!gridb_zseg_count(c, p, z, cz)) {
      cz += z.z_span;
      continue;
    }
    bool direct_pool_vred = (c.can_shift_direct && z.z_interior && z.m_tot > 0 && z.m_tot <= 256) || z.bndry_vred;
    bool fits_cand = (z.m_tot <= LimitSpec::kCandCap && z.m_al_est <= LimitSpec::kCandAlign);
    if (direct_pool_vred || fits_cand) {
      gridb_zseg_gather_cands(c, p, z, direct_pool_vred);
      const int32_t m_pad = (z.m_al + 63) & ~63;
      const uint8_t rep_c = uint8_t(m_pad >> 6);
      if (c.can_shift_direct) {
        gridb_zshift_run(c, p, z, m_pad, rep_c);
      } else {
        gridb_call_general_path(c, p, z, rep_c);
      }
    } else {
      gridb_call_dense_path(c, p, z);
    }
    cz += z.z_span;
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_run_pencils(GridRunCtx& c) {
  for (int32_t p_idx = c.p_lo; p_idx < c.p_hi; ++p_idx) {
    if (c.fast192_elig && gridb_try_fast192(c, p_idx)) { continue; }
    GridPencil9State p;
    if (gridb_prepare_9p(c, p_idx, p)) { continue; }
    if (p.use_9p_fast) {
      gridb_run_9p_zloop(c, p);
    } else {
      gridb_call_pencil_path(c, p);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_finish_batch(GridRunCtx& c) {
  if (c.pvm_inflight_slot >= 0) {
    wait_p<PIPE_V, PIPE_S, EVENT_ID1>();
    c.pvm_inflight_slot = -1;
  }
  gridb_drain_rt(c);
  if (c.qb_cnt > 0) {
    gridb_drain_db16n(c);
    uint64_t bnk = (uint64_t(c.b) << 48) | (uint64_t(c.natoms) << 16) | uint64_t(c.k_lim);
    uint64_t fls = gridb_pack_fls(c);
    cell_flush_tail16(c.idx, c.dist, c.num, c.gm_defer, bnk, fls, c.rc_lo, c.qb_ok_db[c.qb_ok_sl]);
    gridb_unpack_fls(c, fls, false);
    c.qb_cnt = 0;
  }
  gridb_wait_db16s(c, 0);
  gridb_wait_db16s(c, 1);
  if (c.gm_def_cnt > 0 || c.ub_def_cnt > 0) {
    uint64_t bnk = (uint64_t(c.b) << 48) | (uint64_t(c.natoms) << 16) | uint64_t(c.k_lim);
    uint64_t dpk = (uint64_t(uint32_t(c.gm_def_cnt)) << 32) | uint32_t(c.ub_def_cnt);
    cell_pass4_drain(c.pbase, c.box, c.idx, c.dist, c.num, c.gm_defer, bnk, dpk, c.r_cut);
  }
}

#endif
}  // namespace pbc_fusion_v62





namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct SpatialGridEngine {
  __aicore__ __attribute__((always_inline)) inline void
  run(__gm__ const float* pos, __gm__ const float* box, __gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num,
      __gm__ uint32_t* workspace, int64_t bsz, int64_t natoms, int64_t k_lim, float r_cut, int32_t n_chunks) {
    GridRunCtx c;
    gridb_init_run(c, pos, box, idx, dist, num, workspace, bsz, natoms, k_lim, r_cut, n_chunks);
    for (int64_t b = 0; b < bsz; ++b) {
      gridb_init_batch_box(c, b);
      gridb_init_batch_tol(c);
      gridb_init_batch_ub(c);
      gridb_partition_pencils(c);
      gridb_init_pencil_loop(c);
      gridb_run_pencils(c);
      gridb_finish_batch(c);
      if (b + 1 < bsz) { sync_cores(); }
    }
    pipe_barrier(PIPE_ALL);
  }
};

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_GRIDB_ZSHIFT_H_
