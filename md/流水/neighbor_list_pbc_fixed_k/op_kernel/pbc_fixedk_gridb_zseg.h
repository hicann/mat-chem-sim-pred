/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDB_ZSEG_H_
#define PBC_FIXEDK_GRIDB_ZSEG_H_

#include "pbc_fixedk_gridb_p9load.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct GridZSegState {
  int32_t cz;
  int32_t z_span;
  bool z_interior;
  int32_t m_tot;
  int32_t m_al_est;
  int32_t seg_lo[9];
  int32_t seg_hi[9];
  int32_t b_lo2[9];
  int32_t b_hi2[9];
  int32_t m_a_tot;
  int32_t m_b_tot;
  int32_t dcz[3];
  int ndz;
  bool bndry_vred;
  int32_t gi_lo;
  int32_t gi_hi;
  int32_t m_al;
  int32_t center_m0;
  uint64_t vm[10];
};

__aicore__ __attribute__((always_inline)) inline void gridb_zseg_count_int_ub(GridRunCtx& c, const GridPencil9State& p,
                                                                              GridZSegState& z) {
  for (int k = 0; k < p.np; ++k) { z.seg_lo[k] = c.ub_pcs[k * c.pcs_stride + z.cz - 1] + p.p_delta_a[k]; }
  for (;;) {
    z.m_tot = 0;
    z.m_al_est = 0;
    for (int k = 0; k < p.np; ++k) {
      int32_t lo = z.seg_lo[k];
      int32_t hi = c.ub_pcs[k * c.pcs_stride + z.cz + z.z_span + 1] + p.p_delta_a[k];
      z.seg_hi[k] = hi;
      if (lo < hi) {
        z.m_tot += (hi - lo);
        z.m_al_est += ((hi + 7) & ~7) - (lo & ~7);
      }
    }
    if (!(z.z_span > 1 && z.m_tot > 256)) { break; }
    --z.z_span;
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_zseg_count_int_l1(GridRunCtx& c, const GridPencil9State& p,
                                                                              GridZSegState& z) {
  for (int k = 0; k < p.np; ++k) { z.seg_lo[k] = c.pcs_l1[k][z.cz - 1] + p.p_delta_a[k]; }
  for (;;) {
    z.m_tot = 0;
    const int32_t zhi = z.cz + z.z_span + 1;
    for (int k = 0; k < p.np; ++k) {
      int32_t lo = z.seg_lo[k];
      int32_t hi = c.pcs_l1[k][zhi] + p.p_delta_a[k];
      z.seg_hi[k] = hi;
      if (lo < hi) { z.m_tot += (hi - lo); }
    }
    if (!(z.z_span > 1 && z.m_tot > 256)) { break; }
    --z.z_span;
  }
  if (z.m_tot > 256) {
    z.m_al_est = 0;
    for (int k = 0; k < p.np; ++k) {
      int32_t lo = z.seg_lo[k];
      int32_t hi = z.seg_hi[k];
      if (lo < hi) { z.m_al_est += ((hi + 7) & ~7) - (lo & ~7); }
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_zseg_count_general(GridRunCtx& c, const GridPencil9State& p,
                                                                               GridZSegState& z, bool add_tot) {
  z.ndz = LatticeOps::periodic_band(z.cz, c.nz, z.dcz);
  z.m_al_est = 0;
  for (int k = 0; k < p.np; ++k) {
    int32_t pd = p.p_delta_a[k];
    for (int az = 0; az < z.ndz; ++az) {
      int32_t zv = z.dcz[az];
      int32_t lo = c.ub_pcs[k * c.pcs_stride + zv] + pd;
      int32_t hi = c.ub_pcs[k * c.pcs_stride + zv + 1] + pd;
      if (lo < hi) {
        if (add_tot) { z.m_tot += (hi - lo); }
        z.m_al_est += ((hi + 7) & ~7) - (lo & ~7);
      }
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_zseg_count_bnd_shift(GridRunCtx& c,
                                                                                 const GridPencil9State& p,
                                                                                 GridZSegState& z) {
  Alu62::mf();
  va_dup(ub_as<int32_t>(c.ub_cx), int32_t(0), 4);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  for (int k = 0; k < p.np; ++k) {
    int32_t pd = p.p_delta_a[k];
    int32_t a0 = 0;
    int32_t a1 = 0;
    int32_t b0 = 0;
    int32_t b1 = 0;
    if (z.cz != 0) {
      a0 = (c.use_pcs_l1 ? c.pcs_l1[k][c.nz - 2] : c.ub_pcs[k * c.pcs_stride + c.nz - 2]) + pd;
      a1 = p.p_end[k] + pd;
      b0 = p.pool_off[k];
      b1 = (c.use_pcs_l1 ? c.pcs_l1[k][1] : c.ub_pcs[k * c.pcs_stride + 1]) + pd;
    } else {
      a0 = p.pool_off[k];
      a1 = (c.use_pcs_l1 ? c.pcs_l1[k][2] : c.ub_pcs[k * c.pcs_stride + 2]) + pd;
      b0 = (c.use_pcs_l1 ? c.pcs_l1[k][c.nz - 1] : c.ub_pcs[k * c.pcs_stride + c.nz - 1]) + pd;
      b1 = p.p_end[k] + pd;
    }
    z.seg_lo[k] = a0;
    z.seg_hi[k] = a1;
    z.b_lo2[k] = b0;
    z.b_hi2[k] = b1;
    if (a1 > a0) { z.m_a_tot += (a1 - a0); }
    if (b1 > b0) { z.m_b_tot += (b1 - b0); }
  }
  z.m_tot = z.m_a_tot + z.m_b_tot;
  int32_t m_a_al_chk = (z.m_a_tot + 7) & ~7;
  z.bndry_vred = (z.m_tot > 0 && (m_a_al_chk + z.m_b_tot) <= 256);
  if (!z.bndry_vred) { gridb_zseg_count_general(c, p, z, false); }
}

__aicore__ __attribute__((always_inline)) inline bool gridb_zseg_count(GridRunCtx& c, const GridPencil9State& p,
                                                                       GridZSegState& z, int32_t cz) {
  z.cz = cz;
  z.z_span = 1;
  z.z_interior = (cz >= 1 && cz <= c.nz - 2);
  if (c.can_shift_direct && z.z_interior) {
    z.z_span = (c.nz - 1 - cz >= p.z_span_cap) ? p.z_span_cap : (c.nz - 1 - cz);
  }
  z.m_tot = 0;
  z.m_al_est = 0;
  z.m_a_tot = 0;
  z.m_b_tot = 0;
  z.ndz = 3;
  z.bndry_vred = false;
  if (z.z_interior) {
    if (!c.use_pcs_l1) {
      gridb_zseg_count_int_ub(c, p, z);
    } else {
      gridb_zseg_count_int_l1(c, p, z);
    }
  } else if (c.can_shift_direct) {
    gridb_zseg_count_bnd_shift(c, p, z);
  } else {
    gridb_zseg_count_general(c, p, z, true);
  }
  z.gi_lo = c.use_pcs_l1 ? c.pcs_l1[p.center_k][cz] : c.ub_pcs[p.center_k * c.pcs_stride + cz];
  z.gi_hi = c.use_pcs_l1 ? c.pcs_l1[p.center_k][cz + z.z_span] : c.ub_pcs[p.center_k * c.pcs_stride + cz + z.z_span];
  if (c.can_shift_direct && !z.z_interior) { wait_p<PIPE_V, PIPE_S, EVENT_ID0>(); }
  return (z.gi_lo < z.gi_hi);
}

__aicore__ __attribute__((always_inline)) inline void gridb_zseg_set_pvm_bits(__ubuf__ uint64_t* ub_pvm, int32_t lo,
                                                                              int32_t hi) {
  const int32_t w0 = lo >> 6;
  const int32_t w1 = (hi - 1) >> 6;
  if (w0 == w1) {
    const int32_t nb = hi - lo;
    ub_pvm[w0] = (nb == 64) ? ~0ULL : (((1ULL << nb) - 1ULL) << (lo & 63));
    return;
  }
  ub_pvm[w0] = (~0ULL << (lo & 63));
  for (int32_t w = w0 + 1; w < w1; ++w) { ub_pvm[w] = ~0ULL; }
  const int32_t rem = hi - (w1 << 6);
  ub_pvm[w1] = (rem == 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ uint64_t* gridb_zseg_acquire_pvm(GridRunCtx& c,
                                                                                           int32_t& ps_cur) {
  if (!c.pvm_pp_ready) { gridb_reset_pvm_pp(c); }
  ps_cur = c.pvm_db;
  if (c.pvm_inflight_slot == ps_cur) {
    wait_p<PIPE_V, PIPE_S, EVENT_ID1>();
    c.pvm_inflight_slot = -1;
  }
  return c.ub_pvm_pp[ps_cur];
}

__aicore__ __attribute__((always_inline)) inline void gridb_zseg_vred_direct(GridRunCtx& c, const GridPencil9State& p,
                                                                             GridZSegState& z) {
  int32_t ps_cur = 0;
  __ubuf__ uint64_t* ub_pvm = gridb_zseg_acquire_pvm(c, ps_cur);
  int32_t max_hi_p = 0;
  int32_t m_tight = 0;
  for (int k = 0; k < p.np; ++k) {
    const int32_t lo = z.seg_lo[k];
    const int32_t hi = z.seg_hi[k];
    if (k == p.center_k) { z.center_m0 = m_tight + ((z.gi_lo + p.center_pool_base) - lo); }
    if (hi > lo) {
      if (hi > max_hi_p) { max_hi_p = hi; }
      m_tight += (hi - lo);
      gridb_zseg_set_pvm_bits(ub_pvm, lo, hi);
    }
  }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mc();
  m_set(0ULL, uint64_t((max_hi_p + 63) & ~63));
  va_red(ub_as<uint32_t>(c.ub_ncx), ub_as<uint32_t>(c.ub_px), ub_as<uint32_t>(ub_pvm), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(c.ub_ncy), ub_as<uint32_t>(c.ub_py), ub_as<uint32_t>(ub_pvm), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(c.ub_ncz), ub_as<uint32_t>(c.ub_pz), ub_as<uint32_t>(ub_pvm), 1, 1, 0, 8, 8);
  va_red(c.ub_cid, ub_as<uint32_t>(c.ub_pid), ub_as<uint32_t>(ub_pvm), 1, 1, 0, 8, 8);
  Alu62::sync_v();
  Alu62::mf();
  va_dup_s(ub_as<int32_t>(ub_pvm), int32_t(0), uint8_t((p.cur_off <= 2048) ? 1 : 2), 1, 1, 8, 0);
  if (c.pvm_inflight_slot >= 0) { wait_p<PIPE_V, PIPE_S, EVENT_ID1>(); }
  sig_p<PIPE_V, PIPE_S, EVENT_ID1>();
  c.pvm_inflight_slot = ps_cur;
  c.pvm_db = ps_cur ^ 1;
  z.m_al = m_tight;
  for (int r = 0; r < 4; ++r) {
    int32_t rem = z.m_al - r * 64;
    z.vm[r] = (rem >= 64) ? ~0ULL : ((rem > 0) ? ((1ULL << rem) - 1ULL) : 0ULL);
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_zseg_gather_cands(GridRunCtx& c, const GridPencil9State& p,
                                                                              GridZSegState& z, bool direct_pool_vred) {
  for (int i = 0; i < 10; ++i) { z.vm[i] = 0ULL; }
  z.m_al = 0;
  z.center_m0 = -1;
  if (direct_pool_vred && !z.bndry_vred) {
    gridb_zseg_vred_direct(c, p, z);
    return;
  }
  if (c.pvm_inflight_slot >= 0) {
    wait_p<PIPE_V, PIPE_S, EVENT_ID1>();
    c.pvm_inflight_slot = -1;
  }
  c.pvm_pp_ready = false;
  if (z.bndry_vred) {
    uint64_t pk1 = uint64_t(uint32_t(p.np)) | (uint64_t(uint32_t(p.center_k)) << 16) |
                   (uint64_t(uint32_t(z.gi_lo + p.center_pool_base)) << 32);
    uint64_t pk2 = uint64_t(uint32_t(z.m_a_tot)) | (uint64_t(uint32_t(z.m_b_tot)) << 16) |
                   (uint64_t(uint32_t(z.cz)) << 32) | (uint64_t(uint32_t(p.cur_off)) << 48);
    uint64_t vmo[4];
    uint64_t rb = cell_compact_bnd(z.seg_lo, z.seg_hi, z.b_lo2, z.b_hi2, pk1, pk2, c.mat_l[8], vmo);
    z.m_al = int32_t(rb >> 32);
    z.center_m0 = int32_t(rb & 0xFFFFFFFFULL);
    for (int i = 0; i < 4; ++i) { z.vm[i] = vmo[i]; }
  } else {
    uint64_t pk1 = uint64_t(uint32_t(p.np)) | (uint64_t(uint32_t(p.center_k)) << 8) |
                   (uint64_t(uint32_t(z.ndz)) << 16) | (c.can_shift_direct ? (1ULL << 24) : 0ULL) |
                   (z.z_interior ? (1ULL << 25) : 0ULL) | (uint64_t(uint32_t(z.gi_lo)) << 32);
    uint64_t pk2 = uint64_t(uint32_t(z.m_tot)) | (uint64_t(uint32_t(z.m_al_est)) << 16) |
                   (uint64_t(uint32_t(z.cz)) << 32) | (uint64_t(uint32_t(c.nz)) << 48);
    uint64_t vmo[10];
    uint64_t rcv = cell_gather_segs(z.seg_lo, z.seg_hi, p.p_delta_a, z.dcz, pk1, pk2, c.mat_l[8], vmo);
    z.m_al = int32_t(rcv >> 32);
    z.center_m0 = int32_t(rcv & 0xFFFFFFFFULL);
    for (int i = 0; i < 10; ++i) { z.vm[i] = vmo[i]; }
  }
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_GRIDB_ZSEG_H_
