/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDB_P9LOAD_H_
#define PBC_FIXEDK_GRIDB_P9LOAD_H_

#include "pbc_fixedk_gridb_f192b.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct GridPencil9State {
  int32_t pcx;
  int32_t pcy;
  bool xy_interior;
  int32_t dcx[3];
  int32_t dcy[3];
  int ndx;
  int ndy;
  int32_t center_cid0;
  bool use_9p_fast;
  int32_t np;
  int32_t p_start[9];
  int32_t p_end[9];
  int32_t pool_off[9];
  int32_t center_k;
  float p_sx[9];
  float p_sy[9];
  int32_t total_9p;
  int32_t cur_off;
  bool yring_loaded;
  int32_t p_delta_a[9];
  int32_t center_pool_base;
  int32_t z_span_cap;
};

__aicore__ __attribute__((always_inline)) inline void gridb_read_pcs_slot(GridRunCtx& c, int32_t sl, int32_t& ps,
                                                                          int32_t& pe) {
  if (c.use_pcs_l1) {
    const __ubuf__ uint64_t* p64 = ub_cas<uint64_t>(c.ub_pcs + sl * c.pcs_stride);
    for (int32_t u = 0; u < c.pcs_u64_cnt; ++u) {
      uint64_t w = p64[u];
      c.pcs_l1[sl][u * 2 + 0] = int32_t(w);
      c.pcs_l1[sl][u * 2 + 1] = int32_t(w >> 32);
    }
    ps = c.pcs_l1[sl][0];
    pe = c.pcs_l1[sl][c.nz];
  } else {
    ps = c.ub_pcs[sl * c.pcs_stride + 0];
    pe = c.ub_pcs[sl * c.pcs_stride + c.nz];
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_dma_ring_slots(GridRunCtx& c, int32_t sl_beg,
                                                                           int32_t sl_end) {
  for (int32_t sl = sl_beg; sl < sl_end; ++sl) {
    int32_t len = c.ring_pe[sl] - c.ring_ps[sl];
    if (len <= 0) { continue; }
    uint32_t bytes = uint32_t(len * 4);
    int32_t gm_o = c.ring_ps[sl];
    int32_t ub_o = sl * c.ring_stride;
    Alu62::rd(bytes, c.gm_sx + gm_o, c.ub_px + ub_o);
    Alu62::rd(bytes, c.gm_sy + gm_o, c.ub_py + ub_o);
    Alu62::rd(bytes, c.gm_sz + gm_o, c.ub_pz + ub_o);
    Alu62::rd(bytes, c.gm_sid + gm_o, c.ub_pid + ub_o);
  }
  sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void gridb_bias_ring_row(GridRunCtx& c, int32_t yr,
                                                                          const float* sx_ax) {
  for (int ax = 0; ax < 3; ++ax) {
    if (sx_ax[ax] == 0.0f) { continue; }
    int32_t sl = yr * 3 + ax;
    int32_t len = c.ring_pe[sl] - c.ring_ps[sl];
    if (len > 0) {
      uint8_t krep = uint8_t((len + 63) >> 6);
      va_bias(c.ub_px + sl * c.ring_stride, c.ub_px + sl * c.ring_stride, sx_ax[ax], krep);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_yring_finish_state(GridRunCtx& c, GridPencil9State& p,
                                                                               int32_t center_k) {
  p.np = 9;
  p.center_k = center_k;
  p.cur_off = 9 * c.ring_stride;
  for (int sl = 0; sl < 9; ++sl) {
    p.p_start[sl] = c.ring_ps[sl];
    p.p_end[sl] = c.ring_pe[sl];
    p.pool_off[sl] = sl * c.ring_stride;
  }
  p.yring_loaded = true;
}

__aicore__ __attribute__((always_inline)) inline void gridb_yring_load_miss(GridRunCtx& c, GridPencil9State& p,
                                                                            const float* sx_ax) {
  const uint32_t cs_bytes = uint32_t((c.nz + 1) * 4);
  c.ring_yrow[0] = 0;
  c.ring_yrow[1] = 1;
  c.ring_yrow[2] = 2;
  xfer_p<PIPE_V, PIPE_MTE2, EVENT_ID0>();
  xfer_p<PIPE_S, PIPE_MTE2, EVENT_ID0>();
  for (int ay = 0; ay < 3; ++ay) {
    for (int ax = 0; ax < 3; ++ax) {
      int32_t sl = ay * 3 + ax;
      int32_t base_cid = (p.dcx[ax] * c.ny + p.dcy[ay]) * c.nz;
      Alu62::rd(cs_bytes, c.gm_cstart + base_cid, c.ub_pcs + sl * c.pcs_stride);
    }
  }
  xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  int32_t max_plen = 0;
  for (int sl = 0; sl < 9; ++sl) {
    gridb_read_pcs_slot(c, sl, c.ring_ps[sl], c.ring_pe[sl]);
    int32_t ln = c.ring_pe[sl] - c.ring_ps[sl];
    if (ln > max_plen) { max_plen = ln; }
  }
  if (max_plen > 256) {
    c.ring_valid = false;
    return;
  }
  c.ring_stride = (max_plen <= 96) ? 128 : ((max_plen <= 192) ? 192 : 256);
  gridb_dma_ring_slots(c, 0, 9);
  if (p.pcx == 0 || p.pcx == c.nx - 1) {
    Alu62::mf();
    for (int ay = 0; ay < 3; ++ay) { gridb_bias_ring_row(c, ay, sx_ax); }
    Alu62::sync_v();
  }
  c.ring_valid = true;
  c.ring_pcx = p.pcx;
  c.ring_pcy = p.pcy;
  gridb_yring_finish_state(c, p, 4);
}

__aicore__ __attribute__((always_inline)) inline void gridb_yring_load_hit(GridRunCtx& c, GridPencil9State& p,
                                                                           const float* sx_ax) {
  const uint32_t cs_bytes = uint32_t((c.nz + 1) * 4);
  int32_t evict_yr = c.ring_yrow[0];
  c.ring_yrow[0] = c.ring_yrow[1];
  c.ring_yrow[1] = c.ring_yrow[2];
  c.ring_yrow[2] = evict_yr;
  xfer_p<PIPE_V, PIPE_MTE2, EVENT_ID0>();
  xfer_p<PIPE_S, PIPE_MTE2, EVENT_ID0>();
  for (int ax = 0; ax < 3; ++ax) {
    int32_t sl = evict_yr * 3 + ax;
    int32_t base_cid = (p.dcx[ax] * c.ny + p.dcy[2]) * c.nz;
    Alu62::rd(cs_bytes, c.gm_cstart + base_cid, c.ub_pcs + sl * c.pcs_stride);
  }
  xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  bool fits = true;
  for (int ax = 0; ax < 3; ++ax) {
    int32_t sl = evict_yr * 3 + ax;
    gridb_read_pcs_slot(c, sl, c.ring_ps[sl], c.ring_pe[sl]);
    if (c.ring_pe[sl] - c.ring_ps[sl] > c.ring_stride) { fits = false; }
  }
  if (!fits) {
    c.ring_valid = false;
    return;
  }
  gridb_dma_ring_slots(c, evict_yr * 3, evict_yr * 3 + 3);
  if (p.pcx == 0 || p.pcx == c.nx - 1) {
    Alu62::mf();
    gridb_bias_ring_row(c, evict_yr, sx_ax);
    Alu62::sync_v();
  }
  c.ring_pcy = p.pcy;
  gridb_yring_finish_state(c, p, c.ring_yrow[1] * 3 + 1);
}

__aicore__ __attribute__((always_inline)) inline float gridb_axis_shift(bool can_shift, int32_t pc, int32_t dc,
                                                                        int32_t nc, float len) {
  if (!can_shift) { return 0.0f; }
  if (pc == 0 && dc == nc - 1) { return -len; }
  if (pc == nc - 1 && dc != 0) { return -len; }
  return 0.0f;
}

__aicore__ __attribute__((always_inline)) inline bool gridb_load_9p_nonring(GridRunCtx& c, GridPencil9State& p) {
  const uint32_t cs_bytes = uint32_t((c.nz + 1) * 4);
  for (int ax = 0; ax < p.ndx; ++ax) {
    float sx_cur = gridb_axis_shift(c.can_shift_direct, p.pcx, p.dcx[ax], c.nx, c.mat_l[0]);
    for (int ay = 0; ay < p.ndy; ++ay) {
      float sy_cur = gridb_axis_shift(c.can_shift_direct, p.pcy, p.dcy[ay], c.ny, c.mat_l[4]);
      if (p.dcx[ax] == p.pcx && p.dcy[ay] == p.pcy) { p.center_k = p.np; }
      p.p_sx[p.np] = sx_cur;
      p.p_sy[p.np] = sy_cur;
      int32_t base_cid = (p.dcx[ax] * c.ny + p.dcy[ay]) * c.nz;
      Alu62::rd(cs_bytes, c.gm_cstart + base_cid, c.ub_pcs + p.np * c.pcs_stride);
      ++p.np;
    }
  }
  xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  p.cur_off = 0;
  for (int k = 0; k < p.np; ++k) {
    gridb_read_pcs_slot(c, k, p.p_start[k], p.p_end[k]);
    int32_t len = p.p_end[k] - p.p_start[k];
    p.pool_off[k] = p.cur_off;
    p.total_9p += len;
    p.cur_off += c.can_shift_direct ? ((len + 63) & ~63) : ((len + 7) & ~7);
  }
  if (p.p_start[p.center_k] >= p.p_end[p.center_k]) { return true; }
  if (p.total_9p > LimitSpec::kPencilCap || p.cur_off > 2304) { p.use_9p_fast = false; }
  return false;
}

__aicore__ __attribute__((always_inline)) inline void gridb_dma_9p_nonring(GridRunCtx& c, GridPencil9State& p) {
  for (int k = 0; k < p.np; ++k) {
    int32_t len = p.p_end[k] - p.p_start[k];
    if (len == 0) { continue; }
    uint32_t bytes = uint32_t(len * 4);
    int32_t gm_o = p.p_start[k];
    int32_t ub_o = p.pool_off[k];
    Alu62::rd(bytes, c.gm_sx + gm_o, c.ub_px + ub_o);
    Alu62::rd(bytes, c.gm_sy + gm_o, c.ub_py + ub_o);
    Alu62::rd(bytes, c.gm_sz + gm_o, c.ub_pz + ub_o);
    Alu62::rd(bytes, c.gm_sid + gm_o, c.ub_pid + ub_o);
  }
  sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  if (c.can_shift_direct && !p.xy_interior && p.cur_off > 0) {
    Alu62::mf();
    for (int k = 0; k < p.np; ++k) {
      int32_t len = p.p_end[k] - p.p_start[k];
      if (len <= 0) { continue; }
      uint8_t krep = uint8_t((len + 63) >> 6);
      if (p.p_sx[k] != 0.0f) { va_bias(c.ub_px + p.pool_off[k], c.ub_px + p.pool_off[k], p.p_sx[k], krep); }
      if (p.p_sy[k] != 0.0f) { va_bias(c.ub_py + p.pool_off[k], c.ub_py + p.pool_off[k], p.p_sy[k], krep); }
    }
    Alu62::sync_v();
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_try_yring(GridRunCtx& c, GridPencil9State& p) {
  bool y_mid = (p.pcy >= 1 && p.pcy <= c.ny - 2);
  bool yring_ok = (p.use_9p_fast && c.can_shift_direct && c.nx >= 3 && c.ny >= 5 && y_mid);
  if (!yring_ok) {
    c.ring_valid = false;
    return;
  }
  float sx_ax[3];
  for (int ax = 0; ax < 3; ++ax) {
    float sx_cur = 0.0f;
    if (p.pcx == 0 && p.dcx[ax] == c.nx - 1) {
      sx_cur = -c.mat_l[0];
    } else if (p.pcx == c.nx - 1 && p.dcx[ax] != 0) {
      sx_cur = -c.mat_l[0];
    }
    sx_ax[ax] = sx_cur;
  }
  bool is_hit = (c.ring_valid && p.pcx == c.ring_pcx && p.pcy == c.ring_pcy + 1);
  if (!is_hit) {
    gridb_yring_load_miss(c, p, sx_ax);
  } else {
    gridb_yring_load_hit(c, p, sx_ax);
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_reset_pvm_pp(GridRunCtx& c) {
  Alu62::mf();
  va_dup(ub_as<int32_t>(c.ub_pvm_pp[0]), int32_t(0), 4);
  if (c.pvm_inflight_slot >= 0) {
    wait_p<PIPE_V, PIPE_S, EVENT_ID1>();
    c.pvm_inflight_slot = -1;
  }
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  c.pvm_db = 0;
  c.pvm_pp_ready = true;
}

__aicore__ __attribute__((always_inline)) inline void gridb_finalize_9p_pool(GridRunCtx& c, GridPencil9State& p) {
  if (!p.yring_loaded) { gridb_dma_9p_nonring(c, p); }
  int32_t tot9_act = 0;
  for (int k = 0; k < p.np; ++k) {
    p.p_delta_a[k] = p.pool_off[k] - p.p_start[k];
    tot9_act += (p.p_end[k] - p.p_start[k]);
  }
  p.center_pool_base = p.p_delta_a[p.center_k];
  if (c.can_shift_direct && !c.pvm_pp_ready) { gridb_reset_pvm_pp(c); }
  p.z_span_cap = (safe_div_i32(tot9_act + c.nz - 1, c.nz) >= 36) ? 4 : 5;
}

__aicore__ __attribute__((always_inline)) inline bool gridb_prepare_9p(GridRunCtx& c, int32_t p_idx,
                                                                       GridPencil9State& p) {
  p.pcx = safe_div_i32(p_idx, c.ny);
  p.pcy = p_idx - p.pcx * c.ny;
  bool x_in = (p.pcx >= 1 && p.pcx <= c.nx - 2);
  bool y_in = (p.pcy >= 1 && p.pcy <= c.ny - 2);
  p.xy_interior = (c.can_shift_direct && x_in && y_in);
  p.ndx = LatticeOps::periodic_band(p.pcx, c.nx, p.dcx);
  p.ndy = LatticeOps::periodic_band(p.pcy, c.ny, p.dcy);
  p.center_cid0 = p_idx * c.nz;
  p.use_9p_fast = (c.nz <= 256);
  if (!p.use_9p_fast) {
    c.ring_valid = false;
    Alu62::rd(4u, c.gm_cstart + p.center_cid0, c.ub_pcs);
    Alu62::rd(4u, c.gm_cstart + p.center_cid0 + c.nz, c.ub_pcs + 8);
    xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    if (c.ub_pcs[0] >= c.ub_pcs[8]) { return true; }
  }
  p.np = 0;
  p.center_k = 0;
  p.total_9p = 0;
  p.cur_off = 0;
  p.yring_loaded = false;
  gridb_try_yring(c, p);
  if (p.yring_loaded && p.p_start[p.center_k] >= p.p_end[p.center_k]) { return true; }
  if (p.use_9p_fast && !p.yring_loaded && gridb_load_9p_nonring(c, p)) { return true; }
  if (p.use_9p_fast) { gridb_finalize_9p_pool(c, p); }
  return false;
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_GRIDB_P9LOAD_H_
