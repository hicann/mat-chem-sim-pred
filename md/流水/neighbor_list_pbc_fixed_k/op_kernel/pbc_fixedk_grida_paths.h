/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDA_PATHS_H_
#define PBC_FIXEDK_GRIDA_PATHS_H_

#include "pbc_fixedk_grida_emit.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline int32_t gp_filter_mask(
    const uint64_t* vm_arr, int32_t self_pos, uint8_t rep_c) {
  __ubuf__ uint64_t* ub_m0 = ub_at<uint64_t>(uint64_t(117344));
  int32_t k_cnt = 0;
  for (uint8_t r = 0; r < rep_c; ++r) {
    uint64_t mm = ub_m0[r] & vm_arr[r];
    int32_t base = int32_t(r) * 64;
    if (self_pos >= base && self_pos < base + 64) { mm &= ~(1ULL << (self_pos - base)); }
    ub_m0[r] = mm;
    k_cnt += int32_t(popcnt64(mm));
  }
  return k_cnt;
}

__aicore__ __attribute__((always_inline)) inline bool gp_fast_scan(
    uint8_t rep_c, int32_t sc, int32_t cap1, bool batch_in_unit, float rc_lo, float tie_tol, float* best_d,
    int32_t* best_j, int32_t& cnt) {
  __ubuf__ float* ws_fast = UBF(84512);
  __ubuf__ uint64_t* ub_m0 = ub_at<uint64_t>(uint64_t(117344));
  __ubuf__ uint32_t* ub_cid = UBU(81888);
  __ubuf__ float* d2_v = ws_fast + 1 * sc;
  __ubuf__ float* sx_v = ws_fast + 2 * sc;
  __ubuf__ float* sy_v = ws_fast + 3 * sc;
  __ubuf__ float* sz_v = ws_fast + 4 * sc;
  Alu62::mf();
  va_sqrt(ws_fast, d2_v, rep_c);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  bool risky = false;
  for (uint8_t r = 0; r < rep_c; ++r) {
    int32_t base = int32_t(r) * 64;
    uint64_t mm = ub_m0[r];
    while (mm != 0ULL) {
      int32_t ln = ctz64(mm);
      mm &= (mm - 1ULL);
      int32_t ic = base + ln;
      int32_t jj = int32_t(ub_cid[ic]);
      if (d2_v[ic] >= rc_lo) { risky = true; }
      if (!batch_in_unit && (sx_v[ic] != 0.0f || sy_v[ic] != 0.0f || sz_v[ic] != 0.0f)) { risky = true; }
      TopKOps::push_cand(ws_fast[ic], jj, cap1, best_d, best_j, cnt);
    }
  }
  if (!risky && TopKOps::has_near_tie(best_d, cnt, tie_tol)) { risky = true; }
  return risky;
}

__aicore__ __attribute__((always_inline)) inline void gp_exact_rescan(
    float pix, float piy, float piz, const float* mat, const float* inv, bool is_diag, float rc2_h, float rc2_l,
    int32_t ki, uint8_t rep_c, float* best_d, int32_t* best_j, int32_t& cnt) {
  __ubuf__ uint64_t* ub_m0 = ub_at<uint64_t>(uint64_t(117344));
  __ubuf__ uint32_t* ub_cid = UBU(81888);
  __ubuf__ float* ub_cx = UBF(184864);
  __ubuf__ float* ub_cy = UBF(187744);
  __ubuf__ float* ub_cz = UBF(190624);
  cnt = 0;
  for (uint8_t r = 0; r < rep_c; ++r) {
    int32_t base = int32_t(r) * 64;
    uint64_t mm = ub_m0[r];
    while (mm != 0ULL) {
      int32_t ln = ctz64(mm);
      mm &= (mm - 1ULL);
      int32_t ic = base + ln;
      float ed = 0.0f;
      if (LatticeOps::exact_general_dist(pix, piy, piz, ub_cx[ic], ub_cy[ic], ub_cz[ic], mat, inv, is_diag, rc2_h,
                                         rc2_l, ed)) {
        TopKOps::push_cand(ed, int32_t(ub_cid[ic]), ki, best_d, best_j, cnt);
      }
    }
  }
}

__aicore__ static void cell_general_path(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num,
                                         const float* flt_g, const uint64_t* u64_g, uint32_t& db_flags) {
  const float* mat = flt_g;
  const float* inv = flt_g + 9;
  const float rc_hi = flt_g[18];
  const float rc_lo = flt_g[19];
  const float tie_tol = flt_g[20];
  const float rc2_h = flt_g[21];
  const float rc2_l = flt_g[22];
  const uint64_t bnk = u64_g[0];
  const uint64_t pk_g = u64_g[1];
  const int32_t center_pool_base = int32_t(int64_t(u64_g[2]));
  const uint64_t* vm_arr = u64_g + 3;
  const int32_t ki = int32_t(bnk & 0xFFFFULL);
  const int32_t cap1 = (ki + 1 < LimitSpec::kMaxK + 1) ? (ki + 1) : (LimitSpec::kMaxK + 1);
  const int32_t gi_lo = int32_t(pk_g & 0xFFFFFULL);
  const int32_t gi_hi = int32_t((pk_g >> 20) & 0xFFFFFULL);
  const int32_t center_m0 = int32_t((pk_g >> 40) & 0xFFFULL);
  const uint8_t rep_c = uint8_t((pk_g >> 52) & 0xFFULL);
  const bool is_diag = (((pk_g >> 60) & 1ULL) != 0ULL);
  const bool batch_in_unit = (((pk_g >> 61) & 1ULL) != 0ULL);
  float best_d[LimitSpec::kMaxK + 1];
  int32_t best_j[LimitSpec::kMaxK + 1];
  for (int32_t gi = gi_lo; gi < gi_hi; ++gi) {
    const int32_t si = gi + center_pool_base;
    const int32_t orig_i = UBI(37152)[si];
    float pix = UBF(9504)[si];
    float piy = UBF(18720)[si];
    float piz = UBF(27936)[si];
    sterbenz_eval_1vn(UBF(84512), ub_at<uint64_t>(uint64_t(117344)), pix, piy, piz, UBF(184864), UBF(187744),
                      UBF(190624), UBF(74016), UBF(76640), UBF(79264), mat, inv, is_diag, rc_hi, rep_c, false);
    if (gp_filter_mask(vm_arr, center_m0 + (gi - gi_lo), rep_c) == 0) {
      cell_emit_one(idx, dist, num, bnk, uint64_t(uint32_t(orig_i)) << 32, best_d, best_j, db_flags);
      continue;
    }
    int32_t cnt = 0;
    if (gp_fast_scan(rep_c, int32_t(rep_c) * 64, cap1, batch_in_unit, rc_lo, tie_tol, best_d, best_j, cnt)) {
      gp_exact_rescan(pix, piy, piz, mat, inv, is_diag, rc2_h, rc2_l, ki, rep_c, best_d, best_j, cnt);
    } else if (cnt > ki) {
      cnt = ki;
    }
    cell_emit_one(idx, dist, num, bnk, (uint64_t(uint32_t(orig_i)) << 32) | uint32_t(cnt), best_d, best_j, db_flags);
  }
}

__aicore__ __attribute__((always_inline)) inline void dp_scan_range(
    int32_t lo, int32_t hi, int32_t orig_i, float pix, float piy, float piz, const float* mat, const float* inv,
    bool is_diag, float rc2_h, float rc2_l, int32_t ki, float* best_d, int32_t* best_j, int32_t& cnt) {
  __ubuf__ float* ub_px = UBF(9504);
  __ubuf__ float* ub_py = UBF(18720);
  __ubuf__ float* ub_pz = UBF(27936);
  __ubuf__ int32_t* ub_pid = UBI(37152);
  for (int32_t t = lo; t < hi; ++t) {
    int32_t jj = ub_pid[t];
    if (jj == orig_i) { continue; }
    float ed = 0.0f;
    if (LatticeOps::exact_general_dist(pix, piy, piz, ub_px[t], ub_py[t], ub_pz[t], mat, inv, is_diag, rc2_h, rc2_l,
                                       ed)) {
      TopKOps::push_cand(ed, jj, ki, best_d, best_j, cnt);
    }
  }
}

__aicore__ static void cell_dense_path(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num,
                                       const float* flt_d, const int32_t* i32_d, const uint64_t* u64_d,
                                       uint32_t& db_flags) {
  const float* mat = flt_d;
  const float* inv = flt_d + 9;
  const float rc2_h = flt_d[18];
  const float rc2_l = flt_d[19];
  const int32_t* pool_off = i32_d;
  const int32_t* p_start = i32_d + 9;
  const int32_t* dcz = i32_d + 18;
  const uint64_t bnk = u64_d[0];
  const uint64_t pk_d1 = u64_d[1];
  const uint64_t pk_d2 = u64_d[2];
  const int32_t ki = int32_t(bnk & 0xFFFFULL);
  const int32_t gi_lo = int32_t(pk_d1 >> 32);
  const int32_t gi_hi = int32_t(pk_d1 & 0xFFFFFFFFULL);
  const int32_t center_pool_base = int32_t(pk_d2 >> 32);
  const int32_t np = int32_t((pk_d2 >> 24) & 0xFFULL);
  const int32_t ndz = int32_t((pk_d2 >> 16) & 0xFFULL);
  const int32_t cz = int32_t((pk_d2 >> 2) & 0x3FFFULL);
  const bool z_interior = (((pk_d2 >> 1) & 1ULL) != 0ULL);
  const bool is_diag = ((pk_d2 & 1ULL) != 0ULL);
  __ubuf__ int32_t* ub_pcs = UBI(0);
  float best_d[LimitSpec::kMaxK + 1];
  int32_t best_j[LimitSpec::kMaxK + 1];
  for (int32_t gi = gi_lo; gi < gi_hi; ++gi) {
    const int32_t si = gi + center_pool_base;
    const int32_t orig_i = UBI(37152)[si];
    float pix = UBF(9504)[si];
    float piy = UBF(18720)[si];
    float piz = UBF(27936)[si];
    int32_t cnt = 0;
    for (int k = 0; k < np; ++k) {
      int32_t p_delta = pool_off[k] - p_start[k];
      for (int az = 0; az < ndz; ++az) {
        int32_t z = z_interior ? (cz - 1 + az) : dcz[az];
        int32_t lo = ub_pcs[k * 264 + z] + p_delta;
        int32_t hi = ub_pcs[k * 264 + z + 1] + p_delta;
        dp_scan_range(lo, hi, orig_i, pix, piy, piz, mat, inv, is_diag, rc2_h, rc2_l, ki, best_d, best_j, cnt);
      }
    }
    cell_emit_one(idx, dist, num, bnk, (uint64_t(uint32_t(orig_i)) << 32) | uint32_t(cnt), best_d, best_j, db_flags);
  }
}

struct PencilCtx {
  __gm__ int32_t* gm_cstart;
  __gm__ float* gm_sx;
  __gm__ float* gm_sy;
  __gm__ float* gm_sz;
  __gm__ int32_t* gm_sid;
  const float* mat;
  const float* inv;
  float rc2_h;
  float rc2_l;
  int32_t ki;
  int32_t ny;
  int32_t nz;
  int32_t ndx;
  int32_t ndy;
  bool is_diag;
  int32_t dcx[3];
  int32_t dcy[3];
};

__aicore__ __attribute__((always_inline)) inline void pp_scan_ncell(
    const PencilCtx& ctx, int32_t nc, int32_t orig_i, float pix, float piy, float piz, float* best_d, int32_t* best_j,
    int32_t& cnt) {
  __ubuf__ int32_t* ub_pcs = UBI(0);
  __ubuf__ uint32_t* ub_cid = UBU(81888);
  __ubuf__ float* r_pjx = UBF(84512);
  __ubuf__ float* r_pjy = r_pjx + 128;
  __ubuf__ float* r_pjz = r_pjx + 256;
  Alu62::rd(8u, ctx.gm_cstart + nc, ub_pcs + 8);
  xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  int32_t jlo = ub_pcs[8];
  int32_t jhi = ub_pcs[9];
  for (int32_t j0 = jlo; j0 < jhi; j0 += 128) {
    int32_t jn = (jhi - j0 > 128) ? 128 : (jhi - j0);
    uint32_t jb = uint32_t(jn * 4);
    Alu62::rd(jb, ctx.gm_sx + j0, r_pjx);
    Alu62::rd(jb, ctx.gm_sy + j0, r_pjy);
    Alu62::rd(jb, ctx.gm_sz + j0, r_pjz);
    Alu62::rd(jb, ctx.gm_sid + j0, ub_cid);
    xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    for (int32_t k = 0; k < jn; ++k) {
      int32_t jj = int32_t(ub_cid[k]);
      if (jj == orig_i) { continue; }
      float ed = 0.0f;
      if (LatticeOps::exact_general_dist(pix, piy, piz, r_pjx[k], r_pjy[k], r_pjz[k], ctx.mat, ctx.inv, ctx.is_diag,
                                         ctx.rc2_h, ctx.rc2_l, ed)) {
        TopKOps::push_cand(ed, jj, ctx.ki, best_d, best_j, cnt);
      }
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void pp_process_atom(
    const PencilCtx& ctx, __gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk, int32_t gi,
    const int32_t* dcz, int32_t ndz, uint32_t& db_flags) {
  __ubuf__ float* ub_px = UBF(9504);
  __ubuf__ float* ub_py = UBF(18720);
  __ubuf__ float* ub_pz = UBF(27936);
  __ubuf__ int32_t* ub_pid = UBI(37152);
  Alu62::rd(4u, ctx.gm_sx + gi, ub_px);
  Alu62::rd(4u, ctx.gm_sy + gi, ub_py);
  Alu62::rd(4u, ctx.gm_sz + gi, ub_pz);
  Alu62::rd(4u, ctx.gm_sid + gi, ub_pid);
  xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  float pix = ub_px[0];
  float piy = ub_py[0];
  float piz = ub_pz[0];
  int32_t orig_i = ub_pid[0];
  int32_t cnt = 0;
  float best_d[LimitSpec::kMaxK + 1];
  int32_t best_j[LimitSpec::kMaxK + 1];
  for (int ax = 0; ax < ctx.ndx; ++ax) {
    for (int ay = 0; ay < ctx.ndy; ++ay) {
      for (int az = 0; az < ndz; ++az) {
        int32_t nc = (ctx.dcx[ax] * ctx.ny + ctx.dcy[ay]) * ctx.nz + dcz[az];
        pp_scan_ncell(ctx, nc, orig_i, pix, piy, piz, best_d, best_j, cnt);
      }
    }
  }
  cell_emit_one(idx, dist, num, bnk, (uint64_t(uint32_t(orig_i)) << 32) | uint32_t(cnt), best_d, best_j, db_flags);
}

__aicore__ __attribute__((always_inline)) inline int32_t pp_init_ctx(
    PencilCtx& ctx, __gm__ uint32_t* workspace, const float* flt_e, const uint64_t* u64_e) {
  ctx.mat = flt_e;
  ctx.inv = flt_e + 9;
  ctx.rc2_h = flt_e[18];
  ctx.rc2_l = flt_e[19];
  const uint64_t bnk = u64_e[0];
  const uint64_t pk_e1 = u64_e[1];
  const uint64_t pk_e2 = u64_e[2];
  const uint64_t pk_dc = u64_e[3];
  ctx.dcx[0] = int32_t(pk_dc & 0x3FFULL);
  ctx.dcx[1] = int32_t((pk_dc >> 10) & 0x3FFULL);
  ctx.dcx[2] = int32_t((pk_dc >> 20) & 0x3FFULL);
  ctx.dcy[0] = int32_t((pk_dc >> 30) & 0x3FFULL);
  ctx.dcy[1] = int32_t((pk_dc >> 40) & 0x3FFULL);
  ctx.dcy[2] = int32_t((pk_dc >> 50) & 0x3FFULL);
  ctx.ki = int32_t(bnk & 0xFFFFULL);
  const int32_t n_al = int32_t(pk_e1 >> 32);
  const int32_t s_tot = int32_t(pk_e1 & 0xFFFFFFFFULL);
  ctx.ny = int32_t((pk_e2 >> 20) & 0xFFFULL);
  ctx.nz = int32_t((pk_e2 >> 8) & 0xFFFULL);
  ctx.ndx = int32_t((pk_e2 >> 4) & 0x7ULL);
  ctx.ndy = int32_t((pk_e2 >> 1) & 0x7ULL);
  ctx.is_diag = ((pk_e2 & 1ULL) != 0ULL);
  const int64_t off_cstart = int64_t(s_tot) * 64 + int64_t(n_al) * 5;
  const int64_t off_sx = off_cstart + (LimitSpec::kHashSlots + 32);
  ctx.gm_cstart = reinterpret_cast<__gm__ int32_t*>(workspace + off_cstart);
  ctx.gm_sx = reinterpret_cast<__gm__ float*>(workspace + off_sx);
  ctx.gm_sy = reinterpret_cast<__gm__ float*>(workspace + off_sx + n_al);
  ctx.gm_sz = reinterpret_cast<__gm__ float*>(workspace + off_sx + 2 * n_al);
  ctx.gm_sid = reinterpret_cast<__gm__ int32_t*>(workspace + off_sx + 3 * n_al);
  return int32_t(pk_e2 >> 32);
}

__aicore__ static void cell_pencil_path(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num,
                                        __gm__ uint32_t* workspace, const float* flt_e, const uint64_t* u64_e,
                                        uint32_t& db_flags) {
  PencilCtx ctx;
  const int32_t center_cid0 = pp_init_ctx(ctx, workspace, flt_e, u64_e);
  const uint64_t bnk = u64_e[0];
  __ubuf__ int32_t* ub_pcs = UBI(0);
  for (int32_t cz = 0; cz < ctx.nz; ++cz) {
    Alu62::rd(8u, ctx.gm_cstart + center_cid0 + cz, ub_pcs);
    xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    const int32_t gi_lo = ub_pcs[0];
    const int32_t gi_hi = ub_pcs[1];
    if (gi_lo >= gi_hi) { continue; }
    int32_t dcz[3];
    const int ndz = LatticeOps::periodic_band(cz, ctx.nz, dcz);
    for (int32_t gi = gi_lo; gi < gi_hi; ++gi) {
      pp_process_atom(ctx, idx, dist, num, bnk, gi, dcz, ndz, db_flags);
    }
  }
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_GRIDA_PATHS_H_
