/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRID_DECLS_H_
#define PBC_FIXEDK_GRID_DECLS_H_

#include "pbc_fixedk_core_eft.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ static bool cell_invert_box();
__aicore__ static void cell_pass1_bucket(__gm__ const float* pbase, __gm__ uint32_t* workspace, uint64_t pk_w,
                                         uint64_t pk_grid, uint64_t pk_off);
__aicore__ static void cell_pass2_csr(__gm__ uint32_t* workspace, uint64_t pk_w, uint64_t pk_nc, uint64_t pk_off);
__aicore__ static void cell_pass4_drain(__gm__ const float* pbase, __gm__ const float* box, __gm__ int32_t* idx,
                                        __gm__ float* dist, __gm__ int32_t* num, __gm__ uint32_t* gm_defer,
                                        uint64_t bnk_cnt, uint64_t def_pack, float r_cut);
__aicore__ static void cell_emit_one(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk,
                                     uint64_t orig_cnt_state, const float* bestD, const int32_t* bestJ,
                                     uint32_t& db_flags);
__aicore__ static void cell_flush_tail16(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num,
                                         __gm__ uint32_t* gm_defer, uint64_t bnk, uint64_t& fl_state, float rc_lo,
                                         const int32_t* qb_ok);
__aicore__ static uint64_t cell_compact_bnd(const int32_t* seg_lo, const int32_t* seg_hi, const int32_t* b_lo2,
                                            const int32_t* b_hi2, uint64_t pk1, uint64_t pk2, float L8,
                                            uint64_t* vm_out);
__aicore__ static uint64_t cell_gather_segs(const int32_t* seg_lo, const int32_t* seg_hi, const int32_t* p_delta_a,
                                            const int32_t* dcz, uint64_t pk1, uint64_t pk2, float L8,
                                            uint64_t* vm_out);
__aicore__ static void cell_slow_flush(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk,
                                       uint64_t pk_sm, const int32_t* g_pid, const float* sh_rc, uint32_t& db_flags);
__aicore__ static void cell_csr_fallback(__gm__ uint32_t* workspace, const int32_t* src_off, const int32_t* src_len,
                                         uint64_t pk_ns, uint64_t pk_c0, int32_t global_base, int32_t M_p);
__aicore__ static void cell_general_path(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num,
                                         const float* flt_g, const uint64_t* u64_g, uint32_t& db_flags);
__aicore__ static void cell_dense_path(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num,
                                       const float* flt_d, const int32_t* i32_d, const uint64_t* u64_d,
                                       uint32_t& db_flags);
__aicore__ static void cell_pencil_path(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num,
                                        __gm__ uint32_t* workspace, const float* flt_e, const uint64_t* u64_e,
                                        uint32_t& db_flags);

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct SlabCrystalCfg {
  __gm__ int32_t* idx;
  __gm__ float* dist;
  int64_t b;
  int64_t N;
  int64_t K;
  int32_t i0;
  int32_t row_lo;
  int32_t row_hi;
  int32_t max_r_cap;
  uint64_t vm0;
  uint64_t vm1;
  const float* L;
  const float* inv_h;
  const float* inv_l;
  float max_f;
  float rc2_h;
  float rc2_l;
  float hg_thresh;
  float rc_hi_eft;
  uint32_t flags;
  int32_t db;
  bool* db_in_flight;
  int32_t* db_prev_pad;
};

__aicore__ static int32_t slab_refine_flags_s(const uint64_t* flg0, const uint64_t* flg1, const int32_t* sp_cnt,
                                              int32_t* ocnt, uint64_t pk_geom, float rc2_h, float rc2_l);
__aicore__ static int32_t slab_crystal_exec(SlabCrystalCfg* cx);
__aicore__ static void slab_general_exec(__gm__ const float* pos, __gm__ const float* box, __gm__ int32_t* idx,
                                         __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk, float r_cut,
                                         bool force_crystal = false, int32_t single_b = -1, int32_t single_lo = 0,
                                         int32_t single_hi = 0);
__aicore__ static __attribute__((always_inline)) inline void slab_eft_ltri_core(const float* L, bool is_diag_l,
                                                                                bool is_ltri_l, bool fast_col,
                                                                                bool exact_prod, float rc2_h,
                                                                                float rc2_l, uint8_t rep);
__aicore__ static void slab_lean_general_path(int32_t Ni, int32_t row_lo, int32_t n_rows, const int32_t* sp_cnt,
                                              uint8_t repS, bool did_wrap, const float* L_lc, bool is_diag_l,
                                              bool is_ltri_l, bool fast_col, bool exact_prod, float rc2_h,
                                              float rc2_l);
__aicore__ static void slab_lean_skew_d2(const float* L_lc, uint8_t repT);
static __aicore__ bool slab_lean_crystal_path(__gm__ const float* pos, __gm__ const float* box, __gm__ int32_t* idx,
                                              __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk, float r_cut,
                                              bool did_wrap = false, float max_f_in = 1.0f, float max_p_in = 100.0f,
                                              bool check_half = false, float half_thr = 0.499f, int32_t single_b = -1,
                                              int32_t single_lo = 0, int32_t single_hi = 0);
__aicore__ static void slab24_wrap_large(const float* L);
__aicore__ static void slab24_half_vec(int32_t row_lo, int32_t nh, const int32_t* hrows, const uint64_t* h_m0,
                                       const uint64_t* h_m1, bool has_ds_f, bool did_wrap, const float* L,
                                       float rc_hi_f32, int32_t* sp_cnt);

__aicore__ __attribute__((always_inline)) inline void slab_ins_sort_dj(__ubuf__ float* sd, __ubuf__ uint32_t* sj,
                                                                       int32_t lo, int32_t hi) {
  for (int32_t a = lo + 1; a < hi; ++a) {
    float kd = sd[a];
    uint32_t kj = sj[a];
    int32_t p = a - 1;
    while (p >= lo && (sd[p] > kd || (sd[p] == kd && sj[p] > kj))) {
      sd[p + 1] = sd[p];
      sj[p + 1] = sj[p];
      --p;
    }
    sd[p + 1] = kd;
    sj[p + 1] = kj;
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t slab_compact_dj(__ubuf__ float* sd, __ubuf__ uint32_t* sj,
                                                                         int32_t c, float inf_val) {
  int32_t w = 0;
  for (int32_t r = 0; r < c; ++r) {
    if (sj[r] != 0xFFFFFFFFu) {
      if (w != r) {
        sd[w] = sd[r];
        sj[w] = sj[r];
      }
      ++w;
    }
  }
  for (int32_t r = w; r < c; ++r) {
    sd[r] = inf_val;
    sj[r] = 0xFFFFFFFFu;
  }
  return w;
}

__aicore__ __attribute__((always_inline)) inline int32_t slab_eval_smode(
    __ubuf__ float* ws_eft, __ubuf__ uint64_t* ub_vmask, __ubuf__ uint64_t* ub_tmask, uint8_t rke) {
  va_gt(ub_as<uint8_t>(ub_vmask), ws_eft, 2.0f, rke);
  va_gt(ub_as<uint8_t>(ub_tmask), ws_eft, 4096.0f, rke);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  uint64_t gt2 = 0ULL;
  uint64_t gt4k = 0ULL;
  for (uint8_t r = 0; r < rke; ++r) {
    gt2 |= ub_vmask[r];
    gt4k |= ub_tmask[r];
  }
  return (gt2 == 0ULL) ? 0 : ((gt4k == 0ULL) ? 1 : 2);
}

#endif
}  // namespace pbc_fusion_v62





namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline float slabb_shift3_col(const float* dph, const float* dpl,
                                                                        const float* inv_h, const float* inv_l,
                                                                        int c) {
  float sh = 0.0f;
  float sl = 0.0f;
  for (int r = 0; r < 3; ++r) {
    float mh = inv_h[r * 3 + c];
    float ml = inv_l[r * 3 + c];
    if (mh == 0.0f && ml == 0.0f) { continue; }
    F64Pair prod = fp_two_prod(dph[r], mh);
    float pl = prod.l + dph[r] * ml + dpl[r] * mh;
    F64Pair sum = fp_two_sum(sh, prod.h);
    sh = sum.h;
    sl += (sum.l + pl);
  }
  return fp_rint(sh + sl);
}

__aicore__ inline void slab_shift3_ds(float px_i, float py_i, float pz_i, float pxl_i, float pyl_i, float pzl_i,
                                      float px_j, float py_j, float pz_j, float pxl_j, float pyl_j, float pzl_j,
                                      bool has_pl, const float* inv_h, const float* inv_l, float& sx, float& sy,
                                      float& sz) {
  F64Pair p0 = fp_two_sum(px_i, -px_j);
  F64Pair p1 = fp_two_sum(py_i, -py_j);
  F64Pair p2 = fp_two_sum(pz_i, -pz_j);
  float dph[3] = {p0.h, p1.h, p2.h};
  float dpl[3] = {p0.l, p1.l, p2.l};
  if (has_pl) {
    dpl[0] += (pxl_i - pxl_j);
    dpl[1] += (pyl_i - pyl_j);
    dpl[2] += (pzl_i - pzl_j);
  }
  sx = slabb_shift3_col(dph, dpl, inv_h, inv_l, 0);
  sy = slabb_shift3_col(dph, dpl, inv_h, inv_l, 1);
  sz = slabb_shift3_col(dph, dpl, inv_h, inv_l, 2);
}

__aicore__ static void slab24_wrap_large(const float* L) {
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* fx = UBF(5248);
  __ubuf__ float* fy = UBF(5824);
  __ubuf__ float* fz = UBF(6400);
  __ubuf__ float* kx = UBF(9280);
  __ubuf__ float* ky = UBF(21632);
  __ubuf__ float* kz = UBF(33984);
  __ubuf__ float* w_tmp = UBF(58688);
  __ubuf__ float* w0 = UBF(71104);
  __ubuf__ float* w1 = UBF(72128);
  __ubuf__ float* w2 = UBF(73152);
  __ubuf__ float* t_a = UBF(74176);
  __ubuf__ float* t_b = UBF(76224);
  __ubuf__ float* t_c = UBF(78272);
  __ubuf__ float* px_l = UBF(192192);
  __ubuf__ float* py_l = UBF(192704);
  __ubuf__ float* pz_l = UBF(193216);
  __ubuf__ float* fx_l = UBF(193728);
  __ubuf__ float* fy_l = UBF(194240);
  __ubuf__ float* fz_l = UBF(194752);
  float inv_h[9];
  float inv_l[9];
  LatticeOps::invert_ds(L, inv_h, inv_l);
  ds_matmul3_v(fx, fx_l, fy, fy_l, fz, fz_l, px, py, pz, inv_h, inv_l, false, w_tmp, 2);
  Alu62::mf();
  v3_add_b(w0, fx, fx_l, w1, fy, fy_l, w2, fz, fz_l, 2);
  v3_rintf_b(kx, w0, ky, w1, kz, w2, 2);
  v3_sub_b(fx, fx, kx, fy, fy, ky, fz, fz, kz, 2);
  knuth_twosum3_v(fx, fx_l, fy, fy_l, fz, fz_l, t_a, t_b, t_c, 2);
  v3_dup_b(px_l, 0.0f, py_l, 0.0f, pz_l, 0.0f, 2);
  float neg_l[9];
  for (int t = 0; t < 9; ++t) { neg_l[t] = -L[t]; }
  ds_matmul3_v(px, px_l, py, py_l, pz, pz_l, kx, ky, kz, neg_l, nullptr, true, w_tmp, 2);
  knuth_twosum3_v(px, px_l, py, py_l, pz, pz_l, t_a, t_b, t_c, 2);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

struct SlabbWrapBufs {
  __ubuf__ float* pp[3];
  __ubuf__ float* ee[3];
  __ubuf__ float* aa[3];
  __ubuf__ float* bb[3];
  __ubuf__ float* cc[3];
  __ubuf__ float* dd[3];
  __ubuf__ float* ph_a[3];
  __ubuf__ float* pl_a[3];
  __ubuf__ float* ks[3];
};

__aicore__ __attribute__((always_inline)) inline void slabb_wrap_init_bufs(SlabbWrapBufs& b) {
  __ubuf__ float* w_tmp = UBF(58688);
  for (int c = 0; c < 3; ++c) {
    b.pp[c] = w_tmp + (0 + c) * 144;
    b.ee[c] = w_tmp + (3 + c) * 144;
    b.aa[c] = w_tmp + (6 + c) * 144;
    b.bb[c] = w_tmp + (9 + c) * 144;
    b.cc[c] = w_tmp + (12 + c) * 144;
    b.dd[c] = w_tmp + (15 + c) * 144;
  }
  b.ph_a[0] = UBF(1792);
  b.ph_a[1] = UBF(2368);
  b.ph_a[2] = UBF(2944);
  b.pl_a[0] = UBF(192192);
  b.pl_a[1] = UBF(192704);
  b.pl_a[2] = UBF(193216);
  b.ks[0] = UBF(9280);
  b.ks[1] = UBF(21632);
  b.ks[2] = UBF(33984);
}

__aicore__ __attribute__((always_inline)) inline void slabb_wrap_ts_head(const SlabbWrapBufs& b, uint32_t act_mask) {
  for (int c = 0; c < 3; ++c) {
    if ((act_mask >> c) & 1u) { Alu62::a3(2, b.ph_a[c], b.pp[c], b.aa[c]); }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if ((act_mask >> c) & 1u) { Alu62::s3(2, b.aa[c], b.ph_a[c], b.bb[c]); }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if ((act_mask >> c) & 1u) {
      Alu62::s3(2, b.aa[c], b.bb[c], b.cc[c]);
      Alu62::s3(2, b.pp[c], b.bb[c], b.dd[c]);
    }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if ((act_mask >> c) & 1u) { Alu62::s3(2, b.ph_a[c], b.cc[c], b.cc[c]); }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if ((act_mask >> c) & 1u) { Alu62::a3(2, b.cc[c], b.dd[c], b.cc[c]); }
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slabb_wrap_ts_tail(const SlabbWrapBufs& b, uint32_t act_mask,
                                                                         bool init_pl) {
  if (init_pl) {
    for (int c = 0; c < 3; ++c) {
      if ((act_mask >> c) & 1u) {
        Alu62::a3(2, b.ee[c], b.cc[c], b.pl_a[c]);
        va_or(ub_as<uint16_t>(b.ph_a[c]), ub_as<uint16_t>(b.aa[c]), ub_as<uint16_t>(b.aa[c]), 2);
      }
    }
    Alu62::sync_v();
    return;
  }
  for (int c = 0; c < 3; ++c) {
    if ((act_mask >> c) & 1u) { Alu62::a3(2, b.cc[c], b.ee[c], b.cc[c]); }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if ((act_mask >> c) & 1u) {
      Alu62::a3(2, b.pl_a[c], b.cc[c], b.pl_a[c]);
      va_or(ub_as<uint16_t>(b.ph_a[c]), ub_as<uint16_t>(b.aa[c]), ub_as<uint16_t>(b.aa[c]), 2);
    }
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slabb_wrap_finish_wave(const SlabbWrapBufs& b,
                                                                             uint32_t act_mask) {
  if (act_mask == 0u) { return; }
  Alu62::sync_v();
  slabb_wrap_ts_head(b, act_mask);
  slabb_wrap_ts_tail(b, act_mask, false);
}

__aicore__ __attribute__((always_inline)) inline void slabb_wrap_diag_ltri(const SlabbWrapBufs& b, const float* L,
                                                                           const float* lh, const float* ll,
                                                                           bool is_ltri) {
  for (int c = 0; c < 3; ++c) {
    Alu62::sc(2, lh[c * 4], b.ks[c], b.pp[c]);
    Alu62::sc(2, ll[c * 4], b.ks[c], b.ee[c]);
  }
  Alu62::sync_v();
  slabb_wrap_ts_head(b, 7u);
  slabb_wrap_ts_tail(b, 7u, true);
  if (!is_ltri) { return; }
  const int w_r[2][2] = {{1, 2}, {2, -1}};
  const int w_c[2][2] = {{0, 1}, {0, -1}};
#pragma nounroll
  for (int wv = 0; wv < 2; ++wv) {
    int nr = (wv == 0) ? 2 : 1;
    uint32_t act_mask = 0u;
    for (int i = 0; i < nr; ++i) {
      int r = w_r[wv][i];
      int c = w_c[wv][i];
      if (L[r * 3 + c] != 0.0f) {
        act_mask |= (1u << c);
        Alu62::sc(2, lh[r * 3 + c], b.ks[r], b.pp[c]);
        Alu62::sc(2, ll[r * 3 + c], b.ks[r], b.ee[c]);
      }
    }
    slabb_wrap_finish_wave(b, act_mask);
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_wrap_general(const SlabbWrapBufs& b, const float* L,
                                                                         const float* lh, const float* ll) {
  v3_dup_b(b.pl_a[0], 0.0f, b.pl_a[1], 0.0f, b.pl_a[2], 0.0f, 2);
#pragma nounroll
  for (int r = 0; r < 3; ++r) {
    uint32_t act_mask = 0u;
    for (int c = 0; c < 3; ++c) {
      if (L[r * 3 + c] != 0.0f) {
        act_mask |= (1u << c);
        Alu62::sc(2, lh[r * 3 + c], b.ks[r], b.pp[c]);
        Alu62::sc(2, ll[r * 3 + c], b.ks[r], b.ee[c]);
      }
    }
    slabb_wrap_finish_wave(b, act_mask);
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_wrap_renorm(const SlabbWrapBufs& b) {
  __ubuf__ float* px = b.ph_a[0];
  __ubuf__ float* py = b.ph_a[1];
  __ubuf__ float* pz = b.ph_a[2];
  __ubuf__ float* px_l = b.pl_a[0];
  __ubuf__ float* py_l = b.pl_a[1];
  __ubuf__ float* pz_l = b.pl_a[2];
  __ubuf__ float* t_a = UBF(74176);
  __ubuf__ float* t_b = UBF(76224);
  __ubuf__ float* t_c = UBF(78272);
  v3_add_b(t_a, px, px_l, t_b, py, py_l, t_c, pz, pz_l, 2);
  v3_sub_b(b.pp[0], t_a, px, b.pp[1], t_b, py, b.pp[2], t_c, pz, 2);
  v3_sub(b.ee[0], t_a, b.pp[0], b.dd[0], px_l, b.pp[0], b.ee[1], t_b, b.pp[1], 2);
  v3_sub_b(b.dd[1], py_l, b.pp[1], b.ee[2], t_c, b.pp[2], b.dd[2], pz_l, b.pp[2], 2);
  v3_sub_b(b.ee[0], px, b.ee[0], b.ee[1], py, b.ee[1], b.ee[2], pz, b.ee[2], 2);
  Alu62::a3(2, b.ee[0], b.dd[0], px_l);
  va_or(ub_as<uint16_t>(px), ub_as<uint16_t>(t_a), ub_as<uint16_t>(t_a), 2);
  Alu62::a3(2, b.ee[1], b.dd[1], py_l);
  va_or(ub_as<uint16_t>(py), ub_as<uint16_t>(t_b), ub_as<uint16_t>(t_b), 2);
  Alu62::a3(2, b.ee[2], b.dd[2], pz_l);
  va_or_b(ub_as<uint16_t>(pz), ub_as<uint16_t>(t_c), ub_as<uint16_t>(t_c), 2);
}

__aicore__ __attribute__((always_inline)) inline void slabb_wrap_refrac(const float* inv, bool is_diag, bool is_ltri) {
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* fx = UBF(5248);
  __ubuf__ float* fy = UBF(5824);
  __ubuf__ float* fz = UBF(6400);
  if (is_diag) {
    v3_scale(fx, px, inv[0], fy, py, inv[4], fz, pz, inv[8], 2);
  } else if (is_ltri) {
    v3_scale_b(fx, px, inv[0], fy, py, inv[4], fz, pz, inv[8], 2);
    if (inv[3] != 0.0f) { va_axpy(fx, py, inv[3], 2); }
    if (inv[7] != 0.0f) { va_axpy(fy, pz, inv[7], 2); }
    if (inv[3] != 0.0f || inv[7] != 0.0f) { Alu62::sync_v(); }
    if (inv[6] != 0.0f) { va_axpy(fx, pz, inv[6], 2); }
  } else {
    v3_scale_b(fx, px, inv[0], fy, px, inv[1], fz, px, inv[2], 2);
    if (inv[3] != 0.0f) { va_axpy(fx, py, inv[3], 2); }
    if (inv[4] != 0.0f) { va_axpy(fy, py, inv[4], 2); }
    if (inv[5] != 0.0f) { va_axpy(fz, py, inv[5], 2); }
    Alu62::sync_v();
    if (inv[6] != 0.0f) { va_axpy(fx, pz, inv[6], 2); }
    if (inv[7] != 0.0f) { va_axpy(fy, pz, inv[7], 2); }
    if (inv[8] != 0.0f) { va_axpy(fz, pz, inv[8], 2); }
  }
  Alu62::sync_v();
}

__aicore__ static bool slab24_wrap_pos(const float* L, float* inv, float max_f) {
  if (max_f > 4095.0f) {
    slab24_wrap_large(L);
    return true;
  }
  SlabbWrapBufs bufs;
  slabb_wrap_init_bufs(bufs);
  Alu62::mf();
  v3_rintf(bufs.ks[0], UBF(5248), bufs.ks[1], UBF(5824), bufs.ks[2], UBF(6400), 2);
  float lh[9];
  float ll[9];
  for (int t = 0; t < 9; ++t) {
    F64Pair p = fp_split(-L[t]);
    lh[t] = p.h;
    ll[t] = p.l;
  }
  const bool upper_z = (L[1] == 0.0f && L[2] == 0.0f && L[5] == 0.0f);
  const bool lower_z = (L[3] == 0.0f && L[6] == 0.0f && L[7] == 0.0f);
  const bool is_diag = (upper_z && lower_z);
  const bool is_ltri = (!is_diag && upper_z);
  Alu62::sync_v();
  if (is_diag || is_ltri) {
    slabb_wrap_diag_ltri(bufs, L, lh, ll, is_ltri);
  } else {
    slabb_wrap_general(bufs, L, lh, ll);
  }
  slabb_wrap_renorm(bufs);
  slabb_wrap_refrac(inv, is_diag, is_ltri);
  return false;
}

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_GRID_DECLS_H_
