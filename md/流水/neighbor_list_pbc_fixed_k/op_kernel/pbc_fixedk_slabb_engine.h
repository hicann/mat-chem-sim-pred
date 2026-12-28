/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABB_ENGINE_H_
#define PBC_FIXEDK_SLABB_ENGINE_H_

#include "pbc_fixedk_slabb_lean.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline bool slabb_partition_work(int32_t bid, int32_t bnum, int32_t Bi,
                                                                           int32_t Ni, int32_t& g_lo_all,
                                                                           int32_t& g_hi_all, int32_t& b_lo_all,
                                                                           int32_t& b_hi_all) {
  int32_t g_a = bnum;
  int32_t g_b = Bi;
  while (g_b != 0) {
    int32_t t = safe_mod_i32(g_a, g_b);
    g_a = g_b;
    g_b = t;
  }
  const int32_t w_grp = safe_div_i32(bnum, g_a);
  const int32_t b_grp = safe_div_i32(Bi, g_a);
  const int32_t grp_id = safe_div_i32(bid, w_grp);
  const int32_t lw = bid - grp_id * w_grp;
  const int32_t grp_rows = b_grp * Ni;
  const int32_t base_r = safe_div_i32(grp_rows, w_grp);
  const int32_t rem_r = grp_rows - base_r * w_grp;
  const int32_t grp_off = grp_id * grp_rows;
  g_lo_all = grp_off + ((lw < rem_r) ? (lw * (base_r + 1)) : (rem_r * (base_r + 1) + (lw - rem_r) * base_r));
  g_hi_all = g_lo_all + ((lw < rem_r) ? (base_r + 1) : base_r);
  if (g_hi_all <= g_lo_all) { return false; }
  b_lo_all = safe_div_i32(g_lo_all, Ni);
  b_hi_all = safe_div_i32(g_hi_all - 1, Ni);
  return true;
}

__aicore__ __attribute__((always_inline)) inline void slabb_write_mask_tables() {
  __ubuf__ uint64_t* m3x = ub_at<uint64_t>(uint64_t(186944));
  __ubuf__ uint64_t* m3y = ub_at<uint64_t>(uint64_t(187008));
  __ubuf__ uint64_t* m3z = ub_at<uint64_t>(uint64_t(187072));
  const uint64_t m0 = 0x9249249249249249ULL;
  const uint64_t m1 = 0x2492492492492492ULL;
  const uint64_t m2 = 0x4924924924924924ULL;
  for (int32_t r = 0; r < 6; r += 3) {
    m3x[r + 0] = m0;
    m3x[r + 1] = m2;
    m3x[r + 2] = m1;
    m3y[r + 0] = m1;
    m3y[r + 1] = m0;
    m3y[r + 2] = m2;
    m3z[r + 0] = m2;
    m3z[r + 1] = m1;
    m3z[r + 2] = m0;
  }
  __ubuf__ uint64_t* idx_b64 = ub_as<uint64_t>(UBF(108224));
  idx_b64[0] = 0x0000000100000000ULL;
  idx_b64[1] = 0x0000000300000002ULL;
  idx_b64[2] = 0x0000000500000004ULL;
  idx_b64[3] = 0x0000000700000006ULL;
  __ubuf__ uint64_t* idx_s64 = ub_as<uint64_t>(UBF(108224) + 16);
  for (uint64_t k = 0; k < 8; ++k) {
    uint64_t lo = k * 16ULL;
    idx_s64[k] = lo | ((lo + 8ULL) << 32);
  }
  __ubuf__ uint64_t* ub_msh1_p = ub_at<uint64_t>(uint64_t(187136));
  ub_msh1_p[0] = ~1ULL;
  for (int32_t w = 1; w < 24; ++w) { ub_msh1_p[w] = ~0ULL; }
}

__aicore__ __attribute__((always_inline)) inline void slabb_load_deinterleave(__gm__ const float* pos,
                                                                              __gm__ const float* box, int64_t b,
                                                                              int64_t N, int32_t Ni) {
  Alu62::rd(36u, box + b * 9, UBF(1536));
  gm_read_a(UBF(0), pos + b * N * 3, uint32_t(Ni * 12));
  sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  slabb_write_mask_tables();
  sig_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  wait_p<PIPE_S, PIPE_V, EVENT_ID0>();
  va_brcb(ub_as<uint32_t>(UBF(114432)), ub_as<uint32_t>(UBF(108224) + 16), 1, 8, 2);
  Alu62::sync_v();
  va_add_s(ub_as<int32_t>(UBU(8704)), ub_as<int32_t>(UBF(108224)), ub_as<int32_t>(UBF(114432)), 2, 1, 0, 1, 8, 0, 8);
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  Alu62::mc();
  m_set(0ULL, uint64_t(Ni * 3));
  va_red(ub_as<uint32_t>(UBF(1792)), ub_as<uint32_t>(UBF(0)), UBU(186944), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(UBF(2368)), ub_as<uint32_t>(UBF(0)), UBU(187008), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(UBF(2944)), ub_as<uint32_t>(UBF(0)), UBU(187072), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
}

struct SlabbBoxInfo {
  float L[9];
  float inv[9];
  bool is_diag;
  bool is_ltri;
  bool q16_l;
  float max_L;
  float det_abs;
};

__aicore__ __attribute__((always_inline)) inline void slabb_invert_general(const float* L, float* inv, float& det) {
  float c0 = L[4] * L[8] - L[5] * L[7];
  float c1 = L[2] * L[7] - L[1] * L[8];
  float c2 = L[1] * L[5] - L[2] * L[4];
  float c3 = L[5] * L[6] - L[3] * L[8];
  float c4 = L[0] * L[8] - L[2] * L[6];
  float c5 = L[2] * L[3] - L[0] * L[5];
  float c6 = L[3] * L[7] - L[4] * L[6];
  float c7 = L[1] * L[6] - L[0] * L[7];
  float c8 = L[0] * L[4] - L[1] * L[3];
  det = L[0] * c0 + L[1] * c3 + L[2] * c6;
  float idet = safe_rcp_f32(det);
  inv[0] = c0 * idet;
  inv[1] = c1 * idet;
  inv[2] = c2 * idet;
  inv[3] = c3 * idet;
  inv[4] = c4 * idet;
  inv[5] = c5 * idet;
  inv[6] = c6 * idet;
  inv[7] = c7 * idet;
  inv[8] = c8 * idet;
}

__aicore__ __attribute__((always_inline)) inline void slabb_scan_box_props(SlabbBoxInfo& bi) {
  __ubuf__ float* ub_box = UBF(1536);
  bi.max_L = 0.0f;
  bi.q16_l = true;
  for (int t = 0; t < 9; ++t) {
    bi.L[t] = ub_box[t];
    bi.inv[t] = 0.0f;
    float a = (bi.L[t] < 0.0f) ? -bi.L[t] : bi.L[t];
    if (a > bi.max_L) { bi.max_L = a; }
    if (a != 0.0f && (a > 256.0f || (a * 16.0f) != fp_rint(a * 16.0f))) { bi.q16_l = false; }
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_invert_box(SlabbBoxInfo& bi) {
  slabb_scan_box_props(bi);
  const bool upper_z = (bi.L[1] == 0.0f && bi.L[2] == 0.0f && bi.L[5] == 0.0f);
  const bool lower_z = (bi.L[3] == 0.0f && bi.L[6] == 0.0f && bi.L[7] == 0.0f);
  const bool diag_nz = (bi.L[0] != 0.0f && bi.L[4] != 0.0f && bi.L[8] != 0.0f);
  bi.is_diag = (upper_z && lower_z);
  bi.is_ltri = (!bi.is_diag && upper_z && diag_nz);
  if (bi.is_diag || bi.is_ltri) {
    bi.det_abs = bi.L[0] * bi.L[4] * bi.L[8];
    bi.inv[0] = safe_rcp_f32(bi.L[0]);
    bi.inv[4] = safe_rcp_f32(bi.L[4]);
    bi.inv[8] = safe_rcp_f32(bi.L[8]);
    if (bi.is_ltri) {
      bi.inv[3] = -bi.L[3] * bi.inv[0] * bi.inv[4];
      bi.inv[7] = -bi.L[7] * bi.inv[4] * bi.inv[8];
      bi.inv[6] = -(bi.L[6] * bi.inv[0] + bi.L[7] * bi.inv[3]) * bi.inv[8];
    }
  } else {
    slabb_invert_general(bi.L, bi.inv, bi.det_abs);
  }
  if (bi.det_abs < 0.0f) { bi.det_abs = -bi.det_abs; }
}

__aicore__ __attribute__((always_inline)) inline void slabb_frac_matmul_gen(const SlabbBoxInfo& bi) {
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* fx = UBF(5248);
  __ubuf__ float* fy = UBF(5824);
  __ubuf__ float* fz = UBF(6400);
  v3_scale_b(fx, px, bi.inv[0], fy, px, bi.inv[1], fz, px, bi.inv[2], 2);
  if (bi.inv[3] != 0.0f) { va_axpy(fx, py, bi.inv[3], 2); }
  if (bi.inv[4] != 0.0f) { va_axpy(fy, py, bi.inv[4], 2); }
  if (bi.inv[5] != 0.0f) { va_axpy(fz, py, bi.inv[5], 2); }
  Alu62::sync_v();
  if (bi.inv[6] != 0.0f) { va_axpy(fx, pz, bi.inv[6], 2); }
  if (bi.inv[7] != 0.0f) { va_axpy(fy, pz, bi.inv[7], 2); }
  if (bi.inv[8] != 0.0f) { va_axpy(fz, pz, bi.inv[8], 2); }
  Alu62::sync_v();
  Alu62::mx3(2, UBF(58688), UBF(71040), UBF(58688));
  v3_abs(UBF(9280), fx, UBF(21632), fy, UBF(33984), fz, 2);
}

__aicore__ __attribute__((always_inline)) inline void slabb_frac_matmul(const SlabbBoxInfo& bi, uint64_t vm0,
                                                                        uint64_t vm1) {
  __ubuf__ float* ub_pos = UBF(0);
  float ax0 = ub_pos[0];
  float ay0 = ub_pos[1];
  float az0 = ub_pos[2];
  float aax = (ax0 < 0.0f) ? -ax0 : ax0;
  float aay = (ay0 < 0.0f) ? -ay0 : ay0;
  float aaz = (az0 < 0.0f) ? -az0 : az0;
  if (__builtin_expect(aax > 32.0f || aay > 32.0f || aaz > 32.0f, 0)) {
    slab_shift_pos(ax0, ay0, az0, aax, aay, aaz, vm0, vm1);
  }
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* fx = UBF(5248);
  __ubuf__ float* fy = UBF(5824);
  __ubuf__ float* fz = UBF(6400);
  v3_abs(UBF(58688), px, UBF(71040), py, UBF(83392), pz, 2);
  if (bi.is_diag) {
    v3_scale_b(fx, px, bi.inv[0], fy, py, bi.inv[4], fz, pz, bi.inv[8], 2);
    Alu62::mx3(2, UBF(58688), UBF(71040), UBF(58688));
    v3_abs(UBF(9280), fx, UBF(21632), fy, UBF(33984), fz, 2);
  } else if (bi.is_ltri) {
    v3_scale_b(fx, px, bi.inv[0], fy, py, bi.inv[4], fz, pz, bi.inv[8], 2);
    Alu62::mx3(2, UBF(58688), UBF(71040), UBF(58688));
    if (bi.inv[3] != 0.0f) { va_axpy(fx, py, bi.inv[3], 2); }
    if (bi.inv[7] != 0.0f) { va_axpy(fy, pz, bi.inv[7], 2); }
    va_abs_b(UBF(33984), fz, 2);
    Alu62::mx3(2, UBF(58688), UBF(83392), UBF(58688));
    if (bi.inv[6] != 0.0f) { va_axpy(fx, pz, bi.inv[6], 2); }
    va_abs_b(UBF(21632), fy, 2);
    va_abs(UBF(9280), fx, 2);
    Alu62::mx3(2, UBF(21632), UBF(33984), UBF(21632));
  } else {
    slabb_frac_matmul_gen(bi);
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slabb_reduce_bounds(bool is_ltri, bool can_pre_lean,
                                                                          int32_t w_row_lo, int32_t w_row_hi,
                                                                          uint64_t vm0, uint64_t vm1, float& max_p,
                                                                          float& max_f) {
  __ubuf__ float* ub_red = UBF(180288);
  if (!is_ltri) {
    Alu62::mx3(2, UBF(58688), UBF(83392), UBF(58688));
    va_max_b(UBF(9280), UBF(9280), UBF(21632), 2);
    va_max_b(UBF(9280), UBF(9280), UBF(33984), 2);
  } else {
    va_max_b(UBF(9280), UBF(9280), UBF(21632), 2);
  }
  Alu62::mn();
  Alu62::ms(vm0, 0ULL);
  va_cmax<Order_t::VALUE_INDEX>(ub_red + 0, UBF(58688), 1, 1, 1, 8);
  if (vm1 != 0ULL) {
    Alu62::ms(vm1, 0ULL);
    va_cmax<Order_t::VALUE_INDEX>(ub_red + 8, UBF(58688) + 64, 1, 1, 1, 8);
  }
  Alu62::ms(vm0, 0ULL);
  va_cmax<Order_t::VALUE_INDEX>(ub_red + 16, UBF(9280), 1, 1, 1, 8);
  if (vm1 != 0ULL) {
    Alu62::ms(vm1, 0ULL);
    va_cmax<Order_t::VALUE_INDEX>(ub_red + 24, UBF(9280) + 64, 1, 1, 1, 8);
  }
  Alu62::mf();
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  if (can_pre_lean) {
    const uint8_t init_nr = uint8_t(((w_row_hi - w_row_lo) > 24) ? 24 : (w_row_hi - w_row_lo));
    v3_dup(UBU(185024), 0x7F800000u, UBF(195264), -1e38f, UBI(195392), int32_t(-1), 1);
    va_dup(UBU(4800), uint32_t(384u * 4u), 1);
    va_dup(UBI(159936), int32_t(-1), init_nr);
    va_dup(UBU(172224), 0x7F800000u, init_nr);
    Alu62::mn();
    Alu62::ms(~0ULL, ~0ULL);
    va_shl(UBH(3520), ub_as<uint16_t>(UBU(8704)), uint16_t(2), 2);
    Alu62::mf();
  }
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
  max_p = (vm1 != 0ULL && ub_red[8] > ub_red[0]) ? ub_red[8] : ub_red[0];
  max_f = (vm1 != 0ULL && ub_red[24] > ub_red[16]) ? ub_red[24] : ub_red[16];
}

struct SlabbHalfMeta {
  float c0n2;
  float c1n2;
  float c2n2;
  float max_cn2;
  uint32_t need_hmask;
  bool need_h0;
  bool need_h1;
  bool need_h2;
  bool need_half;
};

__aicore__ __attribute__((always_inline)) inline void slabb_calc_half_meta(const SlabbBoxInfo& bi, float r_cut,
                                                                           SlabbHalfMeta& hm) {
  const float rc2 = r_cut * r_cut;
  hm.c0n2 = bi.inv[0] * bi.inv[0] + bi.inv[3] * bi.inv[3] + bi.inv[6] * bi.inv[6];
  hm.c1n2 = bi.inv[1] * bi.inv[1] + bi.inv[4] * bi.inv[4] + bi.inv[7] * bi.inv[7];
  hm.c2n2 = bi.inv[2] * bi.inv[2] + bi.inv[5] * bi.inv[5] + bi.inv[8] * bi.inv[8];
  hm.max_cn2 = (hm.c0n2 > hm.c1n2) ? hm.c0n2 : hm.c1n2;
  if (hm.c2n2 > hm.max_cn2) { hm.max_cn2 = hm.c2n2; }
  hm.need_h0 = (rc2 * hm.c0n2 >= 0.235f);
  hm.need_h1 = (rc2 * hm.c1n2 >= 0.235f);
  hm.need_h2 = (rc2 * hm.c2n2 >= 0.235f);
  hm.need_hmask = (hm.need_h0 ? 1u : 0u) | (hm.need_h1 ? 2u : 0u) | (hm.need_h2 ? 4u : 0u);
  hm.need_half = (hm.need_hmask != 0u);
}

__aicore__ __attribute__((always_inline)) inline void slabb_run_one_batch(__gm__ const float* pos,
                                                                          __gm__ const float* box, __gm__ int32_t* idx,
                                                                          __gm__ float* dist, __gm__ int32_t* num,
                                                                          uint64_t bnk, float r_cut, int32_t my_b,
                                                                          int32_t w_row_lo, int32_t w_row_hi) {
  const int64_t N = int64_t((bnk >> 16) & 0xFFFFULL);
  const int64_t K = int64_t(bnk & 0xFFFFULL);
  const int32_t Ni = int32_t(N);
  const int32_t Ki = int32_t(K);
  const int64_t b = int64_t(my_b);
  slabb_load_deinterleave(pos, box, b, N, Ni);
  SlabbBoxInfo bi;
  slabb_invert_box(bi);
  SlabbHalfMeta hm;
  slabb_calc_half_meta(bi, r_cut, hm);
  const bool lean_density_ok = (4.18879f * r_cut * r_cut * r_cut * static_cast<float>(Ni) <= 50.0f * bi.det_abs);
  const uint64_t vm0 = (Ni >= 64) ? ~0ULL : ((1ULL << Ni) - 1ULL);
  const uint64_t vm1 = (Ni <= 64) ? 0ULL : ((Ni >= 128) ? ~0ULL : ((1ULL << (Ni - 64)) - 1ULL));
  const bool can_pre_lean = (lean_density_ok && (!hm.need_half || bi.is_diag));
  slabb_frac_matmul(bi, vm0, vm1);
  float max_p = 0.0f;
  float max_f = 0.0f;
  slabb_reduce_bounds(bi.is_ltri, can_pre_lean, w_row_lo, w_row_hi, vm0, vm1, max_p, max_f);
  bool tried_lean = false;
  if (can_pre_lean && max_f <= 512.0f && (max_p * max_p * hm.max_cn2) <= 1.0e6f) {
    tried_lean = true;
    if (slabb_lean_run_batch(idx, dist, num, b, N, K, w_row_lo, w_row_hi, vm0, vm1, bi.L, bi.is_diag, bi.q16_l,
                             bi.max_L, max_f, max_p, r_cut)) {
      return;
    }
  }
  if (Ki != 64) {
    slab_general_exec(pos, box, idx, dist, num, bnk, r_cut, false, my_b, w_row_lo, w_row_hi);
    return;
  }
  slab24_fast_exec(pos, box, idx, dist, num, bnk, r_cut, my_b, w_row_lo, w_row_hi, bi.L, bi.inv, bi.is_diag,
                   bi.is_ltri, lean_density_ok, tried_lean, hm.need_half, hm.need_h0, hm.need_h1, hm.need_h2,
                   hm.need_hmask, bi.max_L, max_f, max_p, hm.c0n2, hm.c1n2, hm.c2n2, hm.max_cn2);
}

struct SlabBatchEngine {
  __aicore__ __attribute__((always_inline)) inline void run(__gm__ const float* pos, __gm__ const float* box,
                                                            __gm__ int32_t* idx, __gm__ float* dist,
                                                            __gm__ int32_t* num, uint64_t bnk, float r_cut) {
    const int64_t B = int64_t(bnk >> 32);
    const int64_t N = int64_t((bnk >> 16) & 0xFFFFULL);
    const int64_t K = int64_t(bnk & 0xFFFFULL);
    const int32_t bid = int32_t(get_block_idx()) * 2 + int32_t(get_subblockid());
    const int32_t bnum = int32_t(get_block_num()) * 2;
    const int32_t Bi = int32_t(B);
    const int32_t Ni = int32_t(N);
    const int32_t Ki = int32_t(K);
    if ((Ki != 64 && Ki != 32) || Ni > 128) {
      slab_general_exec(pos, box, idx, dist, num, bnk, r_cut, false);
      return;
    }
    int32_t g_lo_all = 0;
    int32_t g_hi_all = 0;
    int32_t b_lo_all = 0;
    int32_t b_hi_all = 0;
    if (!slabb_partition_work(bid, bnum, Bi, Ni, g_lo_all, g_hi_all, b_lo_all, b_hi_all)) { return; }
    for (int32_t my_b = b_lo_all; my_b <= b_hi_all; ++my_b) {
      if (my_b > b_lo_all) { pipe_barrier(PIPE_ALL); }
      const int32_t w_row_lo = (my_b == b_lo_all) ? (g_lo_all - my_b * Ni) : 0;
      const int32_t w_row_hi = (my_b == b_hi_all) ? (g_hi_all - my_b * Ni) : Ni;
      if (w_row_hi <= w_row_lo) { continue; }
      slabb_run_one_batch(pos, box, idx, dist, num, bnk, r_cut, my_b, w_row_lo, w_row_hi);
    }
  }
};

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_SLABB_ENGINE_H_
