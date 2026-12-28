/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABA_CX_PREP_H_
#define PBC_FIXEDK_SLABA_CX_PREP_H_

#include "pbc_fixedk_slaba_common.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slaba_cx_apply_box(
    const float* L, bool is_diag, uint8_t rep_t) {
  __ubuf__ float* v_dx = UBF(34048);
  __ubuf__ float* v_dy = UBF(42304);
  __ubuf__ float* v_dz = UBF(50560);
  __ubuf__ float* v_t0 = UBF(74112);
  __ubuf__ float* v_t1 = UBF(82368);
  __ubuf__ float* v_t2 = UBF(90624);
  if (is_diag) {
    v3_scale_b(v_t0, v_dx, L[0], v_t1, v_dy, L[4], v_t2, v_dz, L[8], rep_t);
    return;
  }
  v3_scale_b(v_t0, v_dx, L[0], v_t1, v_dx, L[1], v_t2, v_dx, L[2], rep_t);
  if (L[3] != 0.0f) { va_axpy(v_t0, v_dy, L[3], rep_t); }
  if (L[4] != 0.0f) { va_axpy(v_t1, v_dy, L[4], rep_t); }
  if (L[5] != 0.0f) { va_axpy(v_t2, v_dy, L[5], rep_t); }
  Alu62::sync_v();
  if (L[6] != 0.0f) { va_axpy(v_t0, v_dz, L[6], rep_t); }
  if (L[7] != 0.0f) { va_axpy(v_t1, v_dz, L[7], rep_t); }
  if (L[8] != 0.0f) { va_axpy(v_t2, v_dz, L[8], rep_t); }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slaba_screen_d2_lt(uint8_t rep_t, float rc_hi) {
  Alu62::m3b(rep_t, UBF(74112), UBF(74112), UBF(98880));
  Alu62::f3b(rep_t, UBF(82368), UBF(82368), UBF(98880));
  Alu62::f3b(rep_t, UBF(90624), UBF(90624), UBF(98880));
  va_lt(UBB(185152), UBF(98880), rc_hi, rep_t);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void slaba_cx_screen_tile(
    const SlabCrystalCfg* cx, int32_t ri0, int32_t nt, int32_t npad, uint8_t rep_n) {
  const uint8_t rep_t = uint8_t((nt * npad) >> 6);
  const bool is_diag = ((cx->flags & 1u) != 0u);
  const bool need_half = ((cx->flags & 2u) != 0u);
  Alu62::mf();
  slaba_bias_rows(UBF(34048), UBF(42304), UBF(50560), UBF(5248), UBF(5824), UBF(6400), UBF(6976), UBF(7552),
                  UBF(8128), ri0, nt, npad, rep_n);
  Alu62::sync_v();
  v3_rintf_b(UBF(9280), UBF(34048), UBF(17536), UBF(42304), UBF(25792), UBF(50560), rep_t);
  v3_sub_b(UBF(34048), UBF(34048), UBF(9280), UBF(42304), UBF(42304), UBF(17536), UBF(50560), UBF(50560), UBF(25792),
           rep_t);
  if (need_half) {
    v3_abs_b(UBF(74112), UBF(34048), UBF(82368), UBF(42304), UBF(90624), UBF(50560), rep_t);
    va_max_b(UBF(74112), UBF(74112), UBF(82368), rep_t);
    va_max_b(UBF(74112), UBF(74112), UBF(90624), rep_t);
    va_gt_b(UBB(185408), UBF(74112), cx->hg_thresh, rep_t);
  }
  slaba_cx_apply_box(cx->L, is_diag, rep_t);
  slaba_screen_d2_lt(rep_t, cx->rc_hi_eft);
}

__aicore__ __attribute__((always_inline)) inline void slaba_cx_half_fix_row(
    const SlabCrystalCfg* cx, int32_t ii, int32_t t, int32_t npad, uint64_t hm0, uint64_t hm1) {
  const bool has_ds_f = ((cx->flags & 4u) != 0u);
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* rsx = UBF(9280) + t * npad;
  __ubuf__ float* rsy = UBF(17536) + t * npad;
  __ubuf__ float* rsz = UBF(25792) + t * npad;
  float pix_i = px[ii];
  float piy_i = py[ii];
  float piz_i = pz[ii];
  float fxh_i = has_ds_f ? UBF(5248)[ii] : 0.0f;
  float fyh_i = has_ds_f ? UBF(5824)[ii] : 0.0f;
  float fzh_i = has_ds_f ? UBF(6400)[ii] : 0.0f;
  float fxl_i = has_ds_f ? UBF(193728)[ii] : 0.0f;
  float fyl_i = has_ds_f ? UBF(194240)[ii] : 0.0f;
  float fzl_i = has_ds_f ? UBF(194752)[ii] : 0.0f;
  for (int32_t hw = 0; hw < 2; ++hw) {
    uint64_t hm = (hw == 0) ? hm0 : hm1;
    int32_t jbase = hw * 64;
    while (hm != 0ULL) {
      int32_t j = jbase + ctz64(hm);
      hm &= (hm - 1ULL);
      float sxv = 0.0f;
      float syv = 0.0f;
      float szv = 0.0f;
      if (!has_ds_f) {
        LatticeOps::exact_shift3(pix_i, piy_i, piz_i, px[j], py[j], pz[j], cx->inv_h, cx->inv_l, sxv, syv, szv);
      } else {
        slaba_shift_ds_pair(fxh_i, fyh_i, fzh_i, fxl_i, fyl_i, fzl_i, j, sxv, syv, szv);
      }
      rsx[j] = sxv;
      rsy[j] = syv;
      rsz[j] = szv;
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_cx_row_masks(
    const SlabCrystalCfg* cx, int32_t ii, int32_t t, uint8_t rep_n, uint64_t& m0, uint64_t& m1, uint64_t& hm0,
    uint64_t& hm1) {
  const bool need_half = ((cx->flags & 2u) != 0u);
  __ubuf__ uint64_t* ub_mask = ub_at<uint64_t>(185152ULL);
  __ubuf__ uint64_t* ub_half = ub_at<uint64_t>(185408ULL);
  hm0 = need_half ? (((rep_n == 1) ? ub_half[t] : ub_half[2 * t]) & cx->vm0) : 0ULL;
  hm1 = need_half ? (((rep_n == 1) ? 0ULL : ub_half[2 * t + 1]) & cx->vm1) : 0ULL;
  m0 = (((rep_n == 1) ? ub_mask[t] : ub_mask[2 * t]) | hm0) & cx->vm0;
  m1 = (((rep_n == 1) ? 0ULL : ub_mask[2 * t + 1]) | hm1) & cx->vm1;
  if (!(ii < 64)) {
    m1 &= ~(1ULL << (ii - 64));
    hm1 &= ~(1ULL << (ii - 64));
  } else {
    m0 &= ~(1ULL << ii);
    hm0 &= ~(1ULL << ii);
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t slaba_cx_take_rows(
    const SlabCrystalCfg* cx, int32_t ri0, int32_t nt, int32_t npad, uint8_t rep_n, int32_t* sp_cnt,
    int32_t* row_eoff, int32_t& n_rows, int32_t& max_c, int32_t& cur_eoff) {
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(186176ULL);
  int32_t take_nt = 0;
  for (int32_t t = 0; t < nt; ++t) {
    const int32_t ii = ri0 + t;
    uint64_t m0 = 0ULL;
    uint64_t m1 = 0ULL;
    uint64_t hm0 = 0ULL;
    uint64_t hm1 = 0ULL;
    slaba_cx_row_masks(cx, ii, t, rep_n, m0, m1, hm0, hm1);
    int32_t c = int32_t(popcnt64(m0)) + int32_t(popcnt64(m1));
    int32_t cal = (max_c <= 16 && c <= 16) ? 16 : ((c + 7) & ~7);
    int32_t new_max = (c > max_c) ? c : max_c;
    int32_t new_pad = (new_max <= 32) ? 32 : ((new_max <= 64) ? 64 : 128);
    int32_t max_rows_for_pad = safe_div_i32(1024, new_pad);
    if (max_rows_for_pad > cx->max_r_cap) { max_rows_for_pad = cx->max_r_cap; }
    if (n_rows > 0 && (cur_eoff + cal > 512 || n_rows + 1 > max_rows_for_pad)) { break; }
    if ((hm0 | hm1) != 0ULL) { slaba_cx_half_fix_row(cx, ii, t, npad, hm0, hm1); }
    sp_cnt[n_rows] = c;
    row_eoff[n_rows] = cur_eoff;
    ub_am[n_rows * 4 + 0] = m0;
    ub_am[n_rows * 4 + 1] = m1;
    cur_eoff += cal;
    max_c = new_max;
    ++n_rows;
    ++take_nt;
  }
  return take_nt;
}

__aicore__ __attribute__((always_inline)) inline void slaba_cx_compact_tile(
    int32_t ni, int32_t npad, int32_t n_rows, int32_t take_nt, const int32_t* sp_cnt, const int32_t* row_eoff) {
  if (take_nt <= 0) { return; }
  __ubuf__ uint32_t* c_idx = UBU(8704);
  __ubuf__ float* v_sx = UBF(9280);
  __ubuf__ float* v_sy = UBF(17536);
  __ubuf__ float* v_sz = UBF(25792);
  __ubuf__ float* b_sx = UBF(63552);
  __ubuf__ float* b_sy = UBF(65664);
  __ubuf__ float* b_sz = UBF(67776);
  __ubuf__ uint32_t* b_ji = UBU(69888);
  __ubuf__ uint64_t* ub_am = ub_at<uint64_t>(186176ULL);
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mc();
  m_set(0ULL, uint64_t(ni));
  for (int32_t t = 0; t < take_nt; ++t) {
    const int32_t rr = (n_rows - take_nt) + t;
    if (sp_cnt[rr] > 0) {
      const int32_t eoff = row_eoff[rr];
      __ubuf__ uint32_t* mk = ub_as<uint32_t>(ub_am + rr * 4);
      va_red(ub_as<uint32_t>(b_sx + eoff), ub_as<uint32_t>(v_sx + t * npad), mk, 1, 1, 0, 8, 8);
      va_red(ub_as<uint32_t>(b_sy + eoff), ub_as<uint32_t>(v_sy + t * npad), mk, 1, 1, 0, 8, 8);
      va_red(ub_as<uint32_t>(b_sz + eoff), ub_as<uint32_t>(v_sz + t * npad), mk, 1, 1, 0, 8, 8);
      va_red(b_ji + eoff, c_idx, mk, 1, 1, 0, 8, 8);
    }
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slaba_cx_gather_eft(
    const SlabCrystalCfg* cx, int32_t n_rows, const int32_t* sp_cnt, const int32_t* row_eoff, uint8_t rke) {
  const bool did_wrap = ((cx->flags & 8u) != 0u);
  const int32_t se = int32_t(rke) * 64;
  const int32_t sse = ((se & 127) == 0) ? (se + 16) : se;
  __ubuf__ float* ws_eft = UBF(74112);
  __ubuf__ float* e_pl0 = ws_eft + 10 * sse;
  __ubuf__ float* e_pl1 = ws_eft + 12 * sse;
  __ubuf__ float* e_pl2 = ws_eft + 14 * sse;
  __ubuf__ float* e_jl0 = ws_eft + 15 * sse;
  __ubuf__ float* e_jl1 = ws_eft + 16 * sse;
  __ubuf__ float* e_jl2 = ws_eft + 17 * sse;
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* px_l = UBF(192192);
  __ubuf__ float* py_l = UBF(192704);
  __ubuf__ float* pz_l = UBF(193216);
  Alu62::mn();
  for (int32_t t = 0; t < n_rows; ++t) {
    const int32_t cal = (sp_cnt[t] + 7) & ~7;
    if (cal == 0) { continue; }
    const int32_t eoff = row_eoff[t];
    const int32_t ii = cx->i0 + t;
    slaba_dup_pi_row(UBF(50880), UBF(52992), UBF(55104), eoff, cal, px[ii], py[ii], pz[ii]);
    if (did_wrap) { slaba_dup_pi_row(e_pl0, e_pl1, e_pl2, eoff, cal, px_l[ii], py_l[ii], pz_l[ii]); }
  }
  Alu62::ms(~0ULL, ~0ULL);
  va_shl(ub_as<uint16_t>(UBU(72000)), ub_as<uint16_t>(UBU(69888)), uint16_t(2), rke);
  Alu62::mf();
  Alu62::sync_v();
  __ubuf__ uint32_t* b_joff = UBU(72000);
  va_gath(UBU(57216), b_joff, uint32_t(reinterpret_cast<uint64_t>(px)), 8, rke);
  va_gath(UBU(59328), b_joff, uint32_t(reinterpret_cast<uint64_t>(py)), 8, rke);
  va_gath(UBU(61440), b_joff, uint32_t(reinterpret_cast<uint64_t>(pz)), 8, rke);
  if (did_wrap) {
    va_gath(ub_as<uint32_t>(e_jl0), b_joff, uint32_t(reinterpret_cast<uint64_t>(px_l)), 8, rke);
    va_gath(ub_as<uint32_t>(e_jl1), b_joff, uint32_t(reinterpret_cast<uint64_t>(py_l)), 8, rke);
    va_gath(ub_as<uint32_t>(e_jl2), b_joff, uint32_t(reinterpret_cast<uint64_t>(pz_l)), 8, rke);
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t slaba_cx_smode(float max_f, uint8_t rke) {
  if (!(max_f > 1.0f)) {
    Alu62::sync_v();
    return 0;
  }
  __ubuf__ float* ws_eft = UBF(74112);
  v3_abs_b(ws_eft, UBF(63552), ws_eft + 528, UBF(65664), ws_eft + 2 * 528, UBF(67776), rke);
  va_max_b(ws_eft, ws_eft, ws_eft + 528, rke);
  va_max_b(ws_eft, ws_eft, ws_eft + 2 * 528, rke);
  return slab_eval_smode(ws_eft, ub_at<uint64_t>(185664ULL), ub_at<uint64_t>(185920ULL), rke);
}

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slaba_cx_scatter_fast(
    int32_t n_rows, const int32_t* sp_cnt, uint8_t rke) {
  __ubuf__ float* ws_eft = UBF(74112);
  __ubuf__ uint32_t* b_ji = UBU(69888);
  __ubuf__ float* s_sc = UBF(118464);
  __ubuf__ uint32_t* s_ji = UBU(122624);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(185920ULL);
  const int32_t n_u64 = (n_rows + 3) >> 2;
  for (int32_t w = 0; w < n_u64; ++w) {
    uint64_t mw = 0ULL;
    for (int32_t q = 0; q < 4; ++q) {
      int32_t rr = w * 4 + q;
      if (rr < n_rows) {
        int32_t cc = sp_cnt[rr];
        uint64_t rm = (cc >= 16) ? 0xFFFFULL : ((1ULL << cc) - 1ULL);
        mw |= (rm << (q * 16));
      }
    }
    ub_tmask[w] = mw;
  }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  m_cmp(UBF(195264));
  va_sel_s(ws_eft, ws_eft, ub_as<uint8_t>(ub_tmask), rke, 1, 1, 1, 8, 8, 1, 1);
  m_cmp(ub_as<float>(UBI(195392)));
  va_sel_s(ub_as<float>(b_ji), ub_as<float>(b_ji), ub_as<uint8_t>(ub_tmask), rke, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  Alu62::mn();
  Alu62::ms(0xFFFFFFFFULL, 0ULL);
  va_or_s(ub_as<uint16_t>(s_sc), ub_as<uint16_t>(ws_eft), ub_as<uint16_t>(ws_eft), uint8_t(n_rows), 1, 1, 1, 4, 2, 2);
  va_or_s(ub_as<uint16_t>(s_ji), ub_as<uint16_t>(b_ji), ub_as<uint16_t>(b_ji), uint8_t(n_rows), 1, 1, 1, 4, 2, 2);
}

__aicore__ __attribute__((always_inline)) inline void slaba_cx_scatter_row(
    __ubuf__ float* s_sc, __ubuf__ uint32_t* s_ji, __ubuf__ float* ws_eft, __ubuf__ uint32_t* b_ji, int32_t cnt) {
  const uint64_t mlo = (cnt >= 32) ? ~0ULL : ((1ULL << (cnt * 2)) - 1ULL);
  const uint64_t mhi = (cnt <= 32) ? 0ULL : ((cnt >= 64) ? ~0ULL : ((1ULL << ((cnt - 32) * 2)) - 1ULL));
  Alu62::ms(mlo, mhi);
  va_or(ub_as<uint16_t>(s_sc), ub_as<uint16_t>(ws_eft), ub_as<uint16_t>(ws_eft), 1);
  va_or(ub_as<uint16_t>(s_ji), ub_as<uint16_t>(b_ji), ub_as<uint16_t>(b_ji), 1);
}

__aicore__ __attribute__((always_inline)) inline void slaba_cx_scatter_scores(
    int32_t n_rows, int32_t max_c, int32_t pad_s, const int32_t* sp_cnt, const int32_t* row_eoff, uint8_t rke) {
  __ubuf__ float* ws_eft = UBF(74112);
  __ubuf__ uint32_t* b_ji = UBU(69888);
  __ubuf__ float* s_sc = UBF(118464);
  __ubuf__ uint32_t* s_ji = UBU(122624);
  if (max_c <= 16 && n_rows > 0 && row_eoff[n_rows - 1] == (n_rows - 1) * 16) {
    slaba_cx_scatter_fast(n_rows, sp_cnt, rke);
    return;
  }
  Alu62::mn();
  for (int32_t t = 0; t < n_rows; ++t) {
    const int32_t cc = sp_cnt[t];
    if (cc <= 0) { continue; }
    const int32_t eoff = row_eoff[t];
    const int32_t c0 = (cc <= 64) ? cc : 64;
    slaba_cx_scatter_row(s_sc + t * pad_s, s_ji + t * pad_s, ws_eft + eoff, b_ji + eoff, c0);
    if (cc > 64) {
      slaba_cx_scatter_row(s_sc + t * pad_s + 64, s_ji + t * pad_s + 64, ws_eft + eoff + 64, b_ji + eoff + 64,
                           cc - 64);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_cx_fix_pair_ties(
    __ubuf__ uint32_t* oj, int32_t ki, uint64_t em, bool& fixed_t) {
  while (em != 0ULL) {
    int32_t p = ctz64(em);
    em &= (em - 1ULL);
    if (p >= ki) { break; }
    if ((p & 1) == 0) {
      __ubuf__ uint64_t* oj64 = ub_as<uint64_t>(oj + p);
      uint64_t w = oj64[0];
      uint32_t j0 = uint32_t(w);
      uint32_t j1 = uint32_t(w >> 32);
      if (j0 > j1) {
        oj64[0] = uint64_t(j1) | (uint64_t(j0) << 32);
        fixed_t = true;
      }
    } else {
      uint32_t j0 = oj[p];
      uint32_t j1 = oj[p + 1];
      if (j0 > j1) {
        oj[p] = j1;
        oj[p + 1] = j0;
        fixed_t = true;
      }
    }
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t slaba_cx_count_and_fix(
    int32_t i0, int32_t row_lo, int32_t n_rows, int32_t pad_s, int32_t ki, int32_t* ocnt, bool& fixed_t) {
  __ubuf__ float* s_outD = UBF(143296);
  __ubuf__ uint32_t* s_outJ = UBU(147456);
  __ubuf__ int32_t* out_num = UBI(184512);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(185664ULL);
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(185920ULL);
  int32_t max_oc = 0;
  for (int32_t t = 0; t < n_rows; ++t) {
    int32_t oc = 0;
    if (pad_s == 32) {
      oc = int32_t(popcnt64((ub_vmask[t >> 1] >> ((t & 1) * 32)) & 0xFFFFFFFFULL));
    } else if (pad_s == 64) {
      oc = int32_t(popcnt64(ub_vmask[t]));
    } else {
      oc = int32_t(popcnt64(ub_vmask[2 * t])) + int32_t(popcnt64(ub_vmask[2 * t + 1]));
    }
    ocnt[t] = oc;
    out_num[(i0 - row_lo) + t] = (oc < ki) ? oc : ki;
    max_oc = (oc > max_oc) ? oc : max_oc;
    if (oc <= 1) { continue; }
    int32_t nc = oc - 1;
    uint64_t e0 = 0ULL;
    uint64_t e1 = 0ULL;
    if (pad_s == 32) {
      e0 = (ub_tmask[t >> 1] >> ((t & 1) * 32)) & ((1ULL << nc) - 1ULL);
    } else {
      int32_t pr = pad_s >> 6;
      e0 = ub_tmask[t * pr] & ((nc >= 64) ? ~0ULL : ((1ULL << nc) - 1ULL));
      if (pr > 1 && nc > 64) {
        e1 = ub_tmask[t * pr + 1] & ((nc >= 128) ? ~0ULL : ((1ULL << (nc - 64)) - 1ULL));
      }
    }
    if ((e0 | e1) == 0ULL) { continue; }
    if (e1 == 0ULL && (e0 & (e0 << 1)) == 0ULL) {
      slaba_cx_fix_pair_ties(s_outJ + t * pad_s, ki, e0, fixed_t);
    } else {
      TopKOps::sort_tied_runs(s_outD + t * pad_s, s_outJ + t * pad_s, oc, ki, e0, e1);
      fixed_t = true;
    }
  }
  return max_oc;
}

__aicore__ __attribute__((always_inline)) inline void slaba_cx_run_eft(
    const SlabCrystalCfg* cx, int32_t n_rows, const int32_t* sp_cnt, const int32_t* row_eoff, uint8_t rke) {
  const bool did_wrap = ((cx->flags & 8u) != 0u);
  const bool fast_col = ((cx->flags & 16u) != 0u);
  __ubuf__ float* ws_eft = UBF(74112);
  __ubuf__ uint32_t* b_ji = UBU(69888);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(185664ULL);
  slaba_cx_gather_eft(cx, n_rows, sp_cnt, row_eoff, rke);
  int32_t smode = slaba_cx_smode(cx->max_f, rke);
  if (did_wrap) {
    const int32_t se = int32_t(rke) * 64;
    const int32_t sse = ((se & 127) == 0) ? (se + 16) : se;
    v3_sub_b(ws_eft + 10 * sse, ws_eft + 10 * sse, ws_eft + 15 * sse, ws_eft + 12 * sse, ws_eft + 12 * sse,
             ws_eft + 16 * sse, ws_eft + 14 * sse, ws_eft + 14 * sse, ws_eft + 17 * sse, rke);
  }
  eft_pairs_engine(ws_eft, ub_vmask, UBF(50880), UBF(52992), UBF(55104), UBF(57216), UBF(59328), UBF(61440), UBF(63552),
                   UBF(65664), UBF(67776), cx->L, cx->rc2_h, cx->rc2_l, rke, smode, did_wrap, fast_col);
  Alu62::sync_v();
  Alu62::mf();
  va_scale_b(ws_eft, ws_eft, -1.0f, rke);
  m_cmp(UBF(195264));
  va_sel_s(ws_eft, ws_eft, ub_as<uint8_t>(ub_vmask), rke, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  m_cmp(ub_as<float>(UBI(195392)));
  va_sel_s(ub_as<float>(b_ji), ub_as<float>(b_ji), ub_as<uint8_t>(ub_vmask), rke, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline int32_t slaba_cx_eft_and_sort(
    const SlabCrystalCfg* cx, int32_t n_rows, int32_t max_c, int32_t cur_eoff, int32_t pad_s, uint8_t rep_s,
    uint8_t b_rep, const int32_t* sp_cnt, const int32_t* row_eoff, int32_t* ocnt, bool& fixed_t) {
  __ubuf__ float* s_sc = UBF(118464);
  __ubuf__ float* s_outD = UBF(143296);
  __ubuf__ float* s_sh1 = UBF(151616);
  __ubuf__ float* s_diff = UBF(155776);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(185664ULL);
  Alu62::mf();
  Alu62::dp(rep_s, -1e38f, s_sc);
  va_dup_b(ub_as<int32_t>(UBU(122624)), int32_t(-1), rep_s);
  if (!(cur_eoff > 0)) {
    for (int32_t t = 0; t < n_rows; ++t) {
      ocnt[t] = 0;
      UBI(184512)[(cx->i0 - cx->row_lo) + t] = 0;
    }
    return 0;
  }
  const uint8_t rke = uint8_t((cur_eoff + 63) >> 6);
  slaba_cx_run_eft(cx, n_rows, sp_cnt, row_eoff, rke);
  slaba_cx_scatter_scores(n_rows, max_c, pad_s, sp_cnt, row_eoff, rke);
  Alu62::mf();
  Alu62::sync_v();
  slaba_merge_sort_out(pad_s, n_rows, b_rep);
  va_abs(s_outD, s_sc, rep_s);
  va_gt(ub_as<uint8_t>(ub_vmask), s_sc, -1e36f, rep_s);
  va_gath(ub_as<uint32_t>(s_sh1), UBU(187456), uint32_t(reinterpret_cast<uint64_t>(s_sc)), 8, rep_s);
  Alu62::sync_v();
  Alu62::s3(rep_s, s_sc, s_sh1, s_diff);
  m_cmp(UBF(185024));
  va_sel_s(s_outD, s_outD, ub_as<uint8_t>(ub_vmask), rep_s, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_le(UBB(185920), s_diff, 0.0f, rep_s);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  return slaba_cx_count_and_fix(cx->i0, cx->row_lo, n_rows, pad_s, int32_t(cx->K), ocnt, fixed_t);
}

__aicore__ static int32_t slab_crystal_exec(SlabCrystalCfg* cx) {
  const int32_t ni = int32_t(cx->N);
  const int32_t ki = int32_t(cx->K);
  const int32_t npad = (ni <= 64) ? 64 : 128;
  const uint8_t rep_n = uint8_t(npad >> 6);
  int32_t sp_cnt[24];
  int32_t row_eoff[24];
  int32_t ocnt[24];
  int32_t n_rows = 0;
  int32_t max_c = 0;
  int32_t cur_eoff = 0;
  const int32_t max_rem = ((cx->row_hi - cx->i0) < cx->max_r_cap) ? (cx->row_hi - cx->i0) : cx->max_r_cap;
  Alu62::mf();
  v3_dup(UBF(63552), 0.0f, UBF(65664), 0.0f, UBF(67776), 0.0f, 8);
  va_dup_b(ub_as<int32_t>(UBU(69888)), int32_t(0), 8);
  for (int32_t rbase = 0; rbase < max_rem; rbase += 16) {
    const int32_t nt = ((max_rem - rbase) > 16) ? 16 : (max_rem - rbase);
    slaba_cx_screen_tile(cx, cx->i0 + rbase, nt, npad, rep_n);
    int32_t take_nt = slaba_cx_take_rows(cx, cx->i0 + rbase, nt, npad, rep_n, sp_cnt, row_eoff, n_rows, max_c,
                                         cur_eoff);
    slaba_cx_compact_tile(ni, npad, n_rows, take_nt, sp_cnt, row_eoff);
    if (take_nt < nt) { break; }
  }
  const int32_t sl = cx->db;
  slaba_wait_db(sl, cx->db_in_flight);
  __ubuf__ int32_t* out_idx[2] = {UBI(159936), UBI(166080)};
  __ubuf__ float* out_dst[2] = {UBF(172224), UBF(178368)};
  __ubuf__ int32_t* oidx = out_idx[sl];
  __ubuf__ float* odst = out_dst[sl];
  if (max_c != 0) {
    const int32_t pad_s = (max_c <= 32) ? 32 : ((max_c <= 64) ? 64 : 128);
    const uint8_t rep_s = uint8_t((n_rows * pad_s + 63) >> 6);
    const uint8_t b_rep = uint8_t(n_rows * (pad_s >> 5));
    bool fixed_t = false;
    int32_t max_oc = slaba_cx_eft_and_sort(cx, n_rows, max_c, cur_eoff, pad_s, rep_s, b_rep, sp_cnt, row_eoff, ocnt,
                                           fixed_t);
    slaba_pack_nonzero(oidx, odst, ocnt, n_rows, pad_s, ki, rep_s, max_oc, fixed_t, cx->db_prev_pad[sl]);
  } else {
    slaba_pack_empty(oidx, odst, cx->i0 - cx->row_lo, n_rows, ki, cx->db_prev_pad[sl]);
  }
  slaba_dma_out(cx->idx, cx->dist, oidx, odst, (cx->b * cx->N + cx->i0) * cx->K, n_rows, ki, cx->db, cx->db_in_flight);
  return n_rows;
}

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_SLABA_CX_PREP_H_
