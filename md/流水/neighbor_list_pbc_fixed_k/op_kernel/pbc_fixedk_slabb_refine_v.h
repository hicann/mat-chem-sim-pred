/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABB_REFINE_V_H_
#define PBC_FIXEDK_SLABB_REFINE_V_H_

#include "pbc_fixedk_slabb_refine_s.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slabb_refine_v_prep_idx(int32_t row_lo, int32_t n_rows,
                                                                              int32_t padS) {
  __ubuf__ float* s_buf_a = UBF(71104);
  __ubuf__ uint64_t* u64 = ub_as<uint64_t>(s_buf_a);
  for (int32_t t = 0; t < n_rows; t += 2) {
    uint32_t i0 = uint32_t((row_lo + t) << 2);
    uint32_t i1 = uint32_t((row_lo + t + 1) << 2);
    uint32_t s0 = uint32_t(t << 9);
    uint32_t s1 = uint32_t((t + 1) << 9);
    u64[t >> 1] = uint64_t(i0) | (uint64_t(i1) << 32);
    u64[16 + (t >> 1)] = uint64_t(s0) | (uint64_t(s1) << 32);
  }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  const uint8_t brep = uint8_t((n_rows + 7) >> 3);
  __ubuf__ uint32_t* tmp8_a = ub_as<uint32_t>(s_buf_a + 64);
  __ubuf__ uint32_t* tmp8_b = ub_as<uint32_t>(s_buf_a + 256);
  va_brcb(tmp8_a, ub_as<uint32_t>(s_buf_a), 1, 8, brep);
  va_brcb(tmp8_b, ub_as<uint32_t>(s_buf_a + 32), 1, 8, brep);
  Alu62::sync_v();
  uint8_t dst_stride = (padS == 64) ? 8 : 4;
  if (padS != 64) { Alu62::ms(~0ULL, 0ULL); }
  va_or_s(ub_as<uint16_t>(UBF(108224)), ub_as<uint16_t>(tmp8_a), ub_as<uint16_t>(tmp8_a), uint8_t(n_rows), 1, 0, 0,
          dst_stride, 1, 1);
  va_or_s(ub_as<uint16_t>(UBF(114432)), ub_as<uint16_t>(tmp8_b), ub_as<uint16_t>(tmp8_b), uint8_t(n_rows), 1, 0, 0,
          dst_stride, 1, 1);
}

__aicore__ __attribute__((always_inline)) inline void slabb_refine_v_push_bits(uint64_t m, int32_t base,
                                                                               uint16_t* p_pos, int32_t& p_w) {
  while (m != 0ULL) {
    int32_t k = ctz64(m);
    m &= (m - 1ULL);
    p_pos[p_w++] = uint16_t(base + k);
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_refine_v_pack_flags(const uint64_t* flg0, int32_t t_cur,
                                                                                int32_t c_rows, int32_t padS,
                                                                                uint16_t* p_pos) {
  __ubuf__ uint64_t* ub_flg = ub_at<uint64_t>(uint64_t(176000));
  int32_t p_w = 0;
  if (padS == 64) {
    for (int32_t t = 0; t < c_rows; ++t) {
      uint64_t m = flg0[t_cur + t];
      ub_flg[t] = m;
      slabb_refine_v_push_bits(m, (t_cur + t) * 64, p_pos, p_w);
    }
    return;
  }
  for (int32_t t = 0; t < c_rows; t += 2) {
    uint64_t m0 = flg0[t_cur + t] & 0xFFFFFFFFULL;
    uint64_t m1 = (t + 1 < c_rows) ? (flg0[t_cur + t + 1] & 0xFFFFFFFFULL) : 0ULL;
    ub_flg[t >> 1] = m0 | (m1 << 32);
    slabb_refine_v_push_bits(m0, (t_cur + t) * 32, p_pos, p_w);
    slabb_refine_v_push_bits(m1, (t_cur + t + 1) * 32, p_pos, p_w);
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t slabb_refine_v_smode(uint8_t rke, float max_f) {
  Alu62::sync_v();
  if (!(max_f > 1.0f)) { return 0; }
  __ubuf__ float* ws_eft = UBF(133120);
  v3_abs_b(ws_eft, UBF(55552), ws_eft + 400, UBF(57088), ws_eft + 800, UBF(58624), rke);
  va_max_b(ws_eft, ws_eft, ws_eft + 400, rke);
  va_max_b(ws_eft, ws_eft, ws_eft + 800, rke);
  return slab_eval_smode(ws_eft, ub_at<uint64_t>(uint64_t(177024)), ub_at<uint64_t>(uint64_t(177536)), rke);
}

__aicore__ __attribute__((always_inline)) inline int32_t slabb_refine_v_gather(int32_t t_cur, int32_t c_rows,
                                                                               int32_t padS, uint8_t rke, bool did_wrap,
                                                                               float max_f) {
  __ubuf__ uint32_t* b_ioff = UBU(60160);
  __ubuf__ uint32_t* b_joff = UBU(61696);
  __ubuf__ uint32_t* b_soff = UBU(63232);
  __ubuf__ float* ws_eft = UBF(133120);
  const int32_t se = int32_t(rke) * 64;
  const int32_t sse = ((se & 127) == 0) ? (se + 16) : se;
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  v3_dup_b(ub_as<int32_t>(b_ioff), 0, ub_as<int32_t>(b_joff), 0, ub_as<int32_t>(b_soff), 0, rke);
  const int32_t coff = t_cur * padS;
  Alu62::mc();
  m_set(0ULL, uint64_t(c_rows * padS));
  va_red(b_joff, UBU(102016) + coff, UBU(176000), 1, 1, 0, 8, 8);
  va_red(b_ioff, ub_as<uint32_t>(UBF(108224) + coff), UBU(176000), 1, 1, 0, 8, 8);
  va_red(b_soff, ub_as<uint32_t>(UBF(114432) + coff), UBU(176000), 1, 1, 0, 8, 8);
  Alu62::sync_v();
  Alu62::mf();
  va_add_b(ub_as<int32_t>(b_joff), ub_as<int32_t>(b_joff), ub_as<int32_t>(b_joff), rke);
  va_add_b(ub_as<int32_t>(b_joff), ub_as<int32_t>(b_joff), ub_as<int32_t>(b_joff), rke);
  va_add_b(ub_as<int32_t>(b_soff), ub_as<int32_t>(b_soff), ub_as<int32_t>(b_joff), rke);
  va_gath(ub_as<uint32_t>(UBF(46336)), b_ioff, uint32_t(reinterpret_cast<uint64_t>(UBF(1792))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(47872)), b_ioff, uint32_t(reinterpret_cast<uint64_t>(UBF(2368))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(49408)), b_ioff, uint32_t(reinterpret_cast<uint64_t>(UBF(2944))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(50944)), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(1792))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(52480)), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2368))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(54016)), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(2944))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(55552)), b_soff, uint32_t(reinterpret_cast<uint64_t>(UBF(9280))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(57088)), b_soff, uint32_t(reinterpret_cast<uint64_t>(UBF(21632))), 8, rke);
  va_gath(ub_as<uint32_t>(UBF(58624)), b_soff, uint32_t(reinterpret_cast<uint64_t>(UBF(33984))), 8, rke);
  if (did_wrap) {
    va_gath(ub_as<uint32_t>(ws_eft + 10 * sse), b_ioff, uint32_t(reinterpret_cast<uint64_t>(UBF(192192))), 8, rke);
    va_gath(ub_as<uint32_t>(ws_eft + 12 * sse), b_ioff, uint32_t(reinterpret_cast<uint64_t>(UBF(192704))), 8, rke);
    va_gath(ub_as<uint32_t>(ws_eft + 14 * sse), b_ioff, uint32_t(reinterpret_cast<uint64_t>(UBF(193216))), 8, rke);
    va_gath(ub_as<uint32_t>(ws_eft + 15 * sse), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(192192))), 8, rke);
    va_gath(ub_as<uint32_t>(ws_eft + 16 * sse), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(192704))), 8, rke);
    va_gath(ub_as<uint32_t>(ws_eft + 17 * sse), b_joff, uint32_t(reinterpret_cast<uint64_t>(UBF(193216))), 8, rke);
  }
  return slabb_refine_v_smode(rke, max_f);
}

__aicore__ __attribute__((always_inline)) inline void slabb_refine_v_scatter(int32_t n_p, uint8_t rke,
                                                                             const uint16_t* p_pos) {
  __ubuf__ float* ws_eft = UBF(133120);
  __ubuf__ float* s_out_d = UBF(95808);
  __ubuf__ uint32_t* s_out_j = UBU(102016);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(177024));
  Alu62::sync_v();
  m_cmp(UBF(179072));
  va_sel_s(ws_eft, ws_eft, ub_as<uint8_t>(ub_vmask), rke, 1, 1, 1, 8, 8, 1, 1);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  const __ubuf__ uint64_t* w64 = ub_cas<uint64_t>(ws_eft);
  uint64_t vm_l[6];
  uint64_t any_drop = 0ULL;
  for (uint8_t r = 0; r < rke; ++r) {
    int32_t rem = n_p - int32_t(r) * 64;
    uint64_t vfull = (rem >= 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
    vm_l[r] = ub_vmask[r];
    any_drop |= (~vm_l[r]) & vfull;
  }
  int32_t m = 0;
  for (; m + 1 < n_p; m += 2) {
    uint64_t ww = w64[m >> 1];
    uint32_t u0 = uint32_t(ww);
    uint32_t u1 = uint32_t(ww >> 32);
    s_out_d[p_pos[m + 0]] = *reinterpret_cast<const float*>(&u0);
    s_out_d[p_pos[m + 1]] = *reinterpret_cast<const float*>(&u1);
  }
  if (m < n_p) { s_out_d[p_pos[m]] = ws_eft[m]; }
  if (any_drop == 0ULL) { return; }
  for (uint8_t r = 0; r < rke; ++r) {
    int32_t rem = n_p - int32_t(r) * 64;
    uint64_t dm = (~vm_l[r]) & ((rem >= 64) ? ~0ULL : ((1ULL << rem) - 1ULL));
    while (dm != 0ULL) {
      int32_t b_idx = ctz64(dm);
      dm &= (dm - 1ULL);
      s_out_j[p_pos[int32_t(r) * 64 + b_idx]] = 0xFFFFFFFFu;
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_refine_v_build_masks(int32_t n_rows, int32_t padS,
                                                                                 uint8_t rep_s) {
  __ubuf__ float* s_sc = UBF(58688);
  __ubuf__ float* s_out_d = UBF(95808);
  __ubuf__ uint32_t* s_out_j = UBU(102016);
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(177024));
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(177536));
  va_abs(s_out_d, s_sc, rep_s);
  va_gt(ub_as<uint8_t>(ub_vmask), s_sc, -1e36f, rep_s);
  Alu62::mc();
  m_set(0ULL, uint64_t(n_rows * padS));
  va_red(ub_as<uint32_t>(UBF(108224)), ub_as<uint32_t>(s_sc), UBU(187136), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  Alu62::s3(rep_s, s_sc, UBF(108224), UBF(114432));
  m_cmp(UBF(179072));
  va_sel_s(s_out_d, s_out_d, ub_as<uint8_t>(ub_vmask), rep_s, 1, 1, 1, 8, 8, 1, 1);
  m_cmp(UBF(179584));
  va_sel_s(ub_as<float>(s_out_j), ub_as<float>(s_out_j), ub_as<uint8_t>(ub_vmask), rep_s, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_le_b(ub_as<uint8_t>(ub_tmask), UBF(114432), 0.0f, rep_s);
  va_and(ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_vmask), 1);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void slabb_sort_merge_unpack(int32_t n_rows, int32_t padS,
                                                                              uint8_t b_rep, __ubuf__ uint32_t* s_ji) {
  __ubuf__ float* s_sc = UBF(58688);
  __ubuf__ float* s_buf_a = UBF(71104);
  __ubuf__ float* s_buf_b = UBF(83456);
  va_sort(s_buf_a, s_sc, s_ji, b_rep);
  Alu62::sync_v();
  __ubuf__ float* sort_out = s_buf_a;
  if (padS == 64) {
    for (int32_t t = 0; t < n_rows; ++t) {
      __ubuf__ float* a1[4] = {s_buf_a + t * 128, s_buf_a + t * 128 + 64, s_buf_a + t * 128, s_buf_a + t * 128};
      va_mrg4(s_buf_b + t * 128, a1, pack_mrg_lens(32, 32, 0, 0), pack_mrg_cfg(1, 0x3));
    }
    Alu62::sync_v();
    sort_out = s_buf_b;
  }
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(sort_out);
  va_red(ub_as<uint32_t>(s_sc), p32, p32, b_rep, 1, 1, 8, 0);
  va_red(UBU(102016), p32, p32, b_rep, 1, 2, 8, 0);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slabb_refine_v_sort_merge(int32_t n_rows, int32_t padS) {
  const uint8_t rep_s = uint8_t((n_rows * padS + 63) >> 6);
  const uint8_t b_rep = uint8_t(n_rows * (padS >> 5));
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  va_scale_b(UBF(58688), UBF(95808), -1.0f, rep_s);
  slabb_sort_merge_unpack(n_rows, padS, b_rep, UBU(102016));
  slabb_refine_v_build_masks(n_rows, padS, rep_s);
}

__aicore__ __attribute__((always_inline)) inline void slabb_refine_v_fix_ties(__ubuf__ uint32_t* sj, int32_t oc,
                                                                              uint64_t etm, uint32_t* lj) {
  if ((etm & (etm - 1ULL)) == 0ULL) {
    int32_t lo = ctz64(etm);
    uint32_t a = sj[lo];
    uint32_t b = sj[lo + 1];
    if (a > b) {
      sj[lo] = b;
      sj[lo + 1] = a;
    }
    return;
  }
  int32_t n64 = (oc + 1) >> 1;
  __ubuf__ uint64_t* sj64 = ub_as<uint64_t>(sj);
  for (int32_t u = 0; u < n64; ++u) {
    uint64_t w = sj64[u];
    lj[u * 2 + 0] = uint32_t(w);
    lj[u * 2 + 1] = uint32_t(w >> 32);
  }
  bool dirty = false;
  while (etm != 0ULL) {
    int32_t lo = ctz64(etm);
    int32_t hi = lo + 1;
    etm &= ~(1ULL << lo);
    while (hi < oc && ((etm >> hi) & 1ULL)) {
      etm &= ~(1ULL << hi);
      ++hi;
    }
    for (int32_t a = lo + 1; a <= hi; ++a) {
      uint32_t kj = lj[a];
      if (lj[a - 1] <= kj) { continue; }
      dirty = true;
      int32_t p = a - 1;
      while (p >= lo && lj[p] > kj) {
        lj[p + 1] = lj[p];
        --p;
      }
      lj[p + 1] = kj;
    }
  }
  if (!dirty) { return; }
  for (int32_t u = 0; u < n64; ++u) {
    sj64[u] = uint64_t(lj[u * 2 + 0]) | (uint64_t(lj[u * 2 + 1]) << 32);
  }
}

__aicore__ __attribute__((always_inline)) inline void slabb_refine_v_run_ties(int32_t n_rows, int32_t padS) {
  __ubuf__ uint64_t* ub_vmask = ub_at<uint64_t>(uint64_t(177024));
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(177536));
  __ubuf__ int32_t* out_num = UBI(178816);
  uint32_t lj[64];
  for (int32_t t = 0; t < n_rows; ++t) {
    uint64_t vm_t = (padS == 64) ? ub_vmask[t] : ((ub_vmask[t >> 1] >> ((t & 1) * 32)) & 0xFFFFFFFFULL);
    uint64_t tm_t = (padS == 64) ? (ub_tmask[t] & 0x7FFFFFFFFFFFFFFFULL)
                                 : ((ub_tmask[t >> 1] >> ((t & 1) * 32)) & 0x7FFFFFFFULL);
    int32_t oc = int32_t(popcnt64(vm_t));
    out_num[t] = (oc < 64) ? oc : 64;
    if (oc > 1 && tm_t != 0ULL) {
      int32_t nc = oc - 1;
      uint64_t etm = tm_t & ((nc >= 64) ? ~0ULL : ((1ULL << nc) - 1ULL));
      if (etm != 0ULL) { slabb_refine_v_fix_ties(UBU(102016) + t * padS, oc, etm, lj); }
    }
  }
}

__aicore__ static void slab24_refine_v(const uint64_t* flg0, const int32_t* sp_cnt, int32_t row_lo, int32_t n_rows,
                                       int32_t padS, bool did_wrap, bool fast_col_exact, const float* L, float rc2_h,
                                       float rc2_l, float max_f) {
  (void)sp_cnt;
  slabb_refine_v_prep_idx(row_lo, n_rows, padS);
  uint16_t p_pos[384];
  for (int32_t t_cur = 0; t_cur < n_rows;) {
    int32_t t_end = t_cur;
    int32_t n_p = 0;
    while (t_end < n_rows) {
      int32_t rc = int32_t(popcnt64(flg0[t_end]));
      if (t_end > t_cur && n_p + rc > 384) { break; }
      n_p += rc;
      ++t_end;
    }
    if (n_p == 0) {
      t_cur = t_end;
      continue;
    }
    const uint8_t rke = uint8_t((n_p + 63) >> 6);
    const int32_t se = int32_t(rke) * 64;
    const int32_t sse = ((se & 127) == 0) ? (se + 16) : se;
    slabb_refine_v_pack_flags(flg0, t_cur, t_end - t_cur, padS, p_pos);
    int32_t smode = slabb_refine_v_gather(t_cur, t_end - t_cur, padS, rke, did_wrap, max_f);
    __ubuf__ float* ws_eft = UBF(133120);
    if (did_wrap) {
      v3_sub_b(ws_eft + 10 * sse, ws_eft + 10 * sse, ws_eft + 15 * sse, ws_eft + 12 * sse, ws_eft + 12 * sse,
               ws_eft + 16 * sse, ws_eft + 14 * sse, ws_eft + 14 * sse, ws_eft + 17 * sse, rke);
    }
    eft_pairs_engine(ws_eft, ub_at<uint64_t>(uint64_t(177024)), UBF(46336), UBF(47872), UBF(49408), UBF(50944),
                     UBF(52480), UBF(54016), UBF(55552), UBF(57088), UBF(58624), L, rc2_h, rc2_l, rke, smode, did_wrap,
                     fast_col_exact);
    slabb_refine_v_scatter(n_p, rke, p_pos);
    t_cur = t_end;
  }
  slabb_refine_v_sort_merge(n_rows, padS);
  slabb_refine_v_run_ties(n_rows, padS);
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_SLABB_REFINE_V_H_
