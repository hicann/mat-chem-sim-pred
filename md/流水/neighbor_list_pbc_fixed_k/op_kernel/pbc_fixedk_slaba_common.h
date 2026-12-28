/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_SLABA_COMMON_H_
#define PBC_FIXEDK_SLABA_COMMON_H_

#include "pbc_fixedk_grid_decls.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline float slaba_u32_to_f32(uint32_t u) {
  union {
    uint32_t u;
    float f;
  } cv;
  cv.u = u;
  return cv.f;
}

__aicore__ __attribute__((always_inline)) inline float slaba_inf_f32() {
  return slaba_u32_to_f32(0x7F800000u);
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ float* slaba_ws(uint64_t slot_idx) {
  return ub_at<float>(74112ULL + slot_idx * 1600ULL);
}

__aicore__ __attribute__((always_inline)) inline void slaba_copy_box(const __ubuf__ float* ub_box, float* L) {
  for (int t = 0; t < 9; ++t) {
    L[t] = ub_box[t];
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_bias_pair(
    __ubuf__ float* dx, __ubuf__ float* dy, __ubuf__ float* dz, __ubuf__ float* neg_x, __ubuf__ float* neg_y,
    __ubuf__ float* neg_z, uint64_t wx, uint64_t wy, uint64_t wz, int32_t npad, uint8_t rep_n) {
  float x0 = slaba_u32_to_f32(uint32_t(wx));
  float x1 = slaba_u32_to_f32(uint32_t(wx >> 32));
  float y0 = slaba_u32_to_f32(uint32_t(wy));
  float y1 = slaba_u32_to_f32(uint32_t(wy >> 32));
  float z0 = slaba_u32_to_f32(uint32_t(wz));
  float z1 = slaba_u32_to_f32(uint32_t(wz >> 32));
  v3_bias(dx, neg_x, x0, dy, neg_y, y0, dz, neg_z, z0, rep_n);
  v3_bias(dx + npad, neg_x, x1, dy + npad, neg_y, y1, dz + npad, neg_z, z1, rep_n);
}

__aicore__ __attribute__((always_inline)) inline void slaba_bias_rows(
    __ubuf__ float* dx, __ubuf__ float* dy, __ubuf__ float* dz, __ubuf__ float* src_x, __ubuf__ float* src_y,
    __ubuf__ float* src_z, __ubuf__ float* neg_x, __ubuf__ float* neg_y, __ubuf__ float* neg_z, int32_t r0,
    int32_t cnt, int32_t npad, uint8_t rep_n) {
  int32_t t = 0;
  if ((r0 & 1) != 0 && cnt > 0) {
    v3_bias(dx, neg_x, src_x[r0], dy, neg_y, src_y[r0], dz, neg_z, src_z[r0], rep_n);
    t = 1;
  }
  const __ubuf__ uint64_t* sx64 = ub_cas<uint64_t>(src_x + r0 + t);
  const __ubuf__ uint64_t* sy64 = ub_cas<uint64_t>(src_y + r0 + t);
  const __ubuf__ uint64_t* sz64 = ub_cas<uint64_t>(src_z + r0 + t);
  while (t + 1 < cnt) {
    slaba_bias_pair(dx + t * npad, dy + t * npad, dz + t * npad, neg_x, neg_y, neg_z, sx64[0], sy64[0], sz64[0], npad,
                    rep_n);
    sx64 += 1;
    sy64 += 1;
    sz64 += 1;
    t += 2;
  }
  if (t < cnt) {
    int32_t off = t * npad;
    v3_bias(dx + off, neg_x, src_x[r0 + t], dy + off, neg_y, src_y[r0 + t], dz + off, neg_z, src_z[r0 + t], rep_n);
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_shift_ds_pair(
    float fxh_i, float fyh_i, float fzh_i, float fxl_i, float fyl_i, float fzl_i, int32_t j, float& sxv, float& syv,
    float& szv) {
  __ubuf__ float* fx = UBF(5248);
  __ubuf__ float* fy = UBF(5824);
  __ubuf__ float* fz = UBF(6400);
  __ubuf__ float* fx_l = UBF(193728);
  __ubuf__ float* fy_l = UBF(194240);
  __ubuf__ float* fz_l = UBF(194752);
  F64Pair p0 = fp_two_sum(fxh_i, -fx[j]);
  sxv = fp_rint(p0.h + (p0.l + (fxl_i - fx_l[j])));
  F64Pair p1 = fp_two_sum(fyh_i, -fy[j]);
  syv = fp_rint(p1.h + (p1.l + (fyl_i - fy_l[j])));
  F64Pair p2 = fp_two_sum(fzh_i, -fz[j]);
  szv = fp_rint(p2.h + (p2.l + (fzl_i - fz_l[j])));
}

__aicore__ __attribute__((always_inline)) inline void slaba_merge_sort_out(int32_t pad_s, int32_t n_rows,
                                                                           uint8_t b_rep) {
  __ubuf__ float* s_sc = UBF(118464);
  __ubuf__ uint32_t* s_ji = UBU(122624);
  __ubuf__ float* s_bufA = UBF(126784);
  __ubuf__ float* s_bufB = UBF(135040);
  __ubuf__ uint32_t* s_outJ = UBU(147456);
  va_sort(s_bufA, s_sc, s_ji, b_rep);
  Alu62::sync_v();
  __ubuf__ float* sort_out = s_bufA;
  if (pad_s == 64) {
    for (int32_t t = 0; t < n_rows; ++t) {
      __ubuf__ float* a1[4] = {s_bufA + t * 128, s_bufA + t * 128 + 64, s_bufA + t * 128, s_bufA + t * 128};
      va_mrg4(s_bufB + t * 128, a1, pack_mrg_lens(32, 32, 0, 0), pack_mrg_cfg(1, 0x3));
    }
    Alu62::sync_v();
    sort_out = s_bufB;
  } else if (pad_s == 128) {
    for (int32_t t = 0; t < n_rows; ++t) {
      __ubuf__ float* a1[4] = {s_bufA + t * 256, s_bufA + t * 256 + 64, s_bufA + t * 256 + 128,
                               s_bufA + t * 256 + 192};
      va_mrg4(s_bufB + t * 256, a1, pack_mrg_lens(32, 32, 32, 32), pack_mrg_cfg(1, 0xF));
    }
    Alu62::sync_v();
    sort_out = s_bufB;
  }
  __ubuf__ uint32_t* p32 = ub_as<uint32_t>(sort_out);
  va_red(ub_as<uint32_t>(s_sc), p32, p32, b_rep, 1, 1, 8, 0);
  va_red(s_outJ, p32, p32, b_rep, 1, 2, 8, 0);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void slaba_wait_db(int32_t sl, bool* db_in_flight) {
  if (!db_in_flight[sl]) { return; }
  if (sl == 0) {
    wait_p<PIPE_MTE3, PIPE_S, EVENT_ID2>();
  } else {
    wait_p<PIPE_MTE3, PIPE_S, EVENT_ID3>();
  }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID1>();
  db_in_flight[sl] = false;
}

__aicore__ __attribute__((always_inline)) inline void slaba_pack_scalar(__ubuf__ int32_t* oidx, __ubuf__ float* odst,
                                                                        const int32_t* ocnt, int32_t n_rows,
                                                                        int32_t pad_s, int32_t ki) {
  __ubuf__ float* s_outD = UBF(143296);
  __ubuf__ uint32_t* s_outJ = UBU(147456);
  const float inf_val = slaba_inf_f32();
  for (int32_t t = 0; t < n_rows; ++t) {
    int32_t take = (ocnt[t] < ki) ? ocnt[t] : ki;
    __ubuf__ int32_t* ri = oidx + t * ki;
    __ubuf__ float* rd = odst + t * ki;
    __ubuf__ uint32_t* sj = s_outJ + t * pad_s;
    __ubuf__ float* sd = s_outD + t * pad_s;
    for (int32_t k = 0; k < take; ++k) {
      ri[k] = int32_t(sj[k]);
      rd[k] = sd[k];
    }
    for (int32_t k = take; k < ki; ++k) {
      ri[k] = -1;
      rd[k] = inf_val;
    }
  }
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
}

__aicore__ __attribute__((always_inline)) inline void slaba_pack_pad32_k64(__ubuf__ int32_t* oidx,
                                                                           __ubuf__ float* odst, int32_t n_rows,
                                                                           bool fixed_t, int32_t& prev_pad) {
  __ubuf__ float* s_outD = UBF(143296);
  __ubuf__ uint32_t* s_outJ = UBU(147456);
  if (fixed_t) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
  if (prev_pad > 32) {
    Alu62::mf();
    va_dup(oidx, int32_t(-1), 24);
    va_dup_b(ub_as<uint32_t>(odst), 0x7F800000u, 24);
  }
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_or_s(ub_as<uint16_t>(oidx), ub_as<uint16_t>(s_outJ), ub_as<uint16_t>(s_outJ), uint8_t(n_rows), 1, 1, 1, 8, 4, 4);
  va_or_s(ub_as<uint16_t>(odst), ub_as<uint16_t>(s_outD), ub_as<uint16_t>(s_outD), uint8_t(n_rows), 1, 1, 1, 8, 4, 4);
  Alu62::mf();
  xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  prev_pad = 32;
}

__aicore__ __attribute__((always_inline)) inline void slaba_pack_nonzero(__ubuf__ int32_t* oidx, __ubuf__ float* odst,
                                                                         const int32_t* ocnt, int32_t n_rows,
                                                                         int32_t pad_s, int32_t ki, uint8_t rep_s,
                                                                         int32_t max_oc, bool fixed_t,
                                                                         int32_t& prev_pad) {
  __ubuf__ float* s_outD = UBF(143296);
  __ubuf__ uint32_t* s_outJ = UBU(147456);
  if (max_oc == 0) {
    const uint8_t zrep = uint8_t((n_rows * ki + 63) >> 6);
    Alu62::mf();
    va_dup(oidx, int32_t(-1), zrep);
    va_dup(ub_as<uint32_t>(odst), 0x7F800000u, zrep);
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    prev_pad = 0;
  } else if (pad_s == 32 && ki == 64) {
    slaba_pack_pad32_k64(oidx, odst, n_rows, fixed_t, prev_pad);
  } else if (pad_s == ki) {
    if (fixed_t) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
    Alu62::mf();
    va_or(ub_as<uint16_t>(oidx), ub_as<uint16_t>(s_outJ), ub_as<uint16_t>(s_outJ), rep_s);
    va_or(ub_as<uint16_t>(odst), ub_as<uint16_t>(s_outD), ub_as<uint16_t>(s_outD), rep_s);
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    prev_pad = pad_s;
  } else if (pad_s == 128 && ki == 64) {
    if (fixed_t) { xfer_p<PIPE_S, PIPE_V, EVENT_ID0>(); }
    Alu62::mf();
    va_or_s(ub_as<uint16_t>(oidx), ub_as<uint16_t>(s_outJ), ub_as<uint16_t>(s_outJ), uint8_t(n_rows), 1, 1, 1, 8, 16,
            16);
    va_or_s(ub_as<uint16_t>(odst), ub_as<uint16_t>(s_outD), ub_as<uint16_t>(s_outD), uint8_t(n_rows), 1, 1, 1, 8, 16,
            16);
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    prev_pad = 64;
  } else {
    slaba_pack_scalar(oidx, odst, ocnt, n_rows, pad_s, ki);
    prev_pad = ki;
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_pack_empty(__ubuf__ int32_t* oidx, __ubuf__ float* odst,
                                                                       int32_t num_off, int32_t n_rows, int32_t ki,
                                                                       int32_t& prev_pad) {
  __ubuf__ int32_t* out_num = UBI(184512);
  for (int32_t r = 0; r < n_rows; ++r) {
    out_num[num_off + r] = 0;
  }
  const uint8_t zrep = uint8_t((n_rows * ki + 63) >> 6);
  Alu62::mf();
  va_dup(oidx, int32_t(-1), zrep);
  va_dup(ub_as<uint32_t>(odst), 0x7F800000u, zrep);
  xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  prev_pad = 0;
}

__aicore__ __attribute__((always_inline)) inline void slaba_dma_out(__gm__ int32_t* idx, __gm__ float* dist,
                                                                    __ubuf__ int32_t* oidx, __ubuf__ float* odst,
                                                                    int64_t ooff, int32_t n_rows, int32_t ki,
                                                                    int32_t& db, bool* db_in_flight) {
  const int32_t sl = db;
  const uint32_t obytes = uint32_t(n_rows * ki * 4);
  Alu62::wr(obytes, oidx, idx + ooff);
  Alu62::wr(obytes, odst, dist + ooff);
  if (sl == 0) {
    sig_p<PIPE_MTE3, PIPE_S, EVENT_ID2>();
  } else {
    sig_p<PIPE_MTE3, PIPE_S, EVENT_ID3>();
  }
  db_in_flight[sl] = true;
  db = sl ^ 1;
}

__aicore__ __attribute__((always_inline)) inline void slaba_dup_pi_row(
    __ubuf__ float* b_pix, __ubuf__ float* b_piy, __ubuf__ float* b_piz, int32_t eoff, int32_t cal, float pxi,
    float pyi, float pzi) {
  if (cal <= 64) {
    m_set(0ULL, (cal == 64) ? ~0ULL : ((1ULL << cal) - 1ULL));
    v3_dup(b_pix + eoff, pxi, b_piy + eoff, pyi, b_piz + eoff, pzi, 1);
    return;
  }
  Alu62::ms(~0ULL, 0ULL);
  v3_dup(b_pix + eoff, pxi, b_piy + eoff, pyi, b_piz + eoff, pzi, 1);
  int32_t rem_c = cal - 64;
  m_set(0ULL, (rem_c >= 64) ? ~0ULL : ((1ULL << rem_c) - 1ULL));
  v3_dup(b_pix + eoff + 64, pxi, b_piy + eoff + 64, pyi, b_piz + eoff + 64, pzi, 1);
}

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void slaba_refine_axis(
    int ax, const float* dph, const float* dpl, const float* sv, const float* L, float& h_acc, float& l_acc) {
  float dvh = dph[ax];
  float dvl = dpl[ax];
  for (int r = 0; r < 3; ++r) {
    float sr = sv[r];
    float cr = -L[r * 3 + ax];
    if (sr != 0.0f && cr != 0.0f) {
      float asr = (sr < 0.0f) ? -sr : sr;
      float ph = 0.0f;
      float pl = 0.0f;
      if (!(asr <= 2.0f)) {
        F64Pair prod = fp_two_prod(sr, cr);
        ph = prod.h;
        pl = prod.l;
      } else {
        ph = sr * cr;
      }
      F64Pair ts = fp_two_sum(dvh, ph);
      dvh = ts.h;
      dvl = dvl + (ts.l + pl);
    }
  }
  F64Pair sq = fp_two_sqr(dvh);
  float ql = sq.l + (2.0f * dvh * dvl + dvl * dvl);
  if (!(ax == 0)) {
    F64Pair ts = fp_two_sum(h_acc, sq.h);
    h_acc = ts.h;
    l_acc = l_acc + (ts.l + ql);
  } else {
    h_acc = sq.h;
    l_acc = ql;
  }
}

__aicore__ __attribute__((always_inline)) inline void slaba_refine_d2(
    int32_t ii, int32_t jj, float pix_i, float piy_i, float piz_i, const float* sv, const float* L, bool did_wrap,
    float& h_acc, float& l_acc) {
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* px_l = UBF(192192);
  __ubuf__ float* py_l = UBF(192704);
  __ubuf__ float* pz_l = UBF(193216);
  F64Pair p0 = fp_two_sum(pix_i, -px[jj]);
  F64Pair p1 = fp_two_sum(piy_i, -py[jj]);
  F64Pair p2 = fp_two_sum(piz_i, -pz[jj]);
  float dph[3] = {p0.h, p1.h, p2.h};
  float dpl[3] = {p0.l, p1.l, p2.l};
  if (did_wrap) {
    dpl[0] += px_l[ii] - px_l[jj];
    dpl[1] += py_l[ii] - py_l[jj];
    dpl[2] += pz_l[ii] - pz_l[jj];
  }
  h_acc = 0.0f;
  l_acc = 0.0f;
#pragma nounroll
  for (int ax = 0; ax < 3; ++ax) {
    slaba_refine_axis(ax, dph, dpl, sv, L, h_acc, l_acc);
  }
}

__aicore__ __attribute__((always_inline)) inline bool slaba_refine_update_cand(
    int32_t ii, int32_t k, float pix_i, float piy_i, float piz_i, __ubuf__ float* sd, __ubuf__ uint32_t* sj,
    __ubuf__ float* rsx, __ubuf__ float* rsy, __ubuf__ float* rsz, const float* L, bool did_wrap, float rc2_h,
    float rc2_l) {
  int32_t jj = int32_t(sj[k]);
  float sv[3] = {rsx[jj], rsy[jj], rsz[jj]};
  float h_acc = 0.0f;
  float l_acc = 0.0f;
  slaba_refine_d2(ii, jj, pix_i, piy_i, piz_i, sv, L, did_wrap, h_acc, l_acc);
  if (!((h_acc - rc2_h) + (l_acc - rc2_l) < 0.0f)) {
    sd[k] = slaba_inf_f32();
    sj[k] = 0xFFFFFFFFu;
    return true;
  }
  float ed = 0.0f;
  if (h_acc > 0.0f) {
    float r = fp_rsqrt(h_acc);
    float y = h_acc * r;
    F64Pair ysq = fp_two_sqr(y);
    y = y + 0.5f * r * (((h_acc - ysq.h) - ysq.l) + l_acc);
    ed = y;
  }
  sd[k] = ed;
  return false;
}

__aicore__ __attribute__((always_inline)) inline bool slaba_flag_bit(uint64_t f0, uint64_t f1, int32_t k) {
  return (k < 64) ? (((f0 >> k) & 1ULL) != 0ULL) : (((f1 >> (k - 64)) & 1ULL) != 0ULL);
}

__aicore__ __attribute__((always_inline)) inline void slaba_refine_sort_runs(
    __ubuf__ float* sd, __ubuf__ uint32_t* sj, int32_t c, uint64_t f0, uint64_t f1) {
  int32_t k = 0;
  while (k < c) {
    if (!slaba_flag_bit(f0, f1, k)) {
      ++k;
      continue;
    }
    int32_t lo = k;
    while (k < c && slaba_flag_bit(f0, f1, k)) {
      ++k;
    }
    slab_ins_sort_dj(sd, sj, lo, k);
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t slaba_refine_compact(
    __ubuf__ float* sd, __ubuf__ uint32_t* sj, int32_t c) {
  return slab_compact_dj(sd, sj, c, slaba_inf_f32());
}

__aicore__ __attribute__((always_inline)) inline int32_t slaba_refine_row(
    int32_t t, int32_t ii, int32_t c, uint64_t f0, uint64_t f1, int32_t npad, int32_t pad_s, int32_t sub_off,
    const float* L, bool did_wrap, float rc2_h, float rc2_l) {
  __ubuf__ float* px = UBF(1792);
  __ubuf__ float* py = UBF(2368);
  __ubuf__ float* pz = UBF(2944);
  __ubuf__ float* v_sx = UBF(9280);
  __ubuf__ float* v_sy = UBF(17536);
  __ubuf__ float* v_sz = UBF(25792);
  __ubuf__ float* sd = UBF(143296) + t * pad_s;
  __ubuf__ uint32_t* sj = UBU(147456) + t * pad_s;
  __ubuf__ float* rsx = v_sx + (sub_off + t) * npad;
  __ubuf__ float* rsy = v_sy + (sub_off + t) * npad;
  __ubuf__ float* rsz = v_sz + (sub_off + t) * npad;
  float pix_i = px[ii];
  float piy_i = py[ii];
  float piz_i = pz[ii];
  bool dropped = false;
  uint64_t m0 = f0;
  uint64_t m1 = f1;
  while ((m0 | m1) != 0ULL) {
    int32_t k = 0;
    if (!(m0)) {
      k = 64 + ctz64(m1);
      m1 &= (m1 - 1ULL);
    } else {
      k = ctz64(m0);
      m0 &= (m0 - 1ULL);
    }
    if (slaba_refine_update_cand(ii, k, pix_i, piy_i, piz_i, sd, sj, rsx, rsy, rsz, L, did_wrap, rc2_h, rc2_l)) {
      dropped = true;
    }
  }
  slaba_refine_sort_runs(sd, sj, c, f0, f1);
  return dropped ? slaba_refine_compact(sd, sj, c) : c;
}

__aicore__ static int32_t slab_refine_flags_s(const uint64_t* flg0, const uint64_t* flg1, const int32_t* sp_cnt,
                                              int32_t* ocnt, uint64_t pk_geom, float rc2_h, float rc2_l) {
  const int32_t n_rows = int32_t(pk_geom & 0xFFULL);
  const int32_t i0 = int32_t((pk_geom >> 8) & 0xFFULL);
  const int32_t row_lo = int32_t((pk_geom >> 16) & 0xFFULL);
  const int32_t npad = int32_t((pk_geom >> 24) & 0xFFULL);
  const int32_t pad_s = int32_t((pk_geom >> 32) & 0xFFULL);
  const int32_t ki = int32_t((pk_geom >> 40) & 0xFFFFULL);
  const bool did_wrap = (((pk_geom >> 56) & 1ULL) != 0ULL);
  const int32_t sub_off = int32_t((pk_geom >> 57) & 0x1FULL);
  __ubuf__ int32_t* out_num = UBI(184512);
  float L[9];
  slaba_copy_box(UBF(1536), L);
  int32_t max_oc = 0;
  for (int32_t t = 0; t < n_rows; ++t) {
    int32_t c = sp_cnt[t];
    uint64_t f0 = flg0[t];
    uint64_t f1 = flg1[t];
    int32_t oc = c;
    if ((f0 | f1) != 0ULL) {
      oc = slaba_refine_row(t, i0 + t, c, f0, f1, npad, pad_s, sub_off, L, did_wrap, rc2_h, rc2_l);
    }
    ocnt[t] = oc;
    out_num[(i0 - row_lo) + t] = (oc < ki) ? oc : ki;
    max_oc = (oc > max_oc) ? oc : max_oc;
  }
  return max_oc;
}

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_SLABA_COMMON_H_
