/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_MICRO_COMMON_H_
#define PBC_FIXEDK_MICRO_COMMON_H_

#include "pbc_fixedk_core_eft.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct MicroUbBuf {
  __ubuf__ float* ub_pos;
  __ubuf__ float* ub_box;
  __ubuf__ float* v_px;
  __ubuf__ float* v_py;
  __ubuf__ float* v_pz;
  __ubuf__ uint64_t* ub_m3;
  __ubuf__ float* v_dx;
  __ubuf__ float* v_dy;
  __ubuf__ float* v_dz;
  __ubuf__ float* v_tx;
  __ubuf__ float* v_ty;
  __ubuf__ float* v_tz;
  __ubuf__ float* v_d2;
  __ubuf__ float* v_D;
  __ubuf__ uint64_t* ub_mask;
  __ubuf__ int32_t* out_idx;
  __ubuf__ float* out_dst;
  __ubuf__ int32_t* out_num;
};

__aicore__ __attribute__((always_inline)) inline MicroUbBuf make_micro_ub_std() {
  MicroUbBuf ub;
  ub.ub_pos = UBF(0);
  ub.ub_box = UBF(256);
  ub.v_px = UBF(512);
  ub.v_py = UBF(576);
  ub.v_pz = UBF(640);
  ub.ub_m3 = ub_at<uint64_t>(uint64_t(1280));
  ub.v_dx = UBF(2048);
  ub.v_dy = UBF(3136);
  ub.v_dz = UBF(4224);
  ub.v_tx = UBF(5312);
  ub.v_ty = UBF(6912);
  ub.v_tz = UBF(8512);
  ub.v_d2 = UBF(10112);
  ub.v_D = UBF(11200);
  ub.ub_mask = ub_at<uint64_t>(uint64_t(12288));
  ub.out_idx = UBI(UbMapMicro::kIdx);
  ub.out_dst = UBF(UbMapMicro::kDist);
  ub.out_num = UBI(UbMapMicro::kNum);
  return ub;
}

__aicore__ __attribute__((always_inline)) inline MicroUbBuf make_micro_ub_split() {
  MicroUbBuf ub;
  ub.ub_pos = UBF(0);
  ub.ub_box = UBF(256);
  ub.v_px = UBF(512);
  ub.v_py = UBF(576);
  ub.v_pz = UBF(640);
  ub.ub_m3 = ub_as<uint64_t>(UBU(1280));
  ub.v_dx = UBF(2048);
  ub.v_dy = UBF(3072);
  ub.v_dz = UBF(4096);
  ub.v_tx = UBF(5120);
  ub.v_ty = UBF(6656);
  ub.v_tz = UBF(8192);
  ub.v_d2 = UBF(9728);
  ub.v_D = UBF(10752);
  ub.ub_mask = ub_at<uint64_t>(uint64_t(11776));
  ub.out_idx = UBI(UbMapMicro::kIdx);
  ub.out_dst = UBF(UbMapMicro::kDist);
  ub.out_num = UBI(UbMapMicro::kNum);
  return ub;
}

__aicore__ __attribute__((always_inline)) inline uint32_t micro_f32_bits(float v) {
  union {
    float f;
    uint32_t u;
  } cv;
  cv.f = v;
  return cv.u;
}

__aicore__ static void micro_wrap_skew_box(__ubuf__ float* v_dx, __ubuf__ float* v_dy, __ubuf__ float* v_dz,
                                           __ubuf__ float* v_tx, __ubuf__ float* v_ty, __ubuf__ float* v_tz,
                                           float L0_r, float L1_r, float L2_r, float L3_r, float L4_r, float L5_r,
                                           float L6_r, float L7_r, float L8_r, uint8_t vrep = 1) {
  const float adj00 = L4_r * L8_r - L5_r * L7_r;
  const float adj01 = L5_r * L6_r - L3_r * L8_r;
  const float adj02 = L3_r * L7_r - L4_r * L6_r;
  const float adj10 = L2_r * L7_r - L1_r * L8_r;
  const float adj11 = L0_r * L8_r - L2_r * L6_r;
  const float adj12 = L1_r * L6_r - L0_r * L7_r;
  const float adj20 = L1_r * L5_r - L2_r * L4_r;
  const float adj21 = L2_r * L3_r - L0_r * L5_r;
  const float adj22 = L0_r * L4_r - L1_r * L3_r;
  const float det = L0_r * adj00 + L1_r * adj01 + L2_r * adj02;
  const float idet = safe_rcp_f32(det);
  float i0 = adj00 * idet;
  float i1 = adj10 * idet;
  float i2 = adj20 * idet;
  float i3 = adj01 * idet;
  float i4 = adj11 * idet;
  float i5 = adj21 * idet;
  float i6 = adj02 * idet;
  float i7 = adj12 * idet;
  float i8 = adj22 * idet;
  v3_scale_b(v_tx, v_dx, i0, v_ty, v_dx, i1, v_tz, v_dx, i2, vrep);
  v3_axpy_b(v_tx, v_dy, i3, v_ty, v_dy, i4, v_tz, v_dy, i5, vrep);
  v3_axpy_b(v_tx, v_dz, i6, v_ty, v_dz, i7, v_tz, v_dz, i8, vrep);
  v3_rintf_b(v_tx, v_tx, v_ty, v_ty, v_tz, v_tz, vrep);
  v3_axpy_b(v_dx, v_tx, -L0_r, v_dy, v_tx, -L1_r, v_dz, v_tx, -L2_r, vrep);
  v3_axpy_b(v_dx, v_ty, -L3_r, v_dy, v_ty, -L4_r, v_dz, v_ty, -L5_r, vrep);
  v3_axpy_b(v_dx, v_tz, -L6_r, v_dy, v_tz, -L7_r, v_dz, v_tz, -L8_r, vrep);
}

__aicore__ __attribute__((always_inline)) inline bool micro_is_diag_box(float l1, float l2, float l3, float l5,
                                                                        float l6, float l7) {
  bool u_zero = (l1 == 0.0f && l2 == 0.0f && l5 == 0.0f);
  bool l_zero = (l3 == 0.0f && l6 == 0.0f && l7 == 0.0f);
  return u_zero && l_zero;
}

__aicore__ __attribute__((always_inline)) inline void micro_wrap_box(const MicroUbBuf& ub, uint8_t vrep) {
  const float L0_r = ub.ub_box[0];
  const float L1_r = ub.ub_box[1];
  const float L2_r = ub.ub_box[2];
  const float L3_r = ub.ub_box[3];
  const float L4_r = ub.ub_box[4];
  const float L5_r = ub.ub_box[5];
  const float L6_r = ub.ub_box[6];
  const float L7_r = ub.ub_box[7];
  const float L8_r = ub.ub_box[8];
  const bool is_diag = micro_is_diag_box(L1_r, L2_r, L3_r, L5_r, L6_r, L7_r);
  if (!(__builtin_expect(is_diag, 1))) {
    micro_wrap_skew_box(ub.v_dx, ub.v_dy, ub.v_dz, ub.v_tx, ub.v_ty, ub.v_tz, L0_r, L1_r, L2_r, L3_r, L4_r, L5_r, L6_r,
                        L7_r, L8_r, vrep);
  } else {
    float i0 = safe_rcp_f32(L0_r);
    float i4 = safe_rcp_f32(L4_r);
    float i8 = safe_rcp_f32(L8_r);
    v3_scale_b(ub.v_tx, ub.v_dx, i0, ub.v_ty, ub.v_dy, i4, ub.v_tz, ub.v_dz, i8, vrep);
    v3_rintf_b(ub.v_tx, ub.v_tx, ub.v_ty, ub.v_ty, ub.v_tz, ub.v_tz, vrep);
    v3_axpy_b(ub.v_dx, ub.v_tx, -L0_r, ub.v_dy, ub.v_ty, -L4_r, ub.v_dz, ub.v_tz, -L8_r, vrep);
  }
}

__aicore__ __attribute__((always_inline)) inline void micro_setup_m3(__ubuf__ uint64_t* ub_m3, int32_t ni) {
  const uint64_t m_cut = (1ULL << (ni * 3)) - 1ULL;
  ub_m3[0] = 0x0000249249249249ULL & m_cut;
  ub_m3[4] = 0x0000492492492492ULL & m_cut;
  ub_m3[8] = 0x0000924924924924ULL & m_cut;
  sig_p<PIPE_S, PIPE_V, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void micro_deinterleave_pos(const MicroUbBuf& ub) {
  wait_p<PIPE_S, PIPE_V, EVENT_ID0>();
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  va_red(ub_as<uint32_t>(ub.v_px), ub_as<uint32_t>(ub.ub_pos), ub_as<uint32_t>(ub.ub_m3 + 0), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(ub.v_py), ub_as<uint32_t>(ub.ub_pos), ub_as<uint32_t>(ub.ub_m3 + 4), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(ub.v_pz), ub_as<uint32_t>(ub.ub_pos), ub_as<uint32_t>(ub.ub_m3 + 8), 1, 1, 0, 8, 8);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void micro_diff_s8(const MicroUbBuf& ub, int32_t r0_off) {
  va_brcb(ub_as<uint32_t>(ub.v_tx), ub_as<uint32_t>(ub.v_px), 1, 8, 1);
  va_brcb(ub_as<uint32_t>(ub.v_ty), ub_as<uint32_t>(ub.v_py), 1, 8, 1);
  va_brcb(ub_as<uint32_t>(ub.v_tz), ub_as<uint32_t>(ub.v_pz), 1, 8, 1);
  Alu62::sync_v();
  va_sub_s(ub.v_dx, ub.v_px, ub.v_tx + r0_off, 1, 1, 0, 1, 8, 0, 8);
  va_sub_s(ub.v_dy, ub.v_py, ub.v_ty + r0_off, 1, 1, 0, 1, 8, 0, 8);
  va_sub_s(ub.v_dz, ub.v_pz, ub.v_tz + r0_off, 1, 1, 0, 1, 8, 0, 8);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void micro_diff_s16(const MicroUbBuf& ub, int32_t r0_off,
                                                                     uint8_t rep_sub) {
  va_brcb(ub_as<uint32_t>(ub.v_tx), ub_as<uint32_t>(ub.v_px), 1, 8, 2);
  va_brcb(ub_as<uint32_t>(ub.v_ty), ub_as<uint32_t>(ub.v_py), 1, 8, 2);
  va_brcb(ub_as<uint32_t>(ub.v_tz), ub_as<uint32_t>(ub.v_pz), 1, 8, 2);
  Alu62::sync_v();
  va_sub_s(ub.v_dx + 0, ub.v_px + 0, ub.v_tx + r0_off, rep_sub, 2, 0, 1, 16, 0, 8);
  va_sub_s(ub.v_dx + 8, ub.v_px + 8, ub.v_tx + r0_off, rep_sub, 2, 0, 1, 16, 0, 8);
  va_sub_s(ub.v_dy + 0, ub.v_py + 0, ub.v_ty + r0_off, rep_sub, 2, 0, 1, 16, 0, 8);
  va_sub_s(ub.v_dy + 8, ub.v_py + 8, ub.v_ty + r0_off, rep_sub, 2, 0, 1, 16, 0, 8);
  va_sub_s(ub.v_dz + 0, ub.v_pz + 0, ub.v_tz + r0_off, rep_sub, 2, 0, 1, 16, 0, 8);
  va_sub_s(ub.v_dz + 8, ub.v_pz + 8, ub.v_tz + r0_off, rep_sub, 2, 0, 1, 16, 0, 8);
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void micro_dist_and_mask(const MicroUbBuf& ub, float rc2,
                                                                          uint8_t vrep) {
  Alu62::m3b(vrep, ub.v_dx, ub.v_dx, ub.v_d2);
  Alu62::f3b(vrep, ub.v_dy, ub.v_dy, ub.v_d2);
  Alu62::f3b(vrep, ub.v_dz, ub.v_dz, ub.v_d2);
  va_lt(ub_as<uint8_t>(ub.ub_mask), ub.v_d2, rc2, vrep);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  va_sqrt(ub.v_D, ub.v_d2, vrep);
  sig_p<PIPE_V, PIPE_S, EVENT_ID1>();
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void micro_swap_dj(float& d0, float& d1, int32_t& j0, int32_t& j1) {
  if (d0 > d1) {
    float td = d0;
    d0 = d1;
    d1 = td;
    int32_t tj = j0;
    j0 = j1;
    j1 = tj;
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t micro_emit_row_k1(uint32_t rm, __ubuf__ const float* row_d,
                                                                           __ubuf__ int32_t* ri, __ubuf__ float* rd) {
  int32_t bj = ctz32(rm);
  rm &= (rm - 1u);
  float bd = row_d[bj];
  while (rm != 0u) {
    int32_t jj = ctz32(rm);
    rm &= (rm - 1u);
    float dd = row_d[jj];
    if (dd < bd) {
      bd = dd;
      bj = jj;
    }
  }
  ri[0] = bj;
  rd[0] = bd;
  return 1;
}

__aicore__ __attribute__((always_inline)) inline void micro_emit_row_cnt2(uint32_t rm, __ubuf__ const float* row_d,
                                                                          int32_t take, __ubuf__ int32_t* ri,
                                                                          __ubuf__ float* rd) {
  int32_t j0 = ctz32(rm);
  rm &= (rm - 1u);
  int32_t j1 = ctz32(rm);
  float d0 = row_d[j0];
  float d1 = row_d[j1];
  micro_swap_dj(d0, d1, j0, j1);
  ri[0] = j0;
  rd[0] = d0;
  if (take > 1) {
    ri[1] = j1;
    rd[1] = d1;
  }
}

__aicore__ __attribute__((always_inline)) inline void micro_emit_row_cnt3(uint32_t rm, __ubuf__ const float* row_d,
                                                                          int32_t take, __ubuf__ int32_t* ri,
                                                                          __ubuf__ float* rd) {
  int32_t j0 = ctz32(rm);
  rm &= (rm - 1u);
  int32_t j1 = ctz32(rm);
  rm &= (rm - 1u);
  int32_t j2 = ctz32(rm);
  float d0 = row_d[j0];
  float d1 = row_d[j1];
  float d2 = row_d[j2];
  micro_swap_dj(d0, d1, j0, j1);
  micro_swap_dj(d1, d2, j1, j2);
  micro_swap_dj(d0, d1, j0, j1);
  ri[0] = j0;
  rd[0] = d0;
  if (take > 1) {
    ri[1] = j1;
    rd[1] = d1;
  }
  if (take > 2) {
    ri[2] = j2;
    rd[2] = d2;
  }
}

__aicore__ __attribute__((always_inline)) inline void micro_store_sorted(__ubuf__ int32_t* ri, __ubuf__ float* rd,
                                                                         const int32_t* lj, const float* ld,
                                                                         int32_t take, bool pack64) {
  if (!pack64) {
    for (int32_t k = 0; k < take; ++k) {
      ri[k] = lj[k];
      rd[k] = ld[k];
    }
    return;
  }
  __ubuf__ uint64_t* ri64 = ub_as<uint64_t>(ri);
  __ubuf__ uint64_t* rd64 = ub_as<uint64_t>(rd);
  int32_t k = 0;
  while (k + 1 < take) {
    uint32_t d0u = micro_f32_bits(ld[k + 0]);
    uint32_t d1u = micro_f32_bits(ld[k + 1]);
    ri64[k >> 1] = uint64_t(uint32_t(lj[k + 0])) | (uint64_t(uint32_t(lj[k + 1])) << 32);
    rd64[k >> 1] = uint64_t(d0u) | (uint64_t(d1u) << 32);
    k += 2;
  }
  if (k < take) {
    ri[k] = lj[k];
    rd[k] = ld[k];
  }
}

__aicore__ __attribute__((always_inline)) inline void micro_emit_row_gen(uint32_t rm, __ubuf__ const float* row_d,
                                                                         int32_t take, __ubuf__ int32_t* ri,
                                                                         __ubuf__ float* rd, float* ld, int32_t* lj,
                                                                         bool pack64) {
  int32_t c_cur = 0;
  while (rm != 0u) {
    int32_t jj = ctz32(rm);
    rm &= (rm - 1u);
    float dd = row_d[jj];
    int32_t s = c_cur;
    while (s > 0 && ld[s - 1] > dd) {
      ld[s] = ld[s - 1];
      lj[s] = lj[s - 1];
      --s;
    }
    ld[s] = dd;
    lj[s] = jj;
    ++c_cur;
  }
  micro_store_sorted(ri, rd, lj, ld, take, pack64);
}

__aicore__ __attribute__((always_inline)) inline int32_t micro_emit_row(uint32_t rm, int32_t ki,
                                                                        __ubuf__ const float* row_d,
                                                                        __ubuf__ int32_t* ri, __ubuf__ float* rd,
                                                                        float* ld, int32_t* lj, bool pack64) {
  if (ki == 1) { return micro_emit_row_k1(rm, row_d, ri, rd); }
  int32_t cnt = int32_t(popcnt64(uint64_t(rm)));
  int32_t take = (cnt < ki) ? cnt : ki;
  if (cnt == 1) {
    int32_t j0 = ctz32(rm);
    ri[0] = j0;
    rd[0] = row_d[j0];
  } else if (cnt == 2) {
    micro_emit_row_cnt2(rm, row_d, take, ri, rd);
  } else if (cnt == 3) {
    micro_emit_row_cnt3(rm, row_d, take, ri, rd);
  } else {
    micro_emit_row_gen(rm, row_d, take, ri, rd, ld, lj, pack64);
  }
  return take;
}

__aicore__ __attribute__((always_inline)) inline void micro_store_pair_gm(__gm__ int32_t* g_idx, __gm__ float* g_dst,
                                                                          __ubuf__ int32_t* out_idx,
                                                                          __ubuf__ float* out_dst, uint32_t sbytes) {
  uint64_t al_bits = (reinterpret_cast<uint64_t>(g_idx) | reinterpret_cast<uint64_t>(g_dst) | uint64_t(sbytes)) & 31ULL;
  if (al_bits == 0ULL) {
    const uint16_t sblks = uint16_t(sbytes >> 5);
    gm_st_blk(g_idx, out_idx, 0, 1, sblks, 0, 0);
    gm_st_blk(g_dst, out_dst, 0, 1, sblks, 0, 0);
  } else {
    gm_st_b32(g_idx, out_idx, 0, 1, sbytes, 0, 0, 0, 0);
    gm_st_b32(g_dst, out_dst, 0, 1, sbytes, 0, 0, 0, 0);
  }
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_MICRO_COMMON_H_
