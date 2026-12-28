/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDA_TAIL16_H_
#define PBC_FIXEDK_GRIDA_TAIL16_H_

#include "pbc_fixedk_grida_util.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void ft16_vec_sort_step(
    int32_t gn_b, int32_t sl_b, uint8_t rep32_b, uint8_t drep_s, float rc_lo, __ubuf__ int32_t* oi_b,
    __ubuf__ float* od_b, bool* in_flight, bool* dirty_tail) {
  __ubuf__ uint64_t* ub_rmask = ub_at<uint64_t>(uint64_t(119648));
  __ubuf__ uint32_t* off1_512 = UBU(121056);
  __ubuf__ float* b32_d2 = UBF(125152);
  __ubuf__ float* b32_buf = UBF(129312);
  __ubuf__ uint32_t* b32_id = UBU(137568);
  __ubuf__ float* b32_sd = UBF(141728);
  __ubuf__ uint32_t* b32_si = UBU(145888);
  Alu62::mf();
  va_scale_b(b32_d2, b32_d2, -1.0f, rep32_b);
  va_sort(b32_buf, b32_d2, b32_id, uint8_t(gn_b));
  Alu62::sync_v();
  __ubuf__ uint32_t* p32_b = ub_as<uint32_t>(b32_buf);
  va_red(ub_as<uint32_t>(b32_sd), p32_b, p32_b, uint8_t(gn_b), 1, 1, 8, 0);
  va_red(b32_si, p32_b, p32_b, uint8_t(gn_b), 1, 2, 8, 0);
  Alu62::sync_v();
  Alu62::mc();
  m_set(0ULL, uint64_t(gn_b * 32));
  va_red(ub_as<uint32_t>(b32_buf), ub_as<uint32_t>(b32_sd), off1_512, 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sc(rep32_b, -4.7683716e-07f, b32_sd, b32_d2);
  va_le(ub_as<uint8_t>(ub_rmask), b32_sd, -rc_lo, rep32_b);
  va_gt(ub_as<uint8_t>(ub_rmask + 16), b32_sd, -1e36f, rep32_b);
  va_abs(ub_as<float>(b32_id), b32_sd, rep32_b);
  if (in_flight[sl_b]) {
    if (sl_b == 0) { wait_p<PIPE_MTE3, PIPE_V, EVENT_ID2>(); }
    else { wait_p<PIPE_MTE3, PIPE_V, EVENT_ID3>(); }
    in_flight[sl_b] = false;
  }
  if (dirty_tail[sl_b]) {
    va_dup(oi_b, int32_t(-1), 32);
    va_dup_b(ub_as<uint32_t>(od_b), 0x7F800000u, 32);
    dirty_tail[sl_b] = false;
  }
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_or_s(ub_as<uint16_t>(oi_b), ub_as<uint16_t>(b32_si), ub_as<uint16_t>(b32_si),
          uint8_t(gn_b), 1, 1, 1, drep_s, 4, 4);
  Alu62::mf();
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void ft16_vec_mask_step(
    int32_t gn_b, uint8_t rep32_b, uint8_t drep_s, __ubuf__ float* od_b) {
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(119392));
  __ubuf__ uint64_t* ub_rmask = ub_at<uint64_t>(uint64_t(119648));
  __ubuf__ float* b32_d2 = UBF(125152);
  __ubuf__ float* b32_buf = UBF(129312);
  __ubuf__ uint32_t* b32_id = UBU(137568);
  __ubuf__ float* b32_sd = UBF(141728);
  __ubuf__ uint32_t* b32_si = UBU(145888);
  __ubuf__ float* b32_diff = b32_buf + 1040;
  Alu62::s3(rep32_b, b32_sd, b32_buf, b32_diff);
  va_sqrt(ub_as<float>(b32_id), ub_as<float>(b32_id), rep32_b);
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_and(ub_as<uint16_t>(ub_rmask), ub_as<uint16_t>(ub_rmask), ub_as<uint16_t>(ub_rmask + 16), 1);
  va_and(ub_as<uint16_t>(b32_si), ub_as<uint16_t>(ub_rmask + 16), ub_as<uint16_t>(ub_tmask + 16), 1);
  Alu62::mf();
  Alu62::sync_v();
  Alu62::s3(rep32_b, b32_diff, b32_d2, b32_diff);
  va_sel_s(b32_sd, ub_as<float>(b32_id), ub_as<uint8_t>(ub_rmask + 16), rep32_b, 1, 1, 1, 8, 8, 1, 1);
  Alu62::sync_v();
  va_le(ub_as<uint8_t>(ub_tmask), b32_diff, 0.0f, rep32_b);
  Alu62::mn();
  Alu62::ms(~0ULL, 0ULL);
  va_or_s(ub_as<uint16_t>(od_b), ub_as<uint16_t>(b32_sd), ub_as<uint16_t>(b32_sd),
          uint8_t(gn_b), 1, 1, 1, drep_s, 4, 4);
  Alu62::sync_v();
  va_and(ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(ub_tmask), ub_as<uint16_t>(b32_si), 1);
  Alu62::mf();
}

__aicore__ __attribute__((always_inline)) inline void ft16_check_half(
    int32_t q_idx, uint32_t rv, uint32_t tv, int32_t ki, const int32_t* qb_orig, const int32_t* qb_kcnt,
    int32_t& ub_def_cnt) {
  if ((rv | tv) == 0u) { return; }
  __ubuf__ uint32_t* ub_def = UBU(120032);
  const int32_t k0 = qb_kcnt[q_idx];
  const int32_t chk0 = (k0 < ki + 1) ? k0 : (ki + 1);
  const uint32_t tm = (chk0 > 1) ? (tv & uint32_t((1ULL << (chk0 - 1)) - 1ULL)) : 0u;
  if (rv != 0u || tm != 0u) {
    ub_def[ub_def_cnt * 3 + 0] = uint32_t(qb_orig[q_idx]);
    ub_def[ub_def_cnt * 3 + 1] = (uint32_t(k0) << 1) | (rv != 0u ? 1u : 0u);
    ub_def[ub_def_cnt * 3 + 2] = tm;
    ++ub_def_cnt;
  }
}

__aicore__ __attribute__((always_inline)) inline void ft16_collect_defer(
    __gm__ uint32_t* gm_defer, int32_t gn_b, int32_t nw_b, int32_t ki, const int32_t* qb_orig, const int32_t* qb_kcnt,
    int32_t& gm_def_cnt, int32_t& ub_def_cnt) {
  __ubuf__ uint64_t* ub_tmask = ub_at<uint64_t>(uint64_t(119392));
  __ubuf__ uint64_t* ub_rmask = ub_at<uint64_t>(uint64_t(119648));
  __ubuf__ uint32_t* ub_def = UBU(120032);
  for (int32_t w = 0; w < nw_b; ++w) {
    const uint64_t rw = ub_rmask[w];
    const uint64_t tw = ub_tmask[w];
    if ((rw | tw) == 0ULL) { continue; }
    const int32_t q0 = w << 1;
    ft16_check_half(q0, uint32_t(rw), uint32_t(tw), ki, qb_orig, qb_kcnt, ub_def_cnt);
    if (q0 + 1 < gn_b) {
      ft16_check_half(q0 + 1, uint32_t(rw >> 32), uint32_t(tw >> 32), ki, qb_orig, qb_kcnt, ub_def_cnt);
    }
  }
  if (ub_def_cnt >= 48) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
    gm_write_a(gm_defer + int64_t(gm_def_cnt) * 3, ub_def, uint32_t(ub_def_cnt * 12));
    gm_def_cnt += ub_def_cnt;
    ub_def_cnt = 0;
    xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
  }
}

__aicore__ __attribute__((always_inline)) inline void ft16_store_results(
    __gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk, int32_t gn_b, int32_t slot_stride,
    int32_t db16, const int32_t* qb_ok, __ubuf__ int32_t* oi_b, __ubuf__ float* od_b, __ubuf__ int32_t* on_b) {
  const int64_t b = int64_t(bnk >> 48);
  const int64_t n_atoms = int64_t((bnk >> 16) & 0xFFFFFFFFULL);
  const int64_t k_val = int64_t(bnk & 0xFFFFULL);
  const uint32_t rbytes = uint32_t(int32_t(k_val) * 4);
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
  for (int32_t q = 0; q < gn_b; ++q) {
    const int64_t oi = b * n_atoms + qb_ok[q];
    const int64_t oo = oi * k_val;
    Alu62::wr(rbytes, oi_b + q * slot_stride, idx + oo);
    Alu62::wr(rbytes, od_b + q * slot_stride, dist + oo);
    gm_st_b32(num + oi, on_b + q * 8, 0, 1, 4u, 0, 0, 0, 0);
  }
  if (db16 == 0) {
    sig_p<PIPE_MTE3, PIPE_V, EVENT_ID2>();
  } else {
    sig_p<PIPE_MTE3, PIPE_V, EVENT_ID3>();
  }
}

__aicore__ __attribute__((always_inline)) inline uint64_t ft16_pack_state(
    int32_t db16, const bool* in_flight, const bool* dirty_tail, int32_t gm_def_cnt, int32_t ub_def_cnt) {
  uint64_t st = (uint64_t(db16) << 8) | (uint64_t(uint32_t(gm_def_cnt)) << 16) |
                (uint64_t(uint32_t(ub_def_cnt)) << 40);
  if (in_flight[0]) { st |= (1ULL << 9); }
  if (in_flight[1]) { st |= (1ULL << 10); }
  if (dirty_tail[0]) { st |= (1ULL << 11); }
  if (dirty_tail[1]) { st |= (1ULL << 12); }
  return st;
}

__aicore__ static void cell_flush_tail16(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num,
                                         __gm__ uint32_t* gm_defer, uint64_t bnk, uint64_t& fl_state, float rc_lo,
                                         const int32_t* qb_ok) {
  const int32_t gn_b = int32_t(fl_state & 0xFFULL);
  if (gn_b <= 0) { return; }
  const int32_t ki = int32_t(bnk & 0xFFFFULL);
  int32_t db16 = int32_t((fl_state >> 8) & 1ULL);
  bool in_flight[2] = {((fl_state >> 9) & 1ULL) != 0ULL, ((fl_state >> 10) & 1ULL) != 0ULL};
  bool dirty_tail[2] = {((fl_state >> 11) & 1ULL) != 0ULL, ((fl_state >> 12) & 1ULL) != 0ULL};
  int32_t gm_def_cnt = int32_t((fl_state >> 16) & 0xFFFFFFULL);
  int32_t ub_def_cnt = int32_t((fl_state >> 40) & 0xFFFFFFULL);
  const int32_t* qb_kcnt = qb_ok + 32;
  const int32_t slot_stride = (ki <= 32) ? 32 : ((ki <= 64) ? 64 : 128);
  const uint8_t rep32_b = uint8_t((gn_b + 1) >> 1);
  const uint8_t drep_s = (slot_stride == 32) ? 4 : ((slot_stride == 64) ? 8 : 16);
  __ubuf__ int32_t* oi_b = (db16 == 0) ? UBI(150048) : UBI(158240);
  __ubuf__ float* od_b = (db16 == 0) ? UBF(166432) : UBF(174624);
  __ubuf__ int32_t* on_b = (db16 == 0) ? UBI(182816) : UBI(183840);
  ft16_vec_sort_step(gn_b, db16, rep32_b, drep_s, rc_lo, oi_b, od_b, in_flight, dirty_tail);
  ft16_vec_mask_step(gn_b, rep32_b, drep_s, od_b);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  for (int32_t q = 0; q < gn_b; ++q) {
    const int32_t k_cur = qb_kcnt[q];
    on_b[q * 8] = (k_cur < ki) ? k_cur : ki;
  }
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
  ft16_collect_defer(gm_defer, gn_b, int32_t(rep32_b), ki, qb_ok, qb_kcnt, gm_def_cnt, ub_def_cnt);
  ft16_store_results(idx, dist, num, bnk, gn_b, slot_stride, db16, qb_ok, oi_b, od_b, on_b);
  in_flight[db16] = true;
  fl_state = ft16_pack_state(db16 ^ 1, in_flight, dirty_tail, gm_def_cnt, ub_def_cnt);
}

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void cbnd_vec_compact(int32_t max_hi_b, int32_t cz, float l8) {
  __ubuf__ uint64_t* ub_pvm_a = ub_as<uint64_t>(UBF(184864));
  __ubuf__ uint64_t* ub_pvm_b = ub_pvm_a + 64;
  __ubuf__ uint64_t* ub_pvm_ab = ub_pvm_a + 128;
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  const int32_t scan_al = (max_hi_b + 63) & ~63;
  const uint8_t rep_pool = uint8_t(scan_al >> 6);
  __ubuf__ float* ws_fast = UBF(84512);
  Alu62::mf();
  va_or(ub_as<uint16_t>(ub_pvm_ab), ub_as<uint16_t>(ub_pvm_a), ub_as<uint16_t>(ub_pvm_b), 2);
  Alu62::dp(1, -l8, ws_fast + 2304);
  va_dup_b(ws_fast + 2368, 0.0f, 1);
  if (rep_pool > 0) {
    m_cmp(ws_fast + 2368);
    __ubuf__ uint8_t* sh_m = ub_as<uint8_t>((cz == 0) ? ub_pvm_b : ub_pvm_a);
    va_sel_s(ws_fast, ws_fast + 2304, sh_m, rep_pool, 1, 1, 1, 8, 0, 1, 1);
    Alu62::sync_v();
    Alu62::a3(rep_pool, UBF(27936), ws_fast, ws_fast);
    m_cmp(UBF(119904));
    Alu62::sync_v();
    Alu62::mc();
    m_set(0ULL, uint64_t(scan_al));
    va_red(ub_as<uint32_t>(UBF(74016)), ub_as<uint32_t>(UBF(9504)), ub_as<uint32_t>(ub_pvm_ab), 1, 1, 0, 8, 8);
    va_red(ub_as<uint32_t>(UBF(76640)), ub_as<uint32_t>(UBF(18720)), ub_as<uint32_t>(ub_pvm_ab), 1, 1, 0, 8, 8);
    va_red(ub_as<uint32_t>(UBF(79264)), ub_as<uint32_t>(ws_fast), ub_as<uint32_t>(ub_pvm_ab), 1, 1, 0, 8, 8);
    va_red(UBU(81888), ub_as<uint32_t>(UBI(37152)), ub_as<uint32_t>(ub_pvm_ab), 1, 1, 0, 8, 8);
    Alu62::sync_v();
    Alu62::mf();
  }
}

__aicore__ static uint64_t cell_compact_bnd(const int32_t* seg_lo, const int32_t* seg_hi, const int32_t* b_lo2,
                                            const int32_t* b_hi2, uint64_t pk1, uint64_t pk2, float L8,
                                            uint64_t* vm_out) {
  const int32_t np = int32_t(pk1 & 0xFFFFULL);
  const int32_t center_k = int32_t((pk1 >> 16) & 0xFFFFULL);
  const int32_t gi_lo_plus_base = int32_t(pk1 >> 32);
  const int32_t cz = int32_t((pk2 >> 32) & 0xFFFFULL);
  __ubuf__ uint64_t* ub_pvm_a = ub_as<uint64_t>(UBF(184864));
  __ubuf__ uint64_t* ub_pvm_b = ub_pvm_a + 64;
  int32_t tot_acc = 0;
  int32_t center_m0 = -1;
  int32_t max_hi_b = 0;
  for (int k = 0; k < np; ++k) {
    const int32_t a0 = seg_lo[k];
    const int32_t a1 = seg_hi[k];
    const int32_t b0 = b_lo2[k];
    const int32_t b1 = b_hi2[k];
    const int32_t la = (a1 > a0) ? (a1 - a0) : 0;
    const int32_t lb = (b1 > b0) ? (b1 - b0) : 0;
    if (k == center_k) {
      center_m0 = (cz == 0) ? (tot_acc + (gi_lo_plus_base - a0)) : (tot_acc + lb + (gi_lo_plus_base - a0));
    }
    tot_acc += la + lb;
    if (a1 > a0) {
      if (a1 > max_hi_b) { max_hi_b = a1; }
      grida_set_bit_range_ub(ub_pvm_a, a0, a1);
    }
    if (b1 > b0) {
      if (b1 > max_hi_b) { max_hi_b = b1; }
      grida_set_bit_range_ub(ub_pvm_b, b0, b1);
    }
  }
  cbnd_vec_compact(max_hi_b, cz, L8);
  grida_fill_vm4(vm_out, tot_acc);
  return (uint64_t(uint32_t(tot_acc)) << 32) | uint32_t(center_m0);
}

struct GsegState {
  __ubuf__ float* dst_x;
  __ubuf__ float* dst_y;
  __ubuf__ float* dst_z;
  __ubuf__ uint32_t* dst_id;
  uint64_t* vm_out;
  int32_t m_al;
  int32_t m_tight;
  int32_t center_m0;
  int32_t center_m0_tight;
  bool can_shift_direct;
};

__aicore__ __attribute__((always_inline)) inline void gseg_copy_chunk(
    GsegState& st, int32_t lo, int32_t hi, bool is_center, int32_t gi_lo_pool, float sz) {
  if (lo >= hi) { return; }
  __ubuf__ float* ub_px = UBF(9504);
  __ubuf__ float* ub_py = UBF(18720);
  __ubuf__ float* ub_pz = UBF(27936);
  __ubuf__ int32_t* ub_pid = UBI(37152);
  const int32_t lo_a = lo & ~7;
  const int32_t hi_a = (hi + 7) & ~7;
  const int32_t len_a = hi_a - lo_a;
  const uint8_t srep = uint8_t((len_a + 63) >> 6);
  if (st.can_shift_direct) {
    va_or(ub_as<uint16_t>(st.dst_x + st.m_al), ub_as<uint16_t>(ub_px + lo_a), ub_as<uint16_t>(ub_px + lo_a), srep);
    va_or(ub_as<uint16_t>(st.dst_y + st.m_al), ub_as<uint16_t>(ub_py + lo_a), ub_as<uint16_t>(ub_py + lo_a), srep);
    va_or(ub_as<uint16_t>(st.dst_z + st.m_al), ub_as<uint16_t>(ub_pz + lo_a), ub_as<uint16_t>(ub_pz + lo_a), srep);
  } else {
    va_scale(st.dst_x + st.m_al, ub_px + lo_a, -1.0f, srep);
    va_scale(st.dst_y + st.m_al, ub_py + lo_a, -1.0f, srep);
    va_scale(st.dst_z + st.m_al, ub_pz + lo_a, -1.0f, srep);
    va_or(ub_as<uint16_t>(UBF(184864) + st.m_al), ub_as<uint16_t>(ub_px + lo_a), ub_as<uint16_t>(ub_px + lo_a), srep);
    va_or(ub_as<uint16_t>(UBF(187744) + st.m_al), ub_as<uint16_t>(ub_py + lo_a), ub_as<uint16_t>(ub_py + lo_a), srep);
    va_or(ub_as<uint16_t>(UBF(190624) + st.m_al), ub_as<uint16_t>(ub_pz + lo_a), ub_as<uint16_t>(ub_pz + lo_a), srep);
  }
  va_or(ub_as<uint16_t>(st.dst_id + st.m_al), ub_as<uint16_t>(ub_pid + lo_a), ub_as<uint16_t>(ub_pid + lo_a), srep);
  if (st.can_shift_direct && sz != 0.0f) {
    bar_v();
    va_bias(st.dst_z + st.m_al, st.dst_z + st.m_al, sz, srep);
  }
  if (is_center) {
    st.center_m0 = st.m_al + (gi_lo_pool - lo_a);
    st.center_m0_tight = st.m_tight + (gi_lo_pool - lo);
  }
  grida_or_bit_range(st.vm_out, st.m_al + (lo - lo_a), st.m_al + (hi - lo_a));
  st.m_al += len_a;
  st.m_tight += (hi - lo);
}

__aicore__ __attribute__((always_inline)) inline void gseg_gather_z_bnd(
    GsegState& st, const int32_t* p_delta_a, const int32_t* dcz, int32_t np, int32_t center_k, int32_t ndz,
    int32_t cz, int32_t nz, float l8) {
  __ubuf__ int32_t* ub_pcs = UBI(0);
  const int32_t pcs_stride = 264;
  for (int k = 0; k < np; ++k) {
    int32_t p_delta = p_delta_a[k];
    for (int az = 0; az < ndz; ++az) {
      int32_t z = dcz[az];
      float sz_cur = 0.0f;
      if (st.can_shift_direct) {
        if (cz == 0 && z == nz - 1) { sz_cur = -l8; }
        else if (cz == nz - 1 && z != 0) { sz_cur = -l8; }
      }
      int32_t lo = ub_pcs[k * pcs_stride + z] + p_delta;
      int32_t hi = ub_pcs[k * pcs_stride + z + 1] + p_delta;
      gseg_copy_chunk(st, lo, hi, (k == center_k && z == cz), lo, sz_cur);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void gseg_compact_out(GsegState& st) {
  __ubuf__ uint64_t* ub_cvm = ub_at<uint64_t>(uint64_t(196384));
  for (int i = 0; i < 8; ++i) {
    ub_cvm[i] = st.vm_out[i];
  }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::sync_v();
  Alu62::mc();
  m_set(0ULL, uint64_t(st.m_al));
  va_red(ub_as<uint32_t>(UBF(74016)), ub_as<uint32_t>(UBF(184864)), ub_as<uint32_t>(ub_cvm), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(UBF(76640)), ub_as<uint32_t>(UBF(187744)), ub_as<uint32_t>(ub_cvm), 1, 1, 0, 8, 8);
  va_red(ub_as<uint32_t>(UBF(79264)), ub_as<uint32_t>(UBF(190624)), ub_as<uint32_t>(ub_cvm), 1, 1, 0, 8, 8);
  va_red(UBU(81888), UBU(193504), ub_as<uint32_t>(ub_cvm), 1, 1, 0, 8, 8);
  Alu62::sync_v();
  Alu62::mf();
  st.m_al = st.m_tight;
  st.center_m0 = st.center_m0_tight;
  for (int i = 0; i < 10; ++i) {
    st.vm_out[i] = 0ULL;
  }
  grida_fill_vm4(st.vm_out, st.m_al);
}

__aicore__ static uint64_t cell_gather_segs(const int32_t* seg_lo, const int32_t* seg_hi, const int32_t* p_delta_a,
                                            const int32_t* dcz, uint64_t pk1, uint64_t pk2, float L8,
                                            uint64_t* vm_out) {
  const int32_t np = int32_t(pk1 & 0xFFULL);
  const int32_t center_k = int32_t((pk1 >> 8) & 0xFFULL);
  const int32_t ndz = int32_t((pk1 >> 16) & 0xFFULL);
  const bool can_shift_direct = (((pk1 >> 24) & 1ULL) != 0ULL);
  const bool z_interior = (((pk1 >> 25) & 1ULL) != 0ULL);
  const int32_t gi_lo = int32_t(pk1 >> 32);
  const int32_t m_tot = int32_t(pk2 & 0xFFFFULL);
  const int32_t m_al_est = int32_t((pk2 >> 16) & 0xFFFFULL);
  const int32_t cz = int32_t((pk2 >> 32) & 0xFFFFULL);
  const int32_t nz = int32_t((pk2 >> 48) & 0xFFFFULL);
  for (int i = 0; i < 10; ++i) {
    vm_out[i] = 0ULL;
  }
  const bool do_compact = can_shift_direct && (m_tot > 0) && (m_al_est > 256) && (m_tot <= 256);
  GsegState st;
  st.dst_x = do_compact ? UBF(184864) : UBF(74016);
  st.dst_y = do_compact ? UBF(187744) : UBF(76640);
  st.dst_z = do_compact ? UBF(190624) : UBF(79264);
  st.dst_id = do_compact ? UBU(193504) : UBU(81888);
  st.vm_out = vm_out;
  st.m_al = 0;
  st.m_tight = 0;
  st.center_m0 = -1;
  st.center_m0_tight = -1;
  st.can_shift_direct = can_shift_direct;
  Alu62::mf();
  if (!z_interior) {
    gseg_gather_z_bnd(st, p_delta_a, dcz, np, center_k, ndz, cz, nz, L8);
  } else {
    for (int k = 0; k < np; ++k) {
      gseg_copy_chunk(st, seg_lo[k], seg_hi[k], (k == center_k), gi_lo + p_delta_a[k], 0.0f);
    }
  }
  if (!do_compact) {
    Alu62::sync_v();
  } else {
    gseg_compact_out(st);
  }
  return (uint64_t(uint32_t(st.m_al)) << 32) | uint32_t(st.center_m0);
}

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_GRIDA_TAIL16_H_
