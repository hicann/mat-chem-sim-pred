/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDA_UTIL_H_
#define PBC_FIXEDK_GRIDA_UTIL_H_

#include "pbc_fixedk_grid_decls.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct CellWsPtrs {
  __gm__ int32_t* pcnt;
  __gm__ float* tx;
  __gm__ float* ty;
  __gm__ float* tz;
  __gm__ int32_t* tid;
  __gm__ int32_t* tcid;
  __gm__ int32_t* cstart;
  __gm__ float* sx;
  __gm__ float* sy;
  __gm__ float* sz;
  __gm__ int32_t* sid;
  __gm__ float* bflags;
  __gm__ int32_t* pstart;
};

__aicore__ __attribute__((always_inline)) inline void grida_init_ws_ptrs(
    CellWsPtrs& ws, __gm__ uint32_t* workspace, int32_t s_tot, int32_t n_al, int32_t w_cnt) {
  const int64_t off_tx = int64_t(s_tot) * 64;
  const int64_t off_ty = off_tx + n_al;
  const int64_t off_tz = off_ty + n_al;
  const int64_t off_tid = off_tz + n_al;
  const int64_t off_tcid = off_tid + n_al;
  const int64_t off_cstart = off_tcid + n_al;
  const int64_t off_sx = off_cstart + (LimitSpec::kHashSlots + 32);
  const int64_t off_sy = off_sx + n_al;
  const int64_t off_sz = off_sy + n_al;
  const int64_t off_sid = off_sz + n_al;
  const int64_t off_bflags = off_sid + n_al;
  ws.pcnt = reinterpret_cast<__gm__ int32_t*>(workspace);
  ws.tx = reinterpret_cast<__gm__ float*>(workspace + off_tx);
  ws.ty = reinterpret_cast<__gm__ float*>(workspace + off_ty);
  ws.tz = reinterpret_cast<__gm__ float*>(workspace + off_tz);
  ws.tid = reinterpret_cast<__gm__ int32_t*>(workspace + off_tid);
  ws.tcid = reinterpret_cast<__gm__ int32_t*>(workspace + off_tcid);
  ws.cstart = reinterpret_cast<__gm__ int32_t*>(workspace + off_cstart);
  ws.sx = reinterpret_cast<__gm__ float*>(workspace + off_sx);
  ws.sy = reinterpret_cast<__gm__ float*>(workspace + off_sy);
  ws.sz = reinterpret_cast<__gm__ float*>(workspace + off_sz);
  ws.sid = reinterpret_cast<__gm__ int32_t*>(workspace + off_sid);
  ws.bflags = reinterpret_cast<__gm__ float*>(workspace + off_bflags);
  ws.pstart = reinterpret_cast<__gm__ int32_t*>(workspace + off_bflags + int64_t(w_cnt) * 8);
}

__aicore__ __attribute__((always_inline)) inline void grida_mrg4_group(
    __ubuf__ float* src_p, __ubuf__ float* dst_p, int32_t g, int32_t cur_runs, int32_t run_len, int32_t tot_e) {
  int32_t rem = cur_runs - g;
  int32_t ways = (rem >= 4) ? 4 : rem;
  int32_t base_off = g * run_len;
  if (ways == 1) {
    int32_t len = tot_e - base_off;
    uint8_t c_rep = uint8_t((len * 2 + 63) >> 6);
    va_bias(dst_p + base_off * 2, src_p + base_off * 2, 0.0f, c_rep);
    return;
  }
  __ubuf__ float* srcs[4] = {
      src_p + base_off * 2, src_p + base_off * 2, src_p + base_off * 2, src_p + base_off * 2};
  uint64_t src1 = 0ULL;
  uint64_t vmask = 0ULL;
  for (int32_t w = 0; w < ways; ++w) {
    int32_t r_off = (g + w) * run_len;
    int32_t r_len = tot_e - r_off;
    if (r_len > run_len) { r_len = run_len; }
    srcs[w] = src_p + r_off * 2;
    src1 |= (uint64_t(r_len) << (w * 16));
    vmask |= (1ULL << w);
  }
  va_mrg4(dst_p + base_off * 2, srcs, src1, 1ULL | (vmask << 8));
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ float* grida_mrg4_runs(
    __ubuf__ float* src_p, __ubuf__ float* dst_p, int32_t n_blk32, int32_t tot_e) {
  int32_t cur_runs = n_blk32;
  int32_t run_len = 32;
  while (cur_runs > 1) {
    int32_t next_runs = 0;
    for (int32_t g = 0; g < cur_runs; g += 4) {
      grida_mrg4_group(src_p, dst_p, g, cur_runs, run_len, tot_e);
      ++next_runs;
    }
    Alu62::sync_v();
    __ubuf__ float* tmp_p = src_p;
    src_p = dst_p;
    dst_p = tmp_p;
    cur_runs = next_runs;
    run_len *= 4;
  }
  return src_p;
}

__aicore__ __attribute__((always_inline)) inline void grida_zero_perm_tail(
    __ubuf__ uint32_t* ub_perm, int32_t cnt, int32_t cnt_pad) {
  for (int32_t d = cnt; d < cnt_pad; ++d) {
    ub_perm[d] = 0u;
  }
}

__aicore__ __attribute__((always_inline)) inline void grida_fill_uoff64(__ubuf__ uint32_t* p_uoff) {
  __ubuf__ uint64_t* p_u64 = ub_as<uint64_t>(p_uoff);
  for (int32_t k = 0; k < 64; k += 2) {
    p_u64[k >> 1] = uint64_t(k << 2) | (uint64_t((k + 1) << 2) << 32);
  }
}

__aicore__ __attribute__((always_inline)) inline void grida_expand_uoff(__ubuf__ uint32_t* p_uoff, uint8_t s_rep) {
  const int32_t sr_i = int32_t(s_rep);
  for (int32_t d = 1; d < sr_i; d <<= 1) {
    int32_t r = sr_i - d;
    if (r > d) { r = d; }
    va_bias_b(ub_as<int32_t>(p_uoff + d * 64), ub_as<int32_t>(p_uoff), int32_t(d * 256), uint8_t(r));
  }
}

__aicore__ __attribute__((always_inline)) inline void grida_write_pstart(
    __gm__ int32_t* gm_pstart, __ubuf__ int32_t* ub_ccnt, int32_t c0, int32_t c1, int32_t nz_p2, int32_t tp_p2) {
  if (tp_p2 > 4000 || nz_p2 <= 0) { return; }
  int32_t p0_s = safe_div_i32(c0 + nz_p2 - 1, nz_p2);
  int32_t np_s = 0;
  __ubuf__ int32_t* ub_ps = UBI(190464);
  for (int32_t cp = p0_s * nz_p2; cp < c1; cp += nz_p2) {
    ub_ps[np_s++] = ub_ccnt[cp - c0];
  }
  if (np_s > 0) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    gm_write_a(gm_pstart + p0_s, ub_ps, uint32_t(np_s * 4));
  }
}

__aicore__ __attribute__((always_inline)) inline void grida_set_bit_range_ub(
    __ubuf__ uint64_t* dst, int32_t lo, int32_t hi) {
  const int32_t w0 = lo >> 6;
  const int32_t w1 = (hi - 1) >> 6;
  if (w0 == w1) {
    const int32_t nb = hi - lo;
    dst[w0] = (nb == 64) ? ~0ULL : (((1ULL << nb) - 1ULL) << (lo & 63));
    return;
  }
  dst[w0] = (~0ULL << (lo & 63));
  for (int32_t w = w0 + 1; w < w1; ++w) {
    dst[w] = ~0ULL;
  }
  const int32_t rem = hi - (w1 << 6);
  dst[w1] = (rem == 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__aicore__ __attribute__((always_inline)) inline void grida_or_bit_range(uint64_t* dst, int32_t lo, int32_t hi) {
  const int32_t w0 = lo >> 6;
  const int32_t w1 = (hi - 1) >> 6;
  if (w0 == w1) {
    const int32_t nb = hi - lo;
    dst[w0] |= (nb == 64) ? ~0ULL : (((1ULL << nb) - 1ULL) << (lo & 63));
    return;
  }
  dst[w0] |= (~0ULL << (lo & 63));
  for (int32_t w = w0 + 1; w < w1; ++w) {
    dst[w] |= ~0ULL;
  }
  const int32_t rem = hi - (w1 << 6);
  dst[w1] |= (rem == 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
}

__aicore__ __attribute__((always_inline)) inline void grida_fill_vm4(uint64_t* vm_out, int32_t m_al) {
  vm_out[0] = (m_al >= 64) ? ~0ULL : ((m_al > 0) ? ((1ULL << m_al) - 1ULL) : 0ULL);
  vm_out[1] = (m_al >= 128) ? ~0ULL : ((m_al > 64) ? ((1ULL << (m_al - 64)) - 1ULL) : 0ULL);
  vm_out[2] = (m_al >= 192) ? ~0ULL : ((m_al > 128) ? ((1ULL << (m_al - 128)) - 1ULL) : 0ULL);
  vm_out[3] = (m_al >= 256) ? ~0ULL : ((m_al > 192) ? ((1ULL << (m_al - 192)) - 1ULL) : 0ULL);
}

__aicore__ static bool cell_invert_box() {
  __ubuf__ float* ub_box = UBF(0);
  float mat[9];
  float inv[9];
  float inv_l[9];
  for (int t = 0; t < 9; ++t) {
    mat[t] = ub_box[t];
  }
  const bool is_diag = LatticeOps::invert_ds(mat, inv, inv_l);
  for (int t = 0; t < 9; ++t) {
    ub_box[16 + t] = inv[t];
  }
  return is_diag;
}

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct Pass1Ctx {
  CellWsPtrs ws;
  int32_t wid;
  int32_t w_cnt;
  int32_t n_chunks;
  int32_t nx;
  int32_t ny;
  int32_t nz;
  int32_t cpp;
  int32_t w_lo;
  int32_t w_hi;
  bool pack_cid_id;
  bool is_diag;
  bool local_in_unit;
  float local_max_p;
  uint64_t cpp_mul;
  float l0;
  float l4;
  float l8;
  float inv[9];
};

__aicore__ __attribute__((always_inline)) inline void p1_init_ctx(
    Pass1Ctx& ctx, __gm__ uint32_t* workspace, uint64_t pk_w, uint64_t pk_grid, uint64_t pk_off) {
  const int32_t ni = int32_t(pk_w & 0xFFFFFFFFULL);
  ctx.wid = int32_t((pk_w >> 32) & 0xFFULL);
  ctx.w_cnt = int32_t((pk_w >> 40) & 0xFFULL);
  ctx.n_chunks = int32_t((pk_w >> 48) & 0x3FFFULL);
  ctx.pack_cid_id = (((pk_w >> 62) & 1ULL) != 0ULL);
  ctx.is_diag = (((pk_w >> 63) & 1ULL) != 0ULL);
  ctx.nx = int32_t(pk_grid & 0xFFFFULL);
  ctx.ny = int32_t((pk_grid >> 16) & 0xFFFFULL);
  ctx.nz = int32_t((pk_grid >> 32) & 0xFFFFULL);
  ctx.cpp = int32_t((pk_grid >> 48) & 0xFFFFULL);
  const int32_t per_w = int32_t(pk_off & 0xFFFFFFFFULL);
  const int32_t n_al = int32_t(pk_off >> 32);
  grida_init_ws_ptrs(ctx.ws, workspace, ctx.w_cnt * ctx.n_chunks, n_al, ctx.w_cnt);
  __ubuf__ float* ub_box = UBF(0);
  ctx.l0 = ub_box[0];
  ctx.l4 = ub_box[4];
  ctx.l8 = ub_box[8];
  for (int t = 0; t < 9; ++t) {
    ctx.inv[t] = ub_box[16 + t];
  }
  int64_t cpp64 = int64_t(ctx.cpp);
  ctx.cpp_mul = uint64_t(safe_div_i64(int64_t(0x100000000LL) + cpp64 - 1LL, cpp64));
  ctx.local_in_unit = ctx.is_diag;
  ctx.local_max_p = 0.0f;
  ctx.w_lo = ctx.wid * per_w;
  ctx.w_hi = ctx.w_lo + per_w;
  if (ctx.w_hi > ni) { ctx.w_hi = ni; }
}

__aicore__ __attribute__((always_inline)) inline void p1_gather_xyz(int32_t cnt_pad) {
  __ubuf__ float* ub_pos = UBF(0);
  __ubuf__ float* ub_x = UBF(36864);
  __ubuf__ float* ub_y = UBF(49152);
  __ubuf__ float* ub_z = UBF(61440);
  __ubuf__ uint32_t* ub_off3 = UBU(172544);
  Alu62::mf();
  for (int32_t t0 = 0; t0 < cnt_pad; t0 += 256) {
    int32_t rem_p = cnt_pad - t0;
    uint8_t grep = uint8_t((rem_p > 256 ? 256 : rem_p) >> 6);
    uint32_t bx = uint32_t(reinterpret_cast<uint64_t>(ub_pos + t0 * 3 + 0));
    uint32_t by = uint32_t(reinterpret_cast<uint64_t>(ub_pos + t0 * 3 + 1));
    uint32_t bz = uint32_t(reinterpret_cast<uint64_t>(ub_pos + t0 * 3 + 2));
    va_gath(ub_as<uint32_t>(ub_x + t0), ub_off3, bx, 8, grep);
    va_gath(ub_as<uint32_t>(ub_y + t0), ub_off3, by, 8, grep);
    va_gath(ub_as<uint32_t>(ub_z + t0), ub_off3, bz, 8, grep);
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void p1_vec_diag_frac(const Pass1Ctx& ctx, uint8_t vrep) {
  __ubuf__ float* ub_x = UBF(36864);
  __ubuf__ float* ub_y = UBF(49152);
  __ubuf__ float* ub_z = UBF(61440);
  __ubuf__ float* ub_tx = UBF(110592);
  __ubuf__ float* ub_ty = UBF(122880);
  __ubuf__ float* ub_tz = UBF(135168);
  __ubuf__ uint64_t* ub_oob = ub_at<uint64_t>(uint64_t(173568));
  float snx = static_cast<float>(ctx.nx) * ctx.inv[0];
  float sny = static_cast<float>(ctx.ny) * ctx.inv[4];
  float snz = static_cast<float>(ctx.nz) * ctx.inv[8];
  if (ctx.local_in_unit) {
    va_lt(ub_as<uint8_t>(ub_oob + 0), ub_x, 0.0f, vrep);
    va_gt(ub_as<uint8_t>(ub_oob + 64), ub_x, ctx.l0, vrep);
    va_lt(ub_as<uint8_t>(ub_oob + 128), ub_y, 0.0f, vrep);
    va_gt(ub_as<uint8_t>(ub_oob + 192), ub_y, ctx.l4, vrep);
    va_lt(ub_as<uint8_t>(ub_oob + 256), ub_z, 0.0f, vrep);
    va_gt(ub_as<uint8_t>(ub_oob + 320), ub_z, ctx.l8, vrep);
  }
  v3_scale_b(ub_tx, ub_x, snx, ub_ty, ub_y, sny, ub_tz, ub_z, snz, vrep);
  if (ctx.local_in_unit) {
    va_or(ub_as<uint16_t>(ub_oob + 0), ub_as<uint16_t>(ub_oob + 0), ub_as<uint16_t>(ub_oob + 64), 2);
    va_or(ub_as<uint16_t>(ub_oob + 128), ub_as<uint16_t>(ub_oob + 128), ub_as<uint16_t>(ub_oob + 192), 2);
    va_or_b(ub_as<uint16_t>(ub_oob + 256), ub_as<uint16_t>(ub_oob + 256), ub_as<uint16_t>(ub_oob + 320), 2);
    va_or_b(ub_as<uint16_t>(ub_oob + 0), ub_as<uint16_t>(ub_oob + 0), ub_as<uint16_t>(ub_oob + 128), 2);
    va_or(ub_as<uint16_t>(ub_oob + 0), ub_as<uint16_t>(ub_oob + 0), ub_as<uint16_t>(ub_oob + 256), 2);
  }
}

__aicore__ __attribute__((always_inline)) inline void p1_vec_unit_cid(const Pass1Ctx& ctx, uint8_t vrep) {
  __ubuf__ int32_t* ub_c0 = UBI(73728);
  __ubuf__ int32_t* ub_c1 = UBI(86016);
  __ubuf__ int32_t* ub_c2 = UBI(98304);
  __ubuf__ float* ub_tx = UBF(110592);
  __ubuf__ float* ub_ty = UBF(122880);
  __ubuf__ float* ub_tz = UBF(135168);
  __ubuf__ int32_t* ub_tcid = UBI(159744);
  __ubuf__ float* ub_tmp = UBF(24576);
  float fnx = static_cast<float>(ctx.nx);
  float fny = static_cast<float>(ctx.ny);
  float fnz = static_cast<float>(ctx.nz);
  v3_i2f(ub_tx, ub_c0, ub_ty, ub_c1, ub_tz, ub_c2, vrep);
  v3_dup(ub_tmp, 0.0f, ub_tmp + 64, fnx - 1.0f, ub_tmp + 128, fny - 1.0f, 1);
  va_dup_b(ub_tmp + 192, fnz - 1.0f, 1);
  va_max_s(ub_tx, ub_tx, ub_tmp, vrep, 1, 1, 1, 8, 8, 0);
  va_max_s(ub_ty, ub_ty, ub_tmp, vrep, 1, 1, 1, 8, 8, 0);
  va_max_s(ub_tz, ub_tz, ub_tmp, vrep, 1, 1, 1, 8, 8, 0);
  Alu62::sync_v();
  va_min_s(ub_tx, ub_tx, ub_tmp + 64, vrep, 1, 1, 1, 8, 8, 0);
  va_min_s(ub_ty, ub_ty, ub_tmp + 128, vrep, 1, 1, 1, 8, 8, 0);
  va_min_s(ub_tz, ub_tz, ub_tmp + 192, vrep, 1, 1, 1, 8, 8, 0);
  Alu62::sync_v();
  va_scale_b(ub_tx, ub_tx, fny, vrep);
  Alu62::a3b(vrep, ub_tx, ub_ty, ub_tx);
  va_scale_b(ub_tx, ub_tx, fnz, vrep);
  Alu62::a3b(vrep, ub_tx, ub_tz, ub_tx);
  va_rints(ub_tcid, ub_tx, vrep);
}

__aicore__ __attribute__((always_inline)) inline void p1_compute_cells(Pass1Ctx& ctx, int32_t cnt, uint8_t vrep) {
  __ubuf__ float* ub_x = UBF(36864);
  __ubuf__ float* ub_y = UBF(49152);
  __ubuf__ float* ub_z = UBF(61440);
  __ubuf__ int32_t* ub_c0 = UBI(73728);
  __ubuf__ int32_t* ub_c1 = UBI(86016);
  __ubuf__ int32_t* ub_c2 = UBI(98304);
  __ubuf__ float* ub_tx = UBF(110592);
  __ubuf__ float* ub_ty = UBF(122880);
  __ubuf__ float* ub_tz = UBF(135168);
  __ubuf__ uint64_t* ub_oob = ub_at<uint64_t>(uint64_t(173568));
  if (!ctx.is_diag) {
    float fnx = static_cast<float>(ctx.nx);
    float fny = static_cast<float>(ctx.ny);
    float fnz = static_cast<float>(ctx.nz);
    v3_scale_b(ub_tx, ub_x, ctx.inv[0] * fnx, ub_ty, ub_x, ctx.inv[1] * fny, ub_tz, ub_x, ctx.inv[2] * fnz, vrep);
    v3_axpy_b(ub_tx, ub_y, ctx.inv[3] * fnx, ub_ty, ub_y, ctx.inv[4] * fny, ub_tz, ub_y, ctx.inv[5] * fnz, vrep);
    v3_axpy_b(ub_tx, ub_z, ctx.inv[6] * fnx, ub_ty, ub_z, ctx.inv[7] * fny, ub_tz, ub_z, ctx.inv[8] * fnz, vrep);
  } else {
    p1_vec_diag_frac(ctx, vrep);
  }
  va_floors(ub_c0, ub_tx, vrep);
  va_floors(ub_c1, ub_ty, vrep);
  va_floors(ub_c2, ub_tz, vrep);
  Alu62::sync_v();
  if (ctx.local_in_unit) { p1_vec_unit_cid(ctx, vrep); }
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  if (ctx.local_in_unit) {
    uint64_t bad = 0ULL;
    for (uint8_t r = 0; r < vrep; ++r) {
      int32_t rem_n = cnt - int32_t(r) * 64;
      uint64_t vm = (rem_n >= 64) ? ~0ULL : (rem_n > 0 ? ((1ULL << rem_n) - 1ULL) : 0ULL);
      bad |= ub_oob[r] & vm;
    }
    if (bad != 0ULL) { ctx.local_in_unit = false; }
  }
}

__aicore__ __attribute__((always_inline)) inline void p1_update_max_diag(Pass1Ctx& ctx) {
  float ml = (ctx.l0 > ctx.l4) ? ctx.l0 : ctx.l4;
  if (ctx.l8 > ml) { ml = ctx.l8; }
  if (ml > ctx.local_max_p) { ctx.local_max_p = ml; }
}

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_GRIDA_UTIL_H_
