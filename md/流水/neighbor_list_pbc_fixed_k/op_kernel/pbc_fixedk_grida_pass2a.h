/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDA_PASS2A_H_
#define PBC_FIXEDK_GRIDA_PASS2A_H_

#include "pbc_fixedk_grida_util.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct Pass2Ctx {
  CellWsPtrs ws;
  int32_t ni;
  int32_t wid;
  int32_t w_cnt;
  int32_t n_chunks;
  int32_t s_tot;
  int32_t ncell;
  int32_t nz_p2;
  int32_t tp_p2;
  int32_t per_w;
  int32_t n_al;
  int32_t c0;
  int32_t c1;
  int32_t nc_local;
  int32_t global_base;
  int32_t m_p;
  int32_t total_al;
  bool pack_cid_id;
  int32_t src_off[128];
  int32_t src_len[128];
  int32_t seg_ub_off[128];
};

__aicore__ __attribute__((always_inline)) inline void p2fb_count_cells(
    const CellWsPtrs& ws, const int32_t* src_off, const int32_t* src_len, int32_t s_tot, int32_t c0, bool pack_cid_id) {
  __ubuf__ int32_t* ub_ccnt = UBI(0);
  __ubuf__ int32_t* ub_stg_c = UBI(32768);
  for (int32_t s = 0; s < s_tot; ++s) {
    int32_t sl = src_len[s];
    if (sl == 0) { continue; }
    gm_read_a(ub_stg_c, ws.tcid + src_off[s], uint32_t(sl * 4));
    xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    for (int32_t t = 0; t < sl; ++t) {
      int32_t cid_v = pack_cid_id ? int32_t(uint32_t(ub_stg_c[t]) >> 17) : ub_stg_c[t];
      int32_t lc = cid_v - c0;
      ub_ccnt[lc] = ub_ccnt[lc] + 1;
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void p2fb_scatter_atoms(
    const CellWsPtrs& ws, const int32_t* src_off, const int32_t* src_len, int32_t s_tot, int32_t c0,
    int32_t global_base, bool pack_cid_id) {
  __ubuf__ int32_t* ub_coff = UBI(16384);
  __ubuf__ int32_t* ub_stg_c = UBI(32768);
  __ubuf__ float* ub_stg_x = UBF(45056);
  __ubuf__ float* ub_stg_y = UBF(57344);
  __ubuf__ float* ub_stg_z = UBF(69632);
  __ubuf__ int32_t* ub_stg_id = UBI(81920);
  __ubuf__ float* ub_1f = UBF(94208);
  __ubuf__ int32_t* ub_1i = UBI(94336);
  for (int32_t s = 0; s < s_tot; ++s) {
    int32_t sl = src_len[s];
    if (sl == 0) { continue; }
    uint32_t bytes = uint32_t(sl * 4);
    int32_t so = src_off[s];
    Alu62::rd(bytes, ws.tcid + so, ub_stg_c);
    Alu62::rd(bytes, ws.tx + so, ub_stg_x);
    Alu62::rd(bytes, ws.ty + so, ub_stg_y);
    Alu62::rd(bytes, ws.tz + so, ub_stg_z);
    if (!pack_cid_id) { Alu62::rd(bytes, ws.tid + so, ub_stg_id); }
    xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    for (int32_t t = 0; t < sl; ++t) {
      uint32_t raw_c = uint32_t(ub_stg_c[t]);
      int32_t lc = (pack_cid_id ? int32_t(raw_c >> 17) : ub_stg_c[t]) - c0;
      int32_t d = global_base + ub_coff[lc];
      ub_coff[lc] = ub_coff[lc] + 1;
      ub_1f[0] = ub_stg_x[t];
      ub_1f[8] = ub_stg_y[t];
      ub_1f[16] = ub_stg_z[t];
      ub_1i[0] = pack_cid_id ? int32_t(raw_c & 0x1FFFFu) : ub_stg_id[t];
      xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
      gm_st_b32(ws.sx + d, ub_1f, 0, 1, 4u, 0, 0, 0, 0);
      gm_st_b32(ws.sy + d, ub_1f + 8, 0, 1, 4u, 0, 0, 0, 0);
      gm_st_b32(ws.sz + d, ub_1f + 16, 0, 1, 4u, 0, 0, 0, 0);
      gm_st_b32(ws.sid + d, ub_1i, 0, 1, 4u, 0, 0, 0, 0);
      xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
    }
  }
}

__aicore__ static void cell_csr_fallback(__gm__ uint32_t* workspace, const int32_t* src_off, const int32_t* src_len,
                                         uint64_t pk_ns, uint64_t pk_c0, int32_t global_base, int32_t M_p) {
  const int32_t n_al = int32_t(pk_ns >> 32);
  const bool pack_cid_id = (((pk_ns >> 31) & 1ULL) != 0ULL);
  const int32_t s_tot = int32_t(pk_ns & 0x7FFFFFFFULL);
  const int32_t c0 = int32_t(pk_c0 >> 32);
  const int32_t nc_local = int32_t(pk_c0 & 0xFFFFFFFFULL);
  CellWsPtrs ws;
  grida_init_ws_ptrs(ws, workspace, s_tot, n_al, 0);
  __ubuf__ int32_t* ub_ccnt = UBI(0);
  __ubuf__ int32_t* ub_coff = UBI(16384);
  for (int32_t c = 0; c < nc_local; ++c) {
    ub_ccnt[c] = 0;
  }
  p2fb_count_cells(ws, src_off, src_len, s_tot, c0, pack_cid_id);
  int32_t loc_acc = 0;
  for (int32_t c = 0; c < nc_local; ++c) {
    int32_t cnt_c = ub_ccnt[c];
    ub_coff[c] = loc_acc;
    ub_ccnt[c] = global_base + loc_acc;
    loc_acc += cnt_c;
  }
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
  gm_write_a(ws.cstart + c0, ub_ccnt, uint32_t(nc_local * 4));
  xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
  if (M_p > 0) {
    p2fb_scatter_atoms(ws, src_off, src_len, s_tot, c0, global_base, pack_cid_id);
  }
}

__aicore__ __attribute__((always_inline)) inline void p2_load_tcid_segs(
    const Pass2Ctx& ctx, __ubuf__ int32_t* ub_in_c) {
  for (int32_t s = 0; s < ctx.s_tot; ++s) {
    int32_t sl = ctx.src_len[s];
    if (sl == 0) { continue; }
    gm_read_a(ub_in_c + ctx.seg_ub_off[s], ctx.ws.tcid + ctx.src_off[s], uint32_t(sl * 4));
  }
}

__aicore__ __attribute__((always_inline)) inline void p2_load_xyz_segs(
    const Pass2Ctx& ctx, __ubuf__ float* ub_in_x, __ubuf__ float* ub_in_y, __ubuf__ float* ub_in_z) {
  for (int32_t s = 0; s < ctx.s_tot; ++s) {
    int32_t sl = ctx.src_len[s];
    if (sl == 0) { continue; }
    uint32_t bytes = uint32_t(sl * 4);
    int32_t so = ctx.src_off[s];
    int32_t uo = ctx.seg_ub_off[s];
    Alu62::rd(bytes, ctx.ws.tx + so, ub_in_x + uo);
    Alu62::rd(bytes, ctx.ws.ty + so, ub_in_y + uo);
    Alu62::rd(bytes, ctx.ws.tz + so, ub_in_z + uo);
  }
}

__aicore__ __attribute__((always_inline)) inline void p2_pad_packed_cid(
    const Pass2Ctx& ctx, __ubuf__ int32_t* ub_in_c, int32_t tot_e) {
  __ubuf__ uint32_t* p_pk_u = ub_as<uint32_t>(ub_in_c);
  for (int32_t s = 0; s < ctx.s_tot; ++s) {
    int32_t sl = ctx.src_len[s];
    if (sl == 0) { continue; }
    int32_t al = (sl + 7) & ~7;
    int32_t uo = ctx.seg_ub_off[s];
    for (int32_t k = sl; k < al; ++k) {
      p_pk_u[uo + k] = 0xFFFE0000u;
    }
  }
  for (int32_t k = ctx.total_al; k < tot_e; ++k) {
    p_pk_u[k] = 0xFFFE0000u;
  }
}

__aicore__ __attribute__((always_inline)) inline __ubuf__ float* p2_sort_packed_keys(
    __ubuf__ int32_t* ub_in_c, __ubuf__ uint32_t* p_tmp_pk, __ubuf__ float* p_key, __ubuf__ uint32_t* p_uoff,
    __ubuf__ float* p_prop_a, __ubuf__ float* p_prop_b, __ubuf__ uint32_t* p_mask_hi,
    __ubuf__ int32_t* p_sign_flip, int32_t n_blk32, uint8_t s_rep) {
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_and_s(ub_as<uint16_t>(p_tmp_pk), ub_as<uint16_t>(ub_in_c), ub_as<uint16_t>(p_mask_hi), s_rep, 1, 1, 1, 8, 8, 0);
  Alu62::sync_v();
  Alu62::mf();
  va_add_s(ub_as<int32_t>(p_tmp_pk), ub_as<int32_t>(p_tmp_pk), p_sign_flip, s_rep, 1, 1, 1, 8, 8, 0);
  Alu62::sync_v();
  va_i2f_b(p_key, ub_as<int32_t>(p_tmp_pk), s_rep);
  va_scale_b(p_key, p_key, -1.0f / 131072.0f, s_rep);
  va_sort(p_prop_a, p_key, p_uoff, uint8_t(n_blk32));
  Alu62::sync_v();
  return grida_mrg4_runs(p_prop_a, p_prop_b, n_blk32, n_blk32 << 5);
}

__aicore__ __attribute__((always_inline)) inline void p2_decode_cstart(
    const Pass2Ctx& ctx, __ubuf__ float* p_sorted_key, __ubuf__ uint64_t* p_neq64, __ubuf__ int32_t* ub_ccnt) {
  int32_t cur_c = 0;
  int32_t first_lc = (16384 - int32_t(p_sorted_key[0])) - ctx.c0;
  while (cur_c <= first_lc && cur_c < ctx.nc_local) {
    ub_ccnt[cur_c++] = ctx.global_base;
  }
  int32_t n_words = (ctx.m_p + 63) >> 6;
  for (int32_t w = 0; w < n_words; ++w) {
    uint64_t m = p_neq64[w];
    int32_t base = w << 6;
    if (base + 64 >= ctx.m_p) {
      int32_t valid = ctx.m_p - 1 - base;
      if (valid <= 0) {
        m = 0ULL;
      } else if (valid < 64) {
        m &= ((1ULL << valid) - 1ULL);
      }
    }
    while (m != 0ULL) {
      int32_t bit = ctz64(m);
      m &= (m - 1ULL);
      int32_t pos = base + bit + 1;
      int32_t next_lc = (16384 - int32_t(p_sorted_key[pos])) - ctx.c0;
      int32_t g_pos = ctx.global_base + pos;
      while (cur_c <= next_lc && cur_c < ctx.nc_local) {
        ub_ccnt[cur_c++] = g_pos;
      }
    }
  }
  int32_t g_end = ctx.global_base + ctx.m_p;
  while (cur_c < ctx.nc_local) {
    ub_ccnt[cur_c++] = g_end;
  }
}

__aicore__ __attribute__((always_inline)) inline void p2_gather_write_4buf(
    const Pass2Ctx& ctx, __ubuf__ uint32_t* ub_perm, __ubuf__ float* ub_in_x, __ubuf__ float* ub_in_y,
    __ubuf__ float* ub_in_z, __ubuf__ int32_t* ub_in_id, __ubuf__ float* ub_oz, uint8_t mrep) {
  uint32_t mbytes = uint32_t(ctx.m_p * 4);
  __ubuf__ float* ub_ox = UBF(16384);
  __ubuf__ float* ub_oy = UBF(163840);
  __ubuf__ int32_t* ub_oid = UBI(0);
  va_gath(ub_as<uint32_t>(ub_ox), ub_perm, uint32_t(reinterpret_cast<uint64_t>(ub_in_x)), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  va_gath(ub_as<uint32_t>(ub_oy), ub_perm, uint32_t(reinterpret_cast<uint64_t>(ub_in_y)), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  va_gath(ub_as<uint32_t>(ub_oz), ub_perm, uint32_t(reinterpret_cast<uint64_t>(ub_in_z)), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  wait_p<PIPE_MTE3, PIPE_V, EVENT_ID3>();
  va_gath(ub_as<uint32_t>(ub_oid), ub_perm, uint32_t(reinterpret_cast<uint64_t>(ub_in_id)), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  Alu62::wr(mbytes, ub_ox, ctx.ws.sx + ctx.global_base);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  Alu62::wr(mbytes, ub_oy, ctx.ws.sy + ctx.global_base);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  Alu62::wr(mbytes, ub_oz, ctx.ws.sz + ctx.global_base);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  Alu62::wr(mbytes, ub_oid, ctx.ws.sid + ctx.global_base);
  xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID1>();
}

__aicore__ __attribute__((always_inline)) inline void p2_vec3200_sort_phase(
    int32_t n_blk32, uint8_t s_rep, uint8_t mrep) {
  __ubuf__ int32_t* ub_in_c = UBI(16384);
  __ubuf__ float* p_key = UBF(29184);
  __ubuf__ uint32_t* p_uoff = UBU(54784);
  __ubuf__ float* p_sorted_key = UBF(80384);
  __ubuf__ uint32_t* p_mask_hi = UBU(157184);
  __ubuf__ uint32_t* p_mask_lo = UBU(157440);
  __ubuf__ int32_t* p_sign_flip = UBI(157696);
  v3_dup(p_mask_hi, 0xFFFE0000u, p_mask_lo, 0x0001FFFFu, ub_as<uint32_t>(p_sign_flip), 0x80000000u, 1);
  grida_expand_uoff(p_uoff, s_rep);
  Alu62::sync_v();
  __ubuf__ float* src_p = p2_sort_packed_keys(
      ub_in_c, UBU(105984), p_key, p_uoff, UBF(118784), UBF(163840), p_mask_hi, p_sign_flip, n_blk32, s_rep);
  __ubuf__ uint32_t* p_ext = ub_as<uint32_t>(src_p);
  va_red(ub_as<uint32_t>(p_sorted_key), p_ext, p_ext, uint8_t(n_blk32), 1, 1, 8, 0);
  va_red(UBU(144384), p_ext, p_ext, uint8_t(n_blk32), 1, 2, 8, 0);
  Alu62::sync_v();
  va_gath(ub_as<uint32_t>(p_key), p_uoff, uint32_t(reinterpret_cast<uint64_t>(p_sorted_key)) + 4u, 8, mrep);
  Alu62::sync_v();
  Alu62::s3b(mrep, p_sorted_key, p_key, p_key);
  va_gt(ub_as<uint8_t>(ub_at<uint64_t>(uint64_t(158208))), p_key, 0.0f, mrep);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_and_s(ub_as<uint16_t>(UBI(118784)), ub_as<uint16_t>(ub_in_c), ub_as<uint16_t>(p_mask_lo), s_rep, 1, 1, 1, 8, 8, 0);
  Alu62::mf();
}

__aicore__ __attribute__((always_inline)) inline void p2_vec3200_path(const Pass2Ctx& ctx) {
  __ubuf__ int32_t* ub_ccnt = UBI(0);
  __ubuf__ int32_t* ub_in_c = UBI(16384);
  __ubuf__ float* ub_in_x = UBF(41984);
  __ubuf__ float* ub_in_y = UBF(67584);
  __ubuf__ float* ub_in_z = UBF(93184);
  __ubuf__ uint32_t* ub_perm = UBU(144384);
  const int32_t n_blk32 = (ctx.total_al + 31) >> 5;
  const int32_t tot_e = n_blk32 << 5;
  const uint8_t s_rep = uint8_t((tot_e + 63) >> 6);
  const int32_t m_pad = (ctx.m_p + 63) & ~63;
  const uint8_t mrep = uint8_t(m_pad >> 6);
  p2_load_tcid_segs(ctx, ub_in_c);
  sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  p2_load_xyz_segs(ctx, ub_in_x, ub_in_y, ub_in_z);
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID2>();
  grida_fill_uoff64(UBU(54784));
  wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  p2_pad_packed_cid(ctx, ub_in_c, tot_e);
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  p2_vec3200_sort_phase(n_blk32, s_rep, mrep);
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
  p2_decode_cstart(ctx, UBF(80384), ub_at<uint64_t>(uint64_t(158208)), ub_ccnt);
  grida_zero_perm_tail(ub_perm, ctx.m_p, m_pad);
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
  gm_write_a(ctx.ws.cstart + ctx.c0, ub_ccnt, uint32_t(ctx.nc_local * 4));
  grida_write_pstart(ctx.ws.pstart, ub_ccnt, ctx.c0, ctx.c1, ctx.nz_p2, ctx.tp_p2);
  sig_p<PIPE_MTE3, PIPE_V, EVENT_ID3>();
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID2>();
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  Alu62::sync_v();
  p2_gather_write_4buf(ctx, ub_perm, ub_in_x, ub_in_y, ub_in_z, UBI(118784), UBF(176640), mrep);
}

__aicore__ __attribute__((always_inline)) inline void p2_vec6400_sort_phase(
    int32_t n_blk32, uint8_t s_rep, uint8_t mrep) {
  __ubuf__ int32_t* ub_in_c = UBI(0);
  __ubuf__ float* p_key = UBF(25600);
  __ubuf__ uint32_t* p_uoff = UBU(51200);
  __ubuf__ float* p_prop_a = UBF(76800);
  __ubuf__ float* p_prop_b = UBF(128000);
  __ubuf__ uint32_t* p_mask_hi = UBU(187392);
  __ubuf__ uint32_t* p_mask_lo = UBU(187648);
  __ubuf__ int32_t* p_sign_flip = UBI(187904);
  v3_dup(p_mask_hi, 0xFFFE0000u, p_mask_lo, 0x0001FFFFu, ub_as<uint32_t>(p_sign_flip), 0x80000000u, 1);
  grida_expand_uoff(p_uoff, s_rep);
  Alu62::sync_v();
  __ubuf__ float* src_p = p2_sort_packed_keys(
      ub_in_c, ub_as<uint32_t>(p_prop_a), p_key, p_uoff, p_prop_a, p_prop_b, p_mask_hi, p_sign_flip, n_blk32, s_rep);
  __ubuf__ float* dst_p = (src_p == p_prop_a) ? p_prop_b : p_prop_a;
  __ubuf__ uint32_t* p_ext = ub_as<uint32_t>(src_p);
  __ubuf__ uint32_t* ub_perm_tmp = ub_as<uint32_t>(dst_p);
  __ubuf__ float* p_shift_key = dst_p + 6400;
  va_red(ub_as<uint32_t>(p_key), p_ext, p_ext, uint8_t(n_blk32), 1, 1, 8, 0);
  va_red(ub_perm_tmp, p_ext, p_ext, uint8_t(n_blk32), 1, 2, 8, 0);
  Alu62::sync_v();
  va_gath(ub_as<uint32_t>(p_shift_key), p_uoff, uint32_t(reinterpret_cast<uint64_t>(p_key)) + 4u, 8, mrep);
  Alu62::sync_v();
  Alu62::s3b(mrep, p_key, p_shift_key, p_shift_key);
  va_gt(ub_as<uint8_t>(ub_at<uint64_t>(uint64_t(188160))), p_shift_key, 0.0f, mrep);
  sig_p<PIPE_V, PIPE_S, EVENT_ID0>();
  Alu62::mn();
  Alu62::ms(~0ULL, ~0ULL);
  va_and_s(ub_as<uint16_t>(ub_in_c), ub_as<uint16_t>(ub_in_c), ub_as<uint16_t>(p_mask_lo), s_rep, 1, 1, 1, 8, 8, 0);
  Alu62::mf();
  Alu62::sync_v();
  va_bias(ub_as<int32_t>(UBU(153600)), ub_as<int32_t>(ub_perm_tmp), int32_t(0), mrep);
  sig_p<PIPE_V, PIPE_S, EVENT_ID1>();
}

__aicore__ __attribute__((always_inline)) inline void p2_vec6400_gather_store(const Pass2Ctx& ctx, uint8_t mrep) {
  __ubuf__ uint32_t* ub_perm = UBU(153600);
  __ubuf__ int32_t* ub_oid = UBI(76800);
  uint32_t mbytes = uint32_t(ctx.m_p * 4);
  va_gath(ub_as<uint32_t>(ub_oid), ub_perm, uint32_t(reinterpret_cast<uint64_t>(UBI(0))), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  xfer_p<PIPE_V, PIPE_MTE2, EVENT_ID0>();
  __ubuf__ float* ub_in_x = UBF(0);
  __ubuf__ float* ub_in_y = UBF(25600);
  __ubuf__ float* ub_in_z = UBF(51200);
  p2_load_xyz_segs(ctx, ub_in_x, ub_in_y, ub_in_z);
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID2>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  Alu62::wr(mbytes, ub_oid, ctx.ws.sid + ctx.global_base);
  sig_p<PIPE_MTE3, PIPE_V, EVENT_ID0>();
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID2>();
  __ubuf__ float* ub_oy = UBF(102400);
  __ubuf__ float* ub_oz = UBF(128000);
  va_gath(ub_as<uint32_t>(ub_oy), ub_perm, uint32_t(reinterpret_cast<uint64_t>(ub_in_y)), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  va_gath(ub_as<uint32_t>(ub_oz), ub_perm, uint32_t(reinterpret_cast<uint64_t>(ub_in_z)), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  wait_p<PIPE_MTE3, PIPE_V, EVENT_ID0>();
  __ubuf__ float* ub_ox = UBF(76800);
  va_gath(ub_as<uint32_t>(ub_ox), ub_perm, uint32_t(reinterpret_cast<uint64_t>(ub_in_x)), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  Alu62::wr(mbytes, ub_oy, ctx.ws.sy + ctx.global_base);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  Alu62::wr(mbytes, ub_oz, ctx.ws.sz + ctx.global_base);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  Alu62::wr(mbytes, ub_ox, ctx.ws.sx + ctx.global_base);
  xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID1>();
}

__aicore__ __attribute__((always_inline)) inline void p2_vec6400_path(const Pass2Ctx& ctx) {
  __ubuf__ int32_t* ub_in_c = UBI(0);
  __ubuf__ int32_t* ub_ccnt = UBI(179200);
  const int32_t n_blk32 = (ctx.total_al + 31) >> 5;
  const int32_t tot_e = n_blk32 << 5;
  const uint8_t s_rep = uint8_t((tot_e + 63) >> 6);
  const int32_t m_pad = (ctx.m_p + 63) & ~63;
  const uint8_t mrep = uint8_t(m_pad >> 6);
  p2_load_tcid_segs(ctx, ub_in_c);
  sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  grida_fill_uoff64(UBU(51200));
  wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  p2_pad_packed_cid(ctx, ub_in_c, tot_e);
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  p2_vec6400_sort_phase(n_blk32, s_rep, mrep);
  wait_p<PIPE_V, PIPE_S, EVENT_ID0>();
  p2_decode_cstart(ctx, UBF(25600), ub_at<uint64_t>(uint64_t(188160)), ub_ccnt);
  wait_p<PIPE_V, PIPE_S, EVENT_ID1>();
  grida_zero_perm_tail(UBU(153600), ctx.m_p, m_pad);
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
  gm_write_a(ctx.ws.cstart + ctx.c0, ub_ccnt, uint32_t(ctx.nc_local * 4));
  grida_write_pstart(ctx.ws.pstart, ub_ccnt, ctx.c0, ctx.c1, ctx.nz_p2, ctx.tp_p2);
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  p2_vec6400_gather_store(ctx, mrep);
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_GRIDA_PASS2A_H_
