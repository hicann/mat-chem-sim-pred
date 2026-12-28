/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDA_PASS1_H_
#define PBC_FIXEDK_GRIDA_PASS1_H_

#include "pbc_fixedk_grida_util.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void p1_scalar_bucket_unit(
    Pass1Ctx& ctx, int32_t a0, int32_t cnt, uint8_t* s_part, int32_t* lcnt) {
  __ubuf__ int32_t* ub_tcid = UBI(159744);
  p1_update_max_diag(ctx);
  if (ctx.pack_cid_id) {
    for (int32_t t = 0; t < cnt; ++t) {
      uint32_t cv = uint32_t(ub_tcid[t]);
      int32_t p = int32_t((uint64_t(cv) * ctx.cpp_mul) >> 32);
      ub_tcid[t] = int32_t((cv << 17) | uint32_t(a0 + t));
      s_part[t] = uint8_t(p);
      ++lcnt[p];
    }
    return;
  }
  for (int32_t t = 0; t < cnt; ++t) {
    int32_t p = int32_t((uint64_t(ub_tcid[t]) * ctx.cpp_mul) >> 32);
    s_part[t] = uint8_t(p);
    ++lcnt[p];
  }
}

__aicore__ __attribute__((always_inline)) inline void p1_scalar_bucket_gen(
    Pass1Ctx& ctx, int32_t a0, int32_t cnt, uint8_t* s_part, int32_t* lcnt) {
  __ubuf__ float* ub_x = UBF(36864);
  __ubuf__ float* ub_y = UBF(49152);
  __ubuf__ float* ub_z = UBF(61440);
  __ubuf__ int32_t* ub_c0 = UBI(73728);
  __ubuf__ int32_t* ub_c1 = UBI(86016);
  __ubuf__ int32_t* ub_c2 = UBI(98304);
  __ubuf__ int32_t* ub_tcid = UBI(159744);
  for (int32_t t = 0; t < cnt; ++t) {
    float x = ub_x[t];
    float y = ub_y[t];
    float z = ub_z[t];
    float ax = (x < 0.0f) ? -x : x;
    float ay = (y < 0.0f) ? -y : y;
    float az = (z < 0.0f) ? -z : z;
    if (ax > ctx.local_max_p) { ctx.local_max_p = ax; }
    if (ay > ctx.local_max_p) { ctx.local_max_p = ay; }
    if (az > ctx.local_max_p) { ctx.local_max_p = az; }
    int32_t c0 = safe_mod_i32(ub_c0[t], ctx.nx);
    if (c0 < 0) { c0 += ctx.nx; }
    int32_t c1 = safe_mod_i32(ub_c1[t], ctx.ny);
    if (c1 < 0) { c1 += ctx.ny; }
    int32_t c2 = safe_mod_i32(ub_c2[t], ctx.nz);
    if (c2 < 0) { c2 += ctx.nz; }
    int32_t cid = (c0 * ctx.ny + c1) * ctx.nz + c2;
    int32_t p = int32_t((uint64_t(cid) * ctx.cpp_mul) >> 32);
    ub_tcid[t] = ctx.pack_cid_id ? int32_t((uint32_t(cid) << 17) | uint32_t(a0 + t)) : cid;
    s_part[t] = uint8_t(p);
    ++lcnt[p];
  }
}

__aicore__ __attribute__((always_inline)) inline void p1_build_iota_f32(
    int32_t a0, int32_t cnt_pad, uint8_t vrep) {
  __ubuf__ int32_t* ub_id = UBI(12288);
  __ubuf__ float* ub_tmp = UBF(24576);
  for (int32_t k = 0; k < 8; ++k) {
    ub_tmp[k] = static_cast<float>(a0 + k);
  }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mn();
  Alu62::ms(0xFFULL, 0ULL);
  va_bias_b(ub_tmp + 8, ub_tmp, 8.0f, 1);
  Alu62::ms(0xFFFFULL, 0ULL);
  va_bias_b(ub_tmp + 16, ub_tmp, 16.0f, 1);
  Alu62::ms(0xFFFFFFFFULL, 0ULL);
  va_bias_b(ub_tmp + 32, ub_tmp, 32.0f, 1);
  Alu62::mf();
  if (cnt_pad > 64) { va_bias_b(ub_tmp + 64, ub_tmp, 64.0f, 1); }
  if (cnt_pad > 128) { va_bias_b(ub_tmp + 128, ub_tmp, 128.0f, 2); }
  if (cnt_pad > 256) { va_bias_b(ub_tmp + 256, ub_tmp, 256.0f, 4); }
  if (cnt_pad > 512) { va_bias_b(ub_tmp + 512, ub_tmp, 512.0f, 8); }
  if (cnt_pad > 1024) { va_bias_b(ub_tmp + 1024, ub_tmp, 1024.0f, 16); }
  if (cnt_pad > 2048) { va_bias_b(ub_tmp + 2048, ub_tmp, 2048.0f, 16); }
  va_rints_b(ub_id, ub_tmp, vrep);
}

__aicore__ __attribute__((always_inline)) inline void p1_scalar_path(
    Pass1Ctx& ctx, int32_t a0, int32_t cnt, int32_t cnt_pad, uint8_t vrep, int32_t* lcnt) {
  uint8_t s_part[LimitSpec::kPassChunk];
  int32_t loff[LimitSpec::kMaxWorkers];
  __ubuf__ int32_t* ub_lcnt = UBI(172032);
  __ubuf__ uint32_t* ub_perm = UBU(0);
  if (ctx.local_in_unit) {
    p1_scalar_bucket_unit(ctx, a0, cnt, s_part, lcnt);
  } else {
    p1_scalar_bucket_gen(ctx, a0, cnt, s_part, lcnt);
  }
  int32_t acc = 0;
  for (int32_t p = 0; p < ctx.w_cnt; ++p) {
    int32_t c_p = lcnt[p];
    loff[p] = acc;
    ub_lcnt[p] = acc;
    acc += c_p;
  }
  ub_lcnt[ctx.w_cnt] = acc;
  for (int32_t tp = 0; tp < cnt; ++tp) {
    int32_t d = loff[s_part[tp]]++;
    ub_perm[d] = uint32_t(tp << 2);
  }
  grida_zero_perm_tail(ub_perm, cnt, cnt_pad);
  if (!ctx.pack_cid_id) {
    p1_build_iota_f32(a0, cnt_pad, vrep);
  } else {
    xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
    Alu62::mf();
  }
}

__aicore__ __attribute__((always_inline)) inline void p1_vec_iota_i32(__ubuf__ int32_t* p_base_i, int32_t tot_e) {
  for (int32_t k = 0; k < 8; ++k) {
    p_base_i[k] = k;
  }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mn();
  Alu62::ms(0xFFULL, 0ULL);
  va_bias_b(p_base_i + 8, p_base_i, int32_t(8), 1);
  Alu62::ms(0xFFFFULL, 0ULL);
  va_bias_b(p_base_i + 16, p_base_i, int32_t(16), 1);
  Alu62::ms(0xFFFFFFFFULL, 0ULL);
  va_bias_b(p_base_i + 32, p_base_i, int32_t(32), 1);
  Alu62::mf();
  if (tot_e > 64) { va_bias_b(p_base_i + 64, p_base_i, int32_t(64), 1); }
  if (tot_e > 128) { va_bias_b(p_base_i + 128, p_base_i, int32_t(128), 2); }
  if (tot_e > 256) { va_bias_b(p_base_i + 256, p_base_i, int32_t(256), 4); }
  if (tot_e > 512) { va_bias_b(p_base_i + 512, p_base_i, int32_t(512), 8); }
  if (tot_e > 1024) { va_bias_b(p_base_i + 1024, p_base_i, int32_t(1024), 16); }
  if (tot_e > 2048) { va_bias_b(p_base_i + 2048, p_base_i, int32_t(2048), 16); }
}

__aicore__ __attribute__((always_inline)) inline void p1_vec_sort_keys(
    const Pass1Ctx& ctx, int32_t a0, int32_t cnt, uint8_t vrep, int32_t n_blk32) {
  const int32_t tot_e = n_blk32 << 5;
  const uint8_t s_rep = uint8_t((tot_e + 63) >> 6);
  __ubuf__ float* p_key = UBF(73728);
  __ubuf__ uint32_t* p_koff = UBU(86016);
  __ubuf__ float* p_sorted_key = UBF(98304);
  __ubuf__ float* p_prop_a = UBF(110592);
  __ubuf__ float* p_prop_b = UBF(135168);
  __ubuf__ int32_t* p_tmp_i = UBI(24576);
  __ubuf__ int32_t* p_base_i = UBI(12288);
  __ubuf__ int32_t* ub_tcid = UBI(159744);
  p1_vec_iota_i32(p_base_i, tot_e);
  va_bias(p_key, UBF(110592), 0.5f, s_rep);
  va_shl(p_koff, ub_as<uint32_t>(p_base_i), 2u, s_rep);
  va_bias(p_base_i, p_base_i, a0, s_rep);
  if (ctx.pack_cid_id) { va_shl(ub_as<uint32_t>(ub_tcid), ub_as<uint32_t>(ub_tcid), 17u, vrep); }
  Alu62::sync_v();
  if (ctx.cpp > 1) { va_scale(p_key, p_key, safe_rcp_f32(static_cast<float>(ctx.cpp)), s_rep); }
  if (ctx.pack_cid_id) { Alu62::a3(vrep, ub_tcid, p_base_i, ub_tcid); }
  Alu62::sync_v();
  va_floors(p_tmp_i, p_key, s_rep);
  Alu62::sync_v();
  va_i2f_b(p_key, p_tmp_i, s_rep);
  Alu62::sc(s_rep, -1.0f, p_key, p_key);
  if (tot_e > cnt) {
    xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
    const float pad_key = -static_cast<float>(ctx.w_cnt);
    for (int32_t k = cnt; k < tot_e; ++k) {
      p_key[k] = pad_key;
      p_koff[k] = 0u;
    }
    xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  } else {
    Alu62::sync_v();
  }
  va_sort(p_prop_a, p_key, p_koff, uint8_t(n_blk32));
  Alu62::sync_v();
  __ubuf__ uint32_t* p_ext = ub_as<uint32_t>(grida_mrg4_runs(p_prop_a, p_prop_b, n_blk32, tot_e));
  va_red(ub_as<uint32_t>(p_sorted_key), p_ext, p_ext, uint8_t(n_blk32), 1, 1, 8, 0);
  va_red(UBU(0), p_ext, p_ext, uint8_t(n_blk32), 1, 2, 8, 0);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void p1_vec_find_bounds(int32_t w_cnt, int32_t cnt) {
  __ubuf__ float* p_sorted_key = UBF(98304);
  __ubuf__ int32_t* ub_lcnt = UBI(172032);
  int32_t prev_off = 0;
  for (int32_t p = 0; p < w_cnt; ++p) {
    ub_lcnt[p] = prev_off;
    int32_t lo = prev_off;
    int32_t hi = cnt;
    if (p + 1 < w_cnt) {
      const float thresh = -static_cast<float>(p) - 0.5f;
      while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (p_sorted_key[mid] > thresh) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
    } else {
      lo = cnt;
    }
    prev_off = lo;
  }
  ub_lcnt[w_cnt] = cnt;
}

__aicore__ __attribute__((always_inline)) inline void p1_gather_store_chunk(
    const Pass1Ctx& ctx, int32_t a0, int32_t cnt, uint8_t vrep) {
  __ubuf__ uint32_t* ub_perm = UBU(0);
  __ubuf__ float* ub_tx = UBF(110592);
  __ubuf__ float* ub_ty = UBF(122880);
  __ubuf__ float* ub_tz = UBF(135168);
  __ubuf__ int32_t* ub_tid = UBI(147456);
  __ubuf__ int32_t* ub_c0 = UBI(73728);
  uint32_t cbytes = uint32_t(cnt * 4);
  va_gath(ub_as<uint32_t>(ub_tx), ub_perm, uint32_t(reinterpret_cast<uint64_t>(UBF(36864))), 8, vrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  va_gath(ub_as<uint32_t>(ub_ty), ub_perm, uint32_t(reinterpret_cast<uint64_t>(UBF(49152))), 8, vrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  va_gath(ub_as<uint32_t>(ub_tz), ub_perm, uint32_t(reinterpret_cast<uint64_t>(UBF(61440))), 8, vrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  if (!ctx.pack_cid_id) {
    va_gath(ub_as<uint32_t>(ub_tid), ub_perm, uint32_t(reinterpret_cast<uint64_t>(UBI(12288))), 8, vrep);
    sig_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
  }
  va_gath(ub_as<uint32_t>(ub_c0), ub_perm, uint32_t(reinterpret_cast<uint64_t>(UBI(159744))), 8, vrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  Alu62::wr(cbytes, ub_tx, ctx.ws.tx + a0);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  Alu62::wr(cbytes, ub_ty, ctx.ws.ty + a0);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  Alu62::wr(cbytes, ub_tz, ctx.ws.tz + a0);
  if (!ctx.pack_cid_id) {
    wait_p<PIPE_V, PIPE_MTE3, EVENT_ID2>();
    Alu62::wr(cbytes, ub_tid, ctx.ws.tid + a0);
  }
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID3>();
  Alu62::wr(cbytes, ub_c0, ctx.ws.tcid + a0);
}

__aicore__ __attribute__((always_inline)) inline void p1_process_chunk(
    Pass1Ctx& ctx, __gm__ const float* pbase, int32_t ck) {
  __ubuf__ int32_t* ub_lcnt = UBI(172032);
  const int32_t src_idx = ctx.wid * ctx.n_chunks + ck;
  const int32_t a0 = ctx.w_lo + ck * LimitSpec::kPassChunk;
  int32_t a1 = a0 + LimitSpec::kPassChunk;
  if (a1 > ctx.w_hi) { a1 = ctx.w_hi; }
  const int32_t cnt = (a1 > a0) ? (a1 - a0) : 0;
  int32_t lcnt[LimitSpec::kMaxWorkers];
  for (int32_t p = 0; p < ctx.w_cnt; ++p) {
    lcnt[p] = 0;
  }
  if (cnt <= 0) {
    for (int32_t p = 0; p <= ctx.w_cnt; ++p) {
      ub_lcnt[p] = 0;
    }
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
  } else {
    gm_read_a(UBF(0), pbase + int64_t(a0) * 3, uint32_t(cnt * 12));
    xfer_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
    const int32_t cnt_pad = (cnt + 63) & ~63;
    const uint8_t vrep = uint8_t(cnt_pad >> 6);
    p1_gather_xyz(cnt_pad);
    p1_compute_cells(ctx, cnt, vrep);
    const bool use_vec = ctx.local_in_unit && (cnt >= 128) && (cnt <= 3072) && (ctx.cpp <= 4096);
    if (!use_vec) {
      p1_scalar_path(ctx, a0, cnt, cnt_pad, vrep, lcnt);
    } else {
      p1_update_max_diag(ctx);
      p1_vec_sort_keys(ctx, a0, cnt, vrep, (cnt + 31) >> 5);
      p1_vec_find_bounds(ctx.w_cnt, cnt);
      grida_zero_perm_tail(UBU(0), cnt, cnt_pad);
      xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
      Alu62::mf();
    }
    p1_gather_store_chunk(ctx, a0, cnt, vrep);
  }
  Alu62::wr(256u, ub_lcnt, ctx.ws.pcnt + src_idx * 64);
  xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
}

__aicore__ static void cell_pass1_bucket(__gm__ const float* pbase, __gm__ uint32_t* workspace, uint64_t pk_w,
                                         uint64_t pk_grid, uint64_t pk_off) {
  Pass1Ctx ctx;
  p1_init_ctx(ctx, workspace, pk_w, pk_grid, pk_off);
  __ubuf__ uint32_t* ub_off3 = UBU(172544);
  for (int32_t k = 0; k < 256; ++k) {
    ub_off3[k] = uint32_t(k * 12);
  }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  for (int32_t ck = 0; ck < ctx.n_chunks; ++ck) {
    p1_process_chunk(ctx, pbase, ck);
  }
  __ubuf__ float* ub_bf = UBF(172288);
  ub_bf[0] = ctx.local_in_unit ? 1.0f : 0.0f;
  ub_bf[1] = ctx.local_max_p;
  for (int t = 2; t < 8; ++t) {
    ub_bf[t] = 0.0f;
  }
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
  Alu62::wr(32u, ub_bf, ctx.ws.bflags + ctx.wid * 8);
  xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_GRIDA_PASS1_H_
