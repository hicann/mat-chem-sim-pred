/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDA_EMIT_H_
#define PBC_FIXEDK_GRIDA_EMIT_H_

#include "pbc_fixedk_grida_util.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct Pass4Ctx {
  __gm__ const float* pbase;
  __gm__ int32_t* idx;
  __gm__ float* dist;
  __gm__ int32_t* num;
  int64_t b;
  int64_t n_atoms;
  int64_t k_val;
  int32_t ki;
  float l0;
  float l4;
  float l8;
  float i0;
  float i4;
  float i8;
  float rc2_h;
  float rc2_l;
  float inf_val;
};

__aicore__ __attribute__((always_inline)) inline void p4_init_ctx(
    Pass4Ctx& ctx, __gm__ const float* pbase, __gm__ const float* box, __gm__ int32_t* idx, __gm__ float* dist,
    __gm__ int32_t* num, uint64_t bnk_cnt, float r_cut) {
  ctx.pbase = pbase;
  ctx.idx = idx;
  ctx.dist = dist;
  ctx.num = num;
  ctx.b = int64_t(bnk_cnt >> 48);
  ctx.n_atoms = int64_t((bnk_cnt >> 16) & 0xFFFFFFFFULL);
  ctx.k_val = int64_t(bnk_cnt & 0xFFFFULL);
  ctx.ki = int32_t(ctx.k_val);
  const uint32_t inf_bits = 0x7F800000u;
  ctx.inf_val = *reinterpret_cast<const float*>(&inf_bits);
  F64Pair rc2 = fp_two_sqr(r_cut);
  ctx.rc2_h = rc2.h;
  ctx.rc2_l = rc2.l;
  __ubuf__ float* ub_box = UBF(0);
  Alu62::rd(36u, box + ctx.b * 9, ub_box);
  pipe_barrier(PIPE_ALL);
  ctx.l0 = ub_box[0];
  ctx.l4 = ub_box[4];
  ctx.l8 = ub_box[8];
  ctx.i0 = safe_rcp_f32(ctx.l0);
  ctx.i4 = safe_rcp_f32(ctx.l4);
  ctx.i8 = safe_rcp_f32(ctx.l8);
}

__aicore__ __attribute__((always_inline)) inline bool p4_next_cluster(
    bool is_bdr, uint32_t tm_u, int32_t c_end, int32_t take, int32_t& kk, int32_t& cl_lo, int32_t& cl_n) {
  if (is_bdr) {
    cl_lo = 0;
    cl_n = take;
    kk = c_end;
    return true;
  }
  if (kk >= c_end - 1 || !((tm_u >> kk) & 1u)) {
    ++kk;
    return false;
  }
  cl_lo = kk;
  int32_t cl_hi = kk + 1;
  while (cl_hi < c_end - 1 && ((tm_u >> cl_hi) & 1u)) {
    ++cl_hi;
  }
  cl_n = cl_hi - cl_lo + 1;
  kk = cl_hi + 1;
  return true;
}

__aicore__ __attribute__((always_inline)) inline void p4_refine_cluster(
    const Pass4Ctx& ctx, float qpx, float qpy, float qpz, int32_t cl_lo, int32_t cl_n, int32_t take, bool is_bdr,
    int32_t& out_n) {
  __ubuf__ int32_t* p_ri = UBI(150048);
  __ubuf__ float* p_rd = UBF(166432);
  __ubuf__ float* p_pos = UBF(9504);
  float best_d[LimitSpec::kMaxK + 1];
  int32_t best_j[LimitSpec::kMaxK + 1];
  for (int32_t u = 0; u < cl_n; ++u) {
    int32_t jg = p_ri[cl_lo + u];
    gm_read_a(p_pos + (u + 1) * 8, ctx.pbase + int64_t(jg) * 3, 12u);
  }
  pipe_barrier(PIPE_ALL);
  int32_t c_out = 0;
  int32_t lim = is_bdr ? ctx.ki : cl_n;
  for (int32_t u = 0; u < cl_n; ++u) {
    float ed = 0.0f;
    bool ok = LatticeOps::exact_orth_dist(
        qpx, qpy, qpz, p_pos[(u + 1) * 8 + 0], p_pos[(u + 1) * 8 + 1], p_pos[(u + 1) * 8 + 2],
        ctx.l0, ctx.l4, ctx.l8, ctx.i0, ctx.i4, ctx.i8, ctx.rc2_h, ctx.rc2_l, ed);
    if (ok || !is_bdr) { TopKOps::push_cand(ed, p_ri[cl_lo + u], lim, best_d, best_j, c_out); }
  }
  for (int32_t u = 0; u < c_out; ++u) {
    p_rd[cl_lo + u] = best_d[u];
    p_ri[cl_lo + u] = best_j[u];
  }
  if (is_bdr) {
    for (int32_t u = c_out; u < take; ++u) {
      p_rd[u] = ctx.inf_val;
      p_ri[u] = -1;
    }
    out_n = c_out;
  }
}

__aicore__ __attribute__((always_inline)) inline void p4_drain_atom(
    const Pass4Ctx& ctx, __ubuf__ uint32_t* cur_lst, int32_t di) {
  __ubuf__ int32_t* p_ri = UBI(150048);
  __ubuf__ float* p_rd = UBF(166432);
  __ubuf__ int32_t* p_on = UBI(182816);
  __ubuf__ float* p_pos = UBF(9504);
  const int32_t orig_i = int32_t(cur_lst[di * 3 + 0]);
  const uint32_t info = cur_lst[di * 3 + 1];
  const uint32_t tm_u = cur_lst[di * 3 + 2];
  const int32_t kc = int32_t(info >> 1);
  const bool is_bdr = ((info & 1u) != 0u);
  const int32_t take = (kc < ctx.ki) ? kc : ctx.ki;
  const int32_t chk = (kc < ctx.ki + 1) ? kc : (ctx.ki + 1);
  const int64_t oo = (ctx.b * ctx.n_atoms + orig_i) * ctx.k_val;
  const uint32_t kbytes = uint32_t(take * 4);
  Alu62::rd(kbytes, ctx.idx + oo, p_ri);
  Alu62::rd(kbytes, ctx.dist + oo, p_rd);
  gm_read_a(p_pos, ctx.pbase + int64_t(orig_i) * 3, 12u);
  pipe_barrier(PIPE_ALL);
  int32_t kk = 0;
  const int32_t c_end = is_bdr ? take : chk;
  int32_t out_n = take;
  while (kk < c_end) {
    int32_t cl_lo = 0;
    int32_t cl_n = 0;
    if (!p4_next_cluster(is_bdr, tm_u, c_end, take, kk, cl_lo, cl_n)) { continue; }
    p4_refine_cluster(ctx, p_pos[0], p_pos[1], p_pos[2], cl_lo, cl_n, take, is_bdr, out_n);
  }
  p_on[0] = out_n;
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
  Alu62::wr(kbytes, p_ri, ctx.idx + oo);
  Alu62::wr(kbytes, p_rd, ctx.dist + oo);
  if (is_bdr) { gm_st_b32(ctx.num + ctx.b * ctx.n_atoms + orig_i, p_on, 0, 1, 4u, 0, 0, 0, 0); }
  pipe_barrier(PIPE_ALL);
}

__aicore__ static void cell_pass4_drain(__gm__ const float* pbase, __gm__ const float* box, __gm__ int32_t* idx,
                                        __gm__ float* dist, __gm__ int32_t* num, __gm__ uint32_t* gm_defer,
                                        uint64_t bnk_cnt, uint64_t def_pack, float r_cut) {
  Pass4Ctx ctx;
  p4_init_ctx(ctx, pbase, box, idx, dist, num, bnk_cnt, r_cut);
  int32_t gm_def_cnt = int32_t(def_pack >> 32);
  int32_t ub_def_cnt = int32_t(def_pack & 0xFFFFFFFFULL);
  __ubuf__ uint32_t* ub_def = UBU(120032);
  if (ub_def_cnt > 0 && gm_def_cnt > 0) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
    gm_write_a(gm_defer + int64_t(gm_def_cnt) * 3, ub_def, uint32_t(ub_def_cnt * 12));
    gm_def_cnt += ub_def_cnt;
    ub_def_cnt = 0;
    xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
  }
  pipe_barrier(PIPE_ALL);
  const bool use_gm_list = (gm_def_cnt > 0);
  const int32_t tot_def = use_gm_list ? gm_def_cnt : ub_def_cnt;
  __ubuf__ uint32_t* p_lst = ub_as<uint32_t>(UBF(18720));
  for (int32_t d0 = 0; d0 < tot_def; d0 += 64) {
    int32_t dn = tot_def - d0;
    if (dn > 64) { dn = 64; }
    __ubuf__ uint32_t* cur_lst = ub_def;
    if (use_gm_list) {
      gm_read_a(p_lst, gm_defer + int64_t(d0) * 3, uint32_t(dn * 12));
      pipe_barrier(PIPE_ALL);
      cur_lst = p_lst;
    }
    for (int32_t di = 0; di < dn; ++di) {
      p4_drain_atom(ctx, cur_lst, di);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void emit_acquire_slot(uint32_t& db_flags, int32_t se) {
  if ((db_flags & (2u << se)) == 0u) { return; }
  if (se == 0) {
    wait_p<PIPE_MTE3, PIPE_V, EVENT_ID2>();
  } else {
    wait_p<PIPE_MTE3, PIPE_V, EVENT_ID3>();
  }
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  db_flags &= ~(2u << se);
}

__aicore__ static void cell_emit_one(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk,
                                     uint64_t orig_cnt_state, const float* bestD, const int32_t* bestJ,
                                     uint32_t& db_flags) {
  const int64_t b = int64_t(bnk >> 48);
  const int64_t n_atoms = int64_t((bnk >> 16) & 0xFFFFFFFFULL);
  const int64_t k_val = int64_t(bnk & 0xFFFFULL);
  const int32_t ki = int32_t(k_val);
  const int32_t orig_i = int32_t(orig_cnt_state >> 32);
  const int32_t cnt = int32_t(orig_cnt_state & 0xFFFFFFFFULL);
  const uint32_t inf_bits = 0x7F800000u;
  const float inf_val = *reinterpret_cast<const float*>(&inf_bits);
  const int32_t se = int32_t(db_flags & 1u);
  emit_acquire_slot(db_flags, se);
  __ubuf__ int32_t* ri = (se == 0) ? UBI(150048) : UBI(158240);
  __ubuf__ float* rd = (se == 0) ? UBF(166432) : UBF(174624);
  __ubuf__ int32_t* on = (se == 0) ? UBI(182816) : UBI(183840);
  for (int32_t ke = 0; ke < cnt; ++ke) {
    ri[ke] = bestJ[ke];
    rd[ke] = bestD[ke];
  }
  for (int32_t ke = cnt; ke < ki; ++ke) {
    ri[ke] = -1;
    rd[ke] = inf_val;
  }
  on[0] = cnt;
  db_flags |= (8u << se);
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
  const uint32_t rbytes = uint32_t(ki * 4);
  const int64_t oo = (b * n_atoms + orig_i) * k_val;
  Alu62::wr(rbytes, ri, idx + oo);
  Alu62::wr(rbytes, rd, dist + oo);
  gm_st_b32(num + b * n_atoms + orig_i, on, 0, 1, 4u, 0, 0, 0, 0);
  if (se == 0) { sig_p<PIPE_MTE3, PIPE_V, EVENT_ID2>(); }
  else { sig_p<PIPE_MTE3, PIPE_V, EVENT_ID3>(); }
  db_flags |= (2u << se);
  db_flags ^= 1u;
}

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct SlowFlushCtx {
  __gm__ int32_t* idx;
  __gm__ float* dist;
  __gm__ int32_t* num;
  __ubuf__ float* ub_px;
  __ubuf__ float* ub_py;
  __ubuf__ float* ub_pz;
  __ubuf__ float* ub_ncx;
  __ubuf__ float* ub_ncy;
  __ubuf__ float* ub_ncz;
  __ubuf__ uint32_t* ub_cid;
  __ubuf__ float* ub_fd2;
  __ubuf__ float* ub_scr;
  uint64_t bnk;
  int64_t bi_64;
  int64_t ni_64;
  int32_t ki;
  int32_t base_si;
  int32_t m_pad_s;
  int32_t st_cnt_s;
  uint8_t rep_c;
  bool use_flat4;
  bool use_f192;
  float cx_sh;
  float cy_sh;
  float cz_sh;
  float rc2_h;
  float rc2_l;
  float rc_lo_s;
  float tie_tol_s;
};

__aicore__ __attribute__((always_inline)) inline void sf_wait_slot(bool* sm_busy, int32_t slot) {
  if (!sm_busy[slot]) { return; }
  if (slot == 0) {
    wait_p<PIPE_MTE3, PIPE_V, EVENT_ID0>();
    wait_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
  } else {
    wait_p<PIPE_MTE3, PIPE_V, EVENT_ID1>();
    wait_p<PIPE_MTE3, PIPE_S, EVENT_ID1>();
  }
  sm_busy[slot] = false;
}

__aicore__ __attribute__((always_inline)) inline void sf_vec_sort_merge(
    const SlowFlushCtx& ctx, int32_t q, __ubuf__ uint64_t* mq_v, int32_t pad, uint8_t vrep, uint8_t brep) {
  __ubuf__ float* s_d2 = ctx.ub_scr + 0;
  __ubuf__ uint32_t* s_id = ub_as<uint32_t>(ctx.ub_scr + 128);
  __ubuf__ float* p_a = ctx.ub_scr + 256;
  __ubuf__ float* p_b = ctx.ub_scr + 512;
  Alu62::mf();
  Alu62::dp(vrep, 1e38f, s_d2);
  va_dup_b(ub_as<int32_t>(s_id), int32_t(-1), vrep);
  Alu62::mc();
  m_set(0ULL, uint64_t(ctx.st_cnt_s));
  va_red(ub_as<uint32_t>(s_d2), ub_as<uint32_t>(ctx.ub_fd2 + q * ctx.m_pad_s), ub_as<uint32_t>(mq_v), 1, 1, 0, 8, 8);
  va_red(s_id, ctx.ub_cid, ub_as<uint32_t>(mq_v), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  va_scale_b(s_d2, s_d2, -1.0f, vrep);
  va_sort(p_a, s_d2, s_id, brep);
  Alu62::sync_v();
  if (pad != 64) {
    __ubuf__ float* a4[4] = {p_a, p_a + 64, p_a + 128, p_a + 192};
    va_mrg4(p_b, a4, pack_mrg_lens(32, 32, 32, 32), pack_mrg_cfg(1, 0xF));
  } else {
    __ubuf__ float* a2[4] = {p_a, p_a + 64, p_a, p_a};
    va_mrg4(p_b, a2, pack_mrg_lens(32, 32, 0, 0), pack_mrg_cfg(1, 0x3));
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void sf_vec_emit_fast(
    const SlowFlushCtx& ctx, int32_t orig_q, int32_t take, __ubuf__ uint32_t* o_id, __ubuf__ float* o_d,
    __ubuf__ int32_t* o_num, bool* sm_busy, int32_t& sm_db) {
  for (int32_t k = take; k < ctx.ki; ++k) {
    ub_as<int32_t>(o_id)[k] = -1;
    ub_as<uint32_t>(o_d)[k] = 0x7F800000u;
  }
  o_num[0] = take;
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID2>();
  const int64_t row_g = ctx.bi_64 * ctx.ni_64 + orig_q;
  const uint32_t obytes = uint32_t(ctx.ki * 4);
  gm_write_a(ctx.idx + row_g * ctx.ki, ub_as<int32_t>(o_id), obytes);
  Alu62::wr(obytes, o_d, ctx.dist + row_g * ctx.ki);
  Alu62::wr(4u, o_num, ctx.num + row_g);
  if (sm_db != 0) {
    sig_p<PIPE_MTE3, PIPE_V, EVENT_ID1>();
    sig_p<PIPE_MTE3, PIPE_S, EVENT_ID1>();
  } else {
    sig_p<PIPE_MTE3, PIPE_V, EVENT_ID0>();
    sig_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
  }
  sm_busy[sm_db] = true;
  sm_db ^= 1;
}

__aicore__ __attribute__((always_inline)) inline bool sf_try_vec_fast(
    const SlowFlushCtx& ctx, int32_t q, int32_t orig_q, bool* sm_busy, int32_t& sm_db) {
  __ubuf__ uint64_t* ub_mflat = ub_at<uint64_t>(uint64_t(117344));
  __ubuf__ uint64_t* mq_v = ctx.use_flat4 ? (ub_mflat + q * 4) : ub_at<uint64_t>(uint64_t(117344 + q * 128));
  int32_t kc_v = 0;
  for (uint8_t r = 0; r < ctx.rep_c; ++r) {
    kc_v += int32_t(popcnt64(mq_v[r]));
  }
  if (kc_v <= 0 || kc_v > 128) { return false; }
  const int32_t pad = (kc_v <= 64) ? 64 : 128;
  const uint8_t vrep = uint8_t(pad >> 6);
  const uint8_t brep = uint8_t(pad >> 5);
  sf_vec_sort_merge(ctx, q, mq_v, pad, vrep, brep);
  sf_wait_slot(sm_busy, sm_db);
  __ubuf__ float* p_b = ctx.ub_scr + 512;
  __ubuf__ float* o_d2 = ctx.ub_scr + 768;
  __ubuf__ float* s_sh1 = ctx.ub_scr + 896;
  const int32_t dbo = 1152 + sm_db * 320;
  __ubuf__ uint32_t* o_id = ub_as<uint32_t>(ctx.ub_scr + dbo);
  __ubuf__ float* o_d = ctx.ub_scr + dbo + 128;
  __ubuf__ int32_t* o_num = ub_as<int32_t>(ctx.ub_scr + dbo + 256);
  va_red(ub_as<uint32_t>(o_d2), ub_as<uint32_t>(p_b), ub_as<uint32_t>(p_b), brep, 1, 1, 8, 0);
  va_red(o_id, ub_as<uint32_t>(p_b), ub_as<uint32_t>(p_b), brep, 1, 2, 8, 0);
  Alu62::sync_v();
  va_scale_b(o_d2, o_d2, -1.0f, vrep);
  va_sqrt(o_d, o_d2, 1);
  Alu62::mc();
  m_set(0ULL, uint64_t(pad));
  va_red(ub_as<uint32_t>(s_sh1), ub_as<uint32_t>(o_d2), ub_as<uint32_t>(ctx.ub_scr + 1024), 1, 1, 0, 8, 8);
  Alu62::mf();
  Alu62::sync_v();
  Alu62::s3b(1, s_sh1, o_d2, s_sh1);
  va_le(ub_as<uint8_t>(ctx.ub_scr + 1040), s_sh1, ctx.tie_tol_s, 1);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  const int32_t take = (kc_v < ctx.ki) ? kc_v : ctx.ki;
  const int32_t chk_n = (kc_v > ctx.ki) ? ctx.ki : (take - 1);
  const uint64_t tmask = (chk_n >= 64) ? ~0ULL : ((chk_n > 0) ? ((1ULL << chk_n) - 1ULL) : 0ULL);
  const uint64_t tm0 = ub_as<uint64_t>(ctx.ub_scr + 1040)[0];
  if (o_d2[take - 1] >= ctx.rc_lo_s || (tm0 & tmask) != 0ULL) { return false; }
  sf_vec_emit_fast(ctx, orig_q, take, o_id, o_d, o_num, sm_busy, sm_db);
  return true;
}

__aicore__ __attribute__((always_inline)) inline void sf_push_exact_cand(
    const SlowFlushCtx& ctx, float spx_q, float spy_q, float spz_q, int32_t ic, float* best_d, int32_t* best_j,
    int32_t& cnt_e) {
  int32_t jg = int32_t(ctx.ub_cid[ic]);
  F64Pair d0 = fp_two_sum(spx_q, -ctx.ub_ncx[ic]);
  F64Pair d1 = fp_two_sum(spy_q, -ctx.ub_ncy[ic]);
  F64Pair d2 = fp_two_sum(spz_q, -ctx.ub_ncz[ic]);
  F64Pair s0 = fp_two_sqr(d0.h);
  s0.l += 2.0f * d0.h * d0.l + d0.l * d0.l;
  F64Pair s1 = fp_two_sqr(d1.h);
  s1.l += 2.0f * d1.h * d1.l + d1.l * d1.l;
  F64Pair s2 = fp_two_sqr(d2.h);
  s2.l += 2.0f * d2.h * d2.l + d2.l * d2.l;
  F64Pair acc = fp_add(fp_add(s0, s1), s2);
  if ((acc.h - ctx.rc2_h) + (acc.l - ctx.rc2_l) < 0.0f) {
    float y = (acc.h > 0.0f) ? (acc.h * fp_rsqrt(acc.h)) : 0.0f;
    if (acc.h > 0.0f) {
      F64Pair y2 = fp_two_sqr(y);
      y = y + safe_div_f32(((acc.h - y2.h) - y2.l) + acc.l, 2.0f * y + 1e-30f);
      y = fp_refine_sqrt(acc.h, acc.l, y);
    }
    TopKOps::push_cand(y, jg, ctx.ki, best_d, best_j, cnt_e);
  }
}

__aicore__ __attribute__((always_inline)) inline void sf_init_ctx(
    SlowFlushCtx& ctx, __gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk, uint64_t pk_sm,
    const float* sh_rc) {
  const bool use_f256 = (((pk_sm >> 50) & 1ULL) != 0ULL);
  ctx.idx = idx;
  ctx.dist = dist;
  ctx.num = num;
  ctx.bnk = bnk;
  ctx.ki = int32_t(bnk & 0xFFFFULL);
  ctx.ni_64 = int64_t((bnk >> 16) & 0xFFFFFFFFULL);
  ctx.bi_64 = int64_t(bnk >> 48);
  ctx.base_si = int32_t((pk_sm >> 24) & 0xFFFFULL);
  ctx.rep_c = uint8_t((pk_sm >> 40) & 0xFFULL);
  ctx.use_flat4 = (((pk_sm >> 48) & 1ULL) != 0ULL);
  ctx.use_f192 = (((pk_sm >> 49) & 1ULL) != 0ULL);
  ctx.cx_sh = sh_rc[0];
  ctx.cy_sh = sh_rc[1];
  ctx.cz_sh = sh_rc[2];
  ctx.rc2_h = sh_rc[3];
  ctx.rc2_l = sh_rc[4];
  ctx.rc_lo_s = sh_rc[5];
  ctx.tie_tol_s = sh_rc[6];
  ctx.st_cnt_s = int32_t(sh_rc[7]);
  ctx.m_pad_s = int32_t(ctx.rep_c) * 64;
  ctx.ub_px = ctx.use_f192 ? UBF(0) : UBF(9504);
  ctx.ub_py = use_f256 ? UBF(9216) : (ctx.use_f192 ? UBF(6912) : UBF(18720));
  ctx.ub_pz = use_f256 ? UBF(18432) : (ctx.use_f192 ? UBF(13824) : UBF(27936));
  ctx.ub_ncx = use_f256 ? UBF(36864) : (ctx.use_f192 ? UBF(27648) : UBF(74016));
  ctx.ub_ncy = use_f256 ? UBF(38656) : (ctx.use_f192 ? UBF(29440) : UBF(76640));
  ctx.ub_ncz = use_f256 ? UBF(40448) : (ctx.use_f192 ? UBF(31232) : UBF(79264));
  ctx.ub_cid = use_f256 ? UBU(42240) : (ctx.use_f192 ? UBU(33024) : UBU(81888));
  ctx.ub_fd2 = use_f256 ? UBF(47104) : UBF(37952);
  ctx.ub_scr = use_f256 ? UBF(70400) : UBF(62720);
}

__aicore__ static void cell_slow_flush(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, uint64_t bnk,
                                       uint64_t pk_sm, const int32_t* g_pid, const float* sh_rc, uint32_t& db_flags) {
  SlowFlushCtx ctx;
  sf_init_ctx(ctx, idx, dist, num, bnk, pk_sm, sh_rc);
  uint32_t sm = uint32_t(pk_sm & 0xFFFFFFULL);
  const bool can_vec_fast = ctx.use_f192 && (ctx.st_cnt_s > 0) && (ctx.ki <= 64);
  if (can_vec_fast) {
    __ubuf__ uint64_t* msh1_sm = ub_as<uint64_t>(ctx.ub_scr + 1024);
    msh1_sm[0] = ~1ULL;
    msh1_sm[1] = ~0ULL;
    xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  }
  bool sm_busy[2] = {false, false};
  int32_t sm_db = 0;
  float best_d[LimitSpec::kMaxK + 1];
  int32_t best_j[LimitSpec::kMaxK + 1];
  __ubuf__ uint64_t* ub_mflat = ub_at<uint64_t>(uint64_t(117344));
  while (sm != 0u) {
    int32_t q = ctz32(sm);
    sm &= (sm - 1u);
    int32_t orig_q = g_pid[q];
    if (can_vec_fast && sf_try_vec_fast(ctx, q, orig_q, sm_busy, sm_db)) { continue; }
    sf_wait_slot(sm_busy, 0);
    sf_wait_slot(sm_busy, 1);
    float spx_q = ctx.ub_px[ctx.base_si + q] + ctx.cx_sh;
    float spy_q = ctx.ub_py[ctx.base_si + q] + ctx.cy_sh;
    float spz_q = ctx.ub_pz[ctx.base_si + q] + ctx.cz_sh;
    int32_t cnt_e = 0;
    for (uint8_t r = 0; r < ctx.rep_c; ++r) {
      int32_t base = int32_t(r) * 64;
      uint64_t mm = ctx.use_flat4 ? ub_mflat[q * 4 + r] : ub_at<uint64_t>(uint64_t(117344 + q * 128))[r];
      while (mm != 0ULL) {
        int32_t ln = ctz64(mm);
        mm &= (mm - 1ULL);
        sf_push_exact_cand(ctx, spx_q, spy_q, spz_q, base + ln, best_d, best_j, cnt_e);
      }
    }
    uint64_t oc_e = (uint64_t(uint32_t(orig_q)) << 32) | uint32_t(cnt_e);
    cell_emit_one(idx, dist, num, bnk, oc_e, best_d, best_j, db_flags);
  }
  sf_wait_slot(sm_busy, 0);
  sf_wait_slot(sm_busy, 1);
}

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_GRIDA_EMIT_H_
