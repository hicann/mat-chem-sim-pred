/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDA_PASS2B_H_
#define PBC_FIXEDK_GRIDA_PASS2B_H_

#include "pbc_fixedk_grida_pass2a.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline void p2s_prep_ids_vec(const Pass2Ctx& ctx) {
  __ubuf__ int32_t* ub_ccnt = UBI(0);
  __ubuf__ int32_t* ub_in_c = UBI(16384);
  __ubuf__ int32_t* ub_in_id = UBI(114688);
  __ubuf__ uint32_t* ub_perm = UBU(139264);
  __ubuf__ float* ub_out1 = UBF(163840);
  Alu62::mf();
  if (ctx.nc_local > 1280) { va_dup_s(ub_ccnt, int32_t(0), uint8_t((ctx.nc_local + 63) >> 6), 1, 1, 8, 0); }
  if (!ctx.pack_cid_id) {
    va_dup(ub_as<int32_t>(ub_perm), ctx.c0, 1);
    wait_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
    Alu62::sync_v();
    const uint8_t crep_al = uint8_t((ctx.total_al + 63) >> 6);
    va_sub_s(ub_in_c, ub_in_c, ub_as<int32_t>(ub_perm), crep_al, 1, 1, 1, 8, 8, 0);
    xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
    return;
  }
  if (ctx.nc_local > 1280) {
    xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
  } else {
    va_dup(ub_as<uint32_t>(ub_out1), 0x0001FFFFu, 1);
    wait_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
    Alu62::sync_v();
    const uint8_t crep_al = uint8_t((ctx.total_al + 63) >> 6);
    Alu62::mn();
    Alu62::ms(~0ULL, ~0ULL);
    va_and_s(ub_as<uint16_t>(ub_in_id), ub_as<uint16_t>(ub_in_c), ub_as<uint16_t>(ub_out1), crep_al, 1, 1, 1, 8, 8, 0);
    Alu62::mf();
  }
  wait_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void p2s_load_and_prep(const Pass2Ctx& ctx) {
  __ubuf__ float* ub_in_x = UBF(40960);
  __ubuf__ float* ub_in_y = UBF(65536);
  __ubuf__ float* ub_in_z = UBF(90112);
  __ubuf__ int32_t* ub_in_id = UBI(114688);
  p2_load_tcid_segs(ctx, UBI(16384));
  if (!ctx.pack_cid_id) {
    sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>();
  } else {
    sig_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
    if (ctx.nc_local <= 1280) { sig_p<PIPE_MTE2, PIPE_V, EVENT_ID0>(); }
  }
  for (int32_t s = 0; s < ctx.s_tot; ++s) {
    int32_t sl = ctx.src_len[s];
    if (sl == 0) { continue; }
    uint32_t bytes = uint32_t(sl * 4);
    int32_t so = ctx.src_off[s];
    int32_t uo = ctx.seg_ub_off[s];
    Alu62::rd(bytes, ctx.ws.tx + so, ub_in_x + uo);
    Alu62::rd(bytes, ctx.ws.ty + so, ub_in_y + uo);
    Alu62::rd(bytes, ctx.ws.tz + so, ub_in_z + uo);
    if (!ctx.pack_cid_id) { Alu62::rd(bytes, ctx.ws.tid + so, ub_in_id + uo); }
  }
  sig_p<PIPE_MTE2, PIPE_V, EVENT_ID2>();
  p2s_prep_ids_vec(ctx);
}

__aicore__ __attribute__((always_inline)) inline void p2s_large_nc_hist(const Pass2Ctx& ctx) {
  __ubuf__ int32_t* ub_ccnt = UBI(0);
  __ubuf__ int32_t* ub_in_c = UBI(16384);
  __ubuf__ int32_t* ub_in_id = UBI(114688);
  for (int32_t s = 0; s < ctx.s_tot; ++s) {
    int32_t sl = ctx.src_len[s];
    if (sl == 0) { continue; }
    int32_t uo = ctx.seg_ub_off[s];
    for (int32_t t = 0; t < sl; ++t) {
      uint32_t raw = uint32_t(ub_in_c[uo + t]);
      int32_t lc = ctx.pack_cid_id ? int32_t((raw >> 17) - uint32_t(ctx.c0)) : int32_t(raw);
      if (ctx.pack_cid_id) {
        ub_in_c[uo + t] = lc;
        ub_in_id[uo + t] = int32_t(raw & 0x1FFFFu);
      }
      ub_ccnt[lc] = ub_ccnt[lc] + 1;
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void p2s_large_nc(const Pass2Ctx& ctx) {
  __ubuf__ int32_t* ub_ccnt = UBI(0);
  __ubuf__ int32_t* ub_coff = UBI(8192);
  __ubuf__ int32_t* ub_in_c = UBI(16384);
  __ubuf__ uint32_t* ub_perm = UBU(139264);
  p2s_large_nc_hist(ctx);
  int32_t loc_acc = 0;
  for (int32_t c = 0; c < ctx.nc_local; ++c) {
    int32_t cnt_c = ub_ccnt[c];
    ub_coff[c] = loc_acc;
    ub_ccnt[c] = ctx.global_base + loc_acc;
    loc_acc += cnt_c;
  }
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
  gm_write_a(ctx.ws.cstart + ctx.c0, ub_ccnt, uint32_t(ctx.nc_local * 4));
  grida_write_pstart(ctx.ws.pstart, ub_ccnt, ctx.c0, ctx.c1, ctx.nz_p2, ctx.tp_p2);
  sig_p<PIPE_MTE3, PIPE_V, EVENT_ID3>();
  for (int32_t s = 0; s < ctx.s_tot; ++s) {
    int32_t sl = ctx.src_len[s];
    if (sl == 0) { continue; }
    int32_t uo = ctx.seg_ub_off[s];
    for (int32_t t = 0; t < sl; ++t) {
      int32_t lc = ub_in_c[uo + t];
      int32_t d = ub_coff[lc]++;
      ub_perm[d] = uint32_t((uo + t) << 2);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void p2s_small_hist(
    const Pass2Ctx& ctx, uint16_t* s_ccnt, uint16_t* s_lc) {
  __ubuf__ int32_t* ub_in_c = UBI(16384);
  int32_t k_idx = 0;
  const uint32_t c0_u = uint32_t(ctx.c0);
  for (int32_t s = 0; s < ctx.s_tot; ++s) {
    int32_t sl = ctx.src_len[s];
    if (sl == 0) { continue; }
    int32_t uo = ctx.seg_ub_off[s];
    const __ubuf__ uint64_t* c64 = ub_cas<uint64_t>(ub_in_c + uo);
    int32_t t = 0;
    for (; t + 3 < sl; t += 4) {
      uint64_t w0 = c64[(t >> 1) + 0];
      uint64_t w1 = c64[(t >> 1) + 1];
      uint16_t v0 = ctx.pack_cid_id ? uint16_t((uint32_t(w0) >> 17) - c0_u) : uint16_t(w0);
      uint16_t v1 = ctx.pack_cid_id ? uint16_t((uint32_t(w0 >> 32) >> 17) - c0_u) : uint16_t(w0 >> 32);
      uint16_t v2 = ctx.pack_cid_id ? uint16_t((uint32_t(w1) >> 17) - c0_u) : uint16_t(w1);
      uint16_t v3 = ctx.pack_cid_id ? uint16_t((uint32_t(w1 >> 32) >> 17) - c0_u) : uint16_t(w1 >> 32);
      s_lc[k_idx + 0] = v0;
      ++s_ccnt[v0];
      s_lc[k_idx + 1] = v1;
      ++s_ccnt[v1];
      s_lc[k_idx + 2] = v2;
      ++s_ccnt[v2];
      s_lc[k_idx + 3] = v3;
      ++s_ccnt[v3];
      k_idx += 4;
    }
    for (; t < sl; ++t) {
      uint32_t rv = uint32_t(ub_in_c[uo + t]);
      uint16_t cv = ctx.pack_cid_id ? uint16_t((rv >> 17) - c0_u) : uint16_t(rv);
      s_lc[k_idx++] = cv;
      ++s_ccnt[cv];
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void p2s_small_scatter_perm(
    const Pass2Ctx& ctx, uint16_t* s_coff, const uint16_t* s_lc) {
  __ubuf__ uint32_t* ub_perm = UBU(139264);
  int32_t k_idx = 0;
  for (int32_t s = 0; s < ctx.s_tot; ++s) {
    int32_t sl = ctx.src_len[s];
    if (sl == 0) { continue; }
    int32_t uo = ctx.seg_ub_off[s];
    int32_t t = 0;
    for (; t + 3 < sl; t += 4) {
      int32_t d0 = int32_t(s_coff[s_lc[k_idx + 0]]++);
      int32_t d1 = int32_t(s_coff[s_lc[k_idx + 1]]++);
      int32_t d2 = int32_t(s_coff[s_lc[k_idx + 2]]++);
      int32_t d3 = int32_t(s_coff[s_lc[k_idx + 3]]++);
      ub_perm[d0] = uint32_t((uo + t + 0) << 2);
      ub_perm[d1] = uint32_t((uo + t + 1) << 2);
      ub_perm[d2] = uint32_t((uo + t + 2) << 2);
      ub_perm[d3] = uint32_t((uo + t + 3) << 2);
      k_idx += 4;
    }
    for (; t < sl; ++t) {
      int32_t d = int32_t(s_coff[s_lc[k_idx++]]++);
      ub_perm[d] = uint32_t((uo + t) << 2);
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void p2s_small_nc(const Pass2Ctx& ctx) {
  uint16_t s_ccnt[1280];
  uint16_t s_coff[1280];
  uint16_t s_lc[LimitSpec::kCsrScratch];
  __ubuf__ int32_t* ub_ccnt = UBI(0);
  for (int32_t c = 0; c < ctx.nc_local; ++c) {
    s_ccnt[c] = 0u;
  }
  p2s_small_hist(ctx, s_ccnt, s_lc);
  __ubuf__ uint64_t* ub_ccnt64 = ub_as<uint64_t>(ub_ccnt);
  int32_t loc_acc = 0;
  int32_t c = 0;
  for (; c + 1 < ctx.nc_local; c += 2) {
    int32_t cnt0 = int32_t(s_ccnt[c]);
    int32_t cnt1 = int32_t(s_ccnt[c + 1]);
    uint32_t v0 = uint32_t(ctx.global_base + loc_acc);
    s_coff[c] = uint16_t(loc_acc);
    loc_acc += cnt0;
    uint32_t v1 = uint32_t(ctx.global_base + loc_acc);
    s_coff[c + 1] = uint16_t(loc_acc);
    loc_acc += cnt1;
    ub_ccnt64[c >> 1] = uint64_t(v0) | (uint64_t(v1) << 32);
  }
  if (c < ctx.nc_local) {
    s_coff[c] = uint16_t(loc_acc);
    ub_ccnt[c] = ctx.global_base + loc_acc;
    loc_acc += int32_t(s_ccnt[c]);
  }
  xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
  gm_write_a(ctx.ws.cstart + ctx.c0, ub_ccnt, uint32_t(ctx.nc_local * 4));
  grida_write_pstart(ctx.ws.pstart, ub_ccnt, ctx.c0, ctx.c1, ctx.nz_p2, ctx.tp_p2);
  sig_p<PIPE_MTE3, PIPE_V, EVENT_ID3>();
  p2s_small_scatter_perm(ctx, s_coff, s_lc);
}

__aicore__ __attribute__((always_inline)) inline void p2s_gather_write_2buf(const Pass2Ctx& ctx, uint8_t mrep) {
  __ubuf__ int32_t* ub_in_c = UBI(16384);
  __ubuf__ uint32_t* ub_perm = UBU(139264);
  __ubuf__ float* ub_out1 = UBF(163840);
  uint32_t mbytes = uint32_t(ctx.m_p * 4);
  wait_p<PIPE_MTE3, PIPE_V, EVENT_ID3>();
  va_gath(ub_as<uint32_t>(ub_in_c), ub_perm, uint32_t(reinterpret_cast<uint64_t>(UBF(40960))), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  va_gath(ub_as<uint32_t>(ub_out1), ub_perm, uint32_t(reinterpret_cast<uint64_t>(UBF(65536))), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  gm_write_a(ctx.ws.sx + ctx.global_base, ub_as<float>(ub_in_c), mbytes);
  sig_p<PIPE_MTE3, PIPE_V, EVENT_ID1>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  Alu62::wr(mbytes, ub_out1, ctx.ws.sy + ctx.global_base);
  sig_p<PIPE_MTE3, PIPE_V, EVENT_ID2>();
  wait_p<PIPE_MTE3, PIPE_V, EVENT_ID1>();
  va_gath(ub_as<uint32_t>(ub_in_c), ub_perm, uint32_t(reinterpret_cast<uint64_t>(UBF(90112))), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  wait_p<PIPE_MTE3, PIPE_V, EVENT_ID2>();
  va_gath(ub_as<uint32_t>(ub_out1), ub_perm, uint32_t(reinterpret_cast<uint64_t>(UBI(114688))), 8, mrep);
  sig_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  gm_write_a(ctx.ws.sz + ctx.global_base, ub_as<float>(ub_in_c), mbytes);
  wait_p<PIPE_V, PIPE_MTE3, EVENT_ID1>();
  gm_write_a(ctx.ws.sid + ctx.global_base, ub_as<int32_t>(ub_out1), mbytes);
  xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID1>();
}

__aicore__ __attribute__((always_inline)) inline void p2_scalar_csr_path(const Pass2Ctx& ctx) {
  p2s_load_and_prep(ctx);
  if (ctx.nc_local > 1280) {
    p2s_large_nc(ctx);
  } else {
    p2s_small_nc(ctx);
  }
  const int32_t m_pad = (ctx.m_p + 63) & ~63;
  grida_zero_perm_tail(UBU(139264), ctx.m_p, m_pad);
  wait_p<PIPE_MTE2, PIPE_V, EVENT_ID2>();
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  const uint8_t mrep = uint8_t(m_pad >> 6);
  Alu62::mf();
  Alu62::sync_v();
  if (m_pad > 3584) {
    p2s_gather_write_2buf(ctx, mrep);
  } else {
    p2_gather_write_4buf(ctx, UBU(139264), UBF(40960), UBF(65536), UBF(90112), UBI(114688), UBF(178176), mrep);
  }
}

__aicore__ __attribute__((always_inline)) inline void p2_fallback_pstart(const Pass2Ctx& ctx) {
  if (ctx.tp_p2 > 4000 || ctx.nz_p2 <= 0) { return; }
  __ubuf__ int32_t* ub_ps = UBI(190464);
  if (ctx.m_p != 0) {
    ub_ps[0] = -1;
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    gm_st_b32(ctx.ws.pstart, ub_ps, 0, 1, 4u, 0, 0, 0, 0);
    xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
    return;
  }
  int32_t p0_s = safe_div_i32(ctx.c0 + ctx.nz_p2 - 1, ctx.nz_p2);
  int32_t np_s = 0;
  for (int32_t cp = p0_s * ctx.nz_p2; cp < ctx.c1; cp += ctx.nz_p2) {
    ub_ps[np_s++] = ctx.global_base;
  }
  if (np_s > 0) {
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    gm_write_a(ctx.ws.pstart + p0_s, ub_ps, uint32_t(np_s * 4));
    xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
  }
}

__aicore__ __attribute__((always_inline)) inline void p2_init_ctx(
    Pass2Ctx& ctx, __gm__ uint32_t* workspace, uint64_t pk_w, uint64_t pk_nc, uint64_t pk_off) {
  ctx.ni = int32_t(pk_w & 0xFFFFFFFFULL);
  ctx.wid = int32_t((pk_w >> 32) & 0xFFULL);
  ctx.w_cnt = int32_t((pk_w >> 40) & 0xFFULL);
  ctx.n_chunks = int32_t((pk_w >> 48) & 0x7FFFULL);
  ctx.pack_cid_id = ((pk_w >> 63) != 0ULL);
  ctx.ncell = int32_t(pk_nc & 0xFFFFULL);
  const int32_t cpp = int32_t((pk_nc >> 16) & 0xFFFFULL);
  ctx.nz_p2 = int32_t((pk_nc >> 32) & 0xFFFFULL);
  ctx.tp_p2 = int32_t((pk_nc >> 48) & 0xFFFFULL);
  ctx.per_w = int32_t(pk_off & 0xFFFFFFFFULL);
  ctx.n_al = int32_t(pk_off >> 32);
  ctx.s_tot = ctx.w_cnt * ctx.n_chunks;
  grida_init_ws_ptrs(ctx.ws, workspace, ctx.s_tot, ctx.n_al, ctx.w_cnt);
  ctx.c0 = ctx.wid * cpp;
  ctx.c1 = ctx.c0 + cpp;
  if (ctx.c1 > ctx.ncell) { ctx.c1 = ctx.ncell; }
  ctx.nc_local = (ctx.c1 > ctx.c0) ? (ctx.c1 - ctx.c0) : 0;
  __ubuf__ int32_t* ub_pcnt = UBI(0);
  gm_read_a(ub_pcnt, ctx.ws.pcnt, uint32_t(ctx.s_tot * 64 * 4));
  xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  ctx.global_base = 0;
  ctx.m_p = 0;
  ctx.total_al = 0;
  for (int32_t s = 0; s < ctx.s_tot; ++s) {
    int32_t sw = safe_div_i32(s, ctx.n_chunks);
    int32_t sck = s - sw * ctx.n_chunks;
    int32_t chunk_a0 = sw * ctx.per_w + sck * LimitSpec::kPassChunk;
    int32_t pre = ub_pcnt[s * 64 + ctx.wid];
    ctx.global_base += pre;
    int32_t my_len = ub_pcnt[s * 64 + ctx.wid + 1] - pre;
    ctx.src_off[s] = chunk_a0 + pre;
    ctx.src_len[s] = my_len;
    ctx.seg_ub_off[s] = ctx.total_al;
    ctx.total_al += (my_len + 7) & ~7;
    ctx.m_p += my_len;
  }
}

__aicore__ __attribute__((always_inline)) inline int32_t p2_select_mode(const Pass2Ctx& ctx) {
  const bool vec_ok = ctx.pack_cid_id && (ctx.m_p > 0) && (ctx.ncell <= 32700);
  if (vec_ok && (ctx.m_p <= 3200) && (ctx.total_al <= 3200) && (ctx.nc_local <= 1280)) { return 0; }
  if (vec_ok && (ctx.m_p <= 6400) && (ctx.total_al <= 6400) && (ctx.nc_local <= 2048)) { return 1; }
  if ((ctx.m_p > 0) && (ctx.m_p <= LimitSpec::kCsrScratch) &&
      (ctx.total_al <= LimitSpec::kCsrAlign) && (ctx.nc_local <= 2048)) {
    return 2;
  }
  return 3;
}

__aicore__ static void cell_pass2_csr(__gm__ uint32_t* workspace, uint64_t pk_w, uint64_t pk_nc, uint64_t pk_off) {
  Pass2Ctx ctx;
  p2_init_ctx(ctx, workspace, pk_w, pk_nc, pk_off);
  if (ctx.nc_local > 0) {
    const int32_t mode = p2_select_mode(ctx);
    if (mode == 0) {
      p2_vec3200_path(ctx);
    } else if (mode == 1) {
      p2_vec6400_path(ctx);
    } else if (mode == 2) {
      p2_scalar_csr_path(ctx);
    } else {
      uint64_t pk_ns = (uint64_t(uint32_t(ctx.n_al)) << 32) | uint32_t(ctx.s_tot) |
                       (ctx.pack_cid_id ? (1ULL << 31) : 0ULL);
      uint64_t pk_c0 = (uint64_t(uint32_t(ctx.c0)) << 32) | uint32_t(ctx.nc_local);
      cell_csr_fallback(workspace, ctx.src_off, ctx.src_len, pk_ns, pk_c0, ctx.global_base, ctx.m_p);
      p2_fallback_pstart(ctx);
    }
  }
  if (ctx.wid == 0) {
    __ubuf__ int32_t* ub_n = UBI(0);
    ub_n[0] = ctx.ni;
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    gm_st_b32(ctx.ws.cstart + ctx.ncell, ub_n, 0, 1, 4u, 0, 0, 0, 0);
    if (ctx.tp_p2 <= 4000) { gm_st_b32(ctx.ws.pstart + ctx.tp_p2, ub_n, 0, 1, 4u, 0, 0, 0, 0); }
    xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
  }
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_GRIDA_PASS2B_H_
