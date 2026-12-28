/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_GRIDB_CTX_H_
#define PBC_FIXEDK_GRIDB_CTX_H_

#include "pbc_fixedk_grid_decls.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct GridRunCtx {
  __gm__ const float* pos;
  __gm__ const float* box;
  __gm__ int32_t* idx;
  __gm__ float* dist;
  __gm__ int32_t* num;
  __gm__ uint32_t* workspace;
  int64_t bsz;
  int64_t natoms;
  int64_t k_lim;
  float r_cut;
  int32_t n_chunks;
  int32_t wid;
  int32_t nw;
  int32_t ni;
  int32_t ki;
  int32_t per_w;
  int32_t s_tot;
  int32_t n_al;
  __gm__ int32_t* gm_cstart;
  __gm__ float* gm_sx;
  __gm__ float* gm_sy;
  __gm__ float* gm_sz;
  __gm__ int32_t* gm_sid;
  __gm__ float* gm_bflags;
  __gm__ int32_t* gm_pstart;
  __gm__ uint32_t* gm_defer;
  float rc2;
  float rc2_h;
  float rc2_l;
  int64_t b;
  bool is_diag;
  float mat_l[9];
  float inv[9];
  int32_t nx;
  int32_t ny;
  int32_t nz;
  int32_t ncell;
  int32_t cells_per_part;
  __gm__ const float* pbase;
  bool batch_in_unit;
  bool can_shift_direct;
  float rc_hi;
  float rc_lo;
  float tie_tol;
  __gm__ int32_t* idx_b;
  __gm__ float* dist_b;
  __gm__ int32_t* num_b;
  uint32_t rbytes;
  int32_t max_qb;
  int32_t slot_stride;
  bool al32_b;
  uint16_t rblks_b;
  bool preload_pstart;
  __ubuf__ int32_t* ub_pcs;
  __ubuf__ float* ub_px;
  __ubuf__ float* ub_py;
  __ubuf__ float* ub_pz;
  __ubuf__ int32_t* ub_pid;
  __ubuf__ float* ub_ncx;
  __ubuf__ float* ub_ncy;
  __ubuf__ float* ub_ncz;
  __ubuf__ uint32_t* ub_cid;
  __ubuf__ float* ws_fast;
  __ubuf__ uint64_t* ub_mask8[16];
  __ubuf__ uint64_t* ub_tmask;
  __ubuf__ uint64_t* ub_rmask;
  __ubuf__ uint64_t* ub_any_rt;
  __ubuf__ float* cmp_inf;
  __ubuf__ uint32_t* off1_512;
  __ubuf__ uint32_t* ub_def;
  __ubuf__ float* b32_d2;
  __ubuf__ float* b32_buf;
  __ubuf__ uint32_t* b32_id;
  __ubuf__ float* b32_sc;
  __ubuf__ uint32_t* b32_si;
  __ubuf__ float* b32_sd;
  __ubuf__ float* b32_sh1;
  __ubuf__ float* b32_diff;
  __ubuf__ int32_t* out_idx_16[2];
  __ubuf__ float* out_dst_16[2];
  __ubuf__ int32_t* out_num_16[2];
  __ubuf__ float* ub_cx;
  __ubuf__ float* ub_cy;
  int32_t db16;
  bool db16_in_flight[2];
  bool db16_num_if[2];
  bool db16_from_helper[2];
  bool db16_dirty_tail[2];
  int32_t qb_cnt;
  int32_t qb_ok_db[2][64];
  int32_t qb_ok_sl;
  int32_t* qb_orig;
  int32_t* qb_kcnt;
  bool fl_rt_pend;
  int32_t fl_rt_sl;
  int32_t fl_rt_gn;
  int32_t gm_def_cnt;
  int32_t ub_def_cnt;
  int32_t total_pencils;
  int32_t pcs_stride;
  int32_t p_lo;
  int32_t p_hi;
  bool ring_valid;
  int32_t ring_pcx;
  int32_t ring_pcy;
  int32_t ring_yrow[3];
  int32_t ring_ps[9];
  int32_t ring_pe[9];
  int32_t ring_stride;
  bool use_pcs_l1;
  int32_t pcs_u64_cnt;
  int32_t pcs_l1[9][64];
  __ubuf__ uint64_t* ub_pvm_pp[2];
  int32_t pvm_db;
  int32_t pvm_inflight_slot;
  bool pvm_pp_ready;
  bool fast192_elig;
  int32_t f_cap;
  bool use_f256;
  uint64_t f_tot_u;
  uint8_t f_hrep;
  int32_t f_slot_r;
  float inv_z_nz;
  bool f192_valid;
  int32_t f192_pcx;
  int32_t f192_pcy;
  int32_t f192_yrow[3];
  int32_t f192_ps[9];
  int32_t f192_len[9];
  int32_t f192_span[9][64];
  int32_t f192_rsum[3][64];
  __ubuf__ float* f_px;
  __ubuf__ float* f_py;
  __ubuf__ float* f_pz;
  __ubuf__ int32_t* f_pid;
  __ubuf__ float* f_ncx;
  __ubuf__ float* f_ncy;
  __ubuf__ float* f_ncz;
  __ubuf__ uint32_t* f_cid;
  __ubuf__ float* f_qx;
  __ubuf__ float* f_qy;
  __ubuf__ float* f_qz;
  __ubuf__ float* f_d2;
  __ubuf__ float* f_vA;
  __ubuf__ float* f_vB;
  __ubuf__ uint64_t* f_mflat;
  __ubuf__ uint64_t* f_sflat;
  __ubuf__ int32_t* f_pcs;
  __ubuf__ half* f_czh;
};

__aicore__ __attribute__((always_inline)) inline void
gridb_init_run(GridRunCtx& c, __gm__ const float* pos, __gm__ const float* box, __gm__ int32_t* idx,
               __gm__ float* dist, __gm__ int32_t* num, __gm__ uint32_t* workspace, int64_t bsz, int64_t natoms,
               int64_t k_lim, float r_cut, int32_t n_chunks) {
  c.pos = pos;
  c.box = box;
  c.idx = idx;
  c.dist = dist;
  c.num = num;
  c.workspace = workspace;
  c.bsz = bsz;
  c.natoms = natoms;
  c.k_lim = k_lim;
  c.r_cut = r_cut;
  c.n_chunks = n_chunks;
  c.wid = int32_t(get_block_idx()) * 2 + int32_t(get_subblockid());
  c.nw = int32_t(get_block_num()) * 2;
  c.ni = int32_t(natoms);
  c.ki = int32_t(k_lim);
  c.per_w = safe_div_i32(c.ni + c.nw - 1, c.nw);
  c.s_tot = c.nw * n_chunks;
  c.n_al = ((c.ni + 31) & ~31) + 4096;
  int64_t off_tx = int64_t(c.s_tot) * 64;
  int64_t off_cstart = off_tx + int64_t(c.n_al) * 5;
  int64_t off_sx = off_cstart + (LimitSpec::kHashSlots + 32);
  int64_t off_bflags = off_sx + int64_t(c.n_al) * 4;
  int64_t off_pstart = off_bflags + int64_t(c.nw) * 8;
  int64_t off_defer = off_pstart + 4096;
  int64_t def_cap = (int64_t(c.per_w) * 2 > 2048) ? (int64_t(c.per_w) * 2) : 2048;
  c.gm_cstart = reinterpret_cast<__gm__ int32_t*>(workspace + off_cstart);
  c.gm_sx = reinterpret_cast<__gm__ float*>(workspace + off_sx);
  c.gm_sy = reinterpret_cast<__gm__ float*>(workspace + off_sx + c.n_al);
  c.gm_sz = reinterpret_cast<__gm__ float*>(workspace + off_sx + int64_t(c.n_al) * 2);
  c.gm_sid = reinterpret_cast<__gm__ int32_t*>(workspace + off_sx + int64_t(c.n_al) * 3);
  c.gm_bflags = reinterpret_cast<__gm__ float*>(workspace + off_bflags);
  c.gm_pstart = reinterpret_cast<__gm__ int32_t*>(workspace + off_pstart);
  c.gm_defer = workspace + off_defer + int64_t(c.wid) * def_cap * 3;
  Alu62::mf();
  c.rc2 = r_cut * r_cut;
  F64Pair p = fp_two_sqr(r_cut);
  c.rc2_h = p.h;
  c.rc2_l = p.l;
}

__aicore__ __attribute__((always_inline)) inline void gridb_clamp_grid_dims(int32_t& nx, int32_t& ny, int32_t& nz) {
  while (int64_t(nx) * ny * nz > 32700) {
    if (nx >= ny && nx >= nz) {
      if (nx <= 1) { break; }
      --nx;
    } else if (ny >= nx && ny >= nz) {
      if (ny <= 1) { break; }
      --ny;
    } else {
      if (nz <= 1) { break; }
      --nz;
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_init_batch_box(GridRunCtx& c, int64_t b) {
  c.b = b;
  __ubuf__ float* ub_box = UBF(0);
  Alu62::rd(36u, c.box + b * 9, ub_box);
  xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  c.is_diag = cell_invert_box();
  for (int t = 0; t < 9; ++t) {
    c.mat_l[t] = ub_box[t];
    c.inv[t] = ub_box[16 + t];
  }
  int32_t nn[3];
  for (int ax = 0; ax < 3; ++ax) {
    float norm2 = c.inv[ax] * c.inv[ax] + c.inv[3 + ax] * c.inv[3 + ax] + c.inv[6 + ax] * c.inv[6 + ax];
    float ha = fp_rsqrt(norm2);
    int32_t na = int32_t(safe_div_f32(ha, c.r_cut * 1.001f));
    nn[ax] = (na < 1) ? 1 : na;
  }
  c.nx = nn[0];
  c.ny = nn[1];
  c.nz = nn[2];
  gridb_clamp_grid_dims(c.nx, c.ny, c.nz);
  c.ncell = c.nx * c.ny * c.nz;
  int32_t cpp = safe_div_i32(c.ncell + c.nw - 1, c.nw);
  c.cells_per_part = (cpp < 1) ? 1 : cpp;
  c.pbase = c.pos + b * c.natoms * 3;
  bool pack_cid_id = (c.ni <= 131072 && c.ncell <= 32768);
  uint64_t pk_w = uint64_t(uint32_t(c.ni)) | (uint64_t(uint32_t(c.wid)) << 32) |
                  (uint64_t(uint32_t(c.nw)) << 40) | (uint64_t(uint32_t(c.n_chunks)) << 48) |
                  (pack_cid_id ? (1ULL << 62) : 0ULL) | (c.is_diag ? (1ULL << 63) : 0ULL);
  uint64_t pk_grid = uint64_t(uint32_t(c.nx)) | (uint64_t(uint32_t(c.ny)) << 16) |
                     (uint64_t(uint32_t(c.nz)) << 32) | (uint64_t(uint32_t(c.cells_per_part)) << 48);
  uint64_t pk_off = uint64_t(uint32_t(c.per_w)) | (uint64_t(uint32_t(c.n_al)) << 32);
  cell_pass1_bucket(c.pbase, c.workspace, pk_w, pk_grid, pk_off);
  sync_cores();
}

__aicore__ __attribute__((always_inline)) inline void gridb_read_bflags(GridRunCtx& c, float& max_p, float& max_l) {
  c.batch_in_unit = c.is_diag;
  max_p = 0.0f;
  __ubuf__ float* ub_bf = UBF(176128);
  gm_read_a(ub_bf, c.gm_bflags, uint32_t(c.nw * 32));
  xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  for (int32_t w = 0; w < c.nw; ++w) {
    if (ub_bf[w * 8 + 0] < 0.5f) { c.batch_in_unit = false; }
    if (ub_bf[w * 8 + 1] > max_p) { max_p = ub_bf[w * 8 + 1]; }
  }
  max_l = 0.0f;
  for (int t = 0; t < 9; ++t) {
    float a = (c.mat_l[t] < 0.0f) ? -c.mat_l[t] : c.mat_l[t];
    if (a > max_l) { max_l = a; }
  }
}

__aicore__ __attribute__((always_inline)) inline void gridb_init_batch_tol(GridRunCtx& c) {
  float max_p = 0.0f;
  float max_l = 0.0f;
  gridb_read_bflags(c, max_p, max_l);
  bool grid_ge4 = (c.nx >= 4 && c.ny >= 4 && c.nz >= 4);
  c.can_shift_direct = (c.is_diag && c.batch_in_unit && grid_ge4);
  float dvec_err = c.batch_in_unit ? 5e-7f : (3.0f * 1.1920929e-7f * (max_p + max_l));
  float d2_margin = c.can_shift_direct ? (16.0f * 1.1920929e-7f * c.rc2) : (1e-4f * c.rc2);
  if (!c.can_shift_direct && 4.0f * c.r_cut * dvec_err > d2_margin) { d2_margin = 4.0f * c.r_cut * dvec_err; }
  float r_scale = (c.r_cut > 1.0f) ? c.r_cut : 1.0f;
  float tie_tol = c.can_shift_direct ? (6.0f * 1.1920929e-7f * r_scale) : (4e-6f * r_scale);
  if (!c.can_shift_direct && 4.0f * dvec_err > tie_tol) { tie_tol = 4.0f * dvec_err; }
  c.tie_tol = tie_tol;
  c.rc_hi = c.rc2 + d2_margin;
  c.rc_lo = (c.rc2 > d2_margin) ? (c.rc2 - d2_margin) : 0.0f;
  bool pack_flag = (c.ni <= 131072 && c.ncell <= 32768);
  uint64_t pk_w = uint64_t(uint32_t(c.ni)) | (uint64_t(uint32_t(c.wid)) << 32) |
                  (uint64_t(uint32_t(c.nw)) << 40) | (uint64_t(uint32_t(c.n_chunks)) << 48) |
                  (pack_flag ? (1ULL << 63) : 0ULL);
  uint64_t pk_nc = uint64_t(uint32_t(c.ncell)) | (uint64_t(uint32_t(c.cells_per_part)) << 16) |
                   (uint64_t(uint32_t(c.nz)) << 32) | (uint64_t(uint32_t(c.nx * c.ny)) << 48);
  uint64_t pk_off = uint64_t(uint32_t(c.per_w)) | (uint64_t(uint32_t(c.n_al)) << 32);
  cell_pass2_csr(c.workspace, pk_w, pk_nc, pk_off);
  sync_cores();
}

__aicore__ __attribute__((always_inline)) inline void gridb_init_ub_ptrs(GridRunCtx& c) {
  c.ub_pcs = UBI(0);
  c.ub_px = UBF(9504);
  c.ub_py = UBF(18720);
  c.ub_pz = UBF(27936);
  c.ub_pid = UBI(37152);
  c.ub_ncx = UBF(74016);
  c.ub_ncy = UBF(76640);
  c.ub_ncz = UBF(79264);
  c.ub_cid = UBU(81888);
  c.ws_fast = UBF(84512);
  for (int i = 0; i < 16; ++i) { c.ub_mask8[i] = ub_at<uint64_t>(uint64_t(117344 + i * 128)); }
  c.ub_tmask = ub_at<uint64_t>(uint64_t(119392));
  c.ub_rmask = ub_at<uint64_t>(uint64_t(119648));
  c.ub_any_rt = ub_at<uint64_t>(uint64_t(121216));
  c.cmp_inf = UBF(119904);
  c.ub_def = ub_as<uint32_t>(UBF(120032));
  c.off1_512 = UBU(121056);
  c.b32_d2 = UBF(125152);
  c.b32_buf = UBF(129312);
  c.b32_id = UBU(137568);
  c.b32_sc = UBF(141728);
  c.b32_si = UBU(145888);
  c.b32_sd = c.b32_sc;
  c.b32_sh1 = c.b32_buf;
  c.b32_diff = c.b32_buf + 1040;
  c.out_idx_16[0] = UBI(150048);
  c.out_idx_16[1] = UBI(158240);
  c.out_dst_16[0] = UBF(166432);
  c.out_dst_16[1] = UBF(174624);
  c.out_num_16[0] = UBI(182816);
  c.out_num_16[1] = UBI(183840);
  c.ub_cx = UBF(184864);
  c.ub_cy = UBF(187744);
}

__aicore__ __attribute__((always_inline)) inline void gridb_init_batch_ub_vec(GridRunCtx& c) {
  int32_t nxy = c.nx * c.ny;
  c.preload_pstart = (c.nw > 1 && nxy > 0 && nxy <= 4000);
  if (c.preload_pstart) {
    gm_read_a(UBI(0), c.gm_pstart, uint32_t((nxy + 1) * 4));
    sig_p<PIPE_MTE2, PIPE_S, EVENT_ID1>();
  }
  __ubuf__ uint64_t* msh1_b32 = ub_as<uint64_t>(c.off1_512);
  msh1_b32[0] = ~1ULL;
  for (int32_t w = 1; w < 16; ++w) { msh1_b32[w] = ~0ULL; }
  xfer_p<PIPE_S, PIPE_V, EVENT_ID0>();
  Alu62::mf();
  va_dup(ub_as<uint32_t>(c.cmp_inf), 0x7F800000u, 1);
  Alu62::mn();
  Alu62::ms(0xFFFFFFFFULL, 0ULL);
  va_dup(ub_as<uint32_t>(c.ub_tmask + 16), 0x7FFFFFFFu, 1);
  Alu62::mf();
  va_dup(c.out_idx_16[0], int32_t(-1), 64);
  va_dup(ub_as<uint32_t>(c.out_dst_16[0]), 0x7F800000u, 64);
  Alu62::dp(16, 1e38f, c.b32_d2);
  va_dup_b(ub_as<int32_t>(c.b32_id), int32_t(-1), 16);
  m_cmp(c.cmp_inf);
  xfer_p<PIPE_V, PIPE_S, EVENT_ID0>();
}

__aicore__ __attribute__((always_inline)) inline void gridb_init_batch_ub(GridRunCtx& c) {
  gridb_init_ub_ptrs(c);
  gridb_init_batch_ub_vec(c);
  c.rbytes = uint32_t(c.ki * 4);
  c.max_qb = (c.ki <= 64) ? 32 : 16;
  c.slot_stride = (c.ki <= 32) ? 32 : ((c.ki <= 64) ? 64 : 128);
  c.idx_b = c.idx + c.b * c.natoms * c.k_lim;
  c.dist_b = c.dist + c.b * c.natoms * c.k_lim;
  c.num_b = c.num + c.b * c.natoms;
  uint64_t al_bits = reinterpret_cast<uint64_t>(c.idx) | reinterpret_cast<uint64_t>(c.dist) | uint64_t(c.rbytes);
  c.al32_b = ((al_bits & 31ULL) == 0ULL && ((c.k_lim & 7) == 0));
  c.rblks_b = uint16_t(c.rbytes >> 5);
  c.db16 = 0;
  for (int i = 0; i < 2; ++i) {
    c.db16_in_flight[i] = false;
    c.db16_num_if[i] = false;
    c.db16_from_helper[i] = false;
    c.db16_dirty_tail[i] = false;
  }
  c.qb_cnt = 0;
  c.qb_ok_sl = 0;
  c.qb_orig = c.qb_ok_db[0];
  c.qb_kcnt = c.qb_ok_db[0] + 32;
  c.fl_rt_pend = false;
  c.fl_rt_sl = 0;
  c.fl_rt_gn = 0;
  c.gm_def_cnt = 0;
  c.ub_def_cnt = 0;
}

__aicore__ __attribute__((always_inline)) inline uint32_t gridb_pack_dbf(const GridRunCtx& c) {
  return uint32_t(c.db16 & 1) | (c.db16_in_flight[0] ? 2u : 0u) | (c.db16_in_flight[1] ? 4u : 0u) |
         (c.db16_dirty_tail[0] ? 8u : 0u) | (c.db16_dirty_tail[1] ? 16u : 0u);
}

__aicore__ __attribute__((always_inline)) inline void gridb_unpack_dbf(GridRunCtx& c, uint32_t dbf) {
  c.db16 = int32_t(dbf & 1u);
  c.db16_in_flight[0] = ((dbf & 2u) != 0u);
  c.db16_in_flight[1] = ((dbf & 4u) != 0u);
  c.db16_from_helper[0] = c.db16_in_flight[0];
  c.db16_from_helper[1] = c.db16_in_flight[1];
  c.db16_dirty_tail[0] = ((dbf & 8u) != 0u);
  c.db16_dirty_tail[1] = ((dbf & 16u) != 0u);
}

__aicore__ __attribute__((always_inline)) inline uint64_t gridb_pack_fls(const GridRunCtx& c) {
  return uint64_t(uint32_t(c.qb_cnt)) | (uint64_t(c.db16 & 1) << 8) |
         (c.db16_in_flight[0] ? (1ULL << 9) : 0ULL) | (c.db16_in_flight[1] ? (1ULL << 10) : 0ULL) |
         (c.db16_dirty_tail[0] ? (1ULL << 11) : 0ULL) | (c.db16_dirty_tail[1] ? (1ULL << 12) : 0ULL) |
         (uint64_t(uint32_t(c.gm_def_cnt)) << 16) | (uint64_t(uint32_t(c.ub_def_cnt)) << 40);
}

__aicore__ __attribute__((always_inline)) inline void gridb_unpack_fls(GridRunCtx& c, uint64_t fls, bool set_helper) {
  c.db16 = int32_t((fls >> 8) & 1ULL);
  c.db16_in_flight[0] = (((fls >> 9) & 1ULL) != 0ULL);
  c.db16_in_flight[1] = (((fls >> 10) & 1ULL) != 0ULL);
  if (set_helper) {
    c.db16_from_helper[0] = c.db16_in_flight[0];
    c.db16_from_helper[1] = c.db16_in_flight[1];
  }
  c.db16_dirty_tail[0] = (((fls >> 11) & 1ULL) != 0ULL);
  c.db16_dirty_tail[1] = (((fls >> 12) & 1ULL) != 0ULL);
  c.gm_def_cnt = int32_t((fls >> 16) & 0xFFFFFFULL);
  c.ub_def_cnt = int32_t((fls >> 40) & 0xFFFFFFULL);
}

#endif
}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_GRIDB_CTX_H_
