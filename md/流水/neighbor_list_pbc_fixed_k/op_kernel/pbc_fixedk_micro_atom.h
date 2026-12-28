/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_MICRO_ATOM_H_
#define PBC_FIXEDK_MICRO_ATOM_H_

#include "pbc_fixedk_core_eft.h"

namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

struct AtomSolvers {
  __aicore__ __attribute__((always_inline)) static inline void fill_ub_empty(__ubuf__ int32_t* u_idx,
                                                                             __ubuf__ float* u_dst,
                                                                             __ubuf__ int32_t* u_num, int64_t k_cnt,
                                                                             int64_t n_cnt) {
    uint8_t k_rep = uint8_t((k_cnt + 63) >> 6);
    uint8_t n_rep = uint8_t((n_cnt + 63) >> 6);
    va_dup(u_idx, int32_t(-1), k_rep);
    va_dup(ub_as<uint32_t>(u_dst), 0x7F800000u, k_rep);
    va_dup(u_num, int32_t(0), n_rep);
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
  }

  __aicore__ __attribute__((always_inline)) static inline void write_k_chunks(__gm__ int32_t* idx, __gm__ float* dist,
                                                                              __ubuf__ int32_t* u_idx,
                                                                              __ubuf__ float* u_dst, int64_t off,
                                                                              int64_t rem) {
    while (rem > 0) {
      int64_t ch = (rem > 2048) ? 2048 : rem;
      uint32_t nb4 = uint32_t(ch * 4);
      Alu62::wr(nb4, u_idx, idx + off);
      Alu62::wr(nb4, u_dst, dist + off);
      off += ch;
      rem -= ch;
    }
  }

  __aicore__ __attribute__((always_inline)) static inline void write_n_chunks(__gm__ int32_t* num,
                                                                              __ubuf__ int32_t* u_num, int64_t noff,
                                                                              int64_t nrem) {
    while (nrem > 0) {
      int64_t ch = (nrem > 1024) ? 1024 : nrem;
      gm_write_a(num + noff, u_num, uint32_t(ch * 4));
      noff += ch;
      nrem -= ch;
    }
  }

  __aicore__ static void run_batch_worker(__gm__ int32_t* idx, __gm__ float* dist, __gm__ int32_t* num, int64_t bsz,
                                          int64_t k_lim, int64_t wid, int64_t n_workers) {
    __ubuf__ int32_t* u_idx = UBI(UbMapAtom::kIdx);
    __ubuf__ float* u_dst = UBF(UbMapAtom::kDist);
    __ubuf__ int32_t* u_num = UBI(UbMapAtom::kNum);
    Alu62::mf();
    if (n_workers <= 2 && bsz * k_lim <= 2048 && bsz <= 1024) {
      if (wid != 0) { return; }
      fill_ub_empty(u_idx, u_dst, u_num, bsz * k_lim, bsz);
      uint32_t sb = uint32_t(bsz * k_lim * 4);
      Alu62::wr(sb, u_idx, idx);
      Alu62::wr(sb, u_dst, dist);
      gm_write_a(num, u_num, uint32_t(bsz * 4));
      return;
    }
    int64_t span = safe_div_i64(bsz + n_workers - 1, n_workers);
    int64_t lo = wid * span;
    int64_t hi = lo + span;
    if (hi > bsz) { hi = bsz; }
    if (lo >= hi) { return; }
    int64_t nb = hi - lo;
    int64_t tot_k = nb * k_lim;
    int64_t sf = (tot_k > 2048) ? 2048 : tot_k;
    int64_t nf = (nb > 1024) ? 1024 : nb;
    fill_ub_empty(u_idx, u_dst, u_num, sf, nf);
    write_k_chunks(idx, dist, u_idx, u_dst, lo * k_lim, tot_k);
    write_n_chunks(num, u_num, lo, nb);
  }

  __aicore__ __attribute__((always_inline)) inline void run_unit(__gm__ int32_t* idx, __gm__ float* dist,
                                                                 __gm__ int32_t* num, int64_t k_lim) {
    __ubuf__ int32_t* u_num = UBI(UbMapAtom::kNum);
    __ubuf__ int32_t* u_idx = UBI(UbMapAtom::kIdx);
    __ubuf__ float* u_dst = UBF(UbMapAtom::kDist);
    Alu62::mf();
    va_dup(u_idx, int32_t(-1), 1);
    va_dup(ub_as<uint32_t>(u_dst), 0x7F800000u, 1);
    va_dup(u_num, int32_t(0), 1);
    xfer_p<PIPE_V, PIPE_MTE3, EVENT_ID0>();
    uint32_t sb = uint32_t(k_lim * 4);
    uint64_t al_bits = (reinterpret_cast<uint64_t>(idx) | reinterpret_cast<uint64_t>(dist) | uint64_t(sb)) & 31ULL;
    if (al_bits != 0ULL) {
      Alu62::wr(sb, u_idx, idx);
      Alu62::wr(sb, u_dst, dist);
    } else {
      uint16_t blks = uint16_t(sb >> 5);
      gm_st_blk(idx, u_idx, 0, 1, blks, 0, 0);
      gm_st_blk(dist, u_dst, 0, 1, blks, 0, 0);
    }
    gm_st_b32(num, u_num, 0, 1, 4u, 0, 0, 0, 0);
  }

  __aicore__ __attribute__((always_inline)) inline void run_batch(__gm__ int32_t* idx, __gm__ float* dist,
                                                                  __gm__ int32_t* num, int64_t bsz, int64_t k_lim) {
    int64_t wid = int64_t(get_block_idx()) * 2 + int64_t(get_subblockid());
    if (bsz != 1 || k_lim > 64) {
      run_batch_worker(idx, dist, num, bsz, k_lim, wid, int64_t(get_block_num()) * 2);
      return;
    }
    if (wid != 0) { return; }
    __ubuf__ uint64_t* ui64 = ub_at<uint64_t>(UbMapAtom::kIdx);
    __ubuf__ uint64_t* ud64 = ub_at<uint64_t>(UbMapAtom::kDist);
    __ubuf__ int32_t* unum = UBI(UbMapAtom::kNum);
    int32_t p = int32_t((k_lim + 1) >> 1);
    while (p > 0) {
      --p;
      ui64[p] = 0xFFFFFFFFFFFFFFFFULL;
      ud64[p] = 0x7F8000007F800000ULL;
    }
    unum[0] = 0;
    xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
    uint32_t sb = uint32_t(k_lim * 4);
    uint64_t al_bits = (reinterpret_cast<uint64_t>(idx) | reinterpret_cast<uint64_t>(dist) | uint64_t(sb)) & 31ULL;
    if (al_bits != 0ULL) {
      gm_write_a(idx, UBI(UbMapAtom::kIdx), sb);
      gm_write_a(dist, UBF(UbMapAtom::kDist), sb);
    } else {
      uint16_t blks = uint16_t(sb >> 5);
      gm_st_blk(idx, UBI(UbMapAtom::kIdx), 0, 1, blks, 0, 0);
      gm_st_blk(dist, UBF(UbMapAtom::kDist), 0, 1, blks, 0, 0);
    }
    gm_st_b32(num, unum, 0, 1, 4u, 0, 0, 0, 0);
  }
};

#endif
}  // namespace pbc_fusion_v62




namespace pbc_fusion_v62 {
#ifdef __DAV_C220_VEC__

__aicore__ __attribute__((always_inline)) inline float micro_inf_f32() {
  union {
    uint32_t u;
    float f;
  } cv;
  cv.u = 0x7F800000u;
  return cv.f;
}

__aicore__ __attribute__((always_inline)) inline void micro_load_box_inv(__gm__ const float* pos,
                                                                         __gm__ const float* box,
                                                                         __ubuf__ float* upos, __ubuf__ float* ubox,
                                                                         int64_t b, int64_t natoms, int32_t ni,
                                                                         float* lmat, float* imat) {
  gm_read_a(upos, pos + b * natoms * 3, uint32_t(ni * 12));
  Alu62::rd(36u, box + b * 9, ubox);
  xfer_p<PIPE_MTE2, PIPE_S, EVENT_ID0>();
  for (int t = 0; t < 9; ++t) {
    lmat[t] = ubox[t];
  }
  LatticeOps::invert_f32(lmat, imat);
}

__aicore__ __attribute__((always_inline)) inline float micro_mic_d2(float x0, float y0, float z0,
                                                                    __ubuf__ const float* upos, int32_t j,
                                                                    const float* lmat, const float* imat) {
  float dx = x0 - upos[j * 3];
  float dy = y0 - upos[j * 3 + 1];
  float dz = z0 - upos[j * 3 + 2];
  float sx = fp_rint(dx * imat[0] + dy * imat[3] + dz * imat[6]);
  float sy = fp_rint(dx * imat[1] + dy * imat[4] + dz * imat[7]);
  float sz = fp_rint(dx * imat[2] + dy * imat[5] + dz * imat[8]);
  dx -= sx * lmat[0] + sy * lmat[3] + sz * lmat[6];
  dy -= sx * lmat[1] + sy * lmat[4] + sz * lmat[7];
  dz -= sx * lmat[2] + sy * lmat[5] + sz * lmat[8];
  return dx * dx + dy * dy + dz * dz;
}

__aicore__ __attribute__((always_inline)) inline void micro_push_ub_cand(float dd, int32_t j, int32_t ki,
                                                                         __ubuf__ float* odst, __ubuf__ int32_t* oidx,
                                                                         int32_t& cnt) {
  int32_t slot = -1;
  if (cnt < ki) {
    slot = cnt;
    ++cnt;
  } else if (dd < odst[ki - 1] || (dd == odst[ki - 1] && j < oidx[ki - 1])) {
    slot = ki - 1;
  }
  if (slot < 0) { return; }
  while (slot > 0) {
    float pd = odst[slot - 1];
    int32_t pj = oidx[slot - 1];
    if (pd < dd || (pd == dd && pj <= j)) { break; }
    odst[slot] = pd;
    oidx[slot] = pj;
    --slot;
  }
  odst[slot] = dd;
  oidx[slot] = j;
}

__aicore__ __attribute__((always_inline)) inline void micro_flat_solve_row(__ubuf__ const float* upos,
                                                                           const float* lmat, const float* imat,
                                                                           int32_t i, int32_t ni, int32_t ki,
                                                                           float rc2, float inf_f,
                                                                           __ubuf__ int32_t* oidx,
                                                                           __ubuf__ float* odst,
                                                                           __ubuf__ int32_t* onum) {
  float ld[16];
  int32_t lj[16];
  int32_t cnt = 0;
  int32_t lim = (ki < 16) ? ki : 16;
  float x0 = upos[i * 3];
  float y0 = upos[i * 3 + 1];
  float z0 = upos[i * 3 + 2];
  for (int32_t j = 0; j < ni; ++j) {
    if (j == i) { continue; }
    float d2 = micro_mic_d2(x0, y0, z0, upos, j, lmat, imat);
    if (rc2 > d2) {
      float dd = (d2 > 0.0f) ? (d2 * fp_rsqrt(d2)) : 0.0f;
      TopKOps::push_cand(dd, j, lim, ld, lj, cnt);
    }
  }
  onum[i] = cnt;
  __ubuf__ int32_t* ri = oidx + i * ki;
  __ubuf__ float* rd = odst + i * ki;
  for (int32_t k = 0; k < cnt; ++k) {
    ri[k] = lj[k];
    rd[k] = ld[k];
  }
  for (int32_t k = cnt; k < ki; ++k) {
    ri[k] = -1;
    rd[k] = inf_f;
  }
}

struct MicroScanCtx {
  int64_t wid;
  int64_t nw;
  int32_t ni;
  int32_t ki;
  float rc2;
  float inf_f;
};

__aicore__ __attribute__((always_inline)) inline MicroScanCtx micro_make_scan_ctx(int64_t natoms, int64_t k_lim,
                                                                                  float r_cut) {
  MicroScanCtx ctx;
  ctx.wid = int64_t(get_block_idx()) * 2 + int64_t(get_subblockid());
  ctx.nw = int64_t(get_block_num()) * 2;
  ctx.ni = int32_t(natoms);
  ctx.ki = int32_t(k_lim);
  ctx.rc2 = r_cut * r_cut;
  ctx.inf_f = micro_inf_f32();
  return ctx;
}

struct MicroFlatEngine {
  __aicore__ __attribute__((always_inline)) inline void run(__gm__ const float* pos, __gm__ const float* box,
                                                            __gm__ int32_t* idx, __gm__ float* dist,
                                                            __gm__ int32_t* num, int64_t bsz, int64_t natoms,
                                                            int64_t k_lim, float r_cut) {
    const MicroScanCtx ctx = micro_make_scan_ctx(natoms, k_lim, r_cut);
    __ubuf__ float* upos = UBF(0);
    __ubuf__ float* ubox = UBF(256);
    __ubuf__ int32_t* oidx = UBI(UbMapFlat::kIdx);
    __ubuf__ float* odst = UBF(UbMapFlat::kDist);
    __ubuf__ int32_t* onum = UBI(UbMapFlat::kNum);
    for (int64_t b = ctx.wid; b < bsz; b += ctx.nw) {
      float lmat[9];
      float imat[9];
      micro_load_box_inv(pos, box, upos, ubox, b, natoms, ctx.ni, lmat, imat);
      for (int32_t i = 0; i < ctx.ni; ++i) {
        micro_flat_solve_row(upos, lmat, imat, i, ctx.ni, ctx.ki, ctx.rc2, ctx.inf_f, oidx, odst, onum);
      }
      xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
      gm_write_a(idx + b * natoms * k_lim, oidx, uint32_t(ctx.ni * ctx.ki * 4));
      gm_write_a(dist + b * natoms * k_lim, odst, uint32_t(ctx.ni * ctx.ki * 4));
      gm_write_a(num + b * natoms, onum, uint32_t(ctx.ni * 4));
      xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
    }
  }
};

__aicore__ __attribute__((always_inline)) inline void micro_med_solve_row(__ubuf__ const float* upos, const float* lmat,
                                                                          const float* imat, int32_t i, int32_t ni,
                                                                          int32_t ki, float rc2, float inf_f,
                                                                          __ubuf__ int32_t* oidx, __ubuf__ float* odst,
                                                                          __ubuf__ int32_t* onum) {
  float x0 = upos[i * 3];
  float y0 = upos[i * 3 + 1];
  float z0 = upos[i * 3 + 2];
  int32_t cnt = 0;
  for (int32_t j = 0; j < ni; ++j) {
    if (j == i) { continue; }
    float d2 = micro_mic_d2(x0, y0, z0, upos, j, lmat, imat);
    if (rc2 > d2) {
      float dd = (d2 > 0.0f) ? (d2 * fp_rsqrt(d2)) : 0.0f;
      micro_push_ub_cand(dd, j, ki, odst, oidx, cnt);
    }
  }
  for (int32_t k = cnt; k < ki; ++k) {
    oidx[k] = -1;
    odst[k] = inf_f;
  }
  onum[0] = cnt;
}

struct MediumScanEngine {
  __aicore__ __attribute__((always_inline)) inline void run(__gm__ const float* pos, __gm__ const float* box,
                                                            __gm__ int32_t* idx, __gm__ float* dist,
                                                            __gm__ int32_t* num, int64_t bsz, int64_t natoms,
                                                            int64_t k_lim, float r_cut) {
    const MicroScanCtx ctx = micro_make_scan_ctx(natoms, k_lim, r_cut);
    __ubuf__ float* upos = UBF(UbMapMed::kPos);
    __ubuf__ float* ubox = UBF(UbMapMed::kBox);
    __ubuf__ int32_t* oidx = UBI(UbMapMed::kIdx);
    __ubuf__ float* odst = UBF(UbMapMed::kDist);
    __ubuf__ int32_t* onum = UBI(UbMapMed::kNum);
    int64_t total = bsz * natoms;
    int64_t loaded_b = -1;
    float lmat[9];
    float imat[9];
    for (int64_t gid = ctx.wid; gid < total; gid += ctx.nw) {
      int64_t b = safe_div_i64(gid, natoms);
      int32_t i = int32_t(gid - b * natoms);
      if (b != loaded_b) {
        micro_load_box_inv(pos, box, upos, ubox, b, natoms, ctx.ni, lmat, imat);
        loaded_b = b;
      }
      micro_med_solve_row(upos, lmat, imat, i, ctx.ni, ctx.ki, ctx.rc2, ctx.inf_f, oidx, odst, onum);
      xfer_p<PIPE_S, PIPE_MTE3, EVENT_ID0>();
      gm_write_a(idx + gid * k_lim, oidx, uint32_t(ctx.ki * 4));
      gm_write_a(dist + gid * k_lim, odst, uint32_t(ctx.ki * 4));
      Alu62::wr(4u, onum, num + gid);
      xfer_p<PIPE_MTE3, PIPE_S, EVENT_ID0>();
    }
  }
};

#endif
}  // namespace pbc_fusion_v62


#endif  // PBC_FIXEDK_MICRO_ATOM_H_
