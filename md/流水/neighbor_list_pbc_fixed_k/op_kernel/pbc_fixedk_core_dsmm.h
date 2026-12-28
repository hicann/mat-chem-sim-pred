/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PBC_FIXEDK_CORE_DSMM_H_
#define PBC_FIXEDK_CORE_DSMM_H_

#include "pbc_fixedk_core_topk.h"

namespace pbc_fusion_v62 {

struct DsMatmulState {
  __ubuf__ float* xh;
  __ubuf__ float* xl;
  __ubuf__ float* pp[3];
  __ubuf__ float* ee[3];
  __ubuf__ float* aa[3];
  __ubuf__ float* bb[3];
  __ubuf__ float* cc[3];
  __ubuf__ float* dd[3];
  __ubuf__ float* oha[3];
  __ubuf__ float* ola[3];
  bool ready[3];
  uint8_t rep;
};

struct DsRowCoeff {
  float mv[3];
  float lv[3];
  float mhv[3];
  float mlv[3];
  bool act[3];
  bool any_on;
  bool need_ts;
};

__aicore__ __attribute__((always_inline)) inline void ds_mm_load_row(int r, const float* mh, const float* ml,
                                                                     const bool* ready, DsRowCoeff& rc) {
  rc.any_on = false;
  rc.need_ts = false;
  for (int c = 0; c < 3; ++c) {
    rc.mv[c] = mh[r * 3 + c];
    rc.lv[c] = (ml != nullptr) ? ml[r * 3 + c] : 0.0f;
    rc.act[c] = (rc.mv[c] != 0.0f || rc.lv[c] != 0.0f);
    if (rc.act[c]) {
      rc.any_on = true;
      if (ready[c]) { rc.need_ts = true; }
      F64Pair sp = fp_split(rc.mv[c]);
      rc.mhv[c] = sp.h;
      rc.mlv[c] = sp.l;
    }
  }
}

__aicore__ __attribute__((always_inline)) inline void ds_mm_row_prod(DsMatmulState& st, const DsRowCoeff& rc,
                                                                     __ubuf__ float* xr, __ubuf__ float* xrl) {
  uint8_t rep = st.rep;
  va_scale_b(st.xh, xr, 4097.0f, rep);
  Alu62::s3b(rep, st.xh, xr, st.xl);
  Alu62::s3b(rep, st.xh, st.xl, st.xh);
  Alu62::s3b(rep, xr, st.xh, st.xl);
  for (int c = 0; c < 3; ++c) {
    if (!rc.act[c]) { continue; }
    Alu62::sc(rep, rc.mv[c], xr, st.pp[c]);
    Alu62::sc(rep, rc.mhv[c], st.xh, st.aa[c]);
    Alu62::sc(rep, rc.mlv[c], st.xh, st.bb[c]);
    Alu62::sc(rep, rc.mhv[c], st.xl, st.cc[c]);
    Alu62::sc(rep, rc.mlv[c], st.xl, st.dd[c]);
    if (rc.lv[c] != 0.0f) { Alu62::sc(rep, rc.lv[c], xr, st.ee[c]); }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if (!rc.act[c]) { continue; }
    Alu62::s3(rep, st.aa[c], st.pp[c], st.aa[c]);
    Alu62::a3(rep, st.bb[c], st.cc[c], st.bb[c]);
    if (rc.lv[c] != 0.0f) { Alu62::a3(rep, st.dd[c], st.ee[c], st.dd[c]); }
    if (xrl != nullptr) { Alu62::sc(rep, rc.mv[c], xrl, st.ee[c]); }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if (!rc.act[c]) { continue; }
    Alu62::a3(rep, st.aa[c], st.bb[c], st.aa[c]);
    if (xrl != nullptr) { Alu62::a3(rep, st.dd[c], st.ee[c], st.dd[c]); }
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void ds_mm_accum_ts_a(DsMatmulState& st, const DsRowCoeff& rc) {
  uint8_t rep = st.rep;
  for (int c = 0; c < 3; ++c) {
    if (!rc.act[c]) { continue; }
    if (st.ready[c]) {
      Alu62::a3(rep, st.aa[c], st.dd[c], st.ee[c]);
      Alu62::a3(rep, st.oha[c], st.pp[c], st.aa[c]);
    } else {
      Alu62::a3(rep, st.aa[c], st.dd[c], st.ola[c]);
      va_or(ub_as<uint16_t>(st.oha[c]), ub_as<uint16_t>(st.pp[c]), ub_as<uint16_t>(st.pp[c]), rep);
    }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if (rc.act[c] && st.ready[c]) { Alu62::s3(rep, st.aa[c], st.oha[c], st.bb[c]); }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if (rc.act[c] && st.ready[c]) {
      Alu62::s3(rep, st.aa[c], st.bb[c], st.cc[c]);
      Alu62::s3(rep, st.pp[c], st.bb[c], st.dd[c]);
    }
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void ds_mm_accum_ts_b(DsMatmulState& st, const DsRowCoeff& rc) {
  uint8_t rep = st.rep;
  for (int c = 0; c < 3; ++c) {
    if (rc.act[c] && st.ready[c]) { Alu62::s3(rep, st.oha[c], st.cc[c], st.cc[c]); }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if (rc.act[c] && st.ready[c]) { Alu62::a3(rep, st.cc[c], st.dd[c], st.cc[c]); }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if (rc.act[c] && st.ready[c]) { Alu62::a3(rep, st.cc[c], st.ee[c], st.cc[c]); }
  }
  Alu62::sync_v();
  for (int c = 0; c < 3; ++c) {
    if (!rc.act[c]) { continue; }
    if (st.ready[c]) {
      Alu62::a3(rep, st.ola[c], st.cc[c], st.ola[c]);
      va_or(ub_as<uint16_t>(st.oha[c]), ub_as<uint16_t>(st.aa[c]), ub_as<uint16_t>(st.aa[c]), rep);
    }
    st.ready[c] = true;
  }
  Alu62::sync_v();
}

__aicore__ __attribute__((always_inline)) inline void ds_mm_store_init(DsMatmulState& st, const DsRowCoeff& rc) {
  uint8_t rep = st.rep;
  for (int c = 0; c < 3; ++c) {
    if (!rc.act[c]) { continue; }
    Alu62::a3(rep, st.aa[c], st.dd[c], st.ola[c]);
    va_or(ub_as<uint16_t>(st.oha[c]), ub_as<uint16_t>(st.pp[c]), ub_as<uint16_t>(st.pp[c]), rep);
    st.ready[c] = true;
  }
  Alu62::sync_v();
}

__aicore__ inline void ds_matmul3_v(__ubuf__ float* oh0, __ubuf__ float* ol0, __ubuf__ float* oh1,
                                    __ubuf__ float* ol1, __ubuf__ float* oh2, __ubuf__ float* ol2, __ubuf__ float* x0,
                                    __ubuf__ float* x1, __ubuf__ float* x2, const float* mh, const float* ml,
                                    bool accum, __ubuf__ float* scr, uint8_t rep, __ubuf__ float* x0l = nullptr,
                                    __ubuf__ float* x1l = nullptr, __ubuf__ float* x2l = nullptr) {
  DsMatmulState st;
  st.xh = scr;
  st.xl = scr + 144;
  for (int i = 0; i < 3; ++i) {
    st.pp[i] = scr + (2 + i) * 144;
    st.ee[i] = scr + (5 + i) * 144;
    st.aa[i] = scr + (8 + i) * 144;
    st.bb[i] = scr + (11 + i) * 144;
    st.cc[i] = scr + (14 + i) * 144;
    st.dd[i] = scr + (17 + i) * 144;
    st.ready[i] = accum;
  }
  st.oha[0] = oh0;
  st.oha[1] = oh1;
  st.oha[2] = oh2;
  st.ola[0] = ol0;
  st.ola[1] = ol1;
  st.ola[2] = ol2;
  st.rep = rep;
  __ubuf__ float* xs[3] = {x0, x1, x2};
  __ubuf__ float* xls[3] = {x0l, x1l, x2l};
  Alu62::mf();
  if (!accum) {
    v3_dup(oh0, 0.0f, oh1, 0.0f, oh2, 0.0f, rep);
    v3_dup_b(ol0, 0.0f, ol1, 0.0f, ol2, 0.0f, rep);
  }
  for (int r = 0; r < 3; ++r) {
    DsRowCoeff rc;
    ds_mm_load_row(r, mh, ml, st.ready, rc);
    if (!rc.any_on) { continue; }
    ds_mm_row_prod(st, rc, xs[r], xls[r]);
    if (!rc.need_ts) {
      ds_mm_store_init(st, rc);
    } else {
      ds_mm_accum_ts_a(st, rc);
      ds_mm_accum_ts_b(st, rc);
    }
  }
}

}  // namespace pbc_fusion_v62

#endif  // PBC_FIXEDK_CORE_DSMM_H_
