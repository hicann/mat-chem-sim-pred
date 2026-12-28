/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "memp_aiv_mix_step3_agg.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE void MixStep4ProcessTile(
    const __gm__ float* node, __gm__ float* nodeOut,
    __ubuf__ float* uu, __ubuf__ float* rr, __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t myStart, int32_t myCnt, int32_t slot, int32_t bufSlot,
    int32_t dn, int32_t dnp, int32_t act, int32_t residual, __gm__ int32_t* wsNodeFlag) {
  if (residual) { CopyGmToUb2DF32(rr, node + static_cast<int64_t>(myStart) * dn, myCnt, dn, dn); }
  wait_flag_dev(slot);
  CopyGmToUb2DF32(uu, nodeOut + static_cast<int64_t>(myStart) * dn, myCnt, dn, dn);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  VecAddBiasRowsF32(uu, bnUb, myCnt, dnp);
  pipe_barrier(PIPE_V);
  if (wsNodeFlag != nullptr) { FlagNodeRowsContigVec64(wsNodeFlag, uu, myStart, myCnt, dn, dnp, act, tanhScr); }
  VecActivateF32(uu, uu, tanhScr, static_cast<uint32_t>(myCnt * dnp), act);
  pipe_barrier(PIPE_V);
  if (residual) { VecAddF32(uu, uu, rr, static_cast<uint32_t>(myCnt * dnp)); pipe_barrier(PIPE_V); }
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  CopyUbToGm2DF32(nodeOut + static_cast<int64_t>(myStart) * dn, uu, myCnt, dn, dn);
  set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(bufSlot));
}

MESH_NOINLINE void MixStep4NodeEpilogue(
    const __gm__ float* node, __gm__ float* nodeOut,
    __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t nAic0, int32_t nAic1, int32_t sub,
    int32_t dn, int32_t dnp, int32_t act, int32_t residual,
    __gm__ int32_t* wsNodeFlag = nullptr) {
  InitVecMask();
  bool dbStep4 = (dnp <= 128);
  __ubuf__ float* uUb[2] = {reinterpret_cast<__ubuf__ float*>(0x00100), reinterpret_cast<__ubuf__ float*>(dbStep4 ? 0x08300 : 0x00100)};
  __ubuf__ float* resUb[2] = {reinterpret_cast<__ubuf__ float*>(0x10400), reinterpret_cast<__ubuf__ float*>(dbStep4 ? 0x18600 : 0x10400)};
  int32_t numNodeTiles = (nAic1 - nAic0 + 127) >> 7;
  for (int32_t t = 0; t < numNodeTiles; ++t) {
    int32_t slot = t & 1, bufSlot = dbStep4 ? slot : 0;
    if (dbStep4 && t >= 2) { wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(slot)); }
    else if (!dbStep4 && t >= 1) { wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); }
    int32_t r0 = nAic0 + (t << 7), mr = AivMin(nAic1 - r0, 128), half = (mr + 1) >> 1;
    int32_t myOff = (sub == 0) ? 0 : half, myCnt = (sub == 0) ? half : (mr - half);
    if (myCnt > 0) {
      MixStep4ProcessTile(node, nodeOut, uUb[bufSlot], resUb[bufSlot], bnUb, tanhScr,
                          r0 + myOff, myCnt, slot, bufSlot, dn, dnp, act, residual, wsNodeFlag);
    } else {
      wait_flag_dev(slot);
      set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(bufSlot));
    }
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x2, 2 + slot));
  }
  if (numNodeTiles > 0) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (dbStep4 && numNodeTiles >= 2) { wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1); }
  }
}

MESH_NOINLINE void LoadSplitWeightTile64(
    __ubuf__ float* wTile, __ubuf__ float* whTile, __ubuf__ float* wlTile,
    const __gm__ float* W, int32_t k0, int32_t kc, int32_t c0, int32_t cnt, int32_t O) {
  SyncVMte2();
  if (cnt == 64 && O == 64 && c0 == 0) {
    CopyGmToUb1DF32(wTile, W + static_cast<int64_t>(k0) * 64, kc * 64);
  } else {
    for (int32_t r = 0; r < kc; ++r) {
      CopyGmToUb1DF32(wTile + (r << 6), W + static_cast<int64_t>(k0 + r) * O + c0, cnt);
    }
  }
  SyncMte2V();
  uint8_t reps = static_cast<uint8_t>(kc);
  if (cnt < 64) { SetLaneMask(static_cast<uint32_t>(cnt)); }
  vmuls(wlTile, wTile, 4097.0f, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vsub(whTile, wlTile, wTile, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vsub(whTile, wlTile, whTile, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vsub(wlTile, wTile, whTile, reps, 1, 1, 1, 8, 8, 8);
  if (cnt < 64) { SetFullMask(); }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void DekkerFmaSplitInputs(const float* xs, float* xh, float* xl, int32_t rb) {
  for (int32_t r = 0; r < rb; ++r) {
    float x = xs[r];
    if (x > 1.0e33f || x < -1.0e33f) {
      xh[r] = x;
      xl[r] = 0.0f;
    } else {
      volatile float sp = x * 4097.0f;
      volatile float rs = sp - x;
      xh[r] = sp - rs;
      xl[r] = x - xh[r];
    }
  }
}

MESH_INLINE void DekkerFmaMulErrStep(
    __ubuf__ float* prodUb, __ubuf__ float* errUb, __ubuf__ float* tUb,
    __ubuf__ float* wRow, __ubuf__ float* whRow, __ubuf__ float* wlRow,
    const float* xs, const float* xh, const float* xl, int32_t rb) {
  for (int32_t r = 0; r < rb; ++r) { float xv = xs[r]; vmuls(prodUb + (r << 6), wRow, xv, 1, 1, 1, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { float xv = xh[r]; vmuls(errUb + (r << 6), whRow, xv, 1, 1, 1, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vsub(errUb + (r << 6), errUb + (r << 6), prodUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { float xv = xl[r]; vmuls(tUb + (r << 6), whRow, xv, 1, 1, 1, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vadd(errUb + (r << 6), errUb + (r << 6), tUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { float xv = xh[r]; vmuls(tUb + (r << 6), wlRow, xv, 1, 1, 1, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vadd(errUb + (r << 6), errUb + (r << 6), tUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { float xv = xl[r]; vmuls(tUb + (r << 6), wlRow, xv, 1, 1, 1, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vadd(errUb + (r << 6), errUb + (r << 6), tUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void DekkerFmaTwoSumStep(
    __ubuf__ float* accUb, __ubuf__ float* prodUb, __ubuf__ float* errUb,
    __ubuf__ float* sumUb, __ubuf__ float* vUb, __ubuf__ float* tUb,
    __ubuf__ float* uUb, __ubuf__ float* esUb, int32_t rb) {
  for (int32_t r = 0; r < rb; ++r) { vadd(sumUb + (r << 6), accUb + (r << 6), prodUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vsub(vUb + (r << 6), sumUb + (r << 6), accUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vsub(tUb + (r << 6), sumUb + (r << 6), vUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vsub(tUb + (r << 6), accUb + (r << 6), tUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vsub(uUb + (r << 6), prodUb + (r << 6), vUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vadd(esUb + (r << 6), tUb + (r << 6), uUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vadd(esUb + (r << 6), esUb + (r << 6), errUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
  pipe_barrier(PIPE_V);
  for (int32_t r = 0; r < rb; ++r) { vadd(accUb + (r << 6), sumUb + (r << 6), esUb + (r << 6), 1, 1, 1, 1, 8, 8, 8); }
}

MESH_NOINLINE void DekkerFma4RowsStep(
    __ubuf__ float* accUb, __ubuf__ float* prodUb, __ubuf__ float* errUb,
    __ubuf__ float* sumUb, __ubuf__ float* vUb, __ubuf__ float* tUb,
    __ubuf__ float* uUb, __ubuf__ float* esUb,
    __ubuf__ float* wRow, __ubuf__ float* whRow, __ubuf__ float* wlRow,
    const float* xs, int32_t rb, int32_t cnt) {
  float xh[4], xl[4];
  DekkerFmaSplitInputs(xs, xh, xl, rb);
  if (cnt < 64) { SetLaneMask(static_cast<uint32_t>(cnt)); }
  DekkerFmaMulErrStep(prodUb, errUb, tUb, wRow, whRow, wlRow, xs, xh, xl, rb);
  DekkerFmaTwoSumStep(accUb, prodUb, errUb, sumUb, vUb, tUb, uUb, esUb, rb);
  if (cnt < 64) { SetFullMask(); }
  pipe_barrier(PIPE_V);
}

struct ExactFmaUb {
  __ubuf__ float* wTile;
  __ubuf__ float* whTile;
  __ubuf__ float* wlTile;
  __ubuf__ float* einUb;
  __ubuf__ float* accUb;
  __ubuf__ float* prodUb;
  __ubuf__ float* errUb;
  __ubuf__ float* sumUb;
  __ubuf__ float* vUb;
  __ubuf__ float* tUb;
  __ubuf__ float* uUb;
  __ubuf__ float* esUb;
  __ubuf__ int32_t* sBuf;
  __ubuf__ int32_t* dBuf;
  __ubuf__ float* eoTmp;
};

MESH_INLINE ExactFmaUb MakeExactFmaUb() {
  ExactFmaUb u{};
  u.wTile = reinterpret_cast<__ubuf__ float*>(0x00000);
  u.whTile = reinterpret_cast<__ubuf__ float*>(0x08000);
  u.wlTile = reinterpret_cast<__ubuf__ float*>(0x10000);
  u.einUb = reinterpret_cast<__ubuf__ float*>(0x18000);
  u.accUb = reinterpret_cast<__ubuf__ float*>(0x1C000);
  u.prodUb = reinterpret_cast<__ubuf__ float*>(0x1C400);
  u.errUb = reinterpret_cast<__ubuf__ float*>(0x1C800);
  u.sumUb = reinterpret_cast<__ubuf__ float*>(0x1CC00);
  u.vUb = reinterpret_cast<__ubuf__ float*>(0x1D000);
  u.tUb = reinterpret_cast<__ubuf__ float*>(0x1D400);
  u.uUb = reinterpret_cast<__ubuf__ float*>(0x1D800);
  u.esUb = reinterpret_cast<__ubuf__ float*>(0x1DC00);
  u.sBuf = reinterpret_cast<__ubuf__ int32_t*>(0x1E000);
  u.dBuf = reinterpret_cast<__ubuf__ int32_t*>(0x1E800);
  u.eoTmp = reinterpret_cast<__ubuf__ float*>(0x1F000);
  return u;
}

MESH_INLINE float ExactFmaReadEdgeVal(const __ubuf__ float* einUb, bool valid, int32_t r, int32_t gk, int32_t dn) {
  if (!valid) { return 0.0f; }
  if (gk < dn) { return einUb[(r << 10) + gk]; }
  if (gk < 2 * dn) { return einUb[(r << 10) + 256 + (gk - dn)]; }
  return einUb[(r << 10) + 512 + (gk - 2 * dn)];
}

MESH_INLINE void ExactFmaRunEdgeK(
    const ExactFmaUb& u, const __gm__ float* We, const bool* valid,
    int32_t Ke, int32_t c0, int32_t cnt, int32_t rb, int32_t dn, int32_t de, bool singleKTile) {
  for (int32_t k0 = 0; k0 < Ke; k0 += 128) {
    int32_t kc = AivMin(Ke - k0, 128);
    if (!singleKTile) { LoadSplitWeightTile64(u.wTile, u.whTile, u.wlTile, We, k0, kc, c0, cnt, de); }
    for (int32_t k = 0; k < kc; ++k) {
      float xs[4];
      for (int32_t r = 0; r < rb; ++r) { xs[r] = ExactFmaReadEdgeVal(u.einUb, valid[r], r, k0 + k, dn); }
      DekkerFma4RowsStep(u.accUb, u.prodUb, u.errUb, u.sumUb, u.vUb, u.tUb, u.uUb, u.esUb,
                         u.wTile + (k << 6), u.whTile + (k << 6), u.wlTile + (k << 6), xs, rb, cnt);
    }
  }
}

MESH_INLINE void ExactFmaRunEdgeBatch(
    const ExactFmaUb& u, const __gm__ float* node, const __gm__ int32_t* ei, const __gm__ float* ea,
    const __gm__ float* We, __gm__ float* edgeOut, __ubuf__ float* beUb, __ubuf__ float* tanhScr,
    int32_t eb, int32_t rb, int32_t c0, int32_t cnt, int32_t N, int32_t E,
    int32_t dn, int32_t de, int32_t act, bool singleKTile) {
  set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
  CopyGmToUb1DI32(u.sBuf, ei + eb, rb);
  CopyGmToUb1DI32(u.dBuf, ei + E + eb, rb);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
  bool valid[4];
  SyncVMte2();
  for (int32_t r = 0; r < rb; ++r) {
    int32_t s = u.sBuf[r], d = u.dBuf[r];
    valid[r] = (s >= 0 && s < N && d >= 0 && d < N);
    if (valid[r]) {
      __ubuf__ float* dstRow = u.einUb + (r << 10);
      CopyGmToUb1DF32(dstRow, node + static_cast<int64_t>(s) * dn, dn);
      CopyGmToUb1DF32(dstRow + 256, node + static_cast<int64_t>(d) * dn, dn);
      CopyGmToUb1DF32(dstRow + 512, ea + static_cast<int64_t>(eb + r) * de, de);
    }
  }
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
  VecZeroF32(u.accUb, static_cast<uint32_t>(rb << 6));
  pipe_barrier(PIPE_V);
  ExactFmaRunEdgeK(u, We, valid, 2 * dn + de, c0, cnt, rb, dn, de, singleKTile);
  if (cnt < 64) { SetLaneMask(static_cast<uint32_t>(cnt)); }
  for (int32_t r = 0; r < rb; ++r) { vadd(u.accUb + (r << 6), u.accUb + (r << 6), beUb + c0, 1, 1, 1, 1, 8, 8, 8); }
  if (cnt < 64) { SetFullMask(); }
  pipe_barrier(PIPE_V);
  VecActivateF32(u.accUb, u.accUb, tanhScr, static_cast<uint32_t>(rb << 6), act);
  pipe_barrier(PIPE_V);
  SyncVMte3();
  for (int32_t r = 0; r < rb; ++r) { CopyUbToGm1DF32(edgeOut + static_cast<int64_t>(eb + r) * de + c0, u.accUb + (r << 6), cnt); }
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
}

MESH_INLINE void ExactFmaAggIncoming(
    const ExactFmaUb& u, const __gm__ int32_t* ei, __gm__ float* edgeOut,
    int32_t nb, int32_t rb, int32_t N, int32_t E, int32_t de) {
  int32_t nbEnd = nb + rb;
  for (int32_t es = 0; es < E; es += 512) {
    int32_t bc = AivMin(E - es, 512);
    set_flag(PIPE_S, PIPE_MTE2, EVENT_ID5); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID5);
    CopyGmToUb1DI32(u.sBuf, ei + es, bc);
    CopyGmToUb1DI32(u.dBuf, ei + E + es, bc);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    for (int32_t i = 0; i < bc; ++i) {
      int32_t s = u.sBuf[i], d = u.dBuf[i];
      if (s >= 0 && s < N && d >= nb && d < nbEnd) {
        SyncVMte2();
        CopyGmToUb1DF32(u.eoTmp, edgeOut + static_cast<int64_t>(es + i) * de, de);
        SyncMte2V();
        __ubuf__ float* aggRow = u.einUb + ((d - nb) << 10) + 512;
        VecAddF32(aggRow, aggRow, u.eoTmp, static_cast<uint32_t>(de));
        pipe_barrier(PIPE_V);
      }
    }
  }
  set_flag(PIPE_V, PIPE_S, EVENT_ID6); wait_flag(PIPE_V, PIPE_S, EVENT_ID6);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
}

MESH_INLINE void ExactFmaRunNodeCol(
    const ExactFmaUb& u, const __gm__ float* Wn, __gm__ float* nodeOut,
    __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t nb, int32_t rb, int32_t c0, int32_t cnt, int32_t dn, int32_t de, int32_t act, int32_t residual) {
  int32_t Kn = dn + de;
  VecZeroF32(u.accUb, static_cast<uint32_t>(rb << 6));
  pipe_barrier(PIPE_V);
  for (int32_t k0 = 0; k0 < Kn; k0 += 128) {
    int32_t kc = AivMin(Kn - k0, 128);
    LoadSplitWeightTile64(u.wTile, u.whTile, u.wlTile, Wn, k0, kc, c0, cnt, dn);
    for (int32_t k = 0; k < kc; ++k) {
      int32_t gk = k0 + k;
      float xs[4];
      for (int32_t r = 0; r < rb; ++r) { xs[r] = (gk < dn) ? u.einUb[(r << 10) + gk] : u.einUb[(r << 10) + 512 + (gk - dn)]; }
      DekkerFma4RowsStep(u.accUb, u.prodUb, u.errUb, u.sumUb, u.vUb, u.tUb, u.uUb, u.esUb,
                         u.wTile + (k << 6), u.whTile + (k << 6), u.wlTile + (k << 6), xs, rb, cnt);
    }
  }
  if (cnt < 64) { SetLaneMask(static_cast<uint32_t>(cnt)); }
  for (int32_t r = 0; r < rb; ++r) { vadd(u.accUb + (r << 6), u.accUb + (r << 6), bnUb + c0, 1, 1, 1, 1, 8, 8, 8); }
  if (cnt < 64) { SetFullMask(); }
  pipe_barrier(PIPE_V);
  VecActivateF32(u.accUb, u.accUb, tanhScr, static_cast<uint32_t>(rb << 6), act);
  pipe_barrier(PIPE_V);
  if (residual) {
    if (cnt < 64) { SetLaneMask(static_cast<uint32_t>(cnt)); }
    for (int32_t r = 0; r < rb; ++r) { vadd(u.accUb + (r << 6), u.accUb + (r << 6), u.einUb + (r << 10) + c0, 1, 1, 1, 1, 8, 8, 8); }
    if (cnt < 64) { SetFullMask(); }
    pipe_barrier(PIPE_V);
  }
  SyncVMte3();
  for (int32_t r = 0; r < rb; ++r) { CopyUbToGm1DF32(nodeOut + static_cast<int64_t>(nb + r) * dn + c0, u.accUb + (r << 6), cnt); }
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID6); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);
}

MESH_NOINLINE void RunExactFmaRefineAiv(
    const __gm__ float* node, const __gm__ int32_t* ei, const __gm__ float* ea,
    const __gm__ float* We, const __gm__ float* Wn, __gm__ float* nodeOut, __gm__ float* edgeOut,
    __ubuf__ float* beUb, __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t nAiv0, int32_t nAiv1,
    int32_t N, int32_t E, int32_t dn, int32_t de, int32_t act, int32_t residual) {
  InitVecMask();
  AscendC::SyncAll<true>();
  InitVecMask();
  ExactFmaUb u = MakeExactFmaUb();
  int32_t e0 = 0, e1 = 0;
  PartitionRange(vid, E / nAivs, E % nAivs, e0, e1);
  int32_t Ke = 2 * dn + de;
  for (int32_t c0 = 0; e1 > e0 && c0 < de; c0 += 64) {
    int32_t cnt = AivMin(de - c0, 64);
    bool singleKTile = (Ke <= 128);
    if (singleKTile) { LoadSplitWeightTile64(u.wTile, u.whTile, u.wlTile, We, 0, Ke, c0, cnt, de); }
    for (int32_t eb = e0; eb < e1; eb += 4) {
      ExactFmaRunEdgeBatch(u, node, ei, ea, We, edgeOut, beUb, tanhScr, eb, AivMin(e1 - eb, 4),
                           c0, cnt, N, E, dn, de, act, singleKTile);
    }
  }
  pipe_barrier(PIPE_ALL);
  AscendC::SyncAll<true>();
  InitVecMask();
  for (int32_t nb = nAiv0; nb < nAiv1; nb += 4) {
    int32_t rb = AivMin(nAiv1 - nb, 4);
    SyncVMte2();
    for (int32_t r = 0; r < rb; ++r) {
      CopyGmToUb1DF32(u.einUb + (r << 10), node + static_cast<int64_t>(nb + r) * dn, dn);
      VecZeroF32(u.einUb + (r << 10) + 512, static_cast<uint32_t>(Align8(de)));
    }
    pipe_barrier(PIPE_V);
    ExactFmaAggIncoming(u, ei, edgeOut, nb, rb, N, E, de);
    for (int32_t c0 = 0; c0 < dn; c0 += 64) {
      ExactFmaRunNodeCol(u, Wn, nodeOut, bnUb, tanhScr, nb, rb, c0, AivMin(dn - c0, 64), dn, de, act, residual);
    }
  }
  pipe_barrier(PIPE_ALL);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
