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

#include "memp_aiv_balanced_fma_node.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE void L2RingCalcHalfSlice(int32_t mr, int32_t sub, int32_t& myOff, int32_t& myCnt) {
  int32_t half = (mr == 128) ? 64 : Align8((mr + 1) >> 1);
  if (half > mr) { half = mr; }
  myOff = (sub == 0) ? 0 : half;
  myCnt = (sub == 0) ? half : (mr - half);
}

MESH_INLINE void L2RingPreScanEi(
    const __gm__ int32_t* ei, __gm__ float* wsFlag, int32_t slotId, int32_t eiCnt, int32_t N, int32_t E) {
  float myOk = 1.0f, nF = static_cast<float>(N);
  int32_t totI = 2 * E, iStart = 0, iEnd = 0;
  PartitionRange(slotId, totI / eiCnt, totI % eiCnt, iStart, iEnd);
  __ubuf__ int32_t* ib = reinterpret_cast<__ubuf__ int32_t*>(0x00000);
  __ubuf__ float* fb = reinterpret_cast<__ubuf__ float*>(0x04000);
  __ubuf__ float* rb = reinterpret_cast<__ubuf__ float*>(0x08000);
  for (int32_t off = iStart; off < iEnd && myOk > 0.5f; off += 4096) {
    int32_t c = AivMin(iEnd - off, 4096);
    SyncVMte2(); CopyGmToUb1DI32(ib, ei + off, c); SyncMte2V();
    uint32_t full = static_cast<uint32_t>(c) >> 6, rem = static_cast<uint32_t>(c) & 63u;
    if (full > 0u) {
      uint8_t fr = static_cast<uint8_t>(full);
      vconv_s322f32r(fb, ib, fr, 1, 1, 8, 8); pipe_barrier(PIPE_V);
      vcmin(rb, fb, fr, 1, 1, 8, Order_t::ONLY_VALUE); vcmax(rb + 64, fb, fr, 1, 1, 8, Order_t::ONLY_VALUE); pipe_barrier(PIPE_V);
      if (fr < 64) { SetLaneMask(static_cast<uint32_t>(fr)); }
      vcmin(rb + 128, rb, 1, 1, 1, 8, Order_t::ONLY_VALUE); vcmax(rb + 192, rb + 64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
      if (fr < 64) { SetFullMask(); }
      SyncVS();
      if (rb[128] < 0.0f || rb[192] >= nF) { myOk = 0.0f; }
    }
    if (rem > 0u && myOk > 0.5f) {
      SetLaneMask(rem); vconv_s322f32r(fb, ib + (full << 6), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
      vcmin(rb + 128, fb, 1, 1, 1, 8, Order_t::ONLY_VALUE); vcmax(rb + 192, fb, 1, 1, 1, 8, Order_t::ONLY_VALUE);
      SetFullMask(); SyncVS();
      if (rb[128] < 0.0f || rb[192] >= nF) { myOk = 0.0f; }
    }
  }
  __ubuf__ float* sb = reinterpret_cast<__ubuf__ float*>(0x00000);
  sb[0] = myOk; sb[1] = 0.0f; sb[2] = 0.0f; sb[3] = 0.0f;
  sb[4] = 0.0f; sb[5] = 0.0f; sb[6] = 0.0f; sb[7] = 0.0f;
  SyncSMte3(); copy_ubuf_to_gm(wsFlag + 16 + (slotId << 3), sb, 0, 1, 1, 0, 0); SyncMte3V();
}

MESH_INLINE void L2RingReadStage1Flags(
    __gm__ float* wsFlag, int32_t eiCnt, bool preScanEi, const MeshArgs& a,
    bool& needRefine, bool& fastRef, bool& allEdgesValid) {
  __ubuf__ float* fIn = reinterpret_cast<__ubuf__ float*>(0x19000);
  copy_gm_to_ubuf(fIn, wsFlag, 0, 1, static_cast<uint16_t>(preScanEi ? (2 + eiCnt) : 2), 0, 0);
  SyncMte2S();
  needRefine = (fIn[0] * fIn[8] > 16.0f) || (fIn[0] > 4.0f) || (fIn[8] > 4.0f);
  fastRef = needRefine && (a.N <= 1024) && (a.E <= 4096);
  allEdgesValid = preScanEi;
  for (int32_t p = 0; preScanEi && p < eiCnt; ++p) {
    if (fIn[16 + (p << 3)] < 0.5f) { allEdgesValid = false; break; }
  }
}

MESH_INLINE void L2RingStage1Init(
    const __gm__ int32_t* ei, const __gm__ float* We, const __gm__ float* be,
    const __gm__ float* Wn, const __gm__ float* bn, __gm__ float* agg, __gm__ float* wsFlag,
    __ubuf__ float* beUb, __ubuf__ float* bnUb, __ubuf__ float* actBeUb,
    int32_t vid, int32_t nAivs, int32_t nAiv0, int32_t nAiv1, const MeshArgs& a,
    bool& needRefine, bool& fastRef, bool& allEdgesValid) {
  VecZeroF32(beUb, 64u); VecZeroF32(bnUb, 64u);
  __ubuf__ float* zBuf = reinterpret_cast<__ubuf__ float*>(0x00000);
  int32_t aggElems = (nAiv1 - nAiv0) * a.de;
  if (aggElems > 0) { VecZeroF32(zBuf, static_cast<uint32_t>(AivMin(aggElems, 16384))); }
  pipe_barrier(PIPE_V);
  SyncVMte2();
  CopyGmToUb1DF32(beUb, be, a.de);
  CopyGmToUb1DF32(bnUb, bn, a.dn);
  if (aggElems > 0) {
    SyncVMte3();
    int64_t dstOff = static_cast<int64_t>(nAiv0) * a.de;
    for (int32_t o = 0; o < aggElems; o += 16384) {
      int32_t c = AivMin(aggElems - o, 16384);
      copy_ubuf_to_gm(agg + dstOff + o, zBuf, 0, 1, static_cast<uint16_t>(c >> 3), 0, 0);
    }
    SyncMte3V();
  }
  SyncMte2V();
  VecReluF32(actBeUb, beUb, static_cast<uint32_t>(a.de)); pipe_barrier(PIPE_V);
  int32_t eiBase = (nAivs >= 10) ? 2 : 0, eiCnt = (nAivs >= 10) ? 8 : nAivs;
  bool preScanEi = (a.E > 2048) && (a.N <= 1048576);
  if (preScanEi && vid >= eiBase && vid < eiBase + eiCnt) { L2RingPreScanEi(ei, wsFlag, vid - eiBase, eiCnt, a.N, a.E); }
  ScanWeWnMaxAbs2Aiv(We, Wn, wsFlag, vid, nAivs, a.dn, a.de);
  AscendC::SyncAll<false>();
  InitVecMask();
  L2RingReadStage1Flags(wsFlag, eiCnt, preScanEi, a, needRefine, fastRef, allEdgesValid);
}

MESH_INLINE int32_t L2RingCheckTileBad(const __ubuf__ int32_t* si, const __ubuf__ int32_t* di, int32_t myCnt, int32_t nm1) {
  int32_t badOr = 0, bk = 0;
  for (; bk + 3 < myCnt; bk += 4) {
    int32_t s0 = si[bk], d0 = di[bk], s1 = si[bk + 1], d1 = di[bk + 1];
    int32_t s2 = si[bk + 2], d2 = di[bk + 2], s3 = si[bk + 3], d3 = di[bk + 3];
    badOr |= s0 | d0 | (nm1 - s0) | (nm1 - d0) | s1 | d1 | (nm1 - s1) | (nm1 - d1) |
             s2 | d2 | (nm1 - s2) | (nm1 - d2) | s3 | d3 | (nm1 - s3) | (nm1 - d3);
  }
  for (; bk < myCnt; ++bk) { badOr |= si[bk] | di[bk] | (nm1 - si[bk]) | (nm1 - di[bk]); }
  return (badOr < 0) ? 1 : 0;
}

MESH_INLINE void L2RingGatherProjTile(
    __ubuf__ float* gs, __ubuf__ float* gd, __gm__ float* pSrc, __gm__ float* pDst,
    const __ubuf__ int32_t* si, const __ubuf__ int32_t* di,
    int32_t myCnt, int32_t nm1, int32_t de, int32_t badAny, uint16_t deBlks) {
  if (!badAny && de == 64) {
    int32_t q = 0;
    for (; q + 7 < myCnt; q += 8) {
      int32_t s0 = si[q + 0], d0 = di[q + 0], s1 = si[q + 1], d1 = di[q + 1];
      int32_t s2 = si[q + 2], d2 = di[q + 2], s3 = si[q + 3], d3 = di[q + 3];
      int32_t s4 = si[q + 4], d4 = di[q + 4], s5 = si[q + 5], d5 = di[q + 5];
      int32_t s6 = si[q + 6], d6 = di[q + 6], s7 = si[q + 7], d7 = di[q + 7];
      copy_gm_to_ubuf(gs + ((q + 0) << 6), pSrc + (static_cast<int64_t>(s0) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gd + ((q + 0) << 6), pDst + (static_cast<int64_t>(d0) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gs + ((q + 1) << 6), pSrc + (static_cast<int64_t>(s1) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gd + ((q + 1) << 6), pDst + (static_cast<int64_t>(d1) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gs + ((q + 2) << 6), pSrc + (static_cast<int64_t>(s2) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gd + ((q + 2) << 6), pDst + (static_cast<int64_t>(d2) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gs + ((q + 3) << 6), pSrc + (static_cast<int64_t>(s3) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gd + ((q + 3) << 6), pDst + (static_cast<int64_t>(d3) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gs + ((q + 4) << 6), pSrc + (static_cast<int64_t>(s4) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gd + ((q + 4) << 6), pDst + (static_cast<int64_t>(d4) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gs + ((q + 5) << 6), pSrc + (static_cast<int64_t>(s5) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gd + ((q + 5) << 6), pDst + (static_cast<int64_t>(d5) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gs + ((q + 6) << 6), pSrc + (static_cast<int64_t>(s6) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gd + ((q + 6) << 6), pDst + (static_cast<int64_t>(d6) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gs + ((q + 7) << 6), pSrc + (static_cast<int64_t>(s7) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gd + ((q + 7) << 6), pDst + (static_cast<int64_t>(d7) << 6), 0, 1, 8, 0, 0);
    }
    for (; q < myCnt; ++q) {
      copy_gm_to_ubuf(gs + (q << 6), pSrc + (static_cast<int64_t>(si[q]) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gd + (q << 6), pDst + (static_cast<int64_t>(di[q]) << 6), 0, 1, 8, 0, 0);
    }
    return;
  }
  for (int32_t q = 0; q < myCnt; ++q) {
    int32_t sq = si[q], dq = di[q];
    if (!badAny || (sq | dq | (nm1 - sq) | (nm1 - dq)) >= 0) {
      copy_gm_to_ubuf(gs + q * de, pSrc + static_cast<int64_t>(sq) * de, 0, 1, deBlks, 0, 0);
      copy_gm_to_ubuf(gd + q * de, pDst + static_cast<int64_t>(dq) * de, 0, 1, deBlks, 0, 0);
    }
  }
}

MESH_INLINE void L2RingAtomicAggTile(
    __gm__ float* agg, __ubuf__ float* pe, const __ubuf__ int32_t* si, const __ubuf__ int32_t* di,
    int32_t myCnt, int32_t nm1, int32_t de, int32_t badAny, uint16_t deBlks) {
  set_atomic_f32();
  set_atomic_add();
  if (!badAny && de == 64) {
    int32_t q = 0;
    for (; q + 7 < myCnt; q += 8) {
      int32_t d0 = di[q + 0], d1 = di[q + 1], d2 = di[q + 2], d3 = di[q + 3];
      int32_t d4 = di[q + 4], d5 = di[q + 5], d6 = di[q + 6], d7 = di[q + 7];
      copy_ubuf_to_gm(agg + (static_cast<int64_t>(d0) << 6), pe + ((q + 0) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(agg + (static_cast<int64_t>(d1) << 6), pe + ((q + 1) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(agg + (static_cast<int64_t>(d2) << 6), pe + ((q + 2) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(agg + (static_cast<int64_t>(d3) << 6), pe + ((q + 3) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(agg + (static_cast<int64_t>(d4) << 6), pe + ((q + 4) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(agg + (static_cast<int64_t>(d5) << 6), pe + ((q + 5) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(agg + (static_cast<int64_t>(d6) << 6), pe + ((q + 6) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(agg + (static_cast<int64_t>(d7) << 6), pe + ((q + 7) << 6), 0, 1, 8, 0, 0);
    }
    for (; q < myCnt; ++q) { copy_ubuf_to_gm(agg + (static_cast<int64_t>(di[q]) << 6), pe + (q << 6), 0, 1, 8, 0, 0); }
  } else {
    for (int32_t q = 0; q < myCnt; ++q) {
      int32_t sq = si[q], dq = di[q];
      if (!badAny || (sq | dq | (nm1 - sq) | (nm1 - dq)) >= 0) {
        copy_ubuf_to_gm(agg + static_cast<int64_t>(dq) * de, pe + q * de, 0, 1, deBlks, 0, 0);
      }
    }
  }
  pipe_barrier(PIPE_MTE3);
  set_atomic_none();
}

MESH_INLINE void L2RingProcessEdgeTile(
    __gm__ float* edgeOut, __gm__ float* agg, __ubuf__ float* pe, __ubuf__ float* gs, __ubuf__ float* gd,
    __ubuf__ float* beUb, __ubuf__ float* actBeUb, __ubuf__ float* flagScr,
    __ubuf__ int32_t* locEcE, __ubuf__ uint32_t* locEcM, int32_t& myEcCnt, int32_t& myOv,
    const __ubuf__ int32_t* si, const __ubuf__ int32_t* di,
    int32_t rowBase, int32_t myCnt, int32_t sl, int32_t N, int32_t de, int32_t badAny,
    bool fastRef, bool eoAligned, uint16_t deBlks, uint64_t colMaskE) {
  wait_flag(PIPE_MTE2, PIPE_V, AivEv01(sl));
  uint32_t totF = static_cast<uint32_t>(myCnt * de);
  VecAddF32(pe, pe, gs, totF); pipe_barrier(PIPE_V);
  VecAddF32(pe, pe, gd, totF); pipe_barrier(PIPE_V);
  set_flag(PIPE_V, PIPE_MTE2, AivEv23(sl));
  VecAddBiasRowsF32(pe, beUb, myCnt, de); pipe_barrier(PIPE_V);
  if (fastRef) {
    CaptureNearZeroFlags64(pe, flagScr, locEcE, locEcM, myEcCnt, myOv, 24,
                           rowBase, myCnt, de, -1.5e-4f, 1.0e-3f, 0.05f, colMaskE);
  }
  VecReluF32(pe, pe, totF); pipe_barrier(PIPE_V);
  if (badAny) {
    if (de < 64) { SetLaneMask(static_cast<uint32_t>(de)); }
    for (int32_t q = 0; q < myCnt; ++q) {
      int32_t sq = si[q], dq = di[q];
      if ((sq | dq | (N - 1 - sq) | (N - 1 - dq)) < 0) {
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(pe + q * de), reinterpret_cast<__ubuf__ uint32_t*>(actBeUb), 1, 1, 1, 8, 8);
      }
    }
    if (de < 64) { SetFullMask(); }
    pipe_barrier(PIPE_V);
  }
  set_flag(PIPE_V, PIPE_MTE3, AivEv01(sl));
  wait_flag(PIPE_V, PIPE_MTE3, AivEv01(sl));
  if (eoAligned) { copy_ubuf_to_gm(edgeOut + static_cast<int64_t>(rowBase) * de, pe, 0, 1, static_cast<uint16_t>(totF >> 3), 0, 0); }
  else { CopyUbToGm1DF32(edgeOut + static_cast<int64_t>(rowBase) * de, pe, static_cast<int32_t>(totF)); }
  pipe_barrier(PIPE_MTE3);
  L2RingAtomicAggTile(agg, pe, si, di, myCnt, N - 1, de, badAny, deBlks);
  set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl));
  set_flag(PIPE_S, PIPE_MTE2, AivEv45(sl));
}

MESH_INLINE void L2RingPrefetchNextIdx(
    const __gm__ int32_t* ei, __ubuf__ int32_t* sNext, __ubuf__ int32_t* dNext,
    int32_t t, int32_t numETiles, int32_t eAic0, int32_t eAic1, int32_t sub, int32_t E, int32_t nsl) {
  if (t + 1 >= numETiles) { return; }
  int32_t rN = eAic0 + ((t + 1) << 7), myOffN = 0, myCntN = 0;
  L2RingCalcHalfSlice(AivMin(eAic1 - rN, 128), sub, myOffN, myCntN);
  if (t >= 1) { wait_flag(PIPE_S, PIPE_MTE2, AivEv45(nsl)); }
  if (myCntN > 0) {
    CopyGmToUb1DI32(sNext, ei + rN + myOffN, myCntN);
    CopyGmToUb1DI32(dNext, ei + E + rN + myOffN, myCntN);
    set_flag(PIPE_MTE2, PIPE_S, AivEv45(nsl));
  }
}

MESH_INLINE void L2RingStage2TileStep(
    const __gm__ int32_t* ei, __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst,
    __gm__ float* agg, const __gm__ float* myRing,
    __ubuf__ float** peUb, __ubuf__ float** gsUb, __ubuf__ float** gdUb,
    __ubuf__ int32_t** sIdx, __ubuf__ int32_t** dIdx,
    __ubuf__ float* beUb, __ubuf__ float* actBeUb, __ubuf__ float* flagScr,
    __ubuf__ int32_t* locEcE, __ubuf__ uint32_t* locEcM, int32_t& myEcCnt, int32_t& myOv,
    int32_t t, int32_t numETiles, int32_t eAic0, int32_t eAic1, int32_t sub, int32_t ringSlotF,
    int32_t N, int32_t E, int32_t de, bool fastRef, bool allEdgesValid, bool eoAligned,
    uint16_t deBlks, uint64_t colMaskE) {
  int32_t sl = t & 1, nsl = sl ^ 1, r0 = eAic0 + (t << 7), myOff = 0, myCnt = 0, badAny = 0;
  L2RingCalcHalfSlice(AivMin(eAic1 - r0, 128), sub, myOff, myCnt);
  if (t >= 2) { wait_flag(PIPE_V, PIPE_MTE2, AivEv23(sl)); }
  if (myCnt > 0) {
    wait_flag(PIPE_MTE2, PIPE_S, AivEv45(sl));
    if (!allEdgesValid) { badAny = L2RingCheckTileBad(sIdx[sl], dIdx[sl], myCnt, N - 1); }
    L2RingGatherProjTile(gsUb[sl], gdUb[sl], pSrc, pDst, sIdx[sl], dIdx[sl], myCnt, N - 1, de, badAny, deBlks);
  }
  wait_flag_dev(sl);
  if (t >= 2) { wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl)); }
  if (myCnt > 0) {
    copy_gm_to_ubuf(peUb[sl], const_cast<__gm__ float*>(myRing + static_cast<int64_t>(sl) * ringSlotF + myOff * de),
                    0, 1, static_cast<uint16_t>((myCnt * de) >> 3), 0, 0);
    set_flag(PIPE_MTE2, PIPE_V, AivEv01(sl));
  }
  ffts_cross_core_sync(PIPE_MTE2, AscendC::GetffstMsg(0x2, 2 + sl));
  L2RingPrefetchNextIdx(ei, sIdx[nsl], dIdx[nsl], t, numETiles, eAic0, eAic1, sub, E, nsl);
  if (myCnt > 0) {
    L2RingProcessEdgeTile(edgeOut, agg, peUb[sl], gsUb[sl], gdUb[sl], beUb, actBeUb, flagScr,
                          locEcE, locEcM, myEcCnt, myOv, sIdx[sl], dIdx[sl], r0 + myOff, myCnt,
                          sl, N, de, badAny, fastRef, eoAligned, deBlks, colMaskE);
  } else {
    set_flag(PIPE_V, PIPE_MTE2, AivEv23(sl));
    set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl));
    set_flag(PIPE_S, PIPE_MTE2, AivEv45(sl));
  }
}

MESH_INLINE void L2RingRunStage2Edges(
    const __gm__ int32_t* ei, __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst,
    __gm__ float* agg, const __gm__ float* myRing,
    __ubuf__ float* beUb, __ubuf__ float* actBeUb, __ubuf__ float* flagScr,
    __ubuf__ int32_t* locEcE, __ubuf__ uint32_t* locEcM, int32_t& myEcCnt, int32_t& myOv,
    int32_t eAic0, int32_t eAic1, int32_t sub, int32_t ringSlotF,
    int32_t N, int32_t E, int32_t de, bool fastRef, bool allEdgesValid) {
  __ubuf__ float* peUb[2] = {reinterpret_cast<__ubuf__ float*>(0x00000), reinterpret_cast<__ubuf__ float*>(0x04000)};
  __ubuf__ float* gsUb[2] = {reinterpret_cast<__ubuf__ float*>(0x08000), reinterpret_cast<__ubuf__ float*>(0x0C000)};
  __ubuf__ float* gdUb[2] = {reinterpret_cast<__ubuf__ float*>(0x10000), reinterpret_cast<__ubuf__ float*>(0x14000)};
  __ubuf__ int32_t* sIdx[2] = {reinterpret_cast<__ubuf__ int32_t*>(0x18000), reinterpret_cast<__ubuf__ int32_t*>(0x18200)};
  __ubuf__ int32_t* dIdx[2] = {reinterpret_cast<__ubuf__ int32_t*>(0x18400), reinterpret_cast<__ubuf__ int32_t*>(0x18600)};
  uint16_t deBlks = static_cast<uint16_t>(de >> 3);
  bool eoAligned = ((reinterpret_cast<uint64_t>(edgeOut) & 31ULL) == 0ULL);
  int32_t numETiles = (eAic1 > eAic0) ? ((eAic1 - eAic0 + 127) >> 7) : 0;
  uint64_t colMaskE = (de >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << de) - 1ULL);
  if (numETiles > 0) {
    int32_t myOff0 = 0, myCnt0 = 0;
    L2RingCalcHalfSlice(AivMin(eAic1 - eAic0, 128), sub, myOff0, myCnt0);
    if (myCnt0 > 0) {
      SyncVMte2(); CopyGmToUb1DI32(sIdx[0], ei + eAic0 + myOff0, myCnt0);
      CopyGmToUb1DI32(dIdx[0], ei + E + eAic0 + myOff0, myCnt0); set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
    }
  }
  for (int32_t t = 0; t < numETiles; ++t) {
    L2RingStage2TileStep(ei, edgeOut, pSrc, pDst, agg, myRing, peUb, gsUb, gdUb, sIdx, dIdx,
                         beUb, actBeUb, flagScr, locEcE, locEcM, myEcCnt, myOv, t, numETiles,
                         eAic0, eAic1, sub, ringSlotF, N, E, de, fastRef, allEdgesValid, eoAligned, deBlks, colMaskE);
  }
  int32_t drainE = AivMin(numETiles, 2);
  for (int32_t d = 0; d < drainE; ++d) {
    int32_t sl = (numETiles - drainE + d) & 1;
    wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl));
    wait_flag(PIPE_V, PIPE_MTE2, AivEv23(sl));
    wait_flag(PIPE_S, PIPE_MTE2, AivEv45(sl));
  }
  pipe_barrier(PIPE_ALL);
  AscendC::SyncAll<false>();
  InitVecMask();
}

MESH_INLINE void L2RingProcessNodeTile(
    __gm__ float* nodeOut, __ubuf__ float* pe, __ubuf__ float* resUb, __ubuf__ float* bnUb, __ubuf__ float* flagScr,
    __ubuf__ int32_t* locN, __ubuf__ uint32_t* locNM, int32_t& myNcnt, int32_t& myOv,
    int32_t rowBase, int32_t myCnt, int32_t sl, int32_t dn, int32_t residual,
    bool fastRef, bool noAligned, float nHiScale, uint64_t colMaskN) {
  wait_flag(PIPE_MTE2, PIPE_V, AivEv01(sl));
  uint32_t totF = static_cast<uint32_t>(myCnt * dn);
  VecAddBiasRowsF32(pe, bnUb, myCnt, dn); pipe_barrier(PIPE_V);
  if (fastRef) {
    CaptureNearZeroFlags64(pe, flagScr, locN, locNM, myNcnt, myOv, 8,
                           rowBase, myCnt, dn, -2.5e-4f, nHiScale, 1.0f, colMaskN);
  }
  VecReluF32(pe, pe, totF); pipe_barrier(PIPE_V);
  if (residual) { VecAddF32(pe, pe, resUb, totF); pipe_barrier(PIPE_V); }
  set_flag(PIPE_V, PIPE_MTE2, AivEv23(sl));
  set_flag(PIPE_V, PIPE_MTE3, AivEv01(sl));
  wait_flag(PIPE_V, PIPE_MTE3, AivEv01(sl));
  if (noAligned) { copy_ubuf_to_gm(nodeOut + static_cast<int64_t>(rowBase) * dn, pe, 0, 1, static_cast<uint16_t>(totF >> 3), 0, 0); }
  else { CopyUbToGm1DF32(nodeOut + static_cast<int64_t>(rowBase) * dn, pe, static_cast<int32_t>(totF)); }
  set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl));
}

MESH_INLINE void L2RingRunStage3Nodes(
    const __gm__ float* node, __gm__ float* nodeOut, const __gm__ float* myRing,
    __ubuf__ float* bnUb, __ubuf__ float* flagScr,
    __ubuf__ int32_t* locN, __ubuf__ uint32_t* locNM, int32_t& myNcnt, int32_t& myOv,
    int32_t nAic0, int32_t nAic1, int32_t sub, int32_t ringSlotF,
    int32_t dn, int32_t residual, bool fastRef) {
  __ubuf__ float* peUb[2] = {reinterpret_cast<__ubuf__ float*>(0x00000), reinterpret_cast<__ubuf__ float*>(0x04000)};
  __ubuf__ float* gdUb[2] = {reinterpret_cast<__ubuf__ float*>(0x10000), reinterpret_cast<__ubuf__ float*>(0x14000)};
  int32_t numNTiles = (nAic1 > nAic0) ? ((nAic1 - nAic0 + 127) >> 7) : 0;
  bool noAligned = ((reinterpret_cast<uint64_t>(nodeOut) & 31ULL) == 0ULL);
  uint64_t colMaskN = (dn >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << dn) - 1ULL);
  float nHiScale = residual ? 2.5e-3f : 3.5e-3f;
  for (int32_t t = 0; t < numNTiles; ++t) {
    int32_t sl = t & 1, r0 = nAic0 + (t << 7), myOff = 0, myCnt = 0;
    L2RingCalcHalfSlice(AivMin(nAic1 - r0, 128), sub, myOff, myCnt);
    if (t >= 2) { wait_flag(PIPE_V, PIPE_MTE2, AivEv23(sl)); }
    if (myCnt > 0 && residual) { CopyGmToUb1DF32(gdUb[sl], node + static_cast<int64_t>(r0 + myOff) * dn, myCnt * dn); }
    wait_flag_dev(4 + sl);
    if (t >= 2) { wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl)); }
    if (myCnt > 0) {
      copy_gm_to_ubuf(peUb[sl], const_cast<__gm__ float*>(myRing + static_cast<int64_t>(sl) * ringSlotF + myOff * dn),
                      0, 1, static_cast<uint16_t>((myCnt * dn) >> 3), 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, AivEv01(sl));
    }
    ffts_cross_core_sync(PIPE_MTE2, AscendC::GetffstMsg(0x2, 6 + sl));
    if (myCnt > 0) {
      L2RingProcessNodeTile(nodeOut, peUb[sl], gdUb[sl], bnUb, flagScr, locN, locNM, myNcnt, myOv,
                            r0 + myOff, myCnt, sl, dn, residual, fastRef, noAligned, nHiScale, colMaskN);
    } else {
      set_flag(PIPE_V, PIPE_MTE2, AivEv23(sl));
      set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl));
    }
  }
  int32_t drainN = AivMin(numNTiles, 2);
  for (int32_t d = 0; d < drainN; ++d) {
    int32_t sl = (numNTiles - drainN + d) & 1;
    wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl));
    wait_flag(PIPE_V, PIPE_MTE2, AivEv23(sl));
  }
  pipe_barrier(PIPE_ALL);
}

MESH_INLINE void L2RingRunPostRefine(
    const MempGmPtrs& g, GM_ADDR wsFlagGm,
    __ubuf__ int32_t* locEcE, __ubuf__ uint32_t* locEcM, int32_t myEcCnt,
    __ubuf__ int32_t* locN, __ubuf__ uint32_t* locNM, int32_t myNcnt, int32_t myOv,
    __ubuf__ float* beUb, __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, const MeshArgs& a, bool needRefine, bool fastRef) {
  if (fastRef) {
    RunCubeBalancedFmaRefineAiv(g.node, g.ei, g.ea, g.We, g.Wn, g.nodeOut, g.edgeOut,
                                reinterpret_cast<__gm__ int32_t*>(wsFlagGm + 4096u),
                                locEcE, locEcM, myEcCnt, locN, locNM, myNcnt, myOv,
                                beUb, bnUb, tanhScr, vid, nAivs, a.N, a.E, a.dn, a.de, a.act, a.residual);
  } else if (needRefine) {
    SyncAllAivFfts<8>(nAivs);
    DekkerRefineAll64Ub(g.node, g.ei, g.ea, g.We, g.Wn, g.nodeOut, g.edgeOut, beUb, bnUb, tanhScr,
                        vid, nAivs, a.N, a.E, a.dn, a.de, a.act, a.residual);
  }
}

MESH_NOINLINE void RunL2RingCubeAiv(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR nodeOutGm, GM_ADDR edgeOutGm,
    GM_ADDR pSrcGm, GM_ADDR pDstGm, GM_ADDR aggGm, GM_ADDR wsRingGm, GM_ADDR wsFlagGm,
    const MeshArgs& a) {
#if !defined(ASCENDC_CPU_DEBUG)
  AscendC::ICachePreLoad(5);
#endif
  InitVecMask();
  set_atomic_none();
  int32_t cid = static_cast<int32_t>(get_block_idx()), sub = static_cast<int32_t>(get_subblockid());
  int32_t vid = cid * 2 + sub, nAivs = static_cast<int32_t>(get_block_num()) * 2;
  MempGmPtrs g = MakeMempGmPtrs(nodeGm, eiGm, eaGm, weGm, wnGm, nodeOutGm, edgeOutGm, pSrcGm, pDstGm, aggGm);
  int32_t ringSlotF = 128 * a.pSrcStride;
  const __gm__ float* myRing = reinterpret_cast<const __gm__ float*>(wsRingGm) + static_cast<int64_t>(cid) * (2 * ringSlotF);
  int32_t nAic0 = 0, nAic1 = 0, eAic0 = 0, eAic1 = 0;
  PartitionRange(cid, a.nBase, a.nRem, nAic0, nAic1);
  PartitionRange(cid, a.eBase, a.eRem, eAic0, eAic1);
  int32_t nMid = (nAic0 + nAic1) >> 1;
  int32_t nAiv0 = (sub == 0) ? nAic0 : nMid, nAiv1 = (sub == 0) ? nMid : nAic1;
  __ubuf__ float* beUb = reinterpret_cast<__ubuf__ float*>(0x2B000);
  __ubuf__ float* bnUb = reinterpret_cast<__ubuf__ float*>(0x2B100);
  __ubuf__ float* actBeUb = reinterpret_cast<__ubuf__ float*>(0x2B200);
  __ubuf__ float* tanhScr = reinterpret_cast<__ubuf__ float*>(0x2B400);
  __ubuf__ float* flagScr = reinterpret_cast<__ubuf__ float*>(0x1A000);
  __ubuf__ int32_t* locEcE = reinterpret_cast<__ubuf__ int32_t*>(0x2E400);
  __ubuf__ uint32_t* locEcM = reinterpret_cast<__ubuf__ uint32_t*>(0x2E500);
  __ubuf__ int32_t* locN = reinterpret_cast<__ubuf__ int32_t*>(0x2E700);
  __ubuf__ uint32_t* locNM = reinterpret_cast<__ubuf__ uint32_t*>(0x2E780);
  bool needRefine = false, fastRef = false, allEdgesValid = false;
  L2RingStage1Init(g.ei, g.We, reinterpret_cast<const __gm__ float*>(beGm), g.Wn, reinterpret_cast<const __gm__ float*>(bnGm),
                   g.agg, reinterpret_cast<__gm__ float*>(wsFlagGm), beUb, bnUb, actBeUb,
                   vid, nAivs, nAiv0, nAiv1, a, needRefine, fastRef, allEdgesValid);
  int32_t myEcCnt = 0, myNcnt = 0, myOv = 0;
  L2RingRunStage2Edges(g.ei, g.edgeOut, g.pSrc, g.pDst, g.agg, myRing, beUb, actBeUb, flagScr,
                       locEcE, locEcM, myEcCnt, myOv, eAic0, eAic1, sub, ringSlotF, a.N, a.E, a.de, fastRef, allEdgesValid);
  L2RingRunStage3Nodes(g.node, g.nodeOut, myRing, bnUb, flagScr, locN, locNM, myNcnt, myOv,
                       nAic0, nAic1, sub, ringSlotF, a.dn, a.residual, fastRef);
  L2RingRunPostRefine(g, wsFlagGm, locEcE, locEcM, myEcCnt, locN, locNM, myNcnt, myOv,
                      beUb, bnUb, tanhScr, vid, nAivs, a, needRefine, fastRef);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
