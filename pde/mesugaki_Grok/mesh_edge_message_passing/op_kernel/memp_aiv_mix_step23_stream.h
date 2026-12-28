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

#include "memp_aiv_mix_step23.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE int32_t MixStep23StreamGather(
    __ubuf__ float* peUb, __ubuf__ float* gsUb, __gm__ float* edgeOut, __gm__ float* pSrc,
    const __ubuf__ int32_t* hitE, const __ubuf__ int32_t* hitS,
    int32_t eBase, int32_t hb, int32_t N, int32_t de, int32_t dep, int32_t pSrcStride,
    bool eoAligned, bool pSrcAligned, uint16_t deBlks) {
  int32_t anyBad = 0;
  for (int32_t i = 0; i < hb; ++i) {
    int32_t eq = eBase + hitE[i], sq = hitS[i];
    if ((sq | (N - 1 - sq)) < 0) { anyBad = 1; continue; }
    if (eoAligned) { copy_gm_to_ubuf(peUb + i * dep, edgeOut + static_cast<int64_t>(eq) * de, 0, 1, deBlks, 0, 0); }
    else { CopyGmToUb1DF32(peUb + i * dep, edgeOut + static_cast<int64_t>(eq) * de, de); }
    if (pSrcAligned) { copy_gm_to_ubuf(gsUb + i * dep, pSrc + static_cast<int64_t>(sq) * pSrcStride, 0, 1, deBlks, 0, 0); }
    else { CopyGmToUb1DF32(gsUb + i * dep, pSrc + static_cast<int64_t>(sq) * pSrcStride, de); }
  }
  return anyBad;
}

MESH_INLINE void MixStep23StreamAddDst(
    __ubuf__ float* peUb, __ubuf__ float* pDstUb, const __ubuf__ int32_t* hitD,
    int32_t nAiv0, int32_t hb, int32_t dep) {
  if (dep <= 64) {
    if (dep < 64) { SetLaneMask(static_cast<uint32_t>(dep)); }
    for (int32_t i = 0; i < hb; ++i) {
      int32_t dLoc = hitD[i] - nAiv0;
      vadd(peUb + i * dep, peUb + i * dep, pDstUb + dLoc * dep, 1, 1, 1, 1, 8, 8, 8);
    }
    if (dep < 64) { SetFullMask(); }
  } else {
    for (int32_t i = 0; i < hb; ++i) {
      int32_t dLoc = hitD[i] - nAiv0;
      VecAddF32(peUb + i * dep, peUb + i * dep, pDstUb + dLoc * dep, static_cast<uint32_t>(dep));
    }
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void MixStep23StreamBatch(
    __gm__ float* edgeOut, __gm__ float* pSrc, __ubuf__ float* aggUb, __ubuf__ float* pDstUb,
    __ubuf__ float* peUb, __ubuf__ float* gsUb, __ubuf__ float* actBeUb, __ubuf__ float* tanhScr,
    const __ubuf__ int32_t* hitE, const __ubuf__ int32_t* hitD, const __ubuf__ int32_t* hitS,
    int32_t eBase, int32_t hb, int32_t nAiv0, int32_t N, int32_t de, int32_t dep,
    int32_t pSrcStride, int32_t act, bool eoAligned, bool pSrcAligned, uint16_t deBlks) {
  SyncVMte2();
  int32_t anyBad = MixStep23StreamGather(peUb, gsUb, edgeOut, pSrc, hitE, hitS, eBase, hb, N, de, dep,
                                         pSrcStride, eoAligned, pSrcAligned, deBlks);
  SyncMte2V();
  VecAddF32(peUb, peUb, gsUb, static_cast<uint32_t>(hb * dep));
  pipe_barrier(PIPE_V);
  MixStep23StreamAddDst(peUb, pDstUb, hitD, nAiv0, hb, dep);
  VecActivateF32(peUb, peUb, tanhScr, static_cast<uint32_t>(hb * dep), act);
  pipe_barrier(PIPE_V);
  if (anyBad) { MixStep23PatchBadRows(peUb, actBeUb, hitS, hb, N, dep); }
  SyncVMte3();
  for (int32_t i = 0; i < hb; ++i) {
    int32_t eq = eBase + hitE[i];
    if (eoAligned) { copy_ubuf_to_gm(edgeOut + static_cast<int64_t>(eq) * de, peUb + i * dep, 0, 1, deBlks, 0, 0); }
    else { CopyUbToGm1DF32(edgeOut + static_cast<int64_t>(eq) * de, peUb + i * dep, de); }
  }
  MixBloomAggBatchGen<true>(aggUb, peUb, hitD, hitS, nAiv0, hb, N, dep, anyBad);
  pipe_barrier(PIPE_V);
  SyncMte3V();
  SyncMte3Mte2();
}

MESH_INLINE void MixStep23StreamInit(
    __gm__ float* pDst, __ubuf__ float* aggUb, __ubuf__ float* pDstUb, __ubuf__ float* beUb,
    __ubuf__ int32_t* baseIdx, int32_t nAiv0, int32_t cn, int32_t de, int32_t dep) {
  VecZeroF32(aggUb, static_cast<uint32_t>(cn * dep));
  pipe_barrier(PIPE_V);
  SyncVMte2();
  CopyGmToUb2DF32(pDstUb, pDst + static_cast<int64_t>(nAiv0) * de, cn, de, de);
  CopyGmToUb1DI32(baseIdx, g_iota64, 64);
  SyncMte2V();
  VecAddBiasRowsF32(pDstUb, beUb, cn, dep);
  for (int32_t step = 64; step < 1024; step <<= 1) {
    vadds(baseIdx + step, baseIdx, step, static_cast<uint8_t>(step >> 6), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
}

MESH_NOINLINE void MixStep23FusedStreaming(
    const __gm__ int32_t* ei, __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst, __gm__ float* aggGmPtr,
    __ubuf__ float* beUb, __ubuf__ float* actBeUb, __ubuf__ float* tanhScr,
    int32_t nAiv0, int32_t nAiv1, int32_t N, int32_t E, int32_t de, int32_t dep, int32_t pSrcStride, int32_t act) {
  InitVecMask();
  int32_t cn = nAiv1 - nAiv0;
  if (cn <= 0) { return; }
  __ubuf__ float* aggUb = reinterpret_cast<__ubuf__ float*>(0x00000);
  __ubuf__ float* pDstUb = reinterpret_cast<__ubuf__ float*>(0x0E000);
  __ubuf__ float* peUb = reinterpret_cast<__ubuf__ float*>(0x1C100);
  __ubuf__ float* gsUb = reinterpret_cast<__ubuf__ float*>(0x1E200);
  __ubuf__ int32_t* dstI = reinterpret_cast<__ubuf__ int32_t*>(0x20400);
  __ubuf__ int32_t* srcI = reinterpret_cast<__ubuf__ int32_t*>(0x21400);
  __ubuf__ float* dstF = reinterpret_cast<__ubuf__ float*>(0x22400);
  __ubuf__ int32_t* baseIdx = reinterpret_cast<__ubuf__ int32_t*>(0x23400);
  __ubuf__ int32_t* hitE = reinterpret_cast<__ubuf__ int32_t*>(0x24400);
  __ubuf__ int32_t* hitD = reinterpret_cast<__ubuf__ int32_t*>(0x25400);
  __ubuf__ int32_t* hitS = reinterpret_cast<__ubuf__ int32_t*>(0x26400);
  __ubuf__ uint8_t* maskGe = reinterpret_cast<__ubuf__ uint8_t*>(0x27400);
  __ubuf__ uint8_t* maskLt = reinterpret_cast<__ubuf__ uint8_t*>(0x27500);
  bool eoAligned = ((de & 7) == 0) && ((reinterpret_cast<uint64_t>(edgeOut) & 31ULL) == 0ULL);
  bool pSrcAligned = ((de & 7) == 0) && ((pSrcStride & 7) == 0) && ((reinterpret_cast<uint64_t>(pSrc) & 31ULL) == 0ULL);
  uint16_t deBlks = static_cast<uint16_t>(de >> 3);
  int32_t maxB = AivMax(AivMin(2048 / dep, 32), 1);
  MixStep23StreamInit(pDst, aggUb, pDstUb, beUb, baseIdx, nAiv0, cn, de, dep);
  for (int32_t eBase = 0; eBase < E; eBase += 1024) {
    int32_t ec = AivMin(E - eBase, 1024);
    SyncVMte2(); CopyGmToUb1DI32(dstI, ei + E + eBase, ec); CopyGmToUb1DI32(srcI, ei + eBase, ec); SyncMte2V();
    int32_t hits = FilterDstRangeVreduce3(hitE, hitD, hitS, dstI, srcI, baseIdx, dstF, maskGe, maskLt, ec, nAiv0, nAiv1);
    for (int32_t h0 = 0; h0 < hits; h0 += maxB) {
      MixStep23StreamBatch(edgeOut, pSrc, aggUb, pDstUb, peUb, gsUb, actBeUb, tanhScr,
                           hitE + h0, hitD + h0, hitS + h0, eBase, AivMin(hits - h0, maxB),
                           nAiv0, N, de, dep, pSrcStride, act, eoAligned, pSrcAligned, deBlks);
    }
  }
  SyncVMte3();
  CopyUbToGm2DF32(aggGmPtr + static_cast<int64_t>(nAiv0) * de, aggUb, cn, de, de);
  SyncMte3V();
  SyncVMte2();
}

MESH_INLINE int32_t MixStep2GatherFullBlk4(
    __ubuf__ float* gs, __ubuf__ float* gd, __gm__ float* pSrc, __gm__ float* pDst,
    const __ubuf__ int32_t* si, const __ubuf__ int32_t* di, int32_t i, int32_t N,
    int32_t de, int32_t dep, int32_t pSrcStride, uint16_t deBlks) {
  int32_t s0 = si[i], d0 = di[i], s1 = si[i + 1], d1 = di[i + 1];
  int32_t s2 = si[i + 2], d2 = di[i + 2], s3 = si[i + 3], d3 = di[i + 3];
  int32_t bad = (s0 | d0 | (N - 1 - s0) | (N - 1 - d0)) | (s1 | d1 | (N - 1 - s1) | (N - 1 - d1)) |
                (s2 | d2 | (N - 1 - s2) | (N - 1 - d2)) | (s3 | d3 | (N - 1 - s3) | (N - 1 - d3));
  if (bad >= 0) {
    copy_gm_to_ubuf(gs + (i + 0) * dep, pSrc + static_cast<int64_t>(s0) * pSrcStride, 0, 1, deBlks, 0, 0);
    copy_gm_to_ubuf(gd + (i + 0) * dep, pDst + static_cast<int64_t>(d0) * de, 0, 1, deBlks, 0, 0);
    copy_gm_to_ubuf(gs + (i + 1) * dep, pSrc + static_cast<int64_t>(s1) * pSrcStride, 0, 1, deBlks, 0, 0);
    copy_gm_to_ubuf(gd + (i + 1) * dep, pDst + static_cast<int64_t>(d1) * de, 0, 1, deBlks, 0, 0);
    copy_gm_to_ubuf(gs + (i + 2) * dep, pSrc + static_cast<int64_t>(s2) * pSrcStride, 0, 1, deBlks, 0, 0);
    copy_gm_to_ubuf(gd + (i + 2) * dep, pDst + static_cast<int64_t>(d2) * de, 0, 1, deBlks, 0, 0);
    copy_gm_to_ubuf(gs + (i + 3) * dep, pSrc + static_cast<int64_t>(s3) * pSrcStride, 0, 1, deBlks, 0, 0);
    copy_gm_to_ubuf(gd + (i + 3) * dep, pDst + static_cast<int64_t>(d3) * de, 0, 1, deBlks, 0, 0);
    return 0;
  }
  for (int32_t q = 0; q < 4; ++q) {
    int32_t sq = si[i + q], dq = di[i + q];
    if ((sq | dq | (N - 1 - sq) | (N - 1 - dq)) >= 0) {
      copy_gm_to_ubuf(gs + (i + q) * dep, pSrc + static_cast<int64_t>(sq) * pSrcStride, 0, 1, deBlks, 0, 0);
      copy_gm_to_ubuf(gd + (i + q) * dep, pDst + static_cast<int64_t>(dq) * de, 0, 1, deBlks, 0, 0);
    }
  }
  return 1;
}

MESH_INLINE int32_t MixStep2ComputeFull(
    __ubuf__ float* pe, __ubuf__ float* gs, __ubuf__ float* gd, __ubuf__ float* beUb,
    __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst,
    const __ubuf__ int32_t* si, const __ubuf__ int32_t* di,
    int32_t myStart, int32_t myCnt, int32_t slot, int32_t N,
    int32_t de, int32_t dep, int32_t pSrcStride, bool bothAligned, uint16_t deBlks) {
  int32_t anyBad = 0;
  int32_t i = 0;
  if (bothAligned) {
    for (; i + 3 < myCnt; i += 4) {
      anyBad |= MixStep2GatherFullBlk4(gs, gd, pSrc, pDst, si, di, i, N, de, dep, pSrcStride, deBlks);
    }
  }
  for (; i < myCnt; ++i) {
    int32_t s = si[i], d = di[i];
    if ((s | d | (N - 1 - s) | (N - 1 - d)) < 0) { anyBad = 1; continue; }
    if (bothAligned) {
      copy_gm_to_ubuf(gs + i * dep, pSrc + static_cast<int64_t>(s) * pSrcStride, 0, 1, deBlks, 0, 0);
      copy_gm_to_ubuf(gd + i * dep, pDst + static_cast<int64_t>(d) * de, 0, 1, deBlks, 0, 0);
    } else {
      CopyGmToUb1DF32(gs + i * dep, pSrc + static_cast<int64_t>(s) * pSrcStride, de);
      CopyGmToUb1DF32(gd + i * dep, pDst + static_cast<int64_t>(d) * de, de);
    }
  }
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  VecAddF32(gs, gs, gd, static_cast<uint32_t>(myCnt * dep));
  pipe_barrier(PIPE_V);
  VecAddBiasRowsF32(gs, beUb, myCnt, dep);
  pipe_barrier(PIPE_V);
  wait_flag_dev(slot);
  CopyGmToUb2DF32(pe, edgeOut + static_cast<int64_t>(myStart) * de, myCnt, de, de);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID3);
  VecAddF32(pe, pe, gs, static_cast<uint32_t>(myCnt * dep));
  pipe_barrier(PIPE_V);
  return anyBad;
}

MESH_INLINE int32_t MixStep2GatherOneProj(
    __ubuf__ float* gs, __gm__ float* proj, const __ubuf__ int32_t* si, const __ubuf__ int32_t* di,
    const __ubuf__ int32_t* idxArr, int32_t myCnt, int32_t N, int32_t de, int32_t dep,
    int32_t stride, bool aligned, uint16_t deBlks) {
  int32_t anyBad = 0;
  for (int32_t i = 0; i < myCnt; ++i) {
    int32_t s = si[i], d = di[i];
    if ((s | d | (N - 1 - s) | (N - 1 - d)) < 0) { anyBad = 1; continue; }
    if (aligned) { copy_gm_to_ubuf(gs + i * dep, proj + static_cast<int64_t>(idxArr[i]) * stride, 0, 1, deBlks, 0, 0); }
    else { CopyGmToUb1DF32(gs + i * dep, proj + static_cast<int64_t>(idxArr[i]) * stride, de); }
  }
  return anyBad;
}

MESH_INLINE int32_t MixStep2ComputeLargeDe(
    __ubuf__ float* pe, __ubuf__ float* gs, __ubuf__ float* beUb,
    __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst,
    const __ubuf__ int32_t* si, const __ubuf__ int32_t* di,
    int32_t myStart, int32_t myCnt, int32_t slot, int32_t N,
    int32_t de, int32_t dep, int32_t pSrcStride, bool pSrcAligned, bool pDstAligned, uint16_t deBlks) {
  wait_flag_dev(slot);
  CopyGmToUb2DF32(pe, edgeOut + static_cast<int64_t>(myStart) * de, myCnt, de, de);
  int32_t anyBad = MixStep2GatherOneProj(gs, pSrc, si, di, si, myCnt, N, de, dep, pSrcStride, pSrcAligned, deBlks);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  VecAddF32(pe, pe, gs, static_cast<uint32_t>(myCnt * dep));
  SyncVMte2();
  MixStep2GatherOneProj(gs, pDst, si, di, di, myCnt, N, de, dep, de, pDstAligned, deBlks);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID2);
  VecAddF32(pe, pe, gs, static_cast<uint32_t>(myCnt * dep));
  pipe_barrier(PIPE_V);
  VecAddBiasRowsF32(pe, beUb, myCnt, dep);
  pipe_barrier(PIPE_V);
  return anyBad;
}

MESH_INLINE void MixStep2FinalizeTile(
    __ubuf__ float* pe, __ubuf__ float* actBeUb, __ubuf__ float* tanhScr, __gm__ float* edgeOut,
    const __ubuf__ int32_t* si, const __ubuf__ int32_t* di,
    int32_t myStart, int32_t myCnt, int32_t bufSlot, int32_t N, int32_t de, int32_t dep, int32_t act, int32_t anyBad) {
  VecActivateF32(pe, pe, tanhScr, static_cast<uint32_t>(myCnt * dep), act);
  pipe_barrier(PIPE_V);
  if (anyBad) {
    for (int32_t i = 0; i < myCnt; ++i) {
      int32_t s = si[i], d = di[i];
      if ((s | d | (N - 1 - s) | (N - 1 - d)) < 0) {
        VecCopyF32(pe + i * dep, actBeUb, static_cast<uint32_t>(dep));
        pipe_barrier(PIPE_V);
      }
    }
  }
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID2);
  CopyUbToGm2DF32(edgeOut + static_cast<int64_t>(myStart) * de, pe, myCnt, de, de);
  set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(bufSlot));
}

MESH_INLINE void MixStep2RunOneTile(
    const __gm__ int32_t* ei, __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst,
    __ubuf__ float* pe, __ubuf__ float* gs, __ubuf__ float* gd, __ubuf__ int32_t* si, __ubuf__ int32_t* di,
    __ubuf__ float* beUb, __ubuf__ float* actBeUb, __ubuf__ float* tanhScr,
    int32_t myStart, int32_t myCnt, int32_t slot, int32_t bufSlot, int32_t N, int32_t E,
    int32_t de, int32_t dep, int32_t pSrcStride, int32_t act,
    bool dbFull, bool pSrcAl, bool pDstAl, uint16_t deBlks) {
  CopyGmToUb1DI32(si, ei + myStart, myCnt);
  CopyGmToUb1DI32(di, ei + E + myStart, myCnt);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID2);
  int32_t anyBad = dbFull
      ? MixStep2ComputeFull(pe, gs, gd, beUb, edgeOut, pSrc, pDst, si, di, myStart, myCnt, slot,
                            N, de, dep, pSrcStride, pSrcAl && pDstAl, deBlks)
      : MixStep2ComputeLargeDe(pe, gs, beUb, edgeOut, pSrc, pDst, si, di, myStart, myCnt, slot,
                               N, de, dep, pSrcStride, pSrcAl, pDstAl, deBlks);
  MixStep2FinalizeTile(pe, actBeUb, tanhScr, edgeOut, si, di, myStart, myCnt, bufSlot, N, de, dep, act, anyBad);
}

struct MixStep2Ub {
  __ubuf__ float* pe[2];
  __ubuf__ float* gSrc[2];
  __ubuf__ float* gDst[2];
  __ubuf__ int32_t* sIdx[2];
  __ubuf__ int32_t* dIdx[2];
  bool pSrcAl;
  bool pDstAl;
  bool dbFull;
  bool dbStep2;
  uint16_t deBlks;
};

MESH_INLINE MixStep2Ub MakeMixStep2Ub(__gm__ float* pSrc, __gm__ float* pDst, int32_t de, int32_t dep, int32_t pSrcStride) {
  MixStep2Ub u{};
  u.pSrcAl = ((de & 7) == 0) && ((pSrcStride & 7) == 0) && ((reinterpret_cast<uint64_t>(pSrc) & 31ULL) == 0ULL);
  u.pDstAl = ((de & 7) == 0) && ((reinterpret_cast<uint64_t>(pDst) & 31ULL) == 0ULL);
  u.dbFull = (dep <= 64);
  u.dbStep2 = (dep <= 128);
  u.deBlks = static_cast<uint16_t>(de >> 3);
  uint64_t pe1 = u.dbFull ? 0x04300ULL : (u.dbStep2 ? 0x08300ULL : 0x00100ULL);
  uint64_t gs0 = u.dbFull ? 0x08400ULL : 0x10400ULL;
  uint64_t gs1 = u.dbFull ? 0x0C600ULL : (u.dbStep2 ? 0x18600ULL : 0x10400ULL);
  u.pe[0] = reinterpret_cast<__ubuf__ float*>(0x00100ULL);
  u.pe[1] = reinterpret_cast<__ubuf__ float*>(pe1);
  u.gSrc[0] = reinterpret_cast<__ubuf__ float*>(gs0);
  u.gSrc[1] = reinterpret_cast<__ubuf__ float*>(gs1);
  u.gDst[0] = reinterpret_cast<__ubuf__ float*>(0x10900ULL);
  u.gDst[1] = reinterpret_cast<__ubuf__ float*>(0x14B00ULL);
  u.sIdx[0] = reinterpret_cast<__ubuf__ int32_t*>(0x2EA00ULL);
  u.sIdx[1] = reinterpret_cast<__ubuf__ int32_t*>(0x2EE00ULL);
  u.dIdx[0] = reinterpret_cast<__ubuf__ int32_t*>(0x2EC00ULL);
  u.dIdx[1] = reinterpret_cast<__ubuf__ int32_t*>(0x2F000ULL);
  return u;
}

MESH_NOINLINE void MixStep2FinalizeEdge(
    const __gm__ int32_t* ei, __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst,
    __ubuf__ float* beUb, __ubuf__ float* actBeUb, __ubuf__ float* tanhScr,
    int32_t eAic0, int32_t eAic1, int32_t sub,
    int32_t N, int32_t E, int32_t de, int32_t dep, int32_t pSrcStride, int32_t act) {
  InitVecMask();
  MixStep2Ub u = MakeMixStep2Ub(pSrc, pDst, de, dep, pSrcStride);
  int32_t numTiles = (eAic1 - eAic0 + 127) >> 7;
  for (int32_t t = 0; t < numTiles; ++t) {
    int32_t slot = t & 1, bufSlot = u.dbStep2 ? slot : 0;
    if (t >= (u.dbStep2 ? 2 : 1)) { wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(bufSlot)); }
    int32_t r0 = eAic0 + (t << 7), mr = AivMin(eAic1 - r0, 128), half = (mr + 1) >> 1;
    int32_t myOff = (sub == 0) ? 0 : half, myCnt = (sub == 0) ? half : (mr - half);
    if (myCnt > 0) {
      MixStep2RunOneTile(ei, edgeOut, pSrc, pDst, u.pe[bufSlot], u.gSrc[bufSlot], u.gDst[bufSlot],
                         u.sIdx[bufSlot], u.dIdx[bufSlot], beUb, actBeUb, tanhScr, r0 + myOff, myCnt,
                         slot, bufSlot, N, E, de, dep, pSrcStride, act, u.dbFull, u.pSrcAl, u.pDstAl, u.deBlks);
    } else {
      wait_flag_dev(slot);
      set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(bufSlot));
    }
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x2, 2 + slot));
  }
  if (numTiles > 0) {
    wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    if (u.dbStep2 && numTiles >= 2) { wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID1); }
  }
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
