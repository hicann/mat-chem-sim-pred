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

#include "memp_aiv_mix_prefilter.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE int32_t GatherMix23Fast64Blk8(
    __ubuf__ float* pe, __ubuf__ float* gs,
    const __gm__ float* edgeOut, const __gm__ float* pSrc,
    const __ubuf__ int32_t* hitE, const __ubuf__ int32_t* hitS, int32_t i, int32_t N) {
  int32_t s0 = hitS[i + 0], s1 = hitS[i + 1], s2 = hitS[i + 2], s3 = hitS[i + 3];
  int32_t s4 = hitS[i + 4], s5 = hitS[i + 5], s6 = hitS[i + 6], s7 = hitS[i + 7];
  int32_t bad = (s0 | (N - 1 - s0)) | (s1 | (N - 1 - s1)) | (s2 | (N - 1 - s2)) | (s3 | (N - 1 - s3)) |
                (s4 | (N - 1 - s4)) | (s5 | (N - 1 - s5)) | (s6 | (N - 1 - s6)) | (s7 | (N - 1 - s7));
  if (bad >= 0) {
    int32_t e0 = hitE[i + 0], e1 = hitE[i + 1], e2 = hitE[i + 2], e3 = hitE[i + 3];
    int32_t e4 = hitE[i + 4], e5 = hitE[i + 5], e6 = hitE[i + 6], e7 = hitE[i + 7];
    copy_gm_to_ubuf(pe + ((i + 0) << 6), const_cast<__gm__ float*>(edgeOut) + (static_cast<int64_t>(e0) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(pe + ((i + 1) << 6), const_cast<__gm__ float*>(edgeOut) + (static_cast<int64_t>(e1) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(pe + ((i + 2) << 6), const_cast<__gm__ float*>(edgeOut) + (static_cast<int64_t>(e2) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(pe + ((i + 3) << 6), const_cast<__gm__ float*>(edgeOut) + (static_cast<int64_t>(e3) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(pe + ((i + 4) << 6), const_cast<__gm__ float*>(edgeOut) + (static_cast<int64_t>(e4) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(pe + ((i + 5) << 6), const_cast<__gm__ float*>(edgeOut) + (static_cast<int64_t>(e5) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(pe + ((i + 6) << 6), const_cast<__gm__ float*>(edgeOut) + (static_cast<int64_t>(e6) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(pe + ((i + 7) << 6), const_cast<__gm__ float*>(edgeOut) + (static_cast<int64_t>(e7) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(gs + ((i + 0) << 6), const_cast<__gm__ float*>(pSrc) + (static_cast<int64_t>(s0) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(gs + ((i + 1) << 6), const_cast<__gm__ float*>(pSrc) + (static_cast<int64_t>(s1) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(gs + ((i + 2) << 6), const_cast<__gm__ float*>(pSrc) + (static_cast<int64_t>(s2) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(gs + ((i + 3) << 6), const_cast<__gm__ float*>(pSrc) + (static_cast<int64_t>(s3) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(gs + ((i + 4) << 6), const_cast<__gm__ float*>(pSrc) + (static_cast<int64_t>(s4) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(gs + ((i + 5) << 6), const_cast<__gm__ float*>(pSrc) + (static_cast<int64_t>(s5) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(gs + ((i + 6) << 6), const_cast<__gm__ float*>(pSrc) + (static_cast<int64_t>(s6) << 6), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(gs + ((i + 7) << 6), const_cast<__gm__ float*>(pSrc) + (static_cast<int64_t>(s7) << 6), 0, 1, 8, 0, 0);
    return 0;
  }
  for (int32_t q = 0; q < 8; ++q) {
    int32_t eq = hitE[i + q], sq = hitS[i + q];
    if ((sq | (N - 1 - sq)) >= 0) {
      copy_gm_to_ubuf(pe + ((i + q) << 6), const_cast<__gm__ float*>(edgeOut) + (static_cast<int64_t>(eq) << 6), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(gs + ((i + q) << 6), const_cast<__gm__ float*>(pSrc) + (static_cast<int64_t>(sq) << 6), 0, 1, 8, 0, 0);
    }
  }
  return 1;
}

__aicore__ inline int32_t GatherMix23BatchMte2(
    __ubuf__ float* pe, __ubuf__ float* gs,
    const __gm__ float* edgeOut, const __gm__ float* pSrc,
    const __ubuf__ int32_t* hitE, const __ubuf__ int32_t* hitS,
    int32_t hb, int32_t N, int32_t de, int32_t dep, int32_t pSrcStride,
    bool fast64, bool eoAligned, bool pSrcAligned, bool pSrcUbRes, uint16_t deBlks) {
  int32_t anyBad = 0;
  if (fast64) {
    int32_t i = 0;
    for (; i + 7 < hb; i += 8) { anyBad |= GatherMix23Fast64Blk8(pe, gs, edgeOut, pSrc, hitE, hitS, i, N); }
    for (; i < hb; ++i) {
      int32_t eq = hitE[i], sq = hitS[i];
      if ((sq | (N - 1 - sq)) >= 0) {
        copy_gm_to_ubuf(pe + (i << 6), const_cast<__gm__ float*>(edgeOut) + (static_cast<int64_t>(eq) << 6), 0, 1, 8, 0, 0);
        copy_gm_to_ubuf(gs + (i << 6), const_cast<__gm__ float*>(pSrc) + (static_cast<int64_t>(sq) << 6), 0, 1, 8, 0, 0);
      } else {
        anyBad = 1;
      }
    }
    return anyBad;
  }
  bool fastAl = eoAligned && (pSrcUbRes || pSrcAligned);
  for (int32_t i = 0; i < hb; ++i) {
    int32_t eq = hitE[i], sq = hitS[i];
    if ((sq | (N - 1 - sq)) < 0) { anyBad = 1; continue; }
    if (fastAl) {
      copy_gm_to_ubuf(pe + i * dep, const_cast<__gm__ float*>(edgeOut) + static_cast<int64_t>(eq) * de, 0, 1, deBlks, 0, 0);
      if (!pSrcUbRes) { copy_gm_to_ubuf(gs + i * dep, const_cast<__gm__ float*>(pSrc) + static_cast<int64_t>(sq) * pSrcStride, 0, 1, deBlks, 0, 0); }
    } else {
      CopyGmToUb1DF32(pe + i * dep, edgeOut + static_cast<int64_t>(eq) * de, de);
      if (!pSrcUbRes) { CopyGmToUb1DF32(gs + i * dep, pSrc + static_cast<int64_t>(sq) * pSrcStride, de); }
    }
  }
  return anyBad;
}

MESH_INLINE void MixStep23PatchBadRows(
    __ubuf__ float* pe, __ubuf__ float* actBeUb, const __ubuf__ int32_t* cS,
    int32_t hb, int32_t N, int32_t dep) {
  for (int32_t i = 0; i < hb; ++i) {
    int32_t sq = cS[i];
    if ((sq | (N - 1 - sq)) < 0) {
      VecCopyF32(pe + i * dep, actBeUb, static_cast<uint32_t>(dep));
      pipe_barrier(PIPE_V);
    }
  }
}

MESH_INLINE void MixStep23AddDst64(__ubuf__ float* pe, __ubuf__ float* pDstUb, const __ubuf__ int32_t* cD, int32_t hb) {
  int32_t i = 0;
  for (; i + 7 < hb; i += 8) {
    int32_t d0 = cD[i + 0], d1 = cD[i + 1], d2 = cD[i + 2], d3 = cD[i + 3];
    int32_t d4 = cD[i + 4], d5 = cD[i + 5], d6 = cD[i + 6], d7 = cD[i + 7];
    vadd(pe + ((i + 0) << 6), pe + ((i + 0) << 6), pDstUb + (d0 << 6), 1, 1, 1, 1, 8, 8, 8);
    vadd(pe + ((i + 1) << 6), pe + ((i + 1) << 6), pDstUb + (d1 << 6), 1, 1, 1, 1, 8, 8, 8);
    vadd(pe + ((i + 2) << 6), pe + ((i + 2) << 6), pDstUb + (d2 << 6), 1, 1, 1, 1, 8, 8, 8);
    vadd(pe + ((i + 3) << 6), pe + ((i + 3) << 6), pDstUb + (d3 << 6), 1, 1, 1, 1, 8, 8, 8);
    vadd(pe + ((i + 4) << 6), pe + ((i + 4) << 6), pDstUb + (d4 << 6), 1, 1, 1, 1, 8, 8, 8);
    vadd(pe + ((i + 5) << 6), pe + ((i + 5) << 6), pDstUb + (d5 << 6), 1, 1, 1, 1, 8, 8, 8);
    vadd(pe + ((i + 6) << 6), pe + ((i + 6) << 6), pDstUb + (d6 << 6), 1, 1, 1, 1, 8, 8, 8);
    vadd(pe + ((i + 7) << 6), pe + ((i + 7) << 6), pDstUb + (d7 << 6), 1, 1, 1, 1, 8, 8, 8);
  }
  for (; i < hb; ++i) {
    vadd(pe + (i << 6), pe + (i << 6), pDstUb + (cD[i] << 6), 1, 1, 1, 1, 8, 8, 8);
  }
}

MESH_INLINE void MixStep23AddSrcDstUb(
    __ubuf__ float* pe, __ubuf__ float* gs, __ubuf__ float* pSrcAllUb, __ubuf__ float* pDstUb,
    const __ubuf__ int32_t* cD, const __ubuf__ int32_t* cS,
    int32_t hb, int32_t N, int32_t dep, bool pSrcUbRes, int32_t curBad) {
  if (pSrcUbRes) {
    if (dep < 64) { SetLaneMask(static_cast<uint32_t>(dep)); }
    for (int32_t i = 0; i < hb; ++i) {
      int32_t sq = cS[i];
      if (!curBad || (sq | (N - 1 - sq)) >= 0) {
        vadd(pe + i * dep, pe + i * dep, pSrcAllUb + sq * dep, 1, 1, 1, 1, 8, 8, 8);
      }
    }
    pipe_barrier(PIPE_V);
    for (int32_t j = 0; j < hb; ++j) {
      vadd(pe + j * dep, pe + j * dep, pDstUb + cD[j] * dep, 1, 1, 1, 1, 8, 8, 8);
    }
    if (dep < 64) { SetFullMask(); }
    pipe_barrier(PIPE_V);
    return;
  }
  VecAddF32(pe, pe, gs, static_cast<uint32_t>(hb * dep));
  pipe_barrier(PIPE_V);
  if (dep == 64) {
    MixStep23AddDst64(pe, pDstUb, cD, hb);
  } else if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
    for (int32_t i = 0; i < hb; ++i) { vadd(pe + i * dep, pe + i * dep, pDstUb + cD[i] * dep, 1, 1, 1, 1, 8, 8, 8); }
    SetFullMask();
  } else {
    for (int32_t i = 0; i < hb; ++i) { VecAddF32(pe + i * dep, pe + i * dep, pDstUb + cD[i] * dep, static_cast<uint32_t>(dep)); }
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void MixStep23StoreEdges(
    __gm__ float* edgeOut, __ubuf__ float* pe, const __ubuf__ int32_t* cE,
    int32_t hb, int32_t de, int32_t dep, bool fast64, bool eoAligned, uint16_t deBlks) {
  if (fast64) {
    int32_t i = 0;
    for (; i + 7 < hb; i += 8) {
      int32_t e0 = cE[i + 0], e1 = cE[i + 1], e2 = cE[i + 2], e3 = cE[i + 3];
      int32_t e4 = cE[i + 4], e5 = cE[i + 5], e6 = cE[i + 6], e7 = cE[i + 7];
      copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(e0) << 6), pe + ((i + 0) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(e1) << 6), pe + ((i + 1) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(e2) << 6), pe + ((i + 2) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(e3) << 6), pe + ((i + 3) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(e4) << 6), pe + ((i + 4) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(e5) << 6), pe + ((i + 5) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(e6) << 6), pe + ((i + 6) << 6), 0, 1, 8, 0, 0);
      copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(e7) << 6), pe + ((i + 7) << 6), 0, 1, 8, 0, 0);
    }
    for (; i < hb; ++i) { copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(cE[i]) << 6), pe + (i << 6), 0, 1, 8, 0, 0); }
    return;
  }
  for (int32_t i = 0; i < hb; ++i) {
    if (eoAligned) { copy_ubuf_to_gm(edgeOut + static_cast<int64_t>(cE[i]) * de, pe + i * dep, 0, 1, deBlks, 0, 0); }
    else { CopyUbToGm1DF32(edgeOut + static_cast<int64_t>(cE[i]) * de, pe + i * dep, de); }
  }
}

struct MixStep23PreCtx {
  __gm__ float* edgeOut;
  __gm__ float* pSrc;
  __gm__ int32_t* wsEdgeFlag;
  __ubuf__ float* aggUb;
  __ubuf__ float* pDstUb;
  __ubuf__ float* pSrcAllUb;
  __ubuf__ float* peUb[2];
  __ubuf__ float* gsUb[2];
  __ubuf__ int32_t* hitEAll;
  __ubuf__ int32_t* hitDAll;
  __ubuf__ int32_t* hitSAll;
  __ubuf__ int32_t* chunkMetaUb;
  __ubuf__ float* actBeUb;
  __ubuf__ float* tanhScr;
  int32_t numHitChunks;
  int32_t maxB;
  int32_t N;
  int32_t de;
  int32_t dep;
  int32_t pSrcStride;
  int32_t act;
  bool fast64;
  bool eoAligned;
  bool pSrcAligned;
  bool pSrcUbRes;
  uint16_t deBlks;
};

MESH_INLINE void MixStep23PreProcessBatch(const MixStep23PreCtx& c, int32_t sl, int32_t curOff, int32_t curHb, int32_t curBad) {
  wait_flag(PIPE_MTE2, PIPE_V, AivEv01(sl));
  __ubuf__ float* pe = c.peUb[sl];
  __ubuf__ int32_t* cE = c.hitEAll + curOff;
  __ubuf__ int32_t* cD = c.hitDAll + curOff;
  __ubuf__ int32_t* cS = c.hitSAll + curOff;
  MixStep23AddSrcDstUb(pe, c.gsUb[sl], c.pSrcAllUb, c.pDstUb, cD, cS, curHb, c.N, c.dep, c.pSrcUbRes, curBad);
  if (c.wsEdgeFlag != nullptr) { FlagEdgeRowsIndexedVec64(c.wsEdgeFlag, pe, cE, curHb, c.de, c.dep, c.act, c.tanhScr); }
  VecActivateF32(pe, pe, c.tanhScr, static_cast<uint32_t>(curHb * c.dep), c.act);
  pipe_barrier(PIPE_V);
  if (curBad) { MixStep23PatchBadRows(pe, c.actBeUb, cS, curHb, c.N, c.dep); }
  set_flag(PIPE_V, PIPE_MTE3, AivEv01(sl));
  wait_flag(PIPE_V, PIPE_MTE3, AivEv01(sl));
  MixStep23StoreEdges(c.edgeOut, pe, cE, curHb, c.de, c.dep, c.fast64, c.eoAligned, c.deBlks);
  set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl));
  if (c.dep == 64 && !curBad) { MixBloomAggBatch64Fast(c.aggUb, pe, cD, curHb); }
  else { MixBloomAggBatchGen<true>(c.aggUb, pe, cD, cS, 0, curHb, c.N, c.dep, curBad); }
  pipe_barrier(PIPE_V);
  set_flag(PIPE_V, PIPE_MTE2, AivEv23(sl));
}

MESH_INLINE void MixStep23PreRunLoop(const MixStep23PreCtx& c) {
  int32_t chCur = 0, h0Cur = 0, curOff = 0, curHb = 0;
  bool hasCur = NextHitBatch(chCur, h0Cur, c.numHitChunks, c.chunkMetaUb, c.maxB, curOff, curHb);
  if (!hasCur) { return; }
  int32_t curBad = GatherMix23BatchMte2(c.peUb[0], c.gsUb[0], c.edgeOut, c.pSrc, c.hitEAll + curOff,
                                        c.hitSAll + curOff, curHb, c.N, c.de, c.dep, c.pSrcStride,
                                        c.fast64, c.eoAligned, c.pSrcAligned, c.pSrcUbRes, c.deBlks);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  int32_t bIdx = 0;
  while (hasCur) {
    int32_t sl = bIdx & 1, nsl = sl ^ 1, nxtOff = 0, nxtHb = 0, nxtBad = 0;
    bool hasNxt = NextHitBatch(chCur, h0Cur, c.numHitChunks, c.chunkMetaUb, c.maxB, nxtOff, nxtHb);
    if (hasNxt) {
      if (bIdx >= 1) { wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(nsl)); wait_flag(PIPE_V, PIPE_MTE2, AivEv23(nsl)); }
      nxtBad = GatherMix23BatchMte2(c.peUb[nsl], c.gsUb[nsl], c.edgeOut, c.pSrc, c.hitEAll + nxtOff,
                                    c.hitSAll + nxtOff, nxtHb, c.N, c.de, c.dep, c.pSrcStride,
                                    c.fast64, c.eoAligned, c.pSrcAligned, c.pSrcUbRes, c.deBlks);
      set_flag(PIPE_MTE2, PIPE_V, AivEv01(nsl));
    }
    MixStep23PreProcessBatch(c, sl, curOff, curHb, curBad);
    curOff = nxtOff; curHb = nxtHb; curBad = nxtBad; hasCur = hasNxt; ++bIdx;
  }
  int32_t drain = AivMin(bIdx, 2);
  for (int32_t d = 0; d < drain; ++d) {
    int32_t sl = (bIdx - drain + d) & 1;
    wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl));
    wait_flag(PIPE_V, PIPE_MTE2, AivEv23(sl));
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void MixStep23BindUb(MixStep23PreCtx& c, bool pSrcUbRes, bool bigBatch, int32_t dep) {
  c.aggUb = reinterpret_cast<__ubuf__ float*>(0x00000);
  c.pDstUb = reinterpret_cast<__ubuf__ float*>(pSrcUbRes ? 0x02000 : (bigBatch ? 0x04000 : 0x0E000));
  c.pSrcAllUb = reinterpret_cast<__ubuf__ float*>(0x04000);
  c.peUb[0] = reinterpret_cast<__ubuf__ float*>(pSrcUbRes ? 0x14100 : (bigBatch ? 0x08100 : 0x1C100));
  c.peUb[1] = reinterpret_cast<__ubuf__ float*>(pSrcUbRes ? 0x16300 : (bigBatch ? 0x0C300 : 0x1E300));
  c.gsUb[0] = reinterpret_cast<__ubuf__ float*>(bigBatch ? 0x10400 : 0x20400);
  c.gsUb[1] = reinterpret_cast<__ubuf__ float*>(bigBatch ? 0x14600 : 0x22600);
  int32_t baseB = (dep <= 64) ? 32 : ((dep <= 96) ? 21 : 16);
  c.maxB = bigBatch ? 64 : baseB;
}

MESH_INLINE MixStep23PreCtx MixStep23MakePreCtx(
    __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ int32_t* wsEdgeFlag,
    __ubuf__ int32_t* hitEAll, __ubuf__ int32_t* hitDAll, __ubuf__ int32_t* hitSAll,
    __ubuf__ int32_t* chunkMetaUb, __ubuf__ float* actBeUb, __ubuf__ float* tanhScr,
    int32_t numHitChunks, int32_t cn, int32_t N, int32_t de, int32_t dep, int32_t pSrcStride, int32_t act) {
  bool eoAl = ((de & 7) == 0) && ((reinterpret_cast<uint64_t>(edgeOut) & 31ULL) == 0ULL);
  bool psAl = ((de & 7) == 0) && ((pSrcStride & 7) == 0) && ((reinterpret_cast<uint64_t>(pSrc) & 31ULL) == 0ULL);
  bool psRes = (N * dep <= 16384) && (cn * dep <= 2048) && (dep <= 64) && psAl;
  bool bigB = (!psRes) && (wsEdgeFlag == nullptr) && (cn * dep <= 4096) && (dep <= 64);
  MixStep23PreCtx c{};
  c.edgeOut = edgeOut; c.pSrc = pSrc; c.wsEdgeFlag = wsEdgeFlag;
  c.hitEAll = hitEAll; c.hitDAll = hitDAll; c.hitSAll = hitSAll;
  c.chunkMetaUb = chunkMetaUb; c.actBeUb = actBeUb; c.tanhScr = tanhScr;
  c.numHitChunks = numHitChunks;
  c.N = N; c.de = de; c.dep = dep; c.pSrcStride = pSrcStride; c.act = act;
  c.fast64 = (de == 64) && (pSrcStride == 64) && eoAl && psAl && (!psRes);
  c.eoAligned = eoAl; c.pSrcAligned = psAl; c.pSrcUbRes = psRes;
  c.deBlks = static_cast<uint16_t>(de >> 3);
  MixStep23BindUb(c, psRes, bigB, dep);
  return c;
}

MESH_NOINLINE void MixStep23FusedPreFiltered(
    __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst, __gm__ float* aggGmPtr,
    __ubuf__ int32_t* hitEAll, __ubuf__ int32_t* hitDAll, __ubuf__ int32_t* hitSAll,
    __ubuf__ int32_t* chunkMetaUb, __ubuf__ float* beUb, __ubuf__ float* actBeUb, __ubuf__ float* tanhScr,
    int32_t numHitChunks, int32_t nAiv0, int32_t nAiv1,
    int32_t N, int32_t de, int32_t dep, int32_t pSrcStride, int32_t act,
    __gm__ int32_t* wsEdgeFlag = nullptr) {
  InitVecMask();
  int32_t cn = nAiv1 - nAiv0;
  if (cn <= 0) { return; }
  MixStep23PreCtx c = MixStep23MakePreCtx(edgeOut, pSrc, wsEdgeFlag, hitEAll, hitDAll, hitSAll,
                                          chunkMetaUb, actBeUb, tanhScr, numHitChunks, cn, N, de, dep, pSrcStride, act);
  VecZeroF32(c.aggUb, static_cast<uint32_t>(cn * dep));
  pipe_barrier(PIPE_V);
  SyncVMte2();
  CopyGmToUb2DF32(c.pDstUb, pDst + static_cast<int64_t>(nAiv0) * de, cn, de, de);
  if (c.pSrcUbRes) { CopyGmToUb2DF32(c.pSrcAllUb, pSrc, N, de, pSrcStride); }
  SyncMte2V();
  VecAddBiasRowsF32(c.pDstUb, beUb, cn, dep);
  pipe_barrier(PIPE_V);
  if (numHitChunks > 0) { MixStep23PreRunLoop(c); }
  SyncVMte3();
  CopyUbToGm2DF32(aggGmPtr + static_cast<int64_t>(nAiv0) * de, c.aggUb, cn, de, de);
  SyncMte3V();
  SyncVMte2();
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
