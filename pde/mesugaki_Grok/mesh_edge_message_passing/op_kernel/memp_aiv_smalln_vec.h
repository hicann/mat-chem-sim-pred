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

#include "memp_aiv_smalln_shared.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

struct SmallNVecUb {
  __ubuf__ float* nodeUb;
  __ubuf__ float* pairUb;
  __ubuf__ float* pSrcUb;
  __ubuf__ float* pDstUb;
  __ubuf__ float* partAggUb;
  __ubuf__ float* weUb;
  __ubuf__ float* redTmp;
  __ubuf__ float* eaUb[2];
  __ubuf__ float* eoUb[2];
  __ubuf__ float* aBcast;
  __ubuf__ float* pScr;
  __ubuf__ int32_t* sIdx[2];
  __ubuf__ int32_t* dIdx[2];
  __ubuf__ float* beUb;
  __ubuf__ float* bnUb;
  __ubuf__ uint32_t* offUb;
  __ubuf__ float* tanhScr;
};

MESH_INLINE SmallNVecUb MakeSmallNVecUb() {
  SmallNVecUb u{};
  u.nodeUb = reinterpret_cast<__ubuf__ float*>(0x00000);
  u.pairUb = reinterpret_cast<__ubuf__ float*>(0x01000);
  u.pSrcUb = reinterpret_cast<__ubuf__ float*>(0x04000);
  u.pDstUb = reinterpret_cast<__ubuf__ float*>(0x08000);
  u.partAggUb = reinterpret_cast<__ubuf__ float*>(0x0C000);
  u.weUb = reinterpret_cast<__ubuf__ float*>(0x10100);
  u.redTmp = reinterpret_cast<__ubuf__ float*>(0x18200);
  u.eaUb[0] = reinterpret_cast<__ubuf__ float*>(0x1C200);
  u.eaUb[1] = reinterpret_cast<__ubuf__ float*>(0x1E400);
  u.eoUb[0] = reinterpret_cast<__ubuf__ float*>(0x20600);
  u.eoUb[1] = reinterpret_cast<__ubuf__ float*>(0x22800);
  u.aBcast = reinterpret_cast<__ubuf__ float*>(0x24A00);
  u.pScr = reinterpret_cast<__ubuf__ float*>(0x28A00);
  u.sIdx[0] = reinterpret_cast<__ubuf__ int32_t*>(0x2CA00);
  u.sIdx[1] = reinterpret_cast<__ubuf__ int32_t*>(0x2CC00);
  u.dIdx[0] = reinterpret_cast<__ubuf__ int32_t*>(0x2CB00);
  u.dIdx[1] = reinterpret_cast<__ubuf__ int32_t*>(0x2CD00);
  u.beUb = reinterpret_cast<__ubuf__ float*>(0x2CE00);
  u.bnUb = reinterpret_cast<__ubuf__ float*>(0x2CF00);
  u.offUb = reinterpret_cast<__ubuf__ uint32_t*>(0x2D000);
  u.tanhScr = reinterpret_cast<__ubuf__ float*>(0x2D800);
  return u;
}

MESH_INLINE void SmallNVecPrepProj(
    const SmallNVecUb& u, const MeshArgs& a, int32_t dnp, int32_t dep, bool fast16, __ubuf__ float*& weAttOut) {
  __ubuf__ float* weDst = u.weUb + a.dn * dep;
  __ubuf__ float* weAtt = u.weUb + (2 * a.dn) * dep;
  if (fast16) {
    PackW16x16Halves(u.weUb + 768, u.weUb + 896, u.weUb);
    Gemm16x16HalvesUb(u.pSrcUb, u.nodeUb, u.weUb + 768, u.weUb + 896, u.aBcast, u.pScr, u.pScr + 2048, a.N, false);
    PackW16x16Halves(u.weUb + 768, u.weUb + 896, weDst);
    Gemm16x16HalvesUb(u.pDstUb, u.nodeUb, u.weUb + 768, u.weUb + 896, u.aBcast, u.pScr, u.pScr + 2048, a.N, false);
    PackW16x16Halves(u.weUb + 3584, u.weUb + 3712, weAtt);
    weAttOut = weAtt;
  } else {
    GemmKRepUb(u.pSrcUb, u.nodeUb, u.weUb, u.aBcast, u.pScr, a.N, a.dn, dnp, dep, false);
    GemmKRepUb(u.pDstUb, u.nodeUb, weDst, u.aBcast, u.pScr, a.N, a.dn, dnp, dep, false);
    VecCopyF32(u.weUb, weAtt, static_cast<uint32_t>(a.de * dep));
    weAttOut = u.weUb;
  }
  VecAddBiasRowsF32(u.pDstUb, u.beUb, a.N, dep);
  pipe_barrier(PIPE_V);
  if (a.N <= 4) {
    SmallNBuildPairUb(u.pairUb, u.pSrcUb, u.pDstUb, a.N, dep);
  }
}

MESH_INLINE void SmallNVecLoadAndPrep(
    const SmallNVecUb& u, const __gm__ float* node, const __gm__ float* We,
    const __gm__ float* be, const __gm__ float* bn, const MeshArgs& a,
    int32_t dnp, int32_t dep, bool fast16, __ubuf__ float*& weAttOut) {
  int32_t weRows = 2 * a.dn + a.de;
  bool weIsAligned = ((a.de & 7) == 0);
  bool wnIsAligned = ((a.dn & 7) == 0);
  bool weRawFit = (!weIsAligned) && (weRows * a.de <= 8192);
  VecZeroF32(u.beUb, 64u);
  VecZeroF32(u.bnUb, 64u);
  VecZeroF32(u.partAggUb, static_cast<uint32_t>(a.N * dep));
  pipe_barrier(PIPE_V);
  SyncVMte2();
  CopyGmToUb1DF32(wnIsAligned ? u.nodeUb : u.pSrcUb, node, a.N * a.dn);
  CopyGmToUb1DF32(u.beUb, be, a.de);
  CopyGmToUb1DF32(u.bnUb, bn, a.dn);
  if (weIsAligned) { CopyGmToUb1DF32(u.weUb, We, weRows * a.de); }
  else if (weRawFit) { CopyGmToUb1DF32(u.eaUb[0], We, weRows * a.de); }
  SyncMte2V();
  if (!wnIsAligned || !weIsAligned) { InitGatherPhaseTableUb(u.offUb); }
  if (!wnIsAligned) { UnpackWeightsUb(u.nodeUb, u.pSrcUb, u.offUb, a.N, a.dn, dnp); }
  if (!weIsAligned) {
    if (weRawFit) {
      UnpackWeightsUb(u.weUb, u.eaUb[0], u.offUb, weRows, a.de, dep);
    } else {
      SyncVMte2(); CopyGmToUb1DF32(u.eaUb[0], We, a.dn * a.de); SyncMte2V();
      UnpackWeightsUb(u.weUb, u.eaUb[0], u.offUb, a.dn, a.de, dep);
      SyncVMte2(); CopyGmToUb1DF32(u.eaUb[0], We + static_cast<int64_t>(a.dn) * a.de, a.dn * a.de); SyncMte2V();
      UnpackWeightsUb(u.weUb + a.dn * dep, u.eaUb[0], u.offUb, a.dn, a.de, dep);
      SyncVMte2(); CopyGmToUb1DF32(u.eaUb[0], We + static_cast<int64_t>(2 * a.dn) * a.de, a.de * a.de); SyncMte2V();
      UnpackWeightsUb(u.weUb + (2 * a.dn) * dep, u.eaUb[0], u.offUb, a.de, a.de, dep);
    }
    SyncVMte2();
  }
  SmallNVecPrepProj(u, a, dnp, dep, fast16, weAttOut);
}

MESH_INLINE void SmallNVecAddSameD(
    __ubuf__ float* eo, __ubuf__ float* pSrcUb, __ubuf__ float* pdRow, __ubuf__ float* beUb,
    const __ubuf__ int32_t* si, int32_t cnt, int32_t N, int32_t dep, bool& allValid) {
  if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  for (int32_t i = 0; i < cnt; ++i) {
    int32_t s = si[i];
    if ((s | (N - 1 - s)) >= 0) {
      vadd(eo + i * dep, eo + i * dep, pSrcUb + s * dep, 1, 1, 1, 1, 8, 8, 8);
    } else {
      allValid = false;
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(eo + i * dep), reinterpret_cast<__ubuf__ uint32_t*>(beUb), 1, 1, 1, 8, 8);
    }
  }
  pipe_barrier(PIPE_V);
  if (allValid) {
    vadd(eo, eo, pdRow, static_cast<uint8_t>(cnt), 1, 1, 1,
         static_cast<uint8_t>(dep >> 3), static_cast<uint8_t>(dep >> 3), 0);
  } else {
    for (int32_t i = 0; i < cnt; ++i) {
      int32_t s = si[i];
      if ((s | (N - 1 - s)) >= 0) {
        vadd(eo + i * dep, eo + i * dep, pdRow, 1, 1, 1, 1, 8, 8, 8);
      }
    }
  }
  if (dep < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void SmallNVecPrefetchTile(
    const SmallNVecUb& u, const __gm__ int32_t* ei, const __gm__ float* ea,
    int32_t rN, int32_t cntN, int32_t E, int32_t de, int32_t nsl, bool waitPrev) {
  if (waitPrev) {
    wait_flag(PIPE_V, PIPE_MTE2, AivEv23(nsl));
    wait_flag(PIPE_S, PIPE_MTE2, AivEv01(nsl));
  }
  CopyGmToUb2DF32(u.eaUb[nsl], ea + static_cast<int64_t>(rN) * de, cntN, de, de);
  CopyGmToUb1DI32(u.sIdx[nsl], ei + rN, cntN);
  CopyGmToUb1DI32(u.dIdx[nsl], ei + E + rN, cntN);
  set_flag(PIPE_MTE2, PIPE_V, AivEv23(nsl));
  set_flag(PIPE_MTE2, PIPE_S, AivEv01(nsl));
}

MESH_INLINE void SmallNVecComputeTile(
    const SmallNVecUb& u, __gm__ float* edgeOut, __ubuf__ float* weAtt,
    int32_t sl, int32_t r0, int32_t cnt, const MeshArgs& a, int32_t dep, bool fast16) {
  __ubuf__ float* eo = u.eoUb[sl];
  __ubuf__ int32_t* si = u.sIdx[sl];
  __ubuf__ int32_t* di = u.dIdx[sl];
  if (fast16) {
    Gemm16x16HalvesUb(eo, u.eaUb[sl], u.weUb + 3584, u.weUb + 3712, u.aBcast, u.pScr, u.pScr + 2048, cnt, false);
  } else {
    GemmKRepUb(eo, u.eaUb[sl], weAtt, u.aBcast, u.pScr, cnt, a.de, dep, dep, false);
  }
  set_flag(PIPE_V, PIPE_MTE2, AivEv23(sl));
  int32_t firstD = di[0], diffD = 0;
  for (int32_t k = 1; k < cnt; ++k) { diffD |= (di[k] ^ firstD); }
  bool sameD = (diffD == 0);
  bool allValid = true;
  if (a.N > 4 && sameD && (firstD | (a.N - 1 - firstD)) >= 0) {
    SmallNVecAddSameD(eo, u.pSrcUb, u.pDstUb + firstD * dep, u.beUb, si, cnt, a.N, dep, allValid);
  } else {
    SmallNAddSrcDstFallback(eo, u.pairUb, u.pSrcUb, u.pDstUb, u.beUb, si, di, cnt, a.N, dep, a.N <= 4, false, allValid);
  }
  VecActivateF32(eo, eo, u.tanhScr, static_cast<uint32_t>(cnt * dep), a.act);
  pipe_barrier(PIPE_V);
  AccumTileToPartUb(u.partAggUb, u.redTmp, eo, si, di, cnt, a.N, dep, allValid, sameD, firstD);
  set_flag(PIPE_S, PIPE_MTE2, AivEv01(sl));
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID4);
  CopyUbToGm2DF32(edgeOut + static_cast<int64_t>(r0) * a.de, eo, cnt, a.de, a.de);
  set_flag(PIPE_MTE3, PIPE_V, AivEv01(sl));
}

MESH_INLINE void SmallNVecEdgeLoop(
    const SmallNVecUb& u, const __gm__ int32_t* ei, const __gm__ float* ea, __gm__ float* edgeOut,
    __ubuf__ float* weAtt, int32_t e0, int32_t e1, const MeshArgs& a, int32_t dep, bool fast16) {
  int32_t totalE = e1 - e0;
  int32_t numTiles = (totalE + 31) >> 5;
  if (numTiles <= 0) { return; }
  SyncVMte2();
  SmallNVecPrefetchTile(u, ei, ea, e0, AivMin(totalE, 32), a.E, a.de, 0, false);
  for (int32_t t = 0; t < numTiles; ++t) {
    int32_t sl = t & 1;
    int32_t r0 = e0 + (t << 5);
    int32_t cnt = AivMin(e1 - r0, 32);
    if (t + 1 < numTiles) {
      int32_t rN = e0 + ((t + 1) << 5);
      SmallNVecPrefetchTile(u, ei, ea, rN, AivMin(e1 - rN, 32), a.E, a.de, sl ^ 1, t >= 1);
    }
    if (t >= 2) { wait_flag(PIPE_MTE3, PIPE_V, AivEv01(sl)); }
    wait_flag(PIPE_MTE2, PIPE_V, AivEv23(sl));
    wait_flag(PIPE_MTE2, PIPE_S, AivEv01(sl));
    SmallNVecComputeTile(u, edgeOut, weAtt, sl, r0, cnt, a, dep, fast16);
  }
  int32_t drain = AivMin(numTiles, 2);
  for (int32_t d = 0; d < drain; ++d) {
    int32_t sl = (numTiles - drain + d) & 1;
    wait_flag(PIPE_MTE3, PIPE_V, AivEv01(sl));
    wait_flag(PIPE_V, PIPE_MTE2, AivEv23(sl));
    wait_flag(PIPE_S, PIPE_MTE2, AivEv01(sl));
  }
}

__aicore__ inline void RunSmallNVec(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR nodeOutGm, GM_ADDR edgeOutGm,
    GM_ADDR wsPartGm, const MeshArgs& a) {
  InitVecMask();
  int32_t vid = static_cast<int32_t>(get_block_idx());
  int32_t nAivs = static_cast<int32_t>(get_block_num());
  int32_t dnp = Align8(a.dn);
  int32_t dep = Align8(a.de);
  int32_t sliceF = static_cast<int32_t>(a.pDstOff512) << 7;
  int32_t e0 = AivMin(vid * a.maxChunkN, a.E);
  int32_t e1 = AivMin(e0 + a.maxChunkN, a.E);
  bool fast16 = (a.dn == 16 && a.de == 16);
  SmallNVecUb u = MakeSmallNVecUb();
  __ubuf__ float* weAtt = u.weUb;
  SmallNVecLoadAndPrep(
      u, reinterpret_cast<const __gm__ float*>(nodeGm), reinterpret_cast<const __gm__ float*>(weGm),
      reinterpret_cast<const __gm__ float*>(beGm), reinterpret_cast<const __gm__ float*>(bnGm),
      a, dnp, dep, fast16, weAtt);
  __gm__ float* edgeOut = reinterpret_cast<__gm__ float*>(edgeOutGm);
  const __gm__ int32_t* ei = reinterpret_cast<const __gm__ int32_t*>(eiGm);
  SmallNVecEdgeLoop(u, ei, reinterpret_cast<const __gm__ float*>(eaGm), edgeOut, weAtt, e0, e1, a, dep, fast16);
  __gm__ float* wsPart = reinterpret_cast<__gm__ float*>(wsPartGm);
  SyncVMte3();
  copy_ubuf_to_gm(wsPart + static_cast<int64_t>(vid) * sliceF, u.partAggUb, 0, 1, static_cast<uint16_t>((a.N * dep) >> 3), 0, 0);
  SyncAllAivFfts<4>(nAivs);
  __gm__ float* nodeOut = reinterpret_cast<__gm__ float*>(nodeOutGm);
  const __gm__ float* Wn = reinterpret_cast<const __gm__ float*>(wnGm);
  if (TryFast1PassSmallNNodeMlp(
          nodeOut, Wn, wsPart, sliceF, u.nodeUb, u.bnUb, u.tanhScr,
          vid, nAivs, a.N, a.E, a.dn, a.de, dnp, dep, a.act, a.residual, false)) {
    return;
  }
  SmallNUlpBinnedReduceAndNodeMlp(
      nodeOut, ei, edgeOut, Wn, wsPart, wsPart + static_cast<int64_t>(nAivs) * sliceF, sliceF,
      u.nodeUb, u.bnUb, u.tanhScr, vid, nAivs, e0, e1, vid, -1,
      a.N, a.E, a.dn, a.de, dnp, dep, a.act, a.residual);
  pipe_barrier(PIPE_ALL);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
