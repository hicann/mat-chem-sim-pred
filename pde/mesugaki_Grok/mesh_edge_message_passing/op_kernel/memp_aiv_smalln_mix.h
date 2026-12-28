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

struct SmallNMixUb {
  __ubuf__ float* nodeUb;
  __ubuf__ float* pSrcUb;
  __ubuf__ float* pDstUb;
  __ubuf__ float* partAggUb;
  __ubuf__ float* wTmpUb;
  __ubuf__ float* peUb[2];
  __ubuf__ float* redTmp;
  __ubuf__ float* pairUb;
  __ubuf__ int32_t* sIdx[2];
  __ubuf__ int32_t* dIdx[2];
  __ubuf__ float* beUb;
  __ubuf__ float* bnUb;
  __ubuf__ int32_t* neg0;
  __ubuf__ int32_t* neg1;
  __ubuf__ int32_t* zeroI;
  __ubuf__ uint32_t* offUb;
  __ubuf__ float* tanhScr;
};

MESH_INLINE SmallNMixUb MakeSmallNMixUb() {
  SmallNMixUb u{};
  u.nodeUb = reinterpret_cast<__ubuf__ float*>(0x00000);
  u.pSrcUb = reinterpret_cast<__ubuf__ float*>(0x04000);
  u.pDstUb = reinterpret_cast<__ubuf__ float*>(0x08000);
  u.partAggUb = reinterpret_cast<__ubuf__ float*>(0x0C000);
  u.wTmpUb = reinterpret_cast<__ubuf__ float*>(0x10100);
  u.peUb[0] = reinterpret_cast<__ubuf__ float*>(0x18200);
  u.peUb[1] = reinterpret_cast<__ubuf__ float*>(0x1C200);
  u.redTmp = reinterpret_cast<__ubuf__ float*>(0x20200);
  u.pairUb = reinterpret_cast<__ubuf__ float*>(0x24200);
  u.sIdx[0] = reinterpret_cast<__ubuf__ int32_t*>(0x24A00);
  u.sIdx[1] = reinterpret_cast<__ubuf__ int32_t*>(0x24B00);
  u.dIdx[0] = reinterpret_cast<__ubuf__ int32_t*>(0x24C00);
  u.dIdx[1] = reinterpret_cast<__ubuf__ int32_t*>(0x24D00);
  u.beUb = reinterpret_cast<__ubuf__ float*>(0x24E00);
  u.bnUb = reinterpret_cast<__ubuf__ float*>(0x24F00);
  u.neg0 = reinterpret_cast<__ubuf__ int32_t*>(0x25000);
  u.neg1 = reinterpret_cast<__ubuf__ int32_t*>(0x25100);
  u.zeroI = reinterpret_cast<__ubuf__ int32_t*>(0x25200);
  u.offUb = reinterpret_cast<__ubuf__ uint32_t*>(0x25400);
  u.tanhScr = reinterpret_cast<__ubuf__ float*>(0x26000);
  return u;
}

MESH_INLINE void SmallNMixPrepProj(
    const SmallNMixUb& u, const MeshArgs& a, int32_t dnp, int32_t dep, bool usePair, bool wnIsAligned, bool weIsAligned) {
  if (!wnIsAligned || !weIsAligned) { BuildGatherPhaseTableFromIota(u.offUb); }
  if (!wnIsAligned) { UnpackWeightsUb(u.nodeUb, u.pSrcUb, u.offUb, a.N, a.dn, dnp); }
  if (!weIsAligned) { UnpackWeightsUb(u.wTmpUb, u.peUb[0], u.offUb, 2 * a.dn, a.de, dep); }
  if (a.dn == 32 && a.de == 32 && a.N <= 4) {
    Gemm32x32KPacked(u.pSrcUb, u.nodeUb, u.wTmpUb, u.peUb[0], u.peUb[1], a.N, false);
    Gemm32x32KPacked(u.pDstUb, u.nodeUb, u.wTmpUb + 1024, u.peUb[0], u.peUb[1], a.N, false);
  } else {
    Vmla4AccGenUb(u.pSrcUb, u.nodeUb, u.wTmpUb, u.peUb[0], u.redTmp, u.redTmp + 1024, u.redTmp + 2048, a.N, a.dn, dnp, dep, false);
    Vmla4AccGenUb(u.pDstUb, u.nodeUb, u.wTmpUb + a.dn * dep, u.peUb[0], u.redTmp, u.redTmp + 1024, u.redTmp + 2048, a.N, a.dn, dnp, dep, false);
  }
  VecAddBiasRowsF32(u.pDstUb, u.beUb, a.N, dep);
  pipe_barrier(PIPE_V);
  if (usePair) { SmallNBuildPairUb(u.pairUb, u.pSrcUb, u.pDstUb, a.N, dep); }
  SyncVMte2();
}

MESH_INLINE void SmallNMixInitAndPrep(
    const SmallNMixUb& u, const __gm__ float* node, const __gm__ int32_t* ei,
    const __gm__ float* We, const __gm__ float* be, const __gm__ float* bn,
    const MeshArgs& a, int32_t sub, int32_t eAic0, int32_t eAic1, int32_t numTiles,
    int32_t dnp, int32_t dep, bool usePair) {
  bool weIsAligned = ((a.de & 7) == 0);
  bool wnIsAligned = ((a.dn & 7) == 0);
  VecZeroF32(u.beUb, 64u);
  VecZeroF32(u.bnUb, 64u);
  VecZeroF32(u.partAggUb, static_cast<uint32_t>(a.N * dep));
  pipe_barrier(PIPE_V);
  SyncVMte2();
  CopyGmToUb1DF32(wnIsAligned ? u.nodeUb : u.pSrcUb, node, a.N * a.dn);
  CopyGmToUb1DF32(u.beUb, be, a.de);
  CopyGmToUb1DF32(u.bnUb, bn, a.dn);
  CopyGmToUb1DF32(weIsAligned ? u.wTmpUb : u.peUb[0], We, 2 * a.dn * a.de);
  if (!wnIsAligned || !weIsAligned) { CopyGmToUb1DI32(reinterpret_cast<__ubuf__ int32_t*>(u.offUb), g_iota64, 64); }
  if (numTiles > 0) {
    int32_t myOff0 = 0, myCnt0 = 0;
    SmallNCalcHalfSlice(AivMin(eAic1 - eAic0, 128), sub, myOff0, myCnt0);
    if (myCnt0 > 0) {
      CopyGmToUb1DI32(u.sIdx[0], ei + eAic0 + myOff0, myCnt0);
      CopyGmToUb1DI32(u.dIdx[0], ei + a.E + eAic0 + myOff0, myCnt0);
      set_flag(PIPE_MTE2, PIPE_S, EVENT_ID4);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    }
  }
  SyncMte2V();
  SmallNMixPrepProj(u, a, dnp, dep, usePair, wnIsAligned, weIsAligned);
}

MESH_INLINE void SmallNMixComputeTile(
    const SmallNMixUb& u, __gm__ float* edgeOut, int32_t sl2, int32_t myStart, int32_t myCnt,
    const MeshArgs& a, int32_t dep, bool usePair, bool eoAligned) {
  __ubuf__ float* pe = u.peUb[sl2];
  __ubuf__ int32_t* si = u.sIdx[sl2];
  __ubuf__ int32_t* di = u.dIdx[sl2];
  wait_flag(PIPE_MTE2, PIPE_S, AivEv45(sl2));
  wait_flag(PIPE_MTE2, PIPE_V, AivEv67(sl2));
  wait_flag(PIPE_MTE2, PIPE_V, AivEv01(sl2));
  bool allValid = false, sameD = false;
  int32_t firstD = 0;
  SmallNScanTileValid(si, di, myCnt, a.N, allValid, sameD, firstD);
  __ubuf__ uint32_t* m0 = reinterpret_cast<__ubuf__ uint32_t*>(u.wTmpUb);
  __ubuf__ uint32_t* m1 = reinterpret_cast<__ubuf__ uint32_t*>(u.wTmpUb + 2048);
  __ubuf__ float* t0 = u.wTmpUb + 4096;
  __ubuf__ float* t1 = u.wTmpUb + 6144;
  uint32_t pairAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(u.pairUb));
  if (allValid && usePair && a.N == 2 && sameD && (myCnt * dep <= 2048)) {
    SmallNApplyPairN2SameD(pe, u.pairUb, m0, m1, t0, t1, u.neg0, u.neg1, u.zeroI, si, myCnt, dep, firstD);
  } else if (allValid && usePair && ((myCnt & 7) == 0) && (dep == 32 || dep == 16)) {
    SmallNApplyPairGatherB(pe, pairAddr, t0, t1, si, di, myCnt, a.N, dep, true);
  } else {
    bool dummyValid = allValid;
    SmallNAddSrcDstFallback(pe, u.pairUb, u.pSrcUb, u.pDstUb, u.beUb, si, di, myCnt, a.N, dep, usePair, allValid, dummyValid);
  }
  VecActivateF32(pe, pe, u.tanhScr, static_cast<uint32_t>(myCnt * dep), a.act);
  pipe_barrier(PIPE_V);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
  if (eoAligned) {
    copy_ubuf_to_gm(edgeOut + static_cast<int64_t>(myStart) * a.de, pe, 0, 1, static_cast<uint16_t>((myCnt * a.de) >> 3), 0, 0);
  } else {
    CopyUbToGm2DF32(edgeOut + static_cast<int64_t>(myStart) * a.de, pe, myCnt, a.de, a.de);
  }
  set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl2));
  if (allValid && sameD) {
    TreeAddRowsToPartUb(u.partAggUb + firstD * dep, pe, u.redTmp, myCnt, dep, false);
  } else if (allValid && a.N == 2 && (myCnt * dep <= 2048)) {
    SmallNMaskSplitN2(t0, t1, pe, m0, m1, u.neg0, u.neg1, u.zeroI, di, myCnt, dep);
    TreeAddRowsToPartUb(u.partAggUb, t0, u.redTmp, myCnt, dep, false);
    TreeAddRowsToPartUb(u.partAggUb + dep, t1, u.redTmp, myCnt, dep, false);
  } else {
    AccumTileToPartUb(u.partAggUb, u.redTmp, pe, si, di, myCnt, a.N, dep, allValid, sameD, firstD);
  }
}

MESH_INLINE void SmallNMixPrefetchNextIdx(
    const SmallNMixUb& u, const __gm__ int32_t* ei, int32_t eAic0, int32_t eAic1,
    int32_t t, int32_t sub, int32_t E, int32_t nsl) {
  int32_t rN = eAic0 + ((t + 1) << 7);
  int32_t myOffN = 0, myCntN = 0;
  SmallNCalcHalfSlice(AivMin(eAic1 - rN, 128), sub, myOffN, myCntN);
  if (t >= 1) {
    wait_flag(PIPE_S, PIPE_MTE2, AivEv45(nsl));
    wait_flag(PIPE_V, PIPE_MTE2, AivEv67(nsl));
  }
  if (myCntN > 0) {
    CopyGmToUb1DI32(u.sIdx[nsl], ei + rN + myOffN, myCntN);
    CopyGmToUb1DI32(u.dIdx[nsl], ei + E + rN + myOffN, myCntN);
    set_flag(PIPE_MTE2, PIPE_S, AivEv45(nsl));
    set_flag(PIPE_MTE2, PIPE_V, AivEv67(nsl));
  }
}

MESH_INLINE void SmallNMixRingLoop(
    const SmallNMixUb& u, const __gm__ int32_t* ei, const __gm__ float* myRing, __gm__ float* edgeOut,
    int32_t sub, int32_t eAic0, int32_t eAic1, int32_t numTiles,
    const MeshArgs& a, int32_t dep, int32_t ringSlotF, bool usePair, bool eoAligned) {
  for (int32_t t = 0; t < numTiles; ++t) {
    int32_t sl2 = t & 1, sl4 = t & 3;
    int32_t r0 = eAic0 + (t << 7);
    int32_t myOff = 0, myCnt = 0;
    SmallNCalcHalfSlice(AivMin(eAic1 - r0, 128), sub, myOff, myCnt);
    wait_flag_dev(sl4);
    if (t >= 2) {
      wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl2));
      wait_flag(PIPE_V, PIPE_MTE2, AivEv23(sl2));
    }
    if (myCnt > 0) {
      copy_gm_to_ubuf(u.peUb[sl2], const_cast<__gm__ float*>(myRing + static_cast<int64_t>(sl4) * ringSlotF + myOff * dep),
                      0, 1, static_cast<uint16_t>((myCnt * dep) >> 3), 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, AivEv01(sl2));
    }
    ffts_cross_core_sync(PIPE_MTE2, AscendC::GetffstMsg(0x2, 4 + sl4));
    if (t + 1 < numTiles) {
      SmallNMixPrefetchNextIdx(u, ei, eAic0, eAic1, t, sub, a.E, sl2 ^ 1);
    }
    if (myCnt > 0) {
      SmallNMixComputeTile(u, edgeOut, sl2, r0 + myOff, myCnt, a, dep, usePair, eoAligned);
    } else {
      set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl2));
    }
    set_flag(PIPE_V, PIPE_MTE2, AivEv23(sl2));
    set_flag(PIPE_S, PIPE_MTE2, AivEv45(sl2));
    set_flag(PIPE_V, PIPE_MTE2, AivEv67(sl2));
  }
  int32_t drain = AivMin(numTiles, 2);
  for (int32_t d = 0; d < drain; ++d) {
    int32_t sl2 = (numTiles - drain + d) & 1;
    wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl2));
    wait_flag(PIPE_V, PIPE_MTE2, AivEv23(sl2));
    wait_flag(PIPE_S, PIPE_MTE2, AivEv45(sl2));
    wait_flag(PIPE_V, PIPE_MTE2, AivEv67(sl2));
  }
}

MESH_INLINE void SmallNMixFinishStage2(
    const SmallNMixUb& u, const __gm__ int32_t* ei, __gm__ float* edgeOut, const __gm__ float* Wn,
    __gm__ float* nodeOut, __gm__ float* wsPart, __gm__ int32_t* wsStatus, int32_t sliceF,
    int32_t cid, int32_t sub, int32_t vid, int32_t nAivs, int32_t eAic0, int32_t eAic1,
    const MeshArgs& a, int32_t dnp, int32_t dep) {
  bool needPostCert = (a.E > 4096) || (a.E > 512 * a.N);
  if (needPostCert) {
    __ubuf__ int32_t* stUb = reinterpret_cast<__ubuf__ int32_t*>(0x04000);
    if (vid == 0) {
      bool ok = TryFast1PassSmallNNodeMlp(
          nodeOut, Wn, wsPart, sliceF, u.nodeUb, u.bnUb, u.tanhScr,
          0, nAivs, a.N, a.E, a.dn, a.de, dnp, dep, a.act, a.residual, true);
      stUb[0] = ok ? 1 : 0; stUb[1] = 0; stUb[2] = 0; stUb[3] = 0;
      stUb[4] = 0; stUb[5] = 0; stUb[6] = 0; stUb[7] = 0;
      SyncSMte3();
      copy_ubuf_to_gm(wsStatus, stUb, 0, 1, 1, 0, 0);
    }
    SyncAllAivFfts<9>(nAivs);
    copy_gm_to_ubuf(stUb, wsStatus, 0, 1, 1, 0, 0);
    SyncMte2S();
    if (stUb[0] != 0) {
      return;
    }
  } else if (TryFast1PassSmallNNodeMlp(
                 nodeOut, Wn, wsPart, sliceF, u.nodeUb, u.bnUb, u.tanhScr,
                 vid, nAivs, a.N, a.E, a.dn, a.de, dnp, dep, a.act, a.residual, false)) {
    return;
  }
  int32_t halfLen = ((eAic1 - eAic0) >> 1) & ~7;
  int32_t midE = eAic0 + halfLen;
  int32_t myE0 = (sub == 0) ? eAic0 : midE;
  int32_t myE1 = (sub == 0) ? midE : eAic1;
  int32_t halfIdx = (sub == 1 && halfLen > 0) ? (cid * 2) : -1;
  SmallNUlpBinnedReduceAndNodeMlp(
      nodeOut, ei, edgeOut, Wn, wsPart, wsPart + static_cast<int64_t>(nAivs) * sliceF, sliceF,
      u.nodeUb, u.bnUb, u.tanhScr, vid, nAivs, myE0, myE1, cid * 2, halfIdx,
      a.N, a.E, a.dn, a.de, dnp, dep, a.act, a.residual);
  pipe_barrier(PIPE_ALL);
}

__aicore__ inline void RunSmallNMixAiv(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR nodeOutGm, GM_ADDR edgeOutGm,
    GM_ADDR wsPartGm, GM_ADDR wsRingGm, GM_ADDR wsStatusGm, const MeshArgs& a) {
#if !defined(ASCENDC_CPU_DEBUG)
  AscendC::ICachePreLoad(5);
#endif
  InitVecMask();
  int32_t cid = static_cast<int32_t>(get_block_idx());
  int32_t sub = static_cast<int32_t>(get_subblockid());
  int32_t vid = cid * 2 + sub;
  int32_t nAivs = static_cast<int32_t>(get_block_num()) * 2;
  int32_t dnp = Align8(a.dn), dep = Align8(a.de);
  int32_t sliceF = static_cast<int32_t>(a.pDstOff512) << 7;
  int32_t ringSlotF = 128 * dep;
  const __gm__ float* myRing = reinterpret_cast<const __gm__ float*>(wsRingGm) + static_cast<int64_t>(cid) * (4 * ringSlotF);
  int32_t eAic0 = 0, eAic1 = 0;
  if (a.maxChunkN > 0) {
    eAic0 = AivMin(cid * a.maxChunkN, a.E);
    eAic1 = AivMin(eAic0 + a.maxChunkN, a.E);
  } else {
    PartitionRange(cid, a.eBase, a.eRem, eAic0, eAic1);
  }
  int32_t numTiles = (eAic1 > eAic0) ? ((eAic1 - eAic0 + 127) >> 7) : 0;
  bool usePair = (a.N <= 4) && (a.N * a.N * dep <= 512);
  __gm__ float* edgeOut = reinterpret_cast<__gm__ float*>(edgeOutGm);
  bool eoAligned = ((a.de & 7) == 0) && ((reinterpret_cast<uint64_t>(edgeOut) & 31ULL) == 0ULL);
  const __gm__ int32_t* ei = reinterpret_cast<const __gm__ int32_t*>(eiGm);
  SmallNMixUb u = MakeSmallNMixUb();
  SmallNMixInitAndPrep(
      u, reinterpret_cast<const __gm__ float*>(nodeGm), ei,
      reinterpret_cast<const __gm__ float*>(weGm), reinterpret_cast<const __gm__ float*>(beGm),
      reinterpret_cast<const __gm__ float*>(bnGm), a, sub, eAic0, eAic1, numTiles, dnp, dep, usePair);
  SmallNMixRingLoop(u, ei, myRing, edgeOut, sub, eAic0, eAic1, numTiles, a, dep, ringSlotF, usePair, eoAligned);
  __gm__ float* wsPart = reinterpret_cast<__gm__ float*>(wsPartGm);
  SyncVMte3();
  copy_ubuf_to_gm(wsPart + static_cast<int64_t>(vid) * sliceF, u.partAggUb, 0, 1, static_cast<uint16_t>((a.N * dep) >> 3), 0, 0);
  SyncAllAivFfts<8>(nAivs);
  SmallNMixFinishStage2(
      u, ei, edgeOut, reinterpret_cast<const __gm__ float*>(wnGm),
      reinterpret_cast<__gm__ float*>(nodeOutGm), wsPart, reinterpret_cast<__gm__ int32_t*>(wsStatusGm),
      sliceF, cid, sub, vid, nAivs, eAic0, eAic1, a, dnp, dep);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
