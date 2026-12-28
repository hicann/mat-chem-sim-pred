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

struct SmallN2D32Ub {
  __ubuf__ float* nodeUb;
  __ubuf__ float* stageUb;
  __ubuf__ float* wnUb;
  __ubuf__ float* c0TilesUb;
  __ubuf__ float* pSrcUb;
  __ubuf__ float* pDstUb;
  __ubuf__ float* partAggUb;
  __ubuf__ float* prefUb;
  __ubuf__ float* estUb;
  __ubuf__ float* pmUb;
  __ubuf__ float* deltaUb;
  __ubuf__ float* curUb;
  __ubuf__ float* csUb;
  __ubuf__ float* pTileUb;
  __ubuf__ float* statUb;
  __ubuf__ float* pairUb;
  __ubuf__ float* beUb;
  __ubuf__ float* bnUb;
  __ubuf__ int32_t* neg0;
  __ubuf__ int32_t* neg1;
  __ubuf__ int32_t* zeroI;
  __ubuf__ int32_t* sIdxAll;
  __ubuf__ int32_t* dIdxAll;
  __ubuf__ float* tileSumUb;
  __ubuf__ int32_t* siTmp;
  __ubuf__ int32_t* diTmp;
  __ubuf__ float* wTmpUb;
  __ubuf__ float* eoAllUb;
  __ubuf__ float* redTmp;
};

struct SmallN2D32Meta {
  int32_t tCnt[4];
  int32_t tMyOff[4];
  uint8_t tValid[4];
  uint8_t tSameD[4];
  uint8_t tFirstD[4];
};

MESH_INLINE SmallN2D32Ub MakeSmallN2D32Ub() {
  SmallN2D32Ub u{};
  u.nodeUb = reinterpret_cast<__ubuf__ float*>(0x00000);
  u.stageUb = reinterpret_cast<__ubuf__ float*>(0x00400);
  u.wnUb = reinterpret_cast<__ubuf__ float*>(0x08500);
  u.c0TilesUb = reinterpret_cast<__ubuf__ float*>(0x0A600);
  u.pSrcUb = reinterpret_cast<__ubuf__ float*>(0x0B000);
  u.pDstUb = reinterpret_cast<__ubuf__ float*>(0x0B100);
  u.partAggUb = reinterpret_cast<__ubuf__ float*>(0x0B200);
  u.prefUb = reinterpret_cast<__ubuf__ float*>(0x0B300);
  u.estUb = reinterpret_cast<__ubuf__ float*>(0x0B400);
  u.pmUb = reinterpret_cast<__ubuf__ float*>(0x0B500);
  u.deltaUb = reinterpret_cast<__ubuf__ float*>(0x0B600);
  u.curUb = reinterpret_cast<__ubuf__ float*>(0x0B700);
  u.csUb = reinterpret_cast<__ubuf__ float*>(0x0B800);
  u.pTileUb = reinterpret_cast<__ubuf__ float*>(0x0B900);
  u.statUb = reinterpret_cast<__ubuf__ float*>(0x0BA00);
  u.pairUb = reinterpret_cast<__ubuf__ float*>(0x0C000);
  u.beUb = reinterpret_cast<__ubuf__ float*>(0x0C200);
  u.bnUb = reinterpret_cast<__ubuf__ float*>(0x0C300);
  u.neg0 = reinterpret_cast<__ubuf__ int32_t*>(0x0C400);
  u.neg1 = reinterpret_cast<__ubuf__ int32_t*>(0x0C500);
  u.zeroI = reinterpret_cast<__ubuf__ int32_t*>(0x0C600);
  u.sIdxAll = reinterpret_cast<__ubuf__ int32_t*>(0x0C800);
  u.dIdxAll = reinterpret_cast<__ubuf__ int32_t*>(0x0CC00);
  u.tileSumUb = reinterpret_cast<__ubuf__ float*>(0x0D000);
  u.siTmp = reinterpret_cast<__ubuf__ int32_t*>(0x0D400);
  u.diTmp = reinterpret_cast<__ubuf__ int32_t*>(0x0D500);
  u.wTmpUb = reinterpret_cast<__ubuf__ float*>(0x10100);
  u.eoAllUb = reinterpret_cast<__ubuf__ float*>(0x18200);
  u.redTmp = reinterpret_cast<__ubuf__ float*>(0x20200);
  return u;
}

MESH_INLINE void N2D32Pass1AccumTile(
    const SmallN2D32Ub& u, __ubuf__ float* pe, __ubuf__ int32_t* si, __ubuf__ int32_t* di,
    int32_t cid, int32_t t, int32_t myCnt, bool allValid, bool sameD, int32_t firstD) {
  __ubuf__ uint32_t* m0 = reinterpret_cast<__ubuf__ uint32_t*>(u.wTmpUb);
  __ubuf__ uint32_t* m1 = reinterpret_cast<__ubuf__ uint32_t*>(u.wTmpUb + 2048);
  __ubuf__ float* t0 = u.wTmpUb + 4096;
  __ubuf__ float* t1 = u.wTmpUb + 6144;
  __ubuf__ float* accDst = (cid == 0) ? (u.tileSumUb + (t << 6)) : u.partAggUb;
  if (cid == 0) {
    VecZeroF32(accDst, 64u);
    pipe_barrier(PIPE_V);
  }
  if (allValid && sameD) {
    TreeAddRowsToPartUb(accDst + (firstD << 5), pe, u.redTmp, myCnt, 32, false);
  } else if (allValid) {
    SmallNMaskSplitN2(t0, t1, pe, m0, m1, u.neg0, u.neg1, u.zeroI, di, myCnt, 32);
    FusedTreeAddN2Ub32(accDst, t0, t1, myCnt);
  } else {
    AccumTileToPartUb(accDst, u.redTmp, pe, si, di, myCnt, 2, 32, false, false, 0);
  }
  if (cid == 0) {
    VecAddF32(u.partAggUb, u.partAggUb, accDst, 64u);
    pipe_barrier(PIPE_V);
  }
}

MESH_INLINE void N2D32Pass1ComputeTile(
    const SmallN2D32Ub& u, SmallN2D32Meta& m, __gm__ float* edgeOut,
    int32_t cid, int32_t t, int32_t sl2, int32_t r0, int32_t myOff, int32_t myCnt) {
  __ubuf__ float* pe = u.eoAllUb + (t << 11);
  __ubuf__ int32_t* si = u.sIdxAll + (t << 6);
  __ubuf__ int32_t* di = u.dIdxAll + (t << 6);
  wait_flag(PIPE_MTE2, PIPE_V, AivEv67(sl2));
  wait_flag(PIPE_MTE2, PIPE_V, AivEv01(sl2));
  __ubuf__ uint32_t* m0 = reinterpret_cast<__ubuf__ uint32_t*>(u.wTmpUb);
  __ubuf__ uint32_t* m1 = reinterpret_cast<__ubuf__ uint32_t*>(u.wTmpUb + 2048);
  __ubuf__ float* t0 = u.wTmpUb + 4096;
  __ubuf__ float* t1 = u.wTmpUb + 6144;
  bool allValid = false, sameD = false;
  int32_t firstD = 0;
  SmallNCheckTileIdxVec(t1, t1 + 64, u.statUb, si, di, myCnt, 1.0f, allValid, sameD, firstD);
  m.tCnt[t] = myCnt; m.tMyOff[t] = myOff;
  m.tValid[t] = allValid ? 1u : 0u; m.tSameD[t] = sameD ? 1u : 0u; m.tFirstD[t] = static_cast<uint8_t>(firstD & 1);
  uint32_t pairAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(u.pairUb));
  if (allValid && sameD) {
    SmallNApplyPairN2SameD(pe, u.pairUb, m0, m1, t0, t1, u.neg0, u.neg1, u.zeroI, si, myCnt, 32, firstD);
  } else if (allValid && ((myCnt & 7) == 0)) {
    SmallNApplyPairGatherB(pe, pairAddr, t0, t1, si, di, myCnt, 2, 32, false);
  } else {
    bool dummyValid = allValid;
    SmallNAddSrcDstFallback(pe, u.pairUb, u.pSrcUb, u.pDstUb, u.beUb, si, di, myCnt, 2, 32, true, allValid, dummyValid);
  }
  VecReluF32(pe, pe, static_cast<uint32_t>(myCnt << 5));
  pipe_barrier(PIPE_V);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID6);
  copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(r0 + myOff) << 5), pe, 0, 1, static_cast<uint16_t>(myCnt << 2), 0, 0);
  N2D32Pass1AccumTile(u, pe, si, di, cid, t, myCnt, allValid, sameD, firstD);
}

MESH_INLINE void N2D32RunPass1(
    const SmallN2D32Ub& u, SmallN2D32Meta& m, const __gm__ int32_t* ei,
    const __gm__ float* myRing, __gm__ float* edgeOut,
    int32_t cid, int32_t sub, int32_t eAic0, int32_t eAic1, int32_t numTiles, int32_t E) {
  for (int32_t t = 0; t < numTiles; ++t) {
    int32_t sl2 = t & 1, nsl = sl2 ^ 1;
    int32_t r0 = eAic0 + (t << 7);
    int32_t myOff = 0, myCnt = 0;
    SmallNCalcHalfSlice(AivMin(eAic1 - r0, 128), sub, myOff, myCnt);
    wait_flag_dev(t);
    __ubuf__ float* pe = u.eoAllUb + (t << 11);
    if (myCnt > 0) {
      copy_gm_to_ubuf(pe, const_cast<__gm__ float*>(myRing + static_cast<int64_t>(t) * 4096 + (myOff << 5)),
                      0, 1, static_cast<uint16_t>(myCnt << 2), 0, 0);
      set_flag(PIPE_MTE2, PIPE_V, AivEv01(sl2));
    }
    ffts_cross_core_sync(PIPE_MTE2, AscendC::GetffstMsg(0x2, 4 + t));
    if (t + 1 < numTiles) {
      int32_t rN = eAic0 + ((t + 1) << 7);
      int32_t myOffN = 0, myCntN = 0;
      SmallNCalcHalfSlice(AivMin(eAic1 - rN, 128), sub, myOffN, myCntN);
      if (myCntN > 0) {
        CopyGmToUb1DI32(u.sIdxAll + ((t + 1) << 6), ei + rN + myOffN, myCntN);
        CopyGmToUb1DI32(u.dIdxAll + ((t + 1) << 6), ei + E + rN + myOffN, myCntN);
        set_flag(PIPE_MTE2, PIPE_V, AivEv67(nsl));
      }
    }
    if (myCnt > 0) {
      N2D32Pass1ComputeTile(u, m, edgeOut, cid, t, sl2, r0, myOff, myCnt);
    } else if (cid == 0) {
      VecZeroF32(u.tileSumUb + (t << 6), 64u);
      pipe_barrier(PIPE_V);
    }
  }
}

MESH_INLINE void N2D32InitWave0(
    const SmallN2D32Ub& u, GM_ADDR nodeGm, const __gm__ int32_t* ei,
    GM_ADDR weGm, GM_ADDR beGm, GM_ADDR wnGm, GM_ADDR bnGm,
    int32_t vid, int32_t sub, int32_t eAic0, int32_t eAic1, int32_t numTiles, int32_t E) {
  VecZeroF32(u.partAggUb, 64u);
  VecZeroF32(u.prefUb, 64u);
  VecZeroF32(u.deltaUb, 64u);
  pipe_barrier(PIPE_V);
  SyncVMte2();
  copy_gm_to_ubuf(u.nodeUb, reinterpret_cast<__gm__ float*>(nodeGm), 0, 1, 8, 0, 0);
  copy_gm_to_ubuf(u.wTmpUb, reinterpret_cast<__gm__ float*>(weGm), 0, 1, 256, 0, 0);
  if (vid == 0) { copy_gm_to_ubuf(u.wnUb, reinterpret_cast<__gm__ float*>(wnGm), 0, 1, 256, 0, 0); }
  copy_gm_to_ubuf(u.beUb, reinterpret_cast<__gm__ float*>(beGm), 0, 1, 4, 0, 0);
  copy_gm_to_ubuf(u.bnUb, reinterpret_cast<__gm__ float*>(bnGm), 0, 1, 4, 0, 0);
  if (numTiles > 0) {
    int32_t myOff0 = 0, myCnt0 = 0;
    SmallNCalcHalfSlice(AivMin(eAic1 - eAic0, 128), sub, myOff0, myCnt0);
    if (myCnt0 > 0) {
      CopyGmToUb1DI32(u.sIdxAll, ei + eAic0 + myOff0, myCnt0);
      CopyGmToUb1DI32(u.dIdxAll, ei + E + eAic0 + myOff0, myCnt0);
      set_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);
    }
  }
  SyncMte2V();
  Gemm32x32KPacked(u.pSrcUb, u.nodeUb, u.wTmpUb, u.stageUb, u.redTmp, 2, false);
  Gemm32x32KPacked(u.pDstUb, u.nodeUb, u.wTmpUb + 1024, u.stageUb, u.redTmp, 2, false);
  VecAddBiasRowsF32(u.pDstUb, u.beUb, 2, 32);
  pipe_barrier(PIPE_V);
  SmallNBuildPairUb(u.pairUb, u.pSrcUb, u.pDstUb, 2, 32);
  SyncVMte2();
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
