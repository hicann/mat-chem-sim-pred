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

#include "memp_aiv_smalln_n2d32_p1.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE void N2D32Pass2BigJump(
    const SmallN2D32Ub& u, const __gm__ int32_t* ei, const __gm__ float* edgeOut,
    int32_t eAic0, int32_t eAic1, int32_t E) {
  __ubuf__ float* t0 = u.wTmpUb + 4096;
  VecCopyF32(u.curUb, u.prefUb, 64u);
  pipe_barrier(PIPE_V);
  for (int32_t e = eAic0; e < eAic1; e += 64) {
    int32_t cnt = AivMin(eAic1 - e, 64);
    SyncVMte2();
    copy_gm_to_ubuf(t0, const_cast<__gm__ float*>(edgeOut + (static_cast<int64_t>(e) << 5)), 0, 1, static_cast<uint16_t>(cnt << 2), 0, 0);
    CopyGmToUb1DI32(u.siTmp, ei + e, cnt);
    CopyGmToUb1DI32(u.diTmp, ei + E + e, cnt);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    SetLaneMask(32u);
    for (int32_t j = 0; j < cnt; ++j) {
      int32_t sq = u.siTmp[j], dq = u.diTmp[j];
      if ((sq | dq | (1 - sq) | (1 - dq)) >= 0) {
        vadd(u.curUb + (dq << 5), u.curUb + (dq << 5), t0 + (j << 5), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      }
    }
    SetFullMask();
  }
  vsub(u.deltaUb, u.curUb, u.prefUb, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}

MESH_INLINE bool N2D32PrepareTilePm(
    const SmallN2D32Ub& u, const SmallN2D32Meta& m, __ubuf__ float* eo,
    int32_t cid, int32_t sub, int32_t t, int32_t cnt, float invETot) {
  if (cid != 0) {
    float midEdge = static_cast<float>((t << 7) + m.tMyOff[t]) + 0.5f * static_cast<float>(cnt);
    vmuls(u.pmUb, u.estUb, midEdge * invETot, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(u.pmUb, u.prefUb, u.pmUb, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    return false;
  }
  int32_t kTile = t * 2 + sub;
  __ubuf__ float* mySum = u.c0TilesUb + ((sub << 2) + t) * 64;
  VecZeroF32(u.pTileUb, 64u);
  pipe_barrier(PIPE_V);
  for (int32_t j = 0; j < kTile; ++j) {
    vadd(u.pTileUb, u.pTileUb, u.c0TilesUb + (((j & 1) << 2) + (j >> 1)) * 64, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  bool tileSeq = false;
  if (kTile == 0) {
    uint8_t rEo = static_cast<uint8_t>(Align64(cnt << 5) >> 6);
    vcmax(u.statUb, eo, rEo, 1, 1, 8, Order_t::ONLY_VALUE);
    vcmax(u.statUb + 64, mySum, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    pipe_barrier(PIPE_V);
    if (rEo > 1) {
      SetLaneMask(static_cast<uint32_t>(rEo));
      vcmax(u.statUb, u.statUb, 1, 1, 1, 8, Order_t::ONLY_VALUE);
      SetFullMask();
    }
    SyncVS();
    tileSeq = (u.statUb[0] > 0.25f * u.statUb[64]);
  } else {
    vcmax(u.statUb, u.pTileUb, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    vcmax(u.statUb + 64, mySum, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    SyncVS();
    tileSeq = (u.statUb[64] > 2.0f * u.statUb[0]);
  }
  if (!tileSeq) {
    vmuls(u.pmUb, mySum, 0.5f, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadd(u.pmUb, u.pTileUb, u.pmUb, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  }
  return tileSeq;
}

MESH_INLINE void N2D32QuantSeqOrInvalid(
    const SmallN2D32Ub& u, __ubuf__ float* eo, __ubuf__ int32_t* si, __ubuf__ int32_t* di,
    int32_t cnt, bool validTile, bool tileSeq) {
  __ubuf__ float* t0 = u.wTmpUb + 4096;
  if (tileSeq) {
    VecCopyF32(u.curUb, u.pTileUb, 64u);
    pipe_barrier(PIPE_V);
    SetLaneMask(32u);
    for (int32_t j = 0; j < cnt; ++j) {
      int32_t sq = si[j], dq = di[j];
      if (validTile || (sq | dq | (1 - sq) | (1 - dq)) >= 0) {
        vadd(u.curUb + (dq << 5), u.curUb + (dq << 5), eo + (j << 5), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      }
    }
    SetFullMask();
    vsub(u.csUb, u.curUb, u.pTileUb, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(u.deltaUb, u.deltaUb, u.csUb, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    return;
  }
  SetLaneMask(32u);
  for (int32_t j = 0; j < cnt; ++j) {
    int32_t sq = si[j], dq = di[j];
    if ((sq | dq | (1 - sq) | (1 - dq)) >= 0) {
      vadd(t0, eo + (j << 5), u.pmUb + (dq << 5), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      vsub(t0, t0, u.pmUb + (dq << 5), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
      vadd(u.deltaUb + (dq << 5), u.deltaUb + (dq << 5), t0, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    }
  }
  SetFullMask();
}

MESH_INLINE void N2D32Pass2QuantTile(
    const SmallN2D32Ub& u, const SmallN2D32Meta& m, int32_t t, int32_t cnt, bool tileSeq) {
  __ubuf__ float* eo = u.eoAllUb + (t << 11);
  __ubuf__ int32_t* si = u.sIdxAll + (t << 6);
  __ubuf__ int32_t* di = u.dIdxAll + (t << 6);
  if (tileSeq || !m.tValid[t]) {
    N2D32QuantSeqOrInvalid(u, eo, si, di, cnt, m.tValid[t] != 0u, tileSeq);
    return;
  }
  __ubuf__ uint32_t* m0 = reinterpret_cast<__ubuf__ uint32_t*>(u.wTmpUb);
  __ubuf__ uint32_t* m1 = reinterpret_cast<__ubuf__ uint32_t*>(u.wTmpUb + 2048);
  __ubuf__ float* t0 = u.wTmpUb + 4096;
  __ubuf__ float* t1 = u.wTmpUb + 6144;
  if (m.tSameD[t]) {
    int32_t firstD = static_cast<int32_t>(m.tFirstD[t]);
    SetLaneMask(32u);
    vadd(t0, eo, u.pmUb + (firstD << 5), static_cast<uint8_t>(cnt), 1, 1, 1, 4, 4, 0); pipe_barrier(PIPE_V);
    vsub(t0, t0, u.pmUb + (firstD << 5), static_cast<uint8_t>(cnt), 1, 1, 1, 4, 4, 0);
    SetFullMask(); pipe_barrier(PIPE_V);
    TreeAddRowsToPartUb(u.deltaUb + (firstD << 5), t0, t1, cnt, 32, false);
    return;
  }
  SmallNMaskSplitN2(t0, t1, eo, m0, m1, u.neg0, u.neg1, u.zeroI, di, cnt, 32);
  SetLaneMask(32u);
  vadd(t0, t0, u.pmUb, static_cast<uint8_t>(cnt), 1, 1, 1, 4, 4, 0);
  vadd(t1, t1, u.pmUb + 32, static_cast<uint8_t>(cnt), 1, 1, 1, 4, 4, 0); pipe_barrier(PIPE_V);
  vsub(t0, t0, u.pmUb, static_cast<uint8_t>(cnt), 1, 1, 1, 4, 4, 0);
  vsub(t1, t1, u.pmUb + 32, static_cast<uint8_t>(cnt), 1, 1, 1, 4, 4, 0);
  SetFullMask(); pipe_barrier(PIPE_V);
  FusedTreeAddN2Ub32(u.deltaUb, t0, t1, cnt);
}

MESH_INLINE void N2D32FinishVid0(
    const SmallN2D32Ub& u, __gm__ float* nodeOut, __gm__ float* wsPart2, int32_t nAivs, int32_t residual) {
  SyncVMte2();
  copy_gm_to_ubuf(u.stageUb, wsPart2, 0, 1, static_cast<uint16_t>(nAivs << 3), 0, 0);
  SyncMte2V();
  VecZeroF32(u.curUb, 64u);
  pipe_barrier(PIPE_V);
  for (int32_t p = 0; p < nAivs; ++p) {
    vadd(u.curUb, u.curUb, u.stageUb + (p << 6), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  Gemm32x32KPacked(u.pSrcUb, u.nodeUb, u.wnUb, u.stageUb + 4096, u.redTmp, 2, false);
  Gemm32x32KPacked(u.pSrcUb, u.curUb, u.wnUb + 1024, u.stageUb + 4096, u.redTmp, 2, true);
  VecAddBiasRowsF32(u.pSrcUb, u.bnUb, 2, 32);
  pipe_barrier(PIPE_V);
  VecReluF32(u.pSrcUb, u.pSrcUb, 64u);
  pipe_barrier(PIPE_V);
  if (residual) {
    vadd(u.pSrcUb, u.pSrcUb, u.nodeUb, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  SyncVMte3();
  copy_ubuf_to_gm(nodeOut, u.pSrcUb, 0, 1, 8, 0, 0);
  pipe_barrier(PIPE_ALL);
}

MESH_INLINE void N2D32RunPass2AndFinish(
    const SmallN2D32Ub& u, const SmallN2D32Meta& m, const __gm__ int32_t* ei,
    __gm__ float* edgeOut, __gm__ float* nodeOut, __gm__ float* wsPart, __gm__ float* wsPart2,
    __gm__ float* wsStatusF, int32_t cid, int32_t sub, int32_t vid, int32_t nAivs,
    int32_t eAic0, int32_t eAic1, int32_t numTiles, int32_t E, int32_t residual) {
  int32_t nLoad = AivMin(cid * 2 + 2, nAivs);
  SyncVMte2();
  copy_gm_to_ubuf(u.stageUb, wsPart, 0, 1, static_cast<uint16_t>(nLoad << 3), 0, 0);
  if (cid == 0 && numTiles > 0) { copy_gm_to_ubuf(u.c0TilesUb, wsStatusF, 0, 1, 64, 0, 0); }
  SyncMte2V();
  int32_t prefCnt = cid * 2;
  VecCopyF32(u.estUb, u.stageUb + (prefCnt << 6), 64u);
  pipe_barrier(PIPE_V);
  if (prefCnt + 1 < nLoad) {
    vadd(u.estUb, u.estUb, u.stageUb + ((prefCnt + 1) << 6), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  if (prefCnt > 0) {
    Fast1PassTreeSum(u.stageUb, prefCnt, 64);
    VecCopyF32(u.prefUb, u.stageUb, 64u);
    pipe_barrier(PIPE_V);
  }
  vcmax(u.statUb, u.prefUb, 1, 1, 1, 8, Order_t::ONLY_VALUE);
  vcmax(u.statUb + 64, u.estUb, 1, 1, 1, 8, Order_t::ONLY_VALUE);
  SyncVS();
  bool bigJump = (cid > 0) && (u.statUb[64] > 2.0f * u.statUb[0]);
  if (bigJump) {
    if (sub == 0 && eAic1 > eAic0) { N2D32Pass2BigJump(u, ei, edgeOut, eAic0, eAic1, E); }
  } else if (eAic1 > eAic0) {
    float invETot = 1.0f / static_cast<float>(eAic1 - eAic0);
    for (int32_t t = 0; t < numTiles; ++t) {
      if (m.tCnt[t] > 0) {
        bool tileSeq = N2D32PrepareTilePm(u, m, u.eoAllUb + (t << 11), cid, sub, t, m.tCnt[t], invETot);
        N2D32Pass2QuantTile(u, m, t, m.tCnt[t], tileSeq);
      }
    }
  }
  SyncVMte3();
  copy_ubuf_to_gm(wsPart2 + (static_cast<int64_t>(vid) << 6), u.deltaUb, 0, 1, 8, 0, 0);
  SyncAllAivFfts<9>(nAivs);
  if (vid == 0) {
    N2D32FinishVid0(u, nodeOut, wsPart2, nAivs, residual);
  }
}

__aicore__ inline void RunSmallNMixN2D32Aiv(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR nodeOutGm, GM_ADDR edgeOutGm,
    GM_ADDR wsPartGm, GM_ADDR wsRingGm, GM_ADDR wsStatusGm, const MeshArgs& a) {
#if !defined(ASCENDC_CPU_DEBUG)
  AscendC::ICachePreLoad(4);
#endif
  InitVecMask();
  int32_t cid = static_cast<int32_t>(get_block_idx());
  int32_t sub = static_cast<int32_t>(get_subblockid());
  int32_t vid = cid * 2 + sub;
  int32_t nAivs = static_cast<int32_t>(get_block_num()) * 2;
  int32_t eAic0 = AivMin(cid * a.maxChunkN, a.E);
  int32_t eAic1 = AivMin(eAic0 + a.maxChunkN, a.E);
  int32_t numTiles = (eAic1 > eAic0) ? ((eAic1 - eAic0 + 127) >> 7) : 0;
  SmallN2D32Ub u = MakeSmallN2D32Ub();
  SmallN2D32Meta m{{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}};
  const __gm__ int32_t* ei = reinterpret_cast<const __gm__ int32_t*>(eiGm);
  N2D32InitWave0(u, nodeGm, ei, weGm, beGm, wnGm, bnGm, vid, sub, eAic0, eAic1, numTiles, a.E);
  const __gm__ float* myRing = reinterpret_cast<const __gm__ float*>(wsRingGm) + static_cast<int64_t>(cid) * 16384;
  __gm__ float* edgeOut = reinterpret_cast<__gm__ float*>(edgeOutGm);
  N2D32RunPass1(u, m, ei, myRing, edgeOut, cid, sub, eAic0, eAic1, numTiles, a.E);
  __gm__ float* wsPart = reinterpret_cast<__gm__ float*>(wsPartGm);
  __gm__ float* wsStatusF = reinterpret_cast<__gm__ float*>(wsStatusGm);
  SyncVMte3();
  copy_ubuf_to_gm(wsPart + (static_cast<int64_t>(vid) << 6), u.partAggUb, 0, 1, 8, 0, 0);
  if (cid == 0 && numTiles > 0) {
    copy_ubuf_to_gm(wsStatusF + (sub << 8), u.tileSumUb, 0, 1, static_cast<uint16_t>(numTiles << 3), 0, 0);
  }
  SyncAllAivFfts<8>(nAivs);
  N2D32RunPass2AndFinish(
      u, m, ei, edgeOut, reinterpret_cast<__gm__ float*>(nodeOutGm), wsPart,
      wsPart + (static_cast<int64_t>(a.pDstOff512) << 7), wsStatusF,
      cid, sub, vid, nAivs, eAic0, eAic1, numTiles, a.E, a.residual);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
