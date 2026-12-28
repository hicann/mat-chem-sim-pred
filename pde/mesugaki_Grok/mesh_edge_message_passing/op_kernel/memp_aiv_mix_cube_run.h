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

#include "memp_aiv_mix_step4_fma.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE bool MixCubeScanAndSyncRefine(
    const __gm__ float* We, const __gm__ float* Wn, __gm__ int32_t* wsRefineFlag,
    int32_t vid, int32_t nAivs, int32_t dn, int32_t de) {
  bool needRefine = false;
  if (dn <= 256 && de <= 256) {
    if (wsRefineFlag != nullptr) {
      ScanWeWnMaxAbs2Aiv(We, Wn, reinterpret_cast<__gm__ float*>(wsRefineFlag), vid, nAivs, dn, de);
    } else {
      __ubuf__ float* sb = reinterpret_cast<__ubuf__ float*>(0x00000);
      __ubuf__ float* st = reinterpret_cast<__ubuf__ float*>(0x10000);
      float maxWe = MaxAbsGmFastVecF32(We, (2 * dn + de) * de, sb, st);
      float maxWn = MaxAbsGmFastVecF32(Wn, (dn + de) * dn, sb, st);
      needRefine = (maxWe * maxWn > 16.0f) || (maxWe > 4.0f) || (maxWn > 4.0f);
    }
  }
  AscendC::SyncAll<false>();
  InitVecMask();
  if (dn <= 256 && de <= 256 && wsRefineFlag != nullptr) {
    __ubuf__ float* fIn = reinterpret_cast<__ubuf__ float*>(0x00000);
    SyncVMte2();
    copy_gm_to_ubuf(fIn, reinterpret_cast<__gm__ float*>(wsRefineFlag), 0, 1, 2, 0, 0);
    SyncMte2S();
    float maxWe = fIn[0], maxWn = fIn[8];
    needRefine = (maxWe * maxWn > 16.0f) || (maxWe > 4.0f) || (maxWn > 4.0f);
  }
  return needRefine;
}

MESH_INLINE void MixCubeZeroEdgeFlags(__gm__ int32_t* wsEdgeFlag, int32_t vid, int32_t nAivs, int32_t E) {
  const int32_t safeAivs = (nAivs > 0) ? nAivs : 1;
  int32_t z0 = (E * vid) / safeAivs;
  int32_t zc = (E * (vid + 1)) / safeAivs - z0;
  if (zc > 0) {
    __ubuf__ float* zBuf = reinterpret_cast<__ubuf__ float*>(0x00000);
    VecZeroF32(zBuf, static_cast<uint32_t>(AivMin(zc, 2048) * 8));
    pipe_barrier(PIPE_V);
    SyncVMte3();
    for (int32_t zo = 0; zo < zc; zo += 2048) {
      int32_t zb = AivMin(zc - zo, 2048);
      copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(wsEdgeFlag + static_cast<int64_t>(z0 + zo) * 8),
                      zBuf, 0, 1, static_cast<uint16_t>(zb), 0, 0);
    }
    pipe_barrier(PIPE_ALL);
  }
  if (nAivs > 1) {
    AscendC::SyncAll<true>();
    InitVecMask();
  }
}

MESH_INLINE void MixCubeRunFusedPath(
    const __gm__ int32_t* ei, const __gm__ float* We, const __gm__ float* Wn,
    __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst, __gm__ float* aggGmPtr,
    __gm__ int32_t* wsRefineFlag, __gm__ int32_t* wsEdgeFlag,
    __ubuf__ int32_t* hitEAll, __ubuf__ int32_t* hitDAll, __ubuf__ int32_t* hitSAll,
    __ubuf__ int32_t* chunkMetaUb, __ubuf__ float* beUb, __ubuf__ float* actBeUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t nAiv0, int32_t nAiv1, int32_t dep, const MeshArgs& a,
    bool& needRefine, bool& useSelDekker) {
  int32_t numHitChunks = MixStep1PreFilter3(ei, a.E, nAiv0, nAiv1, hitEAll, hitDAll, hitSAll, chunkMetaUb);
  VecActivateF32(actBeUb, beUb, tanhScr, static_cast<uint32_t>(dep), a.act);
  pipe_barrier(PIPE_V);
  needRefine = MixCubeScanAndSyncRefine(We, Wn, wsRefineFlag, vid, nAivs, a.dn, a.de);
  if (a.dn <= 256 && a.de <= 256 && wsRefineFlag != nullptr) {
    if (needRefine && wsEdgeFlag != nullptr) { MixCubeZeroEdgeFlags(wsEdgeFlag, vid, nAivs, a.E); }
    useSelDekker = needRefine && (numHitChunks >= 0) && (wsEdgeFlag != nullptr);
  }
  if (numHitChunks >= 0) {
    MixStep23FusedPreFiltered(edgeOut, pSrc, pDst, aggGmPtr, hitEAll, hitDAll, hitSAll, chunkMetaUb,
                              beUb, actBeUb, tanhScr, numHitChunks, nAiv0, nAiv1, a.N, a.de, dep,
                              a.pSrcStride, a.act, useSelDekker ? wsEdgeFlag : nullptr);
  } else {
    MixStep23FusedStreaming(ei, edgeOut, pSrc, pDst, aggGmPtr, beUb, actBeUb, tanhScr,
                            nAiv0, nAiv1, a.N, a.E, a.de, dep, a.pSrcStride, a.act);
  }
  ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x2, 5));
}

MESH_INLINE void MixCubeRunTwoPassPath(
    const __gm__ int32_t* ei, const __gm__ float* We, const __gm__ float* Wn,
    __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst, __gm__ float* aggGmPtr,
    GM_ADDR csrWsGm, __gm__ int32_t* wsRefineFlag,
    __ubuf__ float* beUb, __ubuf__ float* actBeUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t sub, int32_t nAiv0, int32_t nAiv1,
    int32_t eAic0, int32_t eAic1, int32_t dep, bool useHugeCsr, const MeshArgs& a, bool& needRefine) {
  SyncMte2V();
  VecActivateF32(actBeUb, beUb, tanhScr, static_cast<uint32_t>(dep), a.act);
  pipe_barrier(PIPE_V);
  needRefine = MixCubeScanAndSyncRefine(We, Wn, wsRefineFlag, vid, nAivs, a.dn, a.de);
  MixStep2FinalizeEdge(ei, edgeOut, pSrc, pDst, beUb, actBeUb, tanhScr,
                       eAic0, eAic1, sub, a.N, a.E, a.de, dep, a.pSrcStride, a.act);
  pipe_barrier(PIPE_ALL);
  AscendC::SyncAll<false>();
  InitVecMask();
  if (!useHugeCsr) {
    MixStep3AggStreaming(ei, edgeOut, aggGmPtr, nAiv0, nAiv1, a.E, a.de, dep, a.maxChunkN);
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x2, 5));
  } else {
    MixStep3AggHugeCsr(ei, edgeOut, aggGmPtr, csrWsGm, vid, nAivs, a.N, a.E, a.de, dep,
                       a.csrBlkNodes, a.csrNumBlks, a.maxChunkN);
    pipe_barrier(PIPE_ALL);
    AscendC::SyncAll<false>();
    InitVecMask();
  }
}

MESH_INLINE void MixCubeRunPostRefine(
    const __gm__ float* node, const __gm__ int32_t* ei, const __gm__ float* ea,
    const __gm__ float* We, const __gm__ float* Wn, __gm__ float* nodeOut, __gm__ float* edgeOut,
    __gm__ int32_t* wsNodeFlag, __gm__ int32_t* wsEdgeFlag,
    __ubuf__ float* beUb, __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t nAiv0, int32_t nAiv1, const MeshArgs& a, bool useSelDekker) {
  bool done = false;
  if (useSelDekker) {
    done = RunSelectiveDekkerRefineAiv(node, ei, ea, We, Wn, nodeOut, edgeOut, wsNodeFlag, wsEdgeFlag,
                                       beUb, bnUb, tanhScr, vid, nAivs, a.N, a.E, a.dn, a.de, a.act, a.residual);
  }
  if (done) { return; }
  if (a.dn <= 64 && a.de <= 64) {
    DekkerRefineAll64Ub(node, ei, ea, We, Wn, nodeOut, edgeOut, beUb, bnUb, tanhScr,
                        vid, nAivs, a.N, a.E, a.dn, a.de, a.act, a.residual);
  } else {
    RunExactFmaRefineAiv(node, ei, ea, We, Wn, nodeOut, edgeOut, beUb, bnUb, tanhScr,
                         vid, nAivs, nAiv0, nAiv1, a.N, a.E, a.dn, a.de, a.act, a.residual);
  }
}

MESH_INLINE void MixCubeDispatchEdges(
    const MempGmPtrs& g, GM_ADDR beGm, GM_ADDR bnGm, GM_ADDR csrWsGm,
    __gm__ int32_t* wsRefineFlag, __gm__ int32_t* wsEdgeFlag,
    __ubuf__ float* beUb, __ubuf__ float* bnUb, __ubuf__ float* actBeUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t sub, int32_t nAiv0, int32_t nAiv1,
    int32_t eAic0, int32_t eAic1, int32_t dep, bool useHugeCsr, bool useFusedDest, const MeshArgs& a,
    bool& needRefine, bool& useSelDekker) {
  if (a.E <= 0) {
    CopyGmToUb1DF32(bnUb, reinterpret_cast<const __gm__ float*>(bnGm), a.dn);
    SyncMte2V();
    return;
  }
  CopyGmToUb1DF32(beUb, reinterpret_cast<const __gm__ float*>(beGm), a.de);
  CopyGmToUb1DF32(bnUb, reinterpret_cast<const __gm__ float*>(bnGm), a.dn);
  if (useFusedDest) {
    MixCubeRunFusedPath(g.ei, g.We, g.Wn, g.edgeOut, g.pSrc, g.pDst, g.agg, wsRefineFlag, wsEdgeFlag,
                        reinterpret_cast<__ubuf__ int32_t*>(0x24800), reinterpret_cast<__ubuf__ int32_t*>(0x26800),
                        reinterpret_cast<__ubuf__ int32_t*>(0x28800), reinterpret_cast<__ubuf__ int32_t*>(0x2E800),
                        beUb, actBeUb, tanhScr, vid, nAivs, nAiv0, nAiv1, dep, a, needRefine, useSelDekker);
  } else {
    MixCubeRunTwoPassPath(g.ei, g.We, g.Wn, g.edgeOut, g.pSrc, g.pDst, g.agg, csrWsGm, wsRefineFlag,
                          beUb, actBeUb, tanhScr, vid, nAivs, sub, nAiv0, nAiv1,
                          eAic0, eAic1, dep, useHugeCsr, a, needRefine);
  }
}

__aicore__ inline void RunMixCubeAiv(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR nodeOutGm, GM_ADDR edgeOutGm,
    GM_ADDR pSrcGm, GM_ADDR pDstGm, GM_ADDR aggGm, GM_ADDR csrWsGm, const MeshArgs& a) {
  InitVecMask();
  int32_t cid = static_cast<int32_t>(get_block_idx()), sub = static_cast<int32_t>(get_subblockid());
  int32_t vid = cid * 2 + sub, nAivs = static_cast<int32_t>(get_block_num()) * 2;
  MempGmPtrs g = MakeMempGmPtrs(nodeGm, eiGm, eaGm, weGm, wnGm, nodeOutGm, edgeOutGm, pSrcGm, pDstGm, aggGm);
  int32_t dnp = Align8(a.dn), dep = Align8(a.de);
  bool useHugeCsr = (a.modeFlags & 1) != 0, useFusedDest = (a.modeFlags & 4) != 0;
  int32_t nAic0 = 0, nAic1 = 0, eAic0 = 0, eAic1 = 0;
  PartitionRange(cid, a.nBase, a.nRem, nAic0, nAic1);
  PartitionRange(cid, a.eBase, a.eRem, eAic0, eAic1);
  int32_t nMid = (nAic0 + nAic1) >> 1;
  int32_t nAiv0 = (sub == 0) ? nAic0 : nMid, nAiv1 = (sub == 0) ? nMid : nAic1;
  __ubuf__ float* tanhScr = reinterpret_cast<__ubuf__ float*>(0x2A800);
  __ubuf__ float* beUb = reinterpret_cast<__ubuf__ float*>(0x2D800);
  __ubuf__ float* bnUb = reinterpret_cast<__ubuf__ float*>(0x2DC00);
  __ubuf__ float* actBeUb = reinterpret_cast<__ubuf__ float*>(0x2E000);
  VecZeroF32(beUb, 256u); VecZeroF32(bnUb, 256u); pipe_barrier(PIPE_V); SyncVMte2();
  bool needRefine = false, useSelDekker = false;
  __gm__ int32_t* wsRefineFlag = (!useHugeCsr && csrWsGm != nullptr) ? reinterpret_cast<__gm__ int32_t*>(csrWsGm) : nullptr;
  __gm__ int32_t* wsNodeFlag = (((a.modeFlags & 8) != 0) && wsRefineFlag != nullptr) ? (wsRefineFlag + 128) : nullptr;
  __gm__ int32_t* wsEdgeFlag = (wsNodeFlag != nullptr) ? (wsNodeFlag + static_cast<int64_t>(a.N) * 8) : nullptr;
  MixCubeDispatchEdges(g, beGm, bnGm, csrWsGm, wsRefineFlag, wsEdgeFlag, beUb, bnUb, actBeUb, tanhScr,
                       vid, nAivs, sub, nAiv0, nAiv1, eAic0, eAic1, dep, useHugeCsr, useFusedDest, a, needRefine, useSelDekker);
  MixStep4NodeEpilogue(g.node, g.nodeOut, bnUb, tanhScr, nAic0, nAic1, sub, a.dn, dnp, a.act, a.residual,
                       useSelDekker ? wsNodeFlag : nullptr);
  pipe_barrier(PIPE_ALL);
  if (needRefine) {
    MixCubeRunPostRefine(g.node, g.ei, g.ea, g.We, g.Wn, g.nodeOut, g.edgeOut, wsNodeFlag, wsEdgeFlag,
                         beUb, bnUb, tanhScr, vid, nAivs, nAiv0, nAiv1, a, useSelDekker);
  }
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
