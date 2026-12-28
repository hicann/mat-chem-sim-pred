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

#include "memp_cube_sum2.h"

#if defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

struct CubeL1Weights {
  __cbuf__ float* weSrc;
  __cbuf__ float* weDst;
  __cbuf__ float* weAtt;
  __cbuf__ float* wnH;
  __cbuf__ float* wnG;
};

MESH_INLINE CubeL1Weights CubeDefaultL1Weights() {
  return CubeL1Weights{
      reinterpret_cast<__cbuf__ float*>(0x40000),
      reinterpret_cast<__cbuf__ float*>(0x44000),
      reinterpret_cast<__cbuf__ float*>(0x48000),
      reinterpret_cast<__cbuf__ float*>(0x4C000),
      reinterpret_cast<__cbuf__ float*>(0x50000)};
}

MESH_INLINE void CubeLoadWeToL1(const CubeL1Weights& w, const __gm__ float* We, int32_t dn, int32_t de) {
  int32_t dnP16 = Align16(dn);
  int32_t deP16 = Align16(de);
  bool padDnDe = CubeNeedPadB(dn, de);
  LoadGmToL1Nz(w.weSrc, We, dn, de, de, dnP16, deP16, padDnDe);
  LoadGmToL1Nz(w.weDst, We + static_cast<int64_t>(dn) * de, dn, de, de, dnP16, deP16, padDnDe);
  LoadGmToL1Nz(w.weAtt, We + static_cast<int64_t>(2 * dn) * de, de, de, de, deP16, deP16, CubeNeedPadB(de, de));
}

MESH_INLINE void CubeLoadWnToL1(
    const CubeL1Weights& w, const __gm__ float* Wn, int32_t dn, int32_t de, bool loadG) {
  int32_t dnP16 = Align16(dn);
  LoadGmToL1Nz(w.wnH, Wn, dn, dn, dn, dnP16, dnP16, CubeNeedPadB(dn, dn));
  if (loadG) {
    LoadGmToL1Nz(w.wnG, Wn + static_cast<int64_t>(dn) * dn, de, dn, dn, Align16(de), dnP16, CubeNeedPadB(de, dn));
  }
}

MESH_INLINE void CubeSyncWeightsL1() {
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID5);
}

__aicore__ inline void RunSmallNMixAic(
    GM_ADDR edgeAttrGm, GM_ADDR weGm, GM_ADDR wsRingGm, const MeshArgs& a) {
  int32_t cid = static_cast<int32_t>(get_block_idx());
  const __gm__ float* edgeAttr = reinterpret_cast<const __gm__ float*>(edgeAttrGm);
  const __gm__ float* weAttr = reinterpret_cast<const __gm__ float*>(weGm) + static_cast<int64_t>(2 * a.dn) * a.de;
  int32_t dep = Align8(a.de);
  int32_t ringSlotF = 128 * dep;
  __gm__ float* myRing = reinterpret_cast<__gm__ float*>(wsRingGm) + static_cast<int64_t>(cid) * (4 * ringSlotF);
  int32_t e0 = 0;
  int32_t e1 = 0;
  if (a.maxChunkN > 0) {
    e0 = CubeMin(cid * a.maxChunkN, a.E);
    e1 = CubeMin(e0 + a.maxChunkN, a.E);
  } else {
    PartitionRange(cid, a.eBase, a.eRem, e0, e1);
  }
  set_nd_para(1ULL);
  set_atomic_none();
  pipe_barrier(PIPE_FIX);
  CubeGemmRangeRing4SmallKO(myRing, ringSlotF, dep, edgeAttr, a.de, weAttr, a.de, e0, e1, a.de, a.de);
}

__aicore__ inline void RunL2RingCubeAic(
    GM_ADDR nodeGm, GM_ADDR edgeAttrGm, GM_ADDR weGm, GM_ADDR wnGm,
    GM_ADDR nodeOutGm, GM_ADDR pSrcGm, GM_ADDR pDstGm, GM_ADDR aggGm, GM_ADDR wsRingGm,
    const MeshArgs& a) {
  (void)nodeOutGm;
  int32_t cid = static_cast<int32_t>(get_block_idx());
  const __gm__ float* node = reinterpret_cast<const __gm__ float*>(nodeGm);
  const __gm__ float* edgeAttr = reinterpret_cast<const __gm__ float*>(edgeAttrGm);
  const __gm__ float* We = reinterpret_cast<const __gm__ float*>(weGm);
  const __gm__ float* Wn = reinterpret_cast<const __gm__ float*>(wnGm);
  __gm__ float* pSrc = reinterpret_cast<__gm__ float*>(pSrcGm);
  __gm__ float* pDst = reinterpret_cast<__gm__ float*>(pDstGm);
  __gm__ float* agg = reinterpret_cast<__gm__ float*>(aggGm);
  int32_t ringSlotF = 128 * a.pSrcStride;
  __gm__ float* myRing = reinterpret_cast<__gm__ float*>(wsRingGm) + static_cast<int64_t>(cid) * (2 * ringSlotF);
  int32_t n0 = 0, n1 = 0, e0 = 0, e1 = 0;
  PartitionRange(cid, a.nBase, a.nRem, n0, n1);
  PartitionRange(cid, a.eBase, a.eRem, e0, e1);
  set_nd_para(1ULL);
  set_atomic_none();
  pipe_barrier(PIPE_FIX);
  CubeL1Weights w = CubeDefaultL1Weights();
  CubeLoadWeToL1(w, We, a.dn, a.de);
  CubeLoadWnToL1(w, Wn, a.dn, a.de, true);
  CubeSyncWeightsL1();
  CubeGemmDualSmallKO(pSrc, a.de, pDst, a.de, node, a.dn, w.weSrc, w.weDst, n0, n1, a.dn, a.de);
  AscendC::SyncAll<false>();
  CubeGemmRangeRingSmallKO(myRing, ringSlotF, a.de, edgeAttr, a.de, nullptr, a.de, w.weAtt, e0, e1, a.de, a.de, 0);
  AscendC::SyncAll<false>();
  CubeGemmDualAccumRangeRingSmallKO(myRing, ringSlotF, a.dn, node, a.dn, agg, a.de, w.wnH, w.wnG, n0, n1, a.dn, a.de, a.dn, 4);
}

MESH_INLINE void CubeRunEdgeAttrLarge(
    __gm__ float* edgeOut, const __gm__ float* edgeAttr, const __gm__ float* weAttr,
    int32_t e0, int32_t e1, int32_t de, bool signalAiv) {
  if (!signalAiv) {
    for (int32_t r = e0; r < e1; r += 128) {
      int32_t mr = CubeMin(e1 - r, 128);
      CubeGemmSingle(edgeOut + static_cast<int64_t>(r) * de, de, edgeAttr + static_cast<int64_t>(r) * de, de, weAttr, de, mr, de, de);
    }
    pipe_barrier(PIPE_ALL);
    return;
  }
  int32_t numTiles = (e1 - e0 + 127) >> 7;
  for (int32_t t = 0; t < numTiles; ++t) {
    int32_t slot = t & 1;
    if (t >= 2) {
      wait_flag_dev(2 + slot);
    }
    int32_t r0 = e0 + (t << 7);
    int32_t mr = CubeMin(e1 - r0, 128);
    CubeGemmSingle(edgeOut + static_cast<int64_t>(r0) * de, de, edgeAttr + static_cast<int64_t>(r0) * de, de, weAttr, de, mr, de, de);
    ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x2, slot));
  }
  int32_t drain = CubeMin(numTiles, 2);
  for (int32_t d = 0; d < drain; ++d) {
    wait_flag_dev(2 + ((numTiles - drain + d) & 1));
  }
  pipe_barrier(PIPE_ALL);
}

MESH_INLINE void CubeRunMixEdgeStage(
    const __gm__ float* node, const __gm__ float* edgeAttr, const __gm__ float* We, const __gm__ float* Wn,
    __gm__ float* edgeOut, __gm__ float* pSrc, __gm__ float* pDst,
    const CubeL1Weights& w, const MeshArgs& a, int32_t n0, int32_t n1, int32_t e0, int32_t e1,
    bool smallKO, bool useFusedDest, bool useHugeCsr) {
  const __gm__ float* weDst = We + static_cast<int64_t>(a.dn) * a.de;
  const __gm__ float* weAttr = We + static_cast<int64_t>(2 * a.dn) * a.de;
  if (smallKO) {
    CubeGemmDualSmallKO(pSrc, a.pSrcStride, pDst, a.de, node, a.dn, w.weSrc, w.weDst, n0, n1, a.dn, a.de);
  } else {
    for (int32_t r = n0; r < n1; r += 128) {
      int32_t mr = CubeMin(n1 - r, 128);
      CubeGemmSingle(pSrc + static_cast<int64_t>(r) * a.pSrcStride, a.pSrcStride, node + static_cast<int64_t>(r) * a.dn, a.dn, We, a.de, mr, a.dn, a.de);
      CubeGemmSingle(pDst + static_cast<int64_t>(r) * a.de, a.de, node + static_cast<int64_t>(r) * a.dn, a.dn, weDst, a.de, mr, a.dn, a.de);
    }
    pipe_barrier(PIPE_ALL);
  }
  if (!useFusedDest) {
    AscendC::SyncAll<false>();
  }
  bool sigEdge = !useFusedDest;
  if (smallKO) {
    CubeGemmRangeSmallKO(edgeOut, a.de, edgeAttr, a.de, nullptr, a.de, w.weAtt, e0, e1, a.de, a.de, sigEdge);
  } else if (a.de <= 64) {
    CubeGemmRangeSmallKO(edgeOut, a.de, edgeAttr, a.de, weAttr, a.de, nullptr, e0, e1, a.de, a.de, sigEdge);
  } else {
    CubeRunEdgeAttrLarge(edgeOut, edgeAttr, weAttr, e0, e1, a.de, sigEdge);
  }
  AscendC::SyncAll<false>();
  if (smallKO) {
    CubeLoadWnToL1(w, Wn, a.dn, a.de, true);
    CubeSyncWeightsL1();
  }
  if (!useFusedDest && useHugeCsr) {
    AscendC::SyncAll<false>();
  } else {
    wait_flag_dev(5);
  }
}

MESH_INLINE void CubeRunMixNodeStage(
    const __gm__ float* node, const __gm__ float* agg, const __gm__ float* Wn,
    __gm__ float* nodeOut, const CubeL1Weights& w, const MeshArgs& a,
    int32_t n0, int32_t n1, bool smallKO) {
  const __gm__ float* wnG = Wn + static_cast<int64_t>(a.dn) * a.dn;
  if (smallKO) {
    CubeGemmSum2RangeSmallKO(
        nodeOut, a.dn, node, a.dn, w.wnH, nullptr, a.dn, a.dn,
        agg, a.de, w.wnG, nullptr, a.dn, a.de, n0, n1, a.dn, (a.E > 0), true);
    return;
  }
  int32_t numNodeTiles = (n1 - n0 + 127) >> 7;
  for (int32_t t = 0; t < numNodeTiles; ++t) {
    int32_t slot = t & 1;
    if (t >= 2) {
      wait_flag_dev(2 + slot);
    }
    int32_t r0 = n0 + (t << 7);
    int32_t mr = CubeMin(n1 - r0, 128);
    CubeGemmSum2Tile(
        nodeOut + static_cast<int64_t>(r0) * a.dn, a.dn,
        node + static_cast<int64_t>(r0) * a.dn, a.dn, Wn, a.dn, a.dn,
        agg + static_cast<int64_t>(r0) * a.de, a.de, wnG, a.dn, a.de, mr, a.dn, (a.E > 0));
    ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x2, slot));
  }
  int32_t drainN = CubeMin(numNodeTiles, 2);
  for (int32_t d = 0; d < drainN; ++d) {
    wait_flag_dev(2 + ((numNodeTiles - drainN + d) & 1));
  }
  pipe_barrier(PIPE_ALL);
}

__aicore__ inline void RunMixCubeAic(
    GM_ADDR nodeGm, GM_ADDR edgeAttrGm, GM_ADDR weGm, GM_ADDR wnGm,
    GM_ADDR nodeOutGm, GM_ADDR edgeOutGm,
    GM_ADDR pSrcGm, GM_ADDR pDstGm, GM_ADDR aggGm, const MeshArgs& a) {
  int32_t cid = static_cast<int32_t>(get_block_idx());
  const __gm__ float* node = reinterpret_cast<const __gm__ float*>(nodeGm);
  const __gm__ float* edgeAttr = reinterpret_cast<const __gm__ float*>(edgeAttrGm);
  const __gm__ float* We = reinterpret_cast<const __gm__ float*>(weGm);
  const __gm__ float* Wn = reinterpret_cast<const __gm__ float*>(wnGm);
  __gm__ float* nodeOut = reinterpret_cast<__gm__ float*>(nodeOutGm);
  __gm__ float* edgeOut = reinterpret_cast<__gm__ float*>(edgeOutGm);
  __gm__ float* pSrc = reinterpret_cast<__gm__ float*>(pSrcGm);
  __gm__ float* pDst = reinterpret_cast<__gm__ float*>(pDstGm);
  __gm__ float* agg = reinterpret_cast<__gm__ float*>(aggGm);
  int32_t n0 = 0, n1 = 0, e0 = 0, e1 = 0;
  PartitionRange(cid, a.nBase, a.nRem, n0, n1);
  PartitionRange(cid, a.eBase, a.eRem, e0, e1);
  bool smallKO = (a.dn <= 64 && a.de <= 64);
  set_nd_para(1ULL);
  pipe_barrier(PIPE_FIX);
  CubeL1Weights w = CubeDefaultL1Weights();
  if (smallKO) {
    if (a.E > 0) {
      CubeLoadWeToL1(w, We, a.dn, a.de);
    } else {
      CubeLoadWnToL1(w, Wn, a.dn, a.de, false);
    }
    CubeSyncWeightsL1();
  }
  if (a.E > 0) {
    CubeRunMixEdgeStage(
        node, edgeAttr, We, Wn, edgeOut, pSrc, pDst, w, a, n0, n1, e0, e1,
        smallKO, (a.modeFlags & 4) != 0, (a.modeFlags & 1) != 0);
  }
  CubeRunMixNodeStage(node, agg, Wn, nodeOut, w, a, n0, n1, smallKO);
}

}  // namespace mesh_v7
#endif  // __DAV_C220_CUBE__
