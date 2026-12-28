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

#include "memp_aiv_dekker_batch.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE void SelDekkerBuildIotaAndG32(__ubuf__ int32_t* iotaUb, __ubuf__ uint32_t* g32Off, int32_t N, int32_t E) {
  SyncVMte2();
  CopyGmToUb1DI32(iotaUb, g_iota256, 256);
  SyncMte2V();
  int32_t maxIota = AivMax(AivMin(AivMax(E, N), 4096), 512);
  int32_t limIota = Align64(maxIota);
  for (int32_t st = 256; st < limIota; st <<= 1) {
    vadds(iotaUb + st, iotaUb, st, static_cast<uint8_t>(st >> 6), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  __ubuf__ int32_t* g = reinterpret_cast<__ubuf__ int32_t*>(g32Off);
  vadd(g, iotaUb, iotaUb, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  for (int32_t sh = 0; sh < 4; ++sh) {
    vadd(g, g, g, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  }
}

MESH_INLINE int32_t SelDekkerCollectNodes(
    __gm__ int32_t* wsNodeFlag, __ubuf__ int32_t* rawSect, __ubuf__ int32_t* iotaUb,
    __ubuf__ uint32_t* g32Off, __ubuf__ int32_t* nFlagUb, __ubuf__ int32_t* refNodes,
    __ubuf__ float* tmpF0, __ubuf__ uint8_t* m0, int32_t N) {
  uint32_t rawBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(rawSect));
  int32_t nRefN = 0;
  for (int32_t n0 = 0; n0 < N; n0 += 512) {
    int32_t nc = AivMin(N - n0, 512);
    uint8_t nr = static_cast<uint8_t>((nc + 63) >> 6);
    SyncVMte2();
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(rawSect),
                    reinterpret_cast<__gm__ float*>(wsNodeFlag + static_cast<int64_t>(n0) * 8),
                    0, 1, static_cast<uint16_t>(nc), 0, 0);
    SyncMte2V();
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(nFlagUb + n0), g32Off, rawBase, 8, nr); pipe_barrier(PIPE_V);
    vconv_s322f32r(tmpF0, nFlagUb + n0, nr, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vcmpvs_gt(m0, tmpF0, 0.5f, nr, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(nc));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(refNodes + nRefN), reinterpret_cast<__ubuf__ uint32_t*>(iotaUb),
              reinterpret_cast<__ubuf__ uint32_t*>(m0), 1, 1, 0, 8, 0);
    SyncVS();
    int32_t cntN = static_cast<int32_t>(get_rsvd_cnt());
    InitVecMask();
    if (cntN > 0 && n0 > 0) {
      vadds(refNodes + nRefN, refNodes + nRefN, n0, static_cast<uint8_t>((cntN + 63) >> 6), 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
    }
    nRefN += cntN;
  }
  return nRefN;
}

MESH_INLINE void SelDekkerMaskEdgeChunk(
    __ubuf__ int32_t* srcUb, __ubuf__ int32_t* dstUb, __ubuf__ int32_t* eFlagTmp,
    __ubuf__ float* tmpF0, __ubuf__ float* tmpF1,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2,
    uint32_t nFlgBase, int32_t ec, int32_t N) {
  uint8_t er = static_cast<uint8_t>((ec + 63) >> 6);
  uint8_t mReps = static_cast<uint8_t>((Align64(ec) + 2047) >> 11);
  vconv_s322f32r(tmpF0, srcUb, er, 1, 1, 8, 8);
  vconv_s322f32r(tmpF1, dstUb, er, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vcmpvs_ge(m0, tmpF0, 0.0f, er, 1, 1, 8, 8);
  vcmpvs_lt(m1, tmpF0, static_cast<float>(N), er, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(m0), reinterpret_cast<__ubuf__ uint16_t*>(m0),
       reinterpret_cast<__ubuf__ uint16_t*>(m1), mReps, 1, 1, 1, 8, 8, 8);
  vcmpvs_ge(m1, tmpF1, 0.0f, er, 1, 1, 8, 8);
  vcmpvs_lt(m2, tmpF1, static_cast<float>(N), er, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(m1), reinterpret_cast<__ubuf__ uint16_t*>(m1),
       reinterpret_cast<__ubuf__ uint16_t*>(m2), mReps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(m0), reinterpret_cast<__ubuf__ uint16_t*>(m0),
       reinterpret_cast<__ubuf__ uint16_t*>(m1), mReps, 1, 1, 1, 8, 8, 8);
  vmaxs(tmpF1, tmpF1, 0.0f, er, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vmins(tmpF1, tmpF1, static_cast<float>(N - 1), er, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  __ubuf__ int32_t* bo = reinterpret_cast<__ubuf__ int32_t*>(tmpF0);
  vconv_f322s32r(bo, tmpF1, er, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vadd(bo, bo, bo, er, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vadd(bo, bo, bo, er, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vgather(reinterpret_cast<__ubuf__ uint32_t*>(tmpF1), reinterpret_cast<__ubuf__ uint32_t*>(bo), nFlgBase, 8, er); pipe_barrier(PIPE_V);
  vadd(reinterpret_cast<__ubuf__ int32_t*>(tmpF1), reinterpret_cast<__ubuf__ int32_t*>(tmpF1), eFlagTmp, er, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vconv_s322f32r(tmpF0, reinterpret_cast<__ubuf__ int32_t*>(tmpF1), er, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vcmpvs_gt(m1, tmpF0, 0.5f, er, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(m0), reinterpret_cast<__ubuf__ uint16_t*>(m0),
       reinterpret_cast<__ubuf__ uint16_t*>(m1), mReps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}

MESH_INLINE int32_t SelDekkerCollectEdges(
    const __gm__ int32_t* ei, __gm__ int32_t* wsEdgeFlag,
    __ubuf__ int32_t* rawSect, __ubuf__ int32_t* iotaUb, __ubuf__ uint32_t* g32Off,
    __ubuf__ int32_t* nFlagUb, __ubuf__ int32_t* srcUb, __ubuf__ int32_t* dstUb,
    __ubuf__ float* tmpF0, __ubuf__ float* tmpF1, __ubuf__ int32_t* allRefE, __ubuf__ int32_t* eFlagTmp,
    __ubuf__ uint8_t* m0, __ubuf__ uint8_t* m1, __ubuf__ uint8_t* m2, int32_t N, int32_t E) {
  uint32_t rawBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(rawSect));
  uint32_t nFlgBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(nFlagUb));
  int32_t totalRefE = 0;
  for (int32_t eBase = 0; eBase < E; eBase += 4096) {
    int32_t ec = AivMin(E - eBase, 4096);
    for (int32_t o = 0; o < ec; o += 512) {
      int32_t oc = AivMin(ec - o, 512);
      SyncVMte2();
      copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(rawSect),
                      reinterpret_cast<__gm__ float*>(wsEdgeFlag + static_cast<int64_t>(eBase + o) * 8),
                      0, 1, static_cast<uint16_t>(oc), 0, 0);
      SyncMte2V();
      vgather(reinterpret_cast<__ubuf__ uint32_t*>(eFlagTmp + o), g32Off, rawBase, 8, static_cast<uint8_t>((oc + 63) >> 6));
      pipe_barrier(PIPE_V);
    }
    SyncVMte2();
    CopyGmToUb1DI32(srcUb, ei + eBase, ec);
    CopyGmToUb1DI32(dstUb, ei + E + eBase, ec);
    SyncMte2V();
    SelDekkerMaskEdgeChunk(srcUb, dstUb, eFlagTmp, tmpF0, tmpF1, m0, m1, m2, nFlgBase, ec, N);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(ec));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(allRefE + totalRefE), reinterpret_cast<__ubuf__ uint32_t*>(iotaUb),
              reinterpret_cast<__ubuf__ uint32_t*>(m0), 1, 1, 0, 8, 0);
    SyncVS();
    int32_t cHits = static_cast<int32_t>(get_rsvd_cnt());
    InitVecMask();
    if (totalRefE + cHits > 4096) { return -1; }
    if (cHits > 0 && eBase > 0) {
      vadds(allRefE + totalRefE, allRefE + totalRefE, eBase, static_cast<uint8_t>((cHits + 63) >> 6), 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
    }
    totalRefE += cHits;
  }
  return totalRefE;
}

MESH_INLINE void SelDekkerPatchRowCols64(
    const __ubuf__ float* hRow, const __ubuf__ float* gRow, const __ubuf__ float* wnAllUb,
    const __ubuf__ float* bnUb, __ubuf__ float* yRow, uint64_t bits, int32_t residual) {
  for (int32_t c = 0; c < 64 && bits != 0ULL; ++c) {
    if (bits & 1ULL) {
      float acc = 0.0f;
      for (int32_t k = 0; k < 64; ++k) { acc = ScalarDekkerFma(hRow[k], wnAllUb[(k << 6) + c], acc); }
      for (int32_t k = 0; k < 64; ++k) { acc = ScalarDekkerFma(gRow[k], wnAllUb[((64 + k) << 6) + c], acc); }
      acc += bnUb[c];
      float y = (acc > 0.0f) ? acc : 0.0f;
      if (residual) { y += hRow[c]; }
      yRow[c] = y;
    }
    bits >>= 1;
  }
}

MESH_INLINE bool SelDekkerTryFastSparseCols(
    const __gm__ float* node, const __gm__ float* Wn, __gm__ float* nodeOut, __gm__ int32_t* wsNodeFlag,
    const __ubuf__ int32_t* batchN, const __ubuf__ float* aggRefUb, const __ubuf__ float* bnUb,
    int32_t rb, int32_t residual) {
  __ubuf__ int32_t* nfTmp = reinterpret_cast<__ubuf__ int32_t*>(0x0C000);
  SyncVMte2();
  for (int32_t r = 0; r < rb; ++r) {
    copy_gm_to_ubuf(reinterpret_cast<__ubuf__ float*>(nfTmp + r * 8),
                    reinterpret_cast<__gm__ float*>(wsNodeFlag + static_cast<int64_t>(batchN[r]) * 8), 0, 1, 1, 0, 0);
  }
  SyncMte2S();
  uint64_t colBits[20];
  int32_t totalPairs = 0;
  for (int32_t r = 0; r < rb; ++r) {
    uint64_t bits = static_cast<uint64_t>(static_cast<uint32_t>(nfTmp[r * 8 + 1])) |
                    (static_cast<uint64_t>(static_cast<uint32_t>(nfTmp[r * 8 + 2])) << 32);
    colBits[r] = bits;
    uint64_t tmpB = bits;
    while (tmpB != 0ULL) { tmpB &= (tmpB - 1ULL); ++totalPairs; }
  }
  if (totalPairs <= 0 || totalPairs > 12) { return false; }
  __ubuf__ float* nodeRowUb = reinterpret_cast<__ubuf__ float*>(0x00000);
  __ubuf__ float* outRowUb = reinterpret_cast<__ubuf__ float*>(0x02000);
  __ubuf__ float* wnAllUb = reinterpret_cast<__ubuf__ float*>(0x04000);
  SyncVS();
  SyncVMte2();
  CopyGmToUb1DF32(wnAllUb, Wn, 128 * 64);
  for (int32_t r = 0; r < rb; ++r) {
    int32_t n = batchN[r];
    CopyGmToUb1DF32(nodeRowUb + (r << 6), node + static_cast<int64_t>(n) * 64, 64);
    CopyGmToUb1DF32(outRowUb + (r << 6), nodeOut + static_cast<int64_t>(n) * 64, 64);
  }
  SyncMte2S();
  for (int32_t r = 0; r < rb; ++r) {
    SelDekkerPatchRowCols64(nodeRowUb + (r << 6), aggRefUb + (r << 6), wnAllUb, bnUb, outRowUb + (r << 6), colBits[r], residual);
  }
  SyncSMte3();
  for (int32_t r = 0; r < rb; ++r) {
    CopyUbToGm1DF32(nodeOut + static_cast<int64_t>(batchN[r]) * 64, outRowUb + (r << 6), 64);
  }
  SyncMte3V();
  return true;
}

MESH_INLINE void SelDekkerRunEdgesPart(
    const __gm__ float* node, const __gm__ int32_t* ei, const __gm__ float* ea, const __gm__ float* We,
    __gm__ float* edgeOut, __ubuf__ float* beUb, __ubuf__ float* tanhScr,
    const __ubuf__ int32_t* allRefE, const __ubuf__ int32_t* srcUb, const __ubuf__ int32_t* dstUb,
    __ubuf__ int32_t* myRefE, __ubuf__ int32_t* myRefS, __ubuf__ int32_t* myRefD,
    int32_t totalRefE, int32_t vid, int32_t nAivs, int32_t N, int32_t E, int32_t dn, int32_t de, int32_t act) {
  int32_t r0 = (totalRefE * vid) / nAivs;
  int32_t myRefCnt = (totalRefE * (vid + 1)) / nAivs - r0;
  if (myRefCnt <= 0) { return; }
  SyncVS();
  for (int32_t i = 0; i < myRefCnt; ++i) {
    int32_t e = allRefE[r0 + i];
    myRefE[i] = e;
    myRefS[i] = (E <= 4096) ? srcUb[e] : ei[e];
    myRefD[i] = (E <= 4096) ? dstUb[e] : ei[E + e];
  }
  SyncSV();
  DekkerRefineEdgeBatch64Ub(node, ea, We, edgeOut, beUb, tanhScr, myRefE, myRefS, myRefD, myRefCnt, N, dn, de, act);
}

MESH_INLINE void SelDekkerRunNodesPart(
    const __gm__ float* node, const __gm__ int32_t* ei, const __gm__ float* Wn,
    __gm__ float* nodeOut, __gm__ float* edgeOut, __gm__ int32_t* wsNodeFlag,
    __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    const __ubuf__ int32_t* refNodes, __ubuf__ int32_t* myRefE,
    int32_t nRefN, int32_t vid, int32_t nAivs, int32_t N, int32_t E,
    int32_t dn, int32_t de, int32_t act, int32_t residual) {
  int32_t nr0 = (nRefN * vid) / nAivs;
  int32_t myNodes = (nRefN * (vid + 1)) / nAivs - nr0;
  __ubuf__ float* aggRefUb = reinterpret_cast<__ubuf__ float*>(0x28000);
  for (int32_t b0 = 0; b0 < myNodes; b0 += 20) {
    int32_t rb = AivMin(myNodes - b0, 20);
    for (int32_t r = 0; r < rb; ++r) { myRefE[r] = refNodes[nr0 + b0 + r]; }
    DekkerAccumIncomingBatch(ei, edgeOut, myRefE, aggRefUb, rb, N, E, de);
    bool fastDone = (act == 0 && dn == 64 && de == 64) &&
                    SelDekkerTryFastSparseCols(node, Wn, nodeOut, wsNodeFlag, myRefE, aggRefUb, bnUb, rb, residual);
    if (!fastDone) {
      DekkerRefineNodeBatch64Ub(node, Wn, nodeOut, bnUb, tanhScr, myRefE, aggRefUb, rb, dn, de, act, residual);
    }
  }
}

MESH_NOINLINE bool RunSelectiveDekkerRefineAiv(
    const __gm__ float* node, const __gm__ int32_t* ei, const __gm__ float* ea,
    const __gm__ float* We, const __gm__ float* Wn,
    __gm__ float* nodeOut, __gm__ float* edgeOut,
    __gm__ int32_t* wsNodeFlag, __gm__ int32_t* wsEdgeFlag,
    __ubuf__ float* beUb, __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t N, int32_t E, int32_t dn, int32_t de,
    int32_t act, int32_t residual) {
  InitVecMask();
  pipe_barrier(PIPE_ALL);
  if (nAivs > 1) { AscendC::SyncAll<true>(); InitVecMask(); }
  __ubuf__ int32_t* nFlagUb = reinterpret_cast<__ubuf__ int32_t*>(0x23000);
  __ubuf__ int32_t* refNodes = reinterpret_cast<__ubuf__ int32_t*>(0x25800);
  __ubuf__ int32_t* myRefE = reinterpret_cast<__ubuf__ int32_t*>(0x27800);
  __ubuf__ int32_t* myRefS = reinterpret_cast<__ubuf__ int32_t*>(0x28000);
  __ubuf__ int32_t* myRefD = reinterpret_cast<__ubuf__ int32_t*>(0x28800);
  __ubuf__ int32_t* rawSect = reinterpret_cast<__ubuf__ int32_t*>(0x00000);
  __ubuf__ int32_t* iotaUb = reinterpret_cast<__ubuf__ int32_t*>(0x04000);
  __ubuf__ int32_t* srcUb = reinterpret_cast<__ubuf__ int32_t*>(0x08000);
  __ubuf__ int32_t* dstUb = reinterpret_cast<__ubuf__ int32_t*>(0x0C000);
  __ubuf__ float* tmpF0 = reinterpret_cast<__ubuf__ float*>(0x10000);
  __ubuf__ float* tmpF1 = reinterpret_cast<__ubuf__ float*>(0x14000);
  __ubuf__ int32_t* allRefE = reinterpret_cast<__ubuf__ int32_t*>(0x18000);
  __ubuf__ int32_t* eFlagTmp = reinterpret_cast<__ubuf__ int32_t*>(0x1C000);
  __ubuf__ uint8_t* m0 = reinterpret_cast<__ubuf__ uint8_t*>(0x20000);
  __ubuf__ uint8_t* m1 = reinterpret_cast<__ubuf__ uint8_t*>(0x20400);
  __ubuf__ uint8_t* m2 = reinterpret_cast<__ubuf__ uint8_t*>(0x20800);
  __ubuf__ uint32_t* g32Off = reinterpret_cast<__ubuf__ uint32_t*>(0x20C00);
  SelDekkerBuildIotaAndG32(iotaUb, g32Off, N, E);
  int32_t nRefN = SelDekkerCollectNodes(wsNodeFlag, rawSect, iotaUb, g32Off, nFlagUb, refNodes, tmpF0, m0, N);
  int32_t totalRefE = SelDekkerCollectEdges(ei, wsEdgeFlag, rawSect, iotaUb, g32Off, nFlagUb, srcUb, dstUb, tmpF0, tmpF1, allRefE, eFlagTmp, m0, m1, m2, N, E);
  if (totalRefE < 0 || totalRefE > (E * 3) / 4 || totalRefE > 500 * nAivs) { return false; }
  SelDekkerRunEdgesPart(node, ei, ea, We, edgeOut, beUb, tanhScr, allRefE, srcUb, dstUb, myRefE, myRefS, myRefD, totalRefE, vid, nAivs, N, E, dn, de, act);
  pipe_barrier(PIPE_ALL);
  if (nAivs > 1) { AscendC::SyncAll<true>(); InitVecMask(); }
  SelDekkerRunNodesPart(node, ei, Wn, nodeOut, edgeOut, wsNodeFlag, bnUb, tanhScr, refNodes, myRefE, nRefN, vid, nAivs, N, E, dn, de, act, residual);
  pipe_barrier(PIPE_ALL);
  return true;
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
