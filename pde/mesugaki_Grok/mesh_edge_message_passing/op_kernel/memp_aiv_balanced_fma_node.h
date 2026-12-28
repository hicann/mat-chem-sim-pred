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

#include "memp_aiv_balanced_fma_edge.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE int32_t BalFmaFindSingleColBlk(
    __ubuf__ uint32_t* allNMask, int32_t nStart, int32_t myTotN, bool fast64N) {
  if (!fast64N || myTotN != 1) { return -1; }
  uint64_t b0 = static_cast<uint64_t>(allNMask[nStart * 2 + 0]) | (static_cast<uint64_t>(allNMask[nStart * 2 + 1]) << 32);
  int32_t cbHit = -1, cbCnt = 0;
  for (int32_t cb = 0; cb < 8; ++cb) {
    if (((b0 >> (cb << 3)) & 0xFFULL) != 0ULL) { cbHit = cb; ++cbCnt; }
  }
  return (cbCnt == 1) ? cbHit : -1;
}

MESH_INLINE void BalFmaAccumNodeIncoming(
    __gm__ float* edgeOut, __ubuf__ float* aggRow, __ubuf__ float* eoBatch,
    __ubuf__ int32_t* allEfE, __ubuf__ int32_t* inIdx, int32_t inCnt, int32_t de, uint16_t deBlks) {
  for (int32_t b0 = 0; b0 < inCnt; b0 += 16) {
    int32_t hb = AivMin(inCnt - b0, 16);
    if (b0 > 0) { SyncVMte2(); }
    for (int32_t q = 0; q < hb; ++q) {
      int32_t eId = allEfE[inIdx[b0 + q]];
      copy_gm_to_ubuf(eoBatch + q * de, edgeOut + static_cast<int64_t>(eId) * de, 0, 1, deBlks, 0, 0);
    }
    SyncMte2V();
    if (de < 64) { SetLaneMask(static_cast<uint32_t>(de)); }
    for (int32_t q = 0; q < hb; ++q) {
      vadd(aggRow, aggRow, eoBatch + q * de, 1, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
    if (de < 64) { SetFullMask(); }
  }
  SyncVS();
}

MESH_INLINE void BalFmaComputeNodeCols(
    __ubuf__ float* xNode, __ubuf__ float* noRow, __ubuf__ float* wnAllUb, __ubuf__ float* bnUb,
    uint64_t bits, int32_t singleCb, int32_t dn, int32_t de, int32_t residual) {
  int32_t Kn = dn + de, wColStride = (singleCb >= 0) ? 8 : dn;
  for (int32_t c = 0; c < dn && bits != 0ULL; ++c) {
    if (bits & 1ULL) {
      int32_t wOff = (singleCb >= 0) ? (c & 7) : c;
      float v = ScalarFmaDotF32(xNode, wnAllUb + wOff, Kn, wColStride) + bnUb[c];
      float y = (v > 0.0f) ? v : 0.0f;
      if (residual) { y += xNode[c]; }
      noRow[c] = y;
    }
    bits >>= 1;
  }
}

MESH_INLINE void BalFmaRefineOneNode(
    const __gm__ float* node, __gm__ float* nodeOut, __gm__ float* edgeOut,
    __ubuf__ float* wnAllUb, __ubuf__ float* bnUb, __ubuf__ float* xNode, __ubuf__ float* noRow,
    __ubuf__ float* allEfDF, __ubuf__ int32_t* iota512, __ubuf__ float* eoBatch,
    __ubuf__ int32_t* allEfE, __ubuf__ int32_t* inIdx, __ubuf__ uint8_t* mEq,
    int32_t n, uint64_t bits, int32_t totEfull, uint8_t repEf, int32_t singleCb,
    int32_t dn, int32_t de, int32_t residual, bool fast64N, bool noAligned, uint16_t dnBlks, uint16_t deBlks) {
  __ubuf__ float* aggRow = xNode + dn;
  VecZeroF32(aggRow, static_cast<uint32_t>(de));
  pipe_barrier(PIPE_V);
  int32_t inCnt = 0;
  if (totEfull > 0) {
    vcmpvs_eq(mEq, allEfDF, static_cast<float>(n), repEf, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(totEfull));
    vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(inIdx), reinterpret_cast<__ubuf__ uint32_t*>(iota512),
              reinterpret_cast<__ubuf__ uint32_t*>(mEq), 1, 1, 0, 8, 0);
    SyncVS();
    inCnt = static_cast<int32_t>(get_rsvd_cnt());
    InitVecMask();
  }
  SyncVMte2();
  if (fast64N) {
    copy_gm_to_ubuf(xNode, const_cast<__gm__ float*>(node + (static_cast<int64_t>(n) << 6)), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(noRow, nodeOut + (static_cast<int64_t>(n) << 6), 0, 1, 8, 0, 0);
  } else {
    CopyGmToUb1DF32(xNode, node + static_cast<int64_t>(n) * dn, dn);
    CopyGmToUb1DF32(noRow, nodeOut + static_cast<int64_t>(n) * dn, dn);
  }
  if (inCnt > 0) { BalFmaAccumNodeIncoming(edgeOut, aggRow, eoBatch, allEfE, inIdx, inCnt, de, deBlks); }
  else { SyncMte2S(); SyncVS(); }
  BalFmaComputeNodeCols(xNode, noRow, wnAllUb, bnUb, bits, singleCb, dn, de, residual);
  SyncSMte3();
  if (noAligned) { copy_ubuf_to_gm(nodeOut + static_cast<int64_t>(n) * dn, noRow, 0, 1, dnBlks, 0, 0); }
  else { CopyUbToGm1DF32(nodeOut + static_cast<int64_t>(n) * dn, noRow, dn); }
  SyncMte3V();
}

MESH_INLINE void BalFmaLoadWnAndIota(
    const __gm__ float* Wn, __ubuf__ float* wnAllUb, __ubuf__ float* allEfDF,
    __ubuf__ int32_t* iota512, __ubuf__ int32_t* allEfD,
    int32_t singleCb, bool fast64N, int32_t totEfull, uint8_t repEf, int32_t dn, int32_t de) {
  SyncVMte2();
  if (singleCb >= 0) { copy_gm_to_ubuf(wnAllUb, const_cast<__gm__ float*>(Wn + (singleCb << 3)), 0, 128, 1, 7, 0); }
  else if (fast64N) { copy_gm_to_ubuf(wnAllUb, const_cast<__gm__ float*>(Wn), 0, 1, 1024, 0, 0); }
  else { CopyGmToUb1DF32(wnAllUb, Wn, (dn + de) * dn); }
  if (totEfull > 0) { copy_gm_to_ubuf(iota512, const_cast<__gm__ int32_t*>(g_iota256), 0, 1, 32, 0, 0); }
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  if (totEfull > 0) {
    SyncSV();
    vconv_s322f32r(allEfDF, allEfD, repEf, 1, 1, 8, 8);
    if (totEfull > 256) { vadds(iota512 + 256, iota512, 256, 4, 1, 1, 8, 8); }
    pipe_barrier(PIPE_V);
  }
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
}

MESH_INLINE void BalFmaRunStepFNodes(
    const __gm__ float* node, const __gm__ float* Wn, __gm__ float* nodeOut, __gm__ float* edgeOut,
    __ubuf__ float* bnUb, __ubuf__ int32_t* allEfE, __ubuf__ int32_t* allEfD,
    __ubuf__ int32_t* allNId, __ubuf__ uint32_t* allNMask,
    int32_t totN, int32_t totEfull, int32_t vid, int32_t nAivs,
    int32_t dn, int32_t de, int32_t residual, bool fast64, uint16_t deBlks) {
  int32_t nStart = 0, nEnd = 0;
  PartitionRange(vid, totN / nAivs, totN % nAivs, nStart, nEnd);
  int32_t myTotN = nEnd - nStart;
  if (myTotN <= 0) { pipe_barrier(PIPE_ALL); return; }
  bool noAligned = ((reinterpret_cast<uint64_t>(nodeOut) & 31ULL) == 0ULL);
  uint16_t dnBlks = static_cast<uint16_t>(dn >> 3);
  __ubuf__ float* wnAllUb = reinterpret_cast<__ubuf__ float*>(0x00100);
  __ubuf__ float* xNode = reinterpret_cast<__ubuf__ float*>(0x08200);
  __ubuf__ float* noRow = reinterpret_cast<__ubuf__ float*>(0x08600);
  __ubuf__ float* allEfDF = reinterpret_cast<__ubuf__ float*>(0x09000);
  __ubuf__ int32_t* iota512 = reinterpret_cast<__ubuf__ int32_t*>(0x09800);
  __ubuf__ float* eoBatch = reinterpret_cast<__ubuf__ float*>(0x0A000);
  __ubuf__ int32_t* inIdx = reinterpret_cast<__ubuf__ int32_t*>(0x0B000);
  __ubuf__ uint8_t* mEq = reinterpret_cast<__ubuf__ uint8_t*>(0x0B800);
  bool fast64N = fast64 && noAligned && ((reinterpret_cast<uint64_t>(node) & 31ULL) == 0ULL) && ((reinterpret_cast<uint64_t>(Wn) & 31ULL) == 0ULL);
  int32_t singleCb = BalFmaFindSingleColBlk(allNMask, nStart, myTotN, fast64N);
  uint8_t repEf = static_cast<uint8_t>((totEfull + 63) >> 6);
  BalFmaLoadWnAndIota(Wn, wnAllUb, allEfDF, iota512, allEfD, singleCb, fast64N, totEfull, repEf, dn, de);
  for (int32_t idx = 0; idx < myTotN; ++idx) {
    uint64_t bits = static_cast<uint64_t>(allNMask[(nStart + idx) * 2 + 0]) |
                    (static_cast<uint64_t>(allNMask[(nStart + idx) * 2 + 1]) << 32);
    if (bits == 0ULL) { continue; }
    BalFmaRefineOneNode(node, nodeOut, edgeOut, wnAllUb, bnUb, xNode, noRow, allEfDF, iota512, eoBatch,
                        allEfE, inIdx, mEq, allNId[nStart + idx], bits, totEfull, repEf, singleCb,
                        dn, de, residual, fast64N, noAligned, dnBlks, deBlks);
  }
  pipe_barrier(PIPE_ALL);
}

MESH_INLINE void BalFmaRunStepDEdges(
    const __gm__ float* node, const __gm__ float* ea, const __gm__ float* We, __gm__ float* edgeOut,
    __ubuf__ float* weUb, __ubuf__ float* beUb,
    __ubuf__ int32_t* allEfE, __ubuf__ int32_t* allEfS, __ubuf__ int32_t* allEfD,
    int32_t eStart, int32_t myTotEf, int32_t dn, int32_t de, bool fast64, bool eoAligned, uint16_t deBlks) {
  for (int32_t b0 = 0; b0 < myTotEf; b0 += 8) {
    int32_t rb = AivMin(myTotEf - b0, 8);
    int32_t bE[8], bS[8], bD[8];
    for (int32_t r = 0; r < rb; ++r) {
      bE[r] = allEfE[eStart + b0 + r];
      bS[r] = allEfS[eStart + b0 + r];
      bD[r] = allEfD[eStart + b0 + r];
    }
    if (fast64 && rb <= 4) {
      BalFmaEdgeBatchFast64K16(node, ea, edgeOut, weUb, beUb, bE, bS, bD, rb, eoAligned);
    } else {
      BalFmaEdgeBatchK8(node, ea, We, edgeOut, weUb, beUb, bE, bS, bD, rb, dn, de, fast64, eoAligned, deBlks);
    }
  }
}

MESH_INLINE void BalFmaRunStepsDEF(
    const __gm__ float* node, const __gm__ float* ea, const __gm__ float* We, const __gm__ float* Wn,
    __gm__ float* nodeOut, __gm__ float* edgeOut, __ubuf__ float* beUb, __ubuf__ float* bnUb,
    __ubuf__ int32_t* allEfE, __ubuf__ int32_t* allEfS, __ubuf__ int32_t* allEfD,
    __ubuf__ int32_t* allNId, __ubuf__ uint32_t* allNMask, __ubuf__ float* isFlaggedN,
    __ubuf__ int32_t* ecCacheE, __ubuf__ int32_t* ecCacheS, __ubuf__ int32_t* ecCacheD, __ubuf__ uint32_t* ecCacheM,
    int32_t totN, int32_t totEfull, int32_t myTotEc, int32_t vid, int32_t nAivs,
    int32_t N, int32_t dn, int32_t de, int32_t residual) {
  bool fast64 = (dn == 64 && de == 64);
  bool eoAligned = ((reinterpret_cast<uint64_t>(edgeOut) & 31ULL) == 0ULL);
  uint16_t deBlks = static_cast<uint16_t>(de >> 3);
  __ubuf__ float* weUb = reinterpret_cast<__ubuf__ float*>(0x00100);
  int32_t eStart = 0, eEnd = 0;
  PartitionRange(vid, totEfull / nAivs, totEfull % nAivs, eStart, eEnd);
  int32_t myTotEf = eEnd - eStart;
  bool weLoaded = false;
  if ((myTotEf > 0 || myTotEc > 0) && fast64) {
    SyncVMte2(); SyncSMte2(); copy_gm_to_ubuf(weUb, const_cast<__gm__ float*>(We), 0, 1, 1536, 0, 0); SyncMte2V();
    weLoaded = true;
  }
  if (myTotEf > 0) { BalFmaRunStepDEdges(node, ea, We, edgeOut, weUb, beUb, allEfE, allEfS, allEfD, eStart, myTotEf, dn, de, fast64, eoAligned, deBlks); }
  if (myTotEc > 0) { BalFmaRunStepECells(node, ea, We, edgeOut, weUb, beUb, isFlaggedN, ecCacheE, ecCacheS, ecCacheD, ecCacheM, myTotEc, N, dn, de, fast64, eoAligned, weLoaded, deBlks); }
  if (totN == 0) { pipe_barrier(PIPE_ALL); return; }
  SyncAllAivFfts<9>(nAivs);
  BalFmaRunStepFNodes(node, Wn, nodeOut, edgeOut, bnUb, allEfE, allEfD, allNId, allNMask, totN, totEfull, vid, nAivs, dn, de, residual, fast64, deBlks);
}

struct BalFmaTables {
  __ubuf__ int32_t* allEfE;
  __ubuf__ int32_t* allEfS;
  __ubuf__ int32_t* allEfD;
  __ubuf__ int32_t* allNId;
  __ubuf__ uint32_t* allNMask;
  __ubuf__ float* isFlaggedN;
  __ubuf__ int32_t* ecCacheE;
  __ubuf__ int32_t* ecCacheS;
  __ubuf__ int32_t* ecCacheD;
  __ubuf__ uint32_t* ecCacheM;
  __ubuf__ int32_t* eiS;
  __ubuf__ int32_t* eiD;
  __ubuf__ int32_t* packAll;
  __ubuf__ int32_t* iota1k;
};

MESH_INLINE BalFmaTables MakeBalFmaTables() {
  BalFmaTables t{};
  t.allEfE = reinterpret_cast<__ubuf__ int32_t*>(0x27C00);
  t.allEfS = reinterpret_cast<__ubuf__ int32_t*>(0x28400);
  t.allEfD = reinterpret_cast<__ubuf__ int32_t*>(0x28C00);
  t.allNId = reinterpret_cast<__ubuf__ int32_t*>(0x29400);
  t.allNMask = reinterpret_cast<__ubuf__ uint32_t*>(0x29C00);
  t.isFlaggedN = reinterpret_cast<__ubuf__ float*>(0x2E400);
  t.ecCacheE = reinterpret_cast<__ubuf__ int32_t*>(0x2F400);
  t.ecCacheS = reinterpret_cast<__ubuf__ int32_t*>(0x2F500);
  t.ecCacheD = reinterpret_cast<__ubuf__ int32_t*>(0x2F600);
  t.ecCacheM = reinterpret_cast<__ubuf__ uint32_t*>(0x2F700);
  t.eiS = reinterpret_cast<__ubuf__ int32_t*>(0x00400);
  t.eiD = reinterpret_cast<__ubuf__ int32_t*>(0x04400);
  t.packAll = reinterpret_cast<__ubuf__ int32_t*>(0x08400);
  t.iota1k = reinterpret_cast<__ubuf__ int32_t*>(0x0EC00);
  return t;
}

MESH_NOINLINE void RunCubeBalancedFmaRefineAiv(
    const __gm__ float* node, const __gm__ int32_t* ei, const __gm__ float* ea,
    const __gm__ float* We, const __gm__ float* Wn, __gm__ float* nodeOut, __gm__ float* edgeOut,
    __gm__ int32_t* wsRefBase, __ubuf__ int32_t* locEcE, __ubuf__ uint32_t* locEcM, int32_t myEcCnt,
    __ubuf__ int32_t* locN, __ubuf__ uint32_t* locNM, int32_t myNcnt, int32_t myOv,
    __ubuf__ float* beUb, __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t N, int32_t E, int32_t dn, int32_t de, int32_t act, int32_t residual) {
#if !defined(ASCENDC_CPU_DEBUG)
  AscendC::ICachePreLoad(6);
#endif
  InitVecMask();
  if (nAivs > 64) {
    SyncAllAivFfts<8>(nAivs);
    DekkerRefineAll64Ub(node, ei, ea, We, Wn, nodeOut, edgeOut, beUb, bnUb, tanhScr, vid, nAivs, N, E, dn, de, act, residual);
    return;
  }
  BalFmaPackLocalFlags(wsRefBase, locEcE, locEcM, myEcCnt, locN, locNM, myNcnt, myOv, vid, nAivs);
  BalFmaTables t = MakeBalFmaTables();
  int32_t totEc = 0, totN = 0, anyOv = 0, ecStart = 0, ecEnd = 0;
  BalFmaLoadMetaWave(ei, wsRefBase, t.isFlaggedN, t.eiS, t.eiD, t.packAll, t.iota1k, nAivs, N, E, totEc, totN, anyOv);
  if (totEc == 0 && totN == 0 && anyOv == 0) { wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); return; }
  PartitionRange(vid, totEc / nAivs, totEc % nAivs, ecStart, ecEnd);
  int32_t myTotEc = ecEnd - ecStart;
  if (anyOv != 0 || totEc > 512 || totN > 512 || myTotEc > 64) {
    wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
    DekkerRefineAll64Ub(node, ei, ea, We, Wn, nodeOut, edgeOut, beUb, bnUb, tanhScr, vid, nAivs, N, E, dn, de, act, residual);
    return;
  }
  BalFmaUnpackAllSlots(t.packAll, t.eiS, t.eiD, t.allNId, t.allNMask, t.isFlaggedN, t.ecCacheE, t.ecCacheS, t.ecCacheD, t.ecCacheM, nAivs, ecStart, ecEnd);
  int32_t totEfull = (totN > 0) ? BalFmaFilterAllEfull(t.eiS, t.eiD, t.iota1k, t.isFlaggedN, t.allEfE, t.allEfS, t.allEfD, N, E) : 0;
  if (totEfull > 512) {
    DekkerRefineAll64Ub(node, ei, ea, We, Wn, nodeOut, edgeOut, beUb, bnUb, tanhScr, vid, nAivs, N, E, dn, de, act, residual);
    return;
  }
  BalFmaRunStepsDEF(node, ea, We, Wn, nodeOut, edgeOut, beUb, bnUb, t.allEfE, t.allEfS, t.allEfD,
                    t.allNId, t.allNMask, t.isFlaggedN, t.ecCacheE, t.ecCacheS, t.ecCacheD, t.ecCacheM,
                    totN, totEfull, myTotEc, vid, nAivs, N, dn, de, residual);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
