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

#include "memp_aiv_mix_step23_stream.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE void MixStep3GatherEdgeBatch(
    __ubuf__ float* eBufUb, __gm__ float* edgeOut, const __ubuf__ int32_t* edgeArr,
    int32_t eAdd, int32_t hb, int32_t de, int32_t dep, bool deAligned, uint16_t deBlks) {
  SyncVMte2();
  for (int32_t i = 0; i < hb; ++i) {
    int64_t row = static_cast<int64_t>(eAdd + edgeArr[i]) * de;
    if (deAligned) { copy_gm_to_ubuf(eBufUb + i * dep, edgeOut + row, 0, 1, deBlks, 0, 0); }
    else { CopyGmToUb1DF32(eBufUb + i * dep, edgeOut + row, de); }
  }
  SyncMte2V();
}

MESH_INLINE void MixStep3StreamChunk(
    const __gm__ int32_t* ei, __gm__ float* edgeOut, __gm__ float* aggGmPtr,
    __ubuf__ float* aggUb, __ubuf__ float* eBufUb, __ubuf__ int32_t* dstI, __ubuf__ float* dstF,
    __ubuf__ int32_t* baseIdx, __ubuf__ int32_t* hitE, __ubuf__ int32_t* hitD,
    __ubuf__ uint8_t* maskGe, __ubuf__ uint8_t* maskLt,
    int32_t c0, int32_t cn, int32_t E, int32_t de, int32_t dep,
    int32_t maxBatchE, bool deAligned, uint16_t deBlks) {
  VecZeroF32(aggUb, static_cast<uint32_t>(cn * dep));
  pipe_barrier(PIPE_V);
  for (int32_t eBase = 0; eBase < E; eBase += 2048) {
    int32_t ec = AivMin(E - eBase, 2048);
    SyncVMte2();
    CopyGmToUb1DI32(dstI, ei + E + eBase, ec);
    SyncMte2V();
    int32_t hits = FilterDstRangeVreduce(hitE, hitD, dstI, baseIdx, dstF, maskGe, maskLt, ec, c0, c0 + cn);
    for (int32_t h0 = 0; h0 < hits; h0 += maxBatchE) {
      int32_t hb = AivMin(hits - h0, maxBatchE);
      MixStep3GatherEdgeBatch(eBufUb, edgeOut, hitE + h0, eBase, hb, de, dep, deAligned, deBlks);
      MixBloomAggBatchGen<false>(aggUb, eBufUb, hitD + h0, nullptr, c0, hb, 0, dep, 0);
      pipe_barrier(PIPE_V);
    }
  }
  SyncVMte3();
  CopyUbToGm2DF32(aggGmPtr + static_cast<int64_t>(c0) * de, aggUb, cn, de, de);
  SyncMte3V();
  SyncMte3Mte2();
  SyncVMte2();
}

MESH_NOINLINE void MixStep3AggStreaming(
    const __gm__ int32_t* ei, __gm__ float* edgeOut, __gm__ float* aggGmPtr,
    int32_t nAiv0, int32_t nAiv1, int32_t E, int32_t de, int32_t dep, int32_t maxChunkN) {
  InitVecMask();
  __ubuf__ float* aggUb = reinterpret_cast<__ubuf__ float*>(0x00000);
  __ubuf__ float* eBufUb = reinterpret_cast<__ubuf__ float*>(0x18100);
  __ubuf__ int32_t* dstI = reinterpret_cast<__ubuf__ int32_t*>(0x1C400);
  __ubuf__ float* dstF = reinterpret_cast<__ubuf__ float*>(0x1E400);
  __ubuf__ int32_t* baseIdx = reinterpret_cast<__ubuf__ int32_t*>(0x20400);
  __ubuf__ int32_t* hitE = reinterpret_cast<__ubuf__ int32_t*>(0x22400);
  __ubuf__ int32_t* hitD = reinterpret_cast<__ubuf__ int32_t*>(0x24400);
  __ubuf__ uint8_t* maskGe = reinterpret_cast<__ubuf__ uint8_t*>(0x26400);
  __ubuf__ uint8_t* maskLt = reinterpret_cast<__ubuf__ uint8_t*>(0x26800);
  bool deAligned = ((de & 7) == 0) && ((reinterpret_cast<uint64_t>(edgeOut) & 31ULL) == 0ULL);
  uint16_t deBlks = static_cast<uint16_t>(de >> 3);
  int32_t maxBatchE = AivMax(AivMin(4096 / dep, 64), 1);
  CopyGmToUb1DI32(baseIdx, g_iota64, 64);
  SyncMte2V();
  for (int32_t step = 64; step < 2048; step <<= 1) {
    vadds(baseIdx + step, baseIdx, step, static_cast<uint8_t>(step >> 6), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  for (int32_t c0 = nAiv0; c0 < nAiv1; c0 += maxChunkN) {
    MixStep3StreamChunk(ei, edgeOut, aggGmPtr, aggUb, eBufUb, dstI, dstF, baseIdx, hitE, hitD,
                        maskGe, maskLt, c0, AivMin(nAiv1 - c0, maxChunkN), E, de, dep,
                        maxBatchE, deAligned, deBlks);
  }
}

MESH_INLINE void MixStep3CsrCountBlocks(
    const __gm__ int32_t* ei, __gm__ int32_t* wsCnt,
    __ubuf__ int32_t* cntUb, __ubuf__ int32_t* dChunk, __ubuf__ int32_t* sChunk,
    int32_t vid, int32_t eV0, int32_t eV1, int32_t N, int32_t E, int32_t blkNodes, int32_t numBlks) {
  VecZeroF32(reinterpret_cast<__ubuf__ float*>(cntUb), static_cast<uint32_t>(Align8(numBlks)));
  SyncVS();
  for (int32_t e0 = eV0; e0 < eV1; e0 += 2048) {
    int32_t ec = AivMin(eV1 - e0, 2048);
    CopyGmToUb1DI32(dChunk, ei + E + e0, ec);
    CopyGmToUb1DI32(sChunk, ei + e0, ec);
    SyncMte2S();
    for (int32_t i = 0; i < ec; ++i) {
      int32_t s = sChunk[i], d = dChunk[i];
      if ((s | d | (N - 1 - s) | (N - 1 - d)) >= 0) {
        int32_t b = d / blkNodes;
        cntUb[b] = cntUb[b] + 1;
      }
    }
    SyncSMte2();
  }
  SyncSMte3();
  CopyUbToGm1DI32(wsCnt + static_cast<int64_t>(vid) * numBlks, cntUb, numBlks);
  pipe_barrier(PIPE_ALL);
  AscendC::SyncAll<true>();
  InitVecMask();
}

MESH_INLINE void MixStep3CsrPrefixSum(
    __gm__ int32_t* wsCnt, __gm__ int32_t* wsPtr,
    __ubuf__ int32_t* cntUb, __ubuf__ int32_t* totUb, __ubuf__ int32_t* rowTmp, __ubuf__ int32_t* stgFill,
    int32_t vid, int32_t nAivs, int32_t numBlks) {
  uint32_t nbPad = static_cast<uint32_t>(Align8(numBlks));
  VecZeroF32(reinterpret_cast<__ubuf__ float*>(cntUb), nbPad);
  VecZeroF32(reinterpret_cast<__ubuf__ float*>(totUb), nbPad);
  VecZeroF32(reinterpret_cast<__ubuf__ float*>(stgFill), nbPad);
  pipe_barrier(PIPE_V);
  for (int32_t c = 0; c < nAivs; ++c) {
    SyncVMte2();
    CopyGmToUb1DI32(rowTmp, wsCnt + static_cast<int64_t>(c) * numBlks, numBlks);
    SyncMte2V();
    for (uint32_t off = 0; off < nbPad; off += 64u) {
      uint32_t k = (nbPad - off > 64u) ? 64u : (nbPad - off);
      if (k < 64u) { SetLaneMask(k); }
      vadd(totUb + off, totUb + off, rowTmp + off, 1, 1, 1, 1, 8, 8, 8);
      if (c < vid) { vadd(cntUb + off, cntUb + off, rowTmp + off, 1, 1, 1, 1, 8, 8, 8); }
      if (k < 64u) { SetFullMask(); }
    }
    pipe_barrier(PIPE_V);
  }
  SyncVS();
  int32_t running = 0;
  for (int32_t b = 0; b < numBlks; ++b) {
    int32_t t = totUb[b];
    cntUb[b] = running + cntUb[b];
    totUb[b] = running;
    running += t;
  }
  totUb[numBlks] = running;
  if (vid == 0) {
    SyncSMte3();
    CopyUbToGm1DI32(wsPtr, totUb, numBlks + 1);
    SyncMte3S();
  }
}

MESH_INLINE void MixStep3CsrScatterEdge(
    __gm__ int32_t* wsEdge, __gm__ int32_t* wsDst,
    __ubuf__ int32_t* cntUb, __ubuf__ int32_t* stgFill, __ubuf__ int32_t* stgEdge, __ubuf__ int32_t* stgDst,
    int32_t b, int32_t edgeId, int32_t dstNode) {
  int32_t f = stgFill[b];
  stgEdge[(b << 4) + f] = edgeId;
  stgDst[(b << 4) + f] = dstNode;
  ++f;
  if (f == 16) {
    int32_t pos = cntUb[b];
    cntUb[b] = pos + 16;
    SyncSMte3();
    CopyUbToGm1DI32(wsEdge + pos, stgEdge + (b << 4), 16);
    CopyUbToGm1DI32(wsDst + pos, stgDst + (b << 4), 16);
    SyncMte3S();
    f = 0;
  }
  stgFill[b] = f;
}

MESH_INLINE void MixStep3CsrScatterBlocks(
    const __gm__ int32_t* ei, __gm__ int32_t* wsEdge, __gm__ int32_t* wsDst,
    __ubuf__ int32_t* cntUb, __ubuf__ int32_t* stgFill, __ubuf__ int32_t* dChunk, __ubuf__ int32_t* sChunk,
    __ubuf__ int32_t* stgEdge, __ubuf__ int32_t* stgDst,
    int32_t eV0, int32_t eV1, int32_t N, int32_t E, int32_t blkNodes, int32_t numBlks) {
  for (int32_t e0 = eV0; e0 < eV1; e0 += 2048) {
    int32_t ec = AivMin(eV1 - e0, 2048);
    CopyGmToUb1DI32(dChunk, ei + E + e0, ec);
    CopyGmToUb1DI32(sChunk, ei + e0, ec);
    SyncMte2S();
    for (int32_t i = 0; i < ec; ++i) {
      int32_t s = sChunk[i], d = dChunk[i];
      if ((s | d | (N - 1 - s) | (N - 1 - d)) >= 0) {
        MixStep3CsrScatterEdge(wsEdge, wsDst, cntUb, stgFill, stgEdge, stgDst, d / blkNodes, e0 + i, d);
      }
    }
    SyncSMte2();
  }
  SyncSMte3();
  for (int32_t b = 0; b < numBlks; ++b) {
    int32_t f = stgFill[b];
    if (f > 0) {
      int32_t pos = cntUb[b];
      CopyUbToGm1DI32(wsEdge + pos, stgEdge + (b << 4), f);
      CopyUbToGm1DI32(wsDst + pos, stgDst + (b << 4), f);
    }
  }
  pipe_barrier(PIPE_ALL);
  AscendC::SyncAll<true>();
  InitVecMask();
}

MESH_INLINE int32_t MixStep3CsrCompactChunk(
    __ubuf__ int32_t* bEdge, __ubuf__ int32_t* bDst, int32_t ec, int32_t c0, int32_t c1) {
  int32_t hCnt = 0;
  for (int32_t i = 0; i < ec; ++i) {
    int32_t d = bDst[i];
    if (d >= c0 && d < c1) {
      bEdge[hCnt] = bEdge[i];
      bDst[hCnt] = d - c0;
      ++hCnt;
    }
  }
  return hCnt;
}

MESH_INLINE void MixStep3CsrAggBlockChunk(
    __gm__ float* edgeOut, __gm__ float* aggGmPtr, __gm__ int32_t* wsEdge, __gm__ int32_t* wsDst,
    __ubuf__ float* aggUb, __ubuf__ float* eBufUb, __ubuf__ int32_t* bEdge, __ubuf__ int32_t* bDst,
    int32_t p0b, int32_t p1b, int32_t c0, int32_t cn, bool fullBlk,
    int32_t de, int32_t dep, int32_t maxBatchE, bool deAligned, uint16_t deBlks) {
  VecZeroF32(aggUb, static_cast<uint32_t>(cn * dep));
  pipe_barrier(PIPE_V);
  int32_t c1 = c0 + cn;
  for (int32_t pos = p0b; pos < p1b; pos += 2048) {
    int32_t ec = AivMin(p1b - pos, 2048);
    SyncVMte2();
    CopyGmToUb1DI32(bEdge, wsEdge + pos, ec);
    CopyGmToUb1DI32(bDst, wsDst + pos, ec);
    SyncMte2S();
    int32_t hCnt = fullBlk ? ec : MixStep3CsrCompactChunk(bEdge, bDst, ec, c0, c1);
    int32_t dSub = fullBlk ? c0 : 0;
    for (int32_t h0 = 0; h0 < hCnt; h0 += maxBatchE) {
      int32_t hb = AivMin(hCnt - h0, maxBatchE);
      MixStep3GatherEdgeBatch(eBufUb, edgeOut, bEdge + h0, 0, hb, de, dep, fullBlk && deAligned, deBlks);
      MixBloomAggBatchGen<false>(aggUb, eBufUb, bDst + h0, nullptr, dSub, hb, 0, dep, 0);
      pipe_barrier(PIPE_V);
    }
  }
  SyncVMte3();
  CopyUbToGm2DF32(aggGmPtr + static_cast<int64_t>(c0) * de, aggUb, cn, de, de);
  SyncMte3V();
  SyncMte3Mte2();
  SyncVMte2();
}

MESH_NOINLINE void MixStep3AggHugeCsr(
    const __gm__ int32_t* ei, __gm__ float* edgeOut, __gm__ float* aggGmPtr, GM_ADDR csrWsGm,
    int32_t vid, int32_t nAivs, int32_t N, int32_t E, int32_t de, int32_t dep,
    int32_t blkNodes, int32_t numBlks, int32_t maxChunkN) {
  InitVecMask();
  __gm__ int32_t* wsCnt = reinterpret_cast<__gm__ int32_t*>(csrWsGm);
  __gm__ int32_t* wsPtr = wsCnt + static_cast<int64_t>(nAivs) * numBlks;
  __gm__ int32_t* wsEdge = wsPtr + (numBlks + 1);
  __gm__ int32_t* wsDst = wsEdge + E;
  bool deAligned = ((de & 7) == 0) && ((reinterpret_cast<uint64_t>(edgeOut) & 31ULL) == 0ULL);
  uint16_t deBlks = static_cast<uint16_t>(de >> 3);
  int32_t eV0 = static_cast<int32_t>((static_cast<int64_t>(E) * vid) / nAivs);
  int32_t eV1 = static_cast<int32_t>((static_cast<int64_t>(E) * (vid + 1)) / nAivs);
  __ubuf__ int32_t* cntUb = reinterpret_cast<__ubuf__ int32_t*>(0x00000);
  __ubuf__ int32_t* totUb = reinterpret_cast<__ubuf__ int32_t*>(0x01000);
  __ubuf__ int32_t* rowTmp = reinterpret_cast<__ubuf__ int32_t*>(0x02000);
  __ubuf__ int32_t* stgFill = reinterpret_cast<__ubuf__ int32_t*>(0x03000);
  __ubuf__ int32_t* dChunk = reinterpret_cast<__ubuf__ int32_t*>(0x04000);
  __ubuf__ int32_t* sChunk = reinterpret_cast<__ubuf__ int32_t*>(0x06000);
  __ubuf__ int32_t* stgEdge = reinterpret_cast<__ubuf__ int32_t*>(0x08000);
  __ubuf__ int32_t* stgDst = reinterpret_cast<__ubuf__ int32_t*>(0x12000);
  MixStep3CsrCountBlocks(ei, wsCnt, cntUb, dChunk, sChunk, vid, eV0, eV1, N, E, blkNodes, numBlks);
  MixStep3CsrPrefixSum(wsCnt, wsPtr, cntUb, totUb, rowTmp, stgFill, vid, nAivs, numBlks);
  MixStep3CsrScatterBlocks(ei, wsEdge, wsDst, cntUb, stgFill, dChunk, sChunk, stgEdge, stgDst, eV0, eV1, N, E, blkNodes, numBlks);
  __ubuf__ float* aggUb = reinterpret_cast<__ubuf__ float*>(0x00000);
  __ubuf__ float* eBufUb = reinterpret_cast<__ubuf__ float*>(0x18100);
  __ubuf__ int32_t* bEdge = reinterpret_cast<__ubuf__ int32_t*>(0x1C400);
  __ubuf__ int32_t* bDst = reinterpret_cast<__ubuf__ int32_t*>(0x1E400);
  int32_t maxBatchE = AivMax(AivMin(4096 / dep, 64), 1);
  for (int32_t b = vid; b < numBlks; b += nAivs) {
    int32_t bNode0 = b * blkNodes, bNode1 = AivMin(bNode0 + blkNodes, N);
    if (bNode0 >= bNode1) { continue; }
    CopyGmToUb1DI32(bEdge, wsPtr + b, 2);
    SyncMte2S();
    int32_t p0b = bEdge[0], p1b = bEdge[1];
    for (int32_t c0 = bNode0; c0 < bNode1; c0 += maxChunkN) {
      int32_t cn = AivMin(bNode1 - c0, maxChunkN);
      MixStep3CsrAggBlockChunk(edgeOut, aggGmPtr, wsEdge, wsDst, aggUb, eBufUb, bEdge, bDst,
                               p0b, p1b, c0, cn, (c0 == bNode0 && c0 + cn == bNode1),
                               de, dep, maxBatchE, deAligned, deBlks);
    }
  }
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
