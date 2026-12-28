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

#include "memp_aiv_dekker_select.h"
#include "memp_aiv_gemm_filter.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE void MixBloomAggStep64(uint64_t& seen, __ubuf__ float* aggUb, __ubuf__ float* src, int32_t dLoc) {
  uint64_t bit = 1ULL << static_cast<uint32_t>(dLoc & 63);
  if (seen & bit) {
    pipe_barrier(PIPE_V);
    seen = 0ULL;
  }
  seen |= bit;
  vadd(aggUb + (dLoc << 6), aggUb + (dLoc << 6), src, 1, 1, 1, 1, 8, 8, 8);
}

MESH_INLINE void MixBloomAggBatch64Fast(
    __ubuf__ float* aggUb, __ubuf__ float* pe, const __ubuf__ int32_t* cD, int32_t hb) {
  uint64_t seen = 0ULL;
  int32_t i = 0;
  for (; i + 3 < hb; i += 4) {
    MixBloomAggStep64(seen, aggUb, pe + ((i + 0) << 6), cD[i + 0]);
    MixBloomAggStep64(seen, aggUb, pe + ((i + 1) << 6), cD[i + 1]);
    MixBloomAggStep64(seen, aggUb, pe + ((i + 2) << 6), cD[i + 2]);
    MixBloomAggStep64(seen, aggUb, pe + ((i + 3) << 6), cD[i + 3]);
  }
  for (; i < hb; ++i) {
    MixBloomAggStep64(seen, aggUb, pe + (i << 6), cD[i]);
  }
}

template <bool CheckSrc, bool Le64>
MESH_INLINE void MixBloomAggLoopImpl(
    __ubuf__ float* aggUb, __ubuf__ float* srcBuf,
    const __ubuf__ int32_t* dArr, const __ubuf__ int32_t* sArr,
    int32_t dSub, int32_t hb, int32_t N, int32_t dep, int32_t anyBad) {
  uint64_t seen = 0ULL;
  if (Le64 && dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  for (int32_t i = 0; i < hb; ++i) {
    if (CheckSrc && anyBad && ((sArr[i] | (N - 1 - sArr[i])) < 0)) {
      continue;
    }
    int32_t dLoc = dArr[i] - dSub;
    uint64_t bit = 1ULL << static_cast<uint32_t>(dLoc & 63);
    if (seen & bit) {
      pipe_barrier(PIPE_V);
      seen = 0ULL;
    }
    seen |= bit;
    if (Le64) {
      vadd(aggUb + dLoc * dep, aggUb + dLoc * dep, srcBuf + i * dep, 1, 1, 1, 1, 8, 8, 8);
    } else {
      VecAddF32(aggUb + dLoc * dep, aggUb + dLoc * dep, srcBuf + i * dep, static_cast<uint32_t>(dep));
    }
  }
  if (Le64 && dep < 64) {
    SetFullMask();
  }
}

template <bool CheckSrc>
MESH_INLINE void MixBloomAggBatchGen(
    __ubuf__ float* aggUb, __ubuf__ float* srcBuf,
    const __ubuf__ int32_t* dArr, const __ubuf__ int32_t* sArr,
    int32_t dSub, int32_t hb, int32_t N, int32_t dep, int32_t anyBad) {
  if (dep <= 64) {
    MixBloomAggLoopImpl<CheckSrc, true>(aggUb, srcBuf, dArr, sArr, dSub, hb, N, dep, anyBad);
  } else {
    MixBloomAggLoopImpl<CheckSrc, false>(aggUb, srcBuf, dArr, sArr, dSub, hb, N, dep, anyBad);
  }
}

MESH_INLINE void MixStep1InitFirstChunk(
    const __gm__ int32_t* ei, int32_t E, __ubuf__ int32_t* baseIdx,
    __ubuf__ int32_t* dst0, __ubuf__ int32_t* src0) {
  int32_t ec0 = AivMin(E, 4096);
  CopyGmToUb1DI32(baseIdx, g_iota64, 64);
  CopyGmToUb1DI32(dst0, ei + E, ec0);
  CopyGmToUb1DI32(src0, ei, ec0);
  SyncMte2V();
  int32_t lim = Align64(ec0);
  for (int32_t step = 64; step < lim; step <<= 1) {
    vadds(baseIdx + step, baseIdx, step, static_cast<uint8_t>(step >> 6), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
}

MESH_INLINE void MixStep1PrefetchChunk(
    const __gm__ int32_t* ei, int32_t E, int32_t ch, int32_t numChunks, int32_t nsl,
    __ubuf__ int32_t* dstNext, __ubuf__ int32_t* srcNext, bool* pendV2Mte2) {
  if (ch + 1 >= numChunks) { return; }
  int32_t eNext = (ch + 1) * 4096;
  int32_t ecNext = AivMin(E - eNext, 4096);
  if (pendV2Mte2[nsl]) {
    wait_flag(PIPE_V, PIPE_MTE2, AivEv01(nsl));
    pendV2Mte2[nsl] = false;
  }
  CopyGmToUb1DI32(dstNext, ei + E + eNext, ecNext);
  CopyGmToUb1DI32(srcNext, ei + eNext, ecNext);
  set_flag(PIPE_MTE2, PIPE_V, AivEv01(nsl));
}

MESH_INLINE bool MixStep1AppendHits(
    __ubuf__ int32_t* hitEAll, __ubuf__ int32_t* hitDAll, __ubuf__ int32_t* hitSAll,
    __ubuf__ int32_t* hitETmp, __ubuf__ int32_t* hitDTmp, __ubuf__ int32_t* hitSTmp,
    __ubuf__ int32_t* chunkMetaUb, int32_t hits, int32_t eBase, int32_t nAiv0,
    int32_t& cur, int32_t& outChunks) {
  int32_t hp8 = Align8(hits);
  if (cur + hp8 > 2048) { return false; }
  VecAddsI32(hitEAll + cur, hitETmp, eBase, static_cast<uint32_t>(hp8));
  VecAddsI32(hitDAll + cur, hitDTmp, -nAiv0, static_cast<uint32_t>(hp8));
  VecCopyF32(reinterpret_cast<__ubuf__ float*>(hitSAll + cur),
             reinterpret_cast<__ubuf__ float*>(hitSTmp), static_cast<uint32_t>(hp8));
  pipe_barrier(PIPE_V);
  chunkMetaUb[outChunks] = cur;
  chunkMetaUb[32 + outChunks] = hits;
  ++outChunks;
  cur += hp8;
  return true;
}

MESH_NOINLINE int32_t MixStep1PreFilter3(
    const __gm__ int32_t* ei, int32_t E, int32_t nAiv0, int32_t nAiv1,
    __ubuf__ int32_t* hitEAll, __ubuf__ int32_t* hitDAll, __ubuf__ int32_t* hitSAll,
    __ubuf__ int32_t* chunkMetaUb) {
  InitVecMask();
  if (nAiv1 <= nAiv0) { SyncMte2V(); return 0; }
  int32_t numChunks = (E + 4095) / 4096;
  if (numChunks > 32) { return -1; }
  __ubuf__ int32_t* dstI[2] = {reinterpret_cast<__ubuf__ int32_t*>(0x00000), reinterpret_cast<__ubuf__ int32_t*>(0x04000)};
  __ubuf__ int32_t* srcI[2] = {reinterpret_cast<__ubuf__ int32_t*>(0x08000), reinterpret_cast<__ubuf__ int32_t*>(0x0C000)};
  __ubuf__ float* dstF = reinterpret_cast<__ubuf__ float*>(0x10000);
  __ubuf__ int32_t* baseIdx = reinterpret_cast<__ubuf__ int32_t*>(0x14000);
  __ubuf__ int32_t* hitETmp = reinterpret_cast<__ubuf__ int32_t*>(0x18000);
  __ubuf__ int32_t* hitDTmp = reinterpret_cast<__ubuf__ int32_t*>(0x1C000);
  __ubuf__ int32_t* hitSTmp = reinterpret_cast<__ubuf__ int32_t*>(0x20000);
  __ubuf__ uint8_t* maskGe = reinterpret_cast<__ubuf__ uint8_t*>(0x24000);
  __ubuf__ uint8_t* maskLt = reinterpret_cast<__ubuf__ uint8_t*>(0x24200);
  MixStep1InitFirstChunk(ei, E, baseIdx, dstI[0], srcI[0]);
  bool pendV2Mte2[2] = {false, false};
  int32_t cur = 0, outChunks = 0;
  bool ok = true;
  for (int32_t ch = 0; ch < numChunks; ++ch) {
    int32_t sl = ch & 1, nsl = sl ^ 1, eBase = ch * 4096;
    MixStep1PrefetchChunk(ei, E, ch, numChunks, nsl, dstI[nsl], srcI[nsl], pendV2Mte2);
    if (ch > 0) { wait_flag(PIPE_MTE2, PIPE_V, AivEv01(sl)); }
    int32_t hits = FilterDstRangeVreduce3(hitETmp, hitDTmp, hitSTmp, dstI[sl], srcI[sl],
                                          baseIdx, dstF, maskGe, maskLt, AivMin(E - eBase, 4096), nAiv0, nAiv1);
    set_flag(PIPE_V, PIPE_MTE2, AivEv01(sl));
    pendV2Mte2[sl] = true;
    if (hits > 0 && !MixStep1AppendHits(hitEAll, hitDAll, hitSAll, hitETmp, hitDTmp, hitSTmp,
                                        chunkMetaUb, hits, eBase, nAiv0, cur, outChunks)) {
      ok = false;
      if (ch + 1 < numChunks) { wait_flag(PIPE_MTE2, PIPE_V, AivEv01(nsl)); }
      break;
    }
  }
  if (pendV2Mte2[0]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
  if (pendV2Mte2[1]) { wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1); }
  SyncVS();
  return ok ? outChunks : -1;
}

__aicore__ inline bool NextHitBatch(
    int32_t& ch, int32_t& h0, int32_t numHitChunks, const __ubuf__ int32_t* chunkMetaUb,
    int32_t maxB, int32_t& outOff, int32_t& outHb) {
  while (ch < numHitChunks && h0 >= chunkMetaUb[32 + ch]) {
    ++ch;
    h0 = 0;
  }
  if (ch >= numHitChunks) { return false; }
  int32_t rem = chunkMetaUb[32 + ch] - h0;
  outOff = chunkMetaUb[ch] + h0;
  outHb = AivMin(rem, maxB);
  h0 += outHb;
  return true;
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
