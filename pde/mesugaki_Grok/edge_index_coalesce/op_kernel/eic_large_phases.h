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

#include "eic_large_prim.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void LargeResetHistAndGuard() {
  ResetMaskNorm();
  vector_dup(UbU32(LV2_LHIST), 0u, 8, 1, 1, 8, 8);
  UbI32(LG_K - 4u)[0] = 0;
  SetFlag<HardEvent::S_V>(EVENT_ID3);
  WaitFlag<HardEvent::S_V>(EVENT_ID3);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void LargeReduceGlobalMinMax(
    const LargeCtx& c, int32_t& gMin, int32_t& gMax) {
  LoadB32(UbU8(0x00000u), c.wsMinMax, c.cores * 8u);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  gMin = 0x7FFFFFFF;
  gMax = -1;
  __ubuf__ int32_t* allMM = UbI32(0x00000u);
  for (uint32_t ci = 0u; ci < c.cores; ++ci) {
    int32_t v0 = allMM[ci * 8u + 0u];
    int32_t v1 = allMM[ci * 8u + 1u];
    if (v1 >= 0) {
      if (v0 < gMin) gMin = v0;
      if (v1 > gMax) gMax = v1;
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase1HistSrc(
    const LargeCtx& c, bool singleChunk, int32_t& minS, int32_t& maxS, uint32_t& scM) {
  __ubuf__ uint32_t* lHist = UbU32(LV2_LHIST);
  minS = 0x7FFFFFFF;
  maxS = -1;
  scM = 0u;
  if (singleChunk && c.myN > 0u) {
    LoadB32(UbU8(LG_S), c.srcGm + c.cLo, c.myN);
    LoadB32(UbU8(LG_D), c.dstGm + c.cLo, c.myN);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    UpdateMinMax1Vec(LG_S, LG_PING, c.myN, minS, maxS);
    uint8_t r64 = LargeSortBucketRuns<true, LV2_BSTR>(LG_S, c.shift, c.myN);
    scM = LargeGatherSortedRuns<true, true, LV2_BSTR>(c.myN, r64, static_cast<int32_t>(c.cLo), lHist);
  } else if (!singleChunk) {
    for (uint32_t pos = c.cLo; pos < c.cHi; pos += 4096u) {
      uint32_t tk = (c.cHi - pos) < 4096u ? (c.cHi - pos) : 4096u;
      LoadB32(UbU8(LG_S), c.srcGm + pos, tk);
      SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
      SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
      WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
      UpdateMinMax1Vec(LG_S, LG_PING, tk, minS, maxS);
      LargeSortBucketRuns<false, LV2_BSTR>(LG_S, c.shift, tk);
      LargeAccumBucketHist<LV2_BSTR, EVENT_ID0>(tk, lHist);
    }
  }
  __ubuf__ int32_t* mmp = UbI32(0x00000u);
  mmp[0] = minS; mmp[1] = maxS; mmp[2] = 0; mmp[3] = 0;
  mmp[4] = 0; mmp[5] = 0; mmp[6] = 0; mmp[7] = 0;
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  StoreB32(c.wsHist + c.cid * c.B, UbU8(LV2_LHIST), c.B);
  StoreB32(c.wsMinMax + c.cid * 8u, UbU8(0x00000u), 8u);
  if (c.cid == 0u) {
    UbI32(0x00100u)[0] = 0;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    StoreB32(c.wsFlag, UbU8(0x00100u), 1u);
  }
  SyncAllCores();
}

static __aicore__ __attribute__((always_inline)) inline void LargeEmitAllSameU1Attr(const LargeCtx& c) {
  uint32_t pitch = AlignUp(c.d, 8u);
  __ubuf__ float* acc = UbF32(0x09000u);
  DupF32(acc, 0.0f, pitch);
  pipe_barrier(PIPE_V);
  uint32_t maxRows = 65536u / (c.d << 2);
  if (maxRows == 0u) maxRows = 1u;
  for (uint32_t pos = c.cLo; pos < c.cHi; pos += maxRows) {
    uint32_t take = (c.cHi - pos) < maxRows ? (c.cHi - pos) : maxRows;
    LoadB32(UbU8(0x10000u), c.attrGm + static_cast<uint64_t>(pos) * c.d, take * c.d);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    TreeSumTightInPlace(UbF32(0x10000u), take, c.d);
    VAddF32(acc, acc, UbF32(0x10000u), pitch);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  }
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32(c.wsPattr + c.cid * 256u, UbU8(0x09000u), pitch);
  SyncAllCores();
  if (c.cid == 0u) {
    LoadB32(UbU8(0x10000u), c.wsPattr, c.cores * 256u);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    TreeSumRowsInPlace(UbF32(0x10000u), c.cores, 256u);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32(c.outAttrGm, UbU8(0x10000u), c.d);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void LargeEmitAllSameU1(
    const LargeCtx& c, int32_t gMinS, int32_t gMinD) {
  DupI32(UbI32(0x00000u), 0, 8192u);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  for (uint32_t pos = c.cLo; pos < c.cHi; pos += 8192u) {
    uint32_t take = (c.cHi - pos) < 8192u ? (c.cHi - pos) : 8192u;
    StoreB32(c.invGm + pos, UbU8(0x00000u), take);
  }
  if (c.cid == 0u) {
    UbI32(0x08400u)[0] = gMinS;
    UbI32(0x08420u)[0] = gMinD;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreB32(c.outSrcGm, UbU8(0x08400u), 1u);
    StoreB32(c.outDstGm, UbU8(0x08420u), 1u);
  }
  if (c.d > 0u) LargeEmitAllSameU1Attr(c);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase1RehistDst(
    const LargeCtx& c, int32_t gMaxD, uint32_t& actShift) {
  uint32_t bitsD = 0u;
  uint32_t nv = static_cast<uint32_t>(gMaxD);
  while (nv != 0u) {
    nv >>= 1;
    ++bitsD;
  }
  actShift = (bitsD > c.logB) ? (bitsD - c.logB) : 0u;
  LargeResetHistAndGuard();
  __ubuf__ uint32_t* lHist = UbU32(LV2_LHIST);
  for (uint32_t pos = c.cLo; pos < c.cHi; pos += 4096u) {
    uint32_t tk = (c.cHi - pos) < 4096u ? (c.cHi - pos) : 4096u;
    LoadB32(UbU8(LG_D), c.dstGm + pos, tk);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    LargeSortBucketRuns<false, LV2_BSTR>(LG_D, actShift, tk);
    LargeAccumBucketHist<LV2_BSTR, EVENT_ID0>(tk, lHist);
  }
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  StoreB32(c.wsHist + c.cid * c.B, UbU8(LV2_LHIST), c.B);
  SyncAllCores();
}

static __aicore__ __attribute__((always_inline)) inline bool LargePhase1HandleSingleSrc(
    const LargeCtx& c, int32_t gMinS, bool& singleChunk, bool& bucketByDst, uint32_t& actShift) {
  int32_t minD = 0x7FFFFFFF;
  int32_t maxD = -1;
  for (uint32_t pos = c.cLo; pos < c.cHi; pos += 4096u) {
    uint32_t tk = (c.cHi - pos) < 4096u ? (c.cHi - pos) : 4096u;
    LoadB32(UbU8(LG_D), c.dstGm + pos, tk);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID1);
    UpdateMinMax1Vec(LG_D, LG_PING, tk, minD, maxD);
  }
  __ubuf__ int32_t* mmp = UbI32(0x00000u);
  mmp[0] = minD;
  mmp[1] = maxD;
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  StoreB32(c.wsMinMax + c.cid * 8u, UbU8(0x00000u), 8u);
  SyncAllCores();
  int32_t gMinD = 0;
  int32_t gMaxD = 0;
  LargeReduceGlobalMinMax(c, gMinD, gMaxD);
  if (gMinD == gMaxD) {
    LargeEmitAllSameU1(c, gMinS, gMinD);
    return true;
  }
  bucketByDst = true;
  singleChunk = false;
  LargePhase1RehistDst(c, gMaxD, actShift);
  return false;
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase2Scatter(
    const LargeCtx& c, bool singleChunk, bool bucketByDst, uint32_t actShift, uint32_t scM) {
  __ubuf__ uint32_t* myOff = UbU32(LV2_BMY);
  if (singleChunk && c.myN > 0u) {
    LargeScatterRuns<true, false, LV2_BSTR>(c.wsSrc, c.wsDst, c.wsIdx, myOff, scM);
  } else if (!singleChunk) {
    for (uint32_t pos = c.cLo; pos < c.cHi; pos += 4096u) {
      uint32_t tk = (c.cHi - pos) < 4096u ? (c.cHi - pos) : 4096u;
      LoadB32(UbU8(LG_S), c.srcGm + pos, tk);
      LoadB32(UbU8(LG_D), c.dstGm + pos, tk);
      SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
      uint8_t r64 = LargeSortBucketRuns<true, LV2_BSTR>(bucketByDst ? LG_D : LG_S, actShift, tk);
      uint32_t m = LargeGatherSortedRuns<true, false, LV2_BSTR>(tk, r64, static_cast<int32_t>(pos), nullptr);
      LargeScatterRuns<true, true, LV2_BSTR>(c.wsSrc, c.wsDst, c.wsIdx, myOff, m);
      SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
      WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
      SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
  }
  SyncAllCores();
}

static __aicore__ __attribute__((always_inline)) inline uint32_t LargePhase3SortOneBucket(
    const LargeCtx& c, uint32_t b, uint32_t lo, uint32_t M, bool fastInvPath, uint32_t actShift,
    bool bucketByDst, __gm__ int32_t* mySubSrc, __gm__ int32_t* mySubDst, __gm__ int32_t* mySubIdx,
    bool& doubleSkewHit) {
  if (M == 0u) return 0u;
  if (M <= SMALL4K_LIMIT) {
    return SortSliceInUb(c.wsSrc + lo, c.wsDst + lo, c.wsIdx + lo,
                         c.wsSrc + lo, c.wsDst + lo, c.wsIdx + lo, c.wsGrp + lo + b,
                         M, c.p.nodes, fastInvPath ? (c.wsRank + lo) : nullptr);
  }
  uint32_t Ub = SortMediumBucketPrivate(c.wsSrc + lo, c.wsDst + lo, c.wsIdx + lo, c.wsGrp + lo + b,
                                        mySubSrc, mySubDst, mySubIdx, M, c.p.nodes, actShift, bucketByDst);
  if (Ub == 0xFFFFFFFFu) {
    doubleSkewHit = true;
    return 0u;
  }
  return Ub;
}

static __aicore__ __attribute__((always_inline)) inline bool LargePhase3SortBuckets(
    const LargeCtx& c, bool fastInvPath, uint32_t actShift, bool bucketByDst) {
  __ubuf__ uint32_t* bBase = UbU32(LV2_BBASE);
  __ubuf__ uint32_t* bSize = UbU32(LV2_BSIZE);
  __gm__ int32_t* mySubSrc = c.wsSub + static_cast<uint64_t>(c.cid) * c.p.subCap * 3u;
  __gm__ int32_t* mySubDst = mySubSrc + c.p.subCap;
  __gm__ int32_t* mySubIdx = mySubDst + c.p.subCap;
  bool doubleSkewHit = false;
  for (uint32_t b = c.cid; b < c.B; b += c.cores) {
    uint32_t Ub = LargePhase3SortOneBucket(c, b, bBase[b], bSize[b], fastInvPath, actShift,
                                           bucketByDst, mySubSrc, mySubDst, mySubIdx, doubleSkewHit);
    UbI32(0x00000u)[0] = static_cast<int32_t>(Ub);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreB32(c.wsBu + b * 8u, UbU8(0x00000u), 1u);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
  if (doubleSkewHit) {
    UbI32(0x00000u)[0] = 1;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreB32(c.wsFlag, UbU8(0x00000u), 1u);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
  SyncAllCores();
  LoadB32(UbU8(0x00000u), c.wsFlag, 1u);
  LoadB32(UbU8(0x00400u), c.wsBu, c.B * 8u);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  return UbI32(0x00000u)[0] != 0;
}

} // namespace edge_v5
