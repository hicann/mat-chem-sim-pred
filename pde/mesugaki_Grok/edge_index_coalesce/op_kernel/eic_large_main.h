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

#include "eic_large_phases.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void LargePhase4FastInvOneBucket(
    const LargeCtx& c, uint32_t b, uint32_t lo, uint32_t M, uint32_t Ub,
    uint32_t gOutBase, __ubuf__ uint32_t* lHist) {
  LoadB32(UbU8(0x00000u), c.wsSrc + lo, Ub);
  LoadB32(UbU8(0x04000u), c.wsDst + lo, Ub);
  SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
  StoreB32(c.outSrcGm + gOutBase, UbU8(0x00000u), Ub);
  StoreB32(c.outDstGm + gOutBase, UbU8(0x04000u), Ub);
  SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);

  LoadB32(UbU8(0x00000u), c.wsIdx + lo, M);
  if (c.d > 0u) LoadB32(UbU8(0x04400u), c.wsGrp + lo + b, Ub + 1u);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  LargeSortBucketRuns<false, LV2_BSTR4>(0x00000u, c.origShift, M);
  LargeAccumBucketHist<LV2_BSTR4, EVENT_ID1>(M, lHist);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  if (c.d > 0u) {
    StreamAttrGroups(c.attrGm, c.outAttrGm, UbI32(0x00000u), UbI32(0x04400u), 0u, Ub, c.d, gOutBase);
    BuildIota4KLarge(LG_IOTA, LG_PREV);
    UbI32(LG_K - 4u)[0] = 0;
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
  }
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase4FastInvHist(const LargeCtx& c) {
  __ubuf__ uint32_t* bBase = UbU32(LV2_BBASE);
  __ubuf__ uint32_t* bSize = UbU32(LV2_BSIZE);
  __ubuf__ uint32_t* bU = UbU32(LV2_BU);
  __ubuf__ uint32_t* bOut = UbU32(LV2_BOUT);
  __ubuf__ uint32_t* lHist = UbU32(LV2_LHIST);
  BuildIota4KLarge(LG_IOTA, LG_PREV);
  LargeResetHistAndGuard();
  for (uint32_t b = c.cid; b < c.B; b += c.cores) {
    uint32_t M = bSize[b];
    uint32_t Ub = bU[b];
    if (M == 0u || Ub == 0u) continue;
    LargePhase4FastInvOneBucket(c, b, bBase[b], M, Ub, bOut[b], lHist);
  }
  uint32_t OBpad = AlignUp(c.OB, 64u);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  StoreB32(c.wsHist + c.cid * OBpad, UbU8(LV2_LHIST), OBpad);
  SyncAllCores();
  ColSumAndPrefixLarge(c.wsHist, c.cores, c.cid, OBpad, 0x00000u, 0x18600u, 0x18E00u,
                       LV2_OBASE, LV2_OSIZE, LV2_OMY);
  UbI32(LG_K - 4u)[0] = 0;
  SetFlag<HardEvent::S_V>(EVENT_ID3);
  WaitFlag<HardEvent::S_V>(EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase4FastInvScatter(const LargeCtx& c) {
  __ubuf__ uint32_t* bBase = UbU32(LV2_BBASE);
  __ubuf__ uint32_t* bSize = UbU32(LV2_BSIZE);
  __ubuf__ uint32_t* bU = UbU32(LV2_BU);
  __ubuf__ uint32_t* bOut = UbU32(LV2_BOUT);
  __ubuf__ uint32_t* oMy = UbU32(LV2_OMY);
  for (uint32_t b = c.cid; b < c.B; b += c.cores) {
    uint32_t lo = bBase[b];
    uint32_t M = bSize[b];
    uint32_t Ub = bU[b];
    uint32_t gOutBase = bOut[b];
    if (M == 0u) continue;
    LoadB32(UbU8(LG_S), c.wsIdx + lo, M);
    if (Ub < M) LoadB32(UbU8(LG_D), c.wsRank + lo, M);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint8_t r64 = static_cast<uint8_t>(AlignUp(M, 64u) >> 6);
    ResetMaskNorm();
    if (Ub == M) vadds(UbI32(LG_D), UbI32(LG_IOTA), static_cast<int32_t>(gOutBase), r64, 1, 1, 8, 8);
    else         vadds(UbI32(LG_D), UbI32(LG_D), static_cast<int32_t>(gOutBase), r64, 1, 1, 8, 8);
    LargeSortBucketRuns<true, LV2_BSTR4>(LG_S, c.origShift, M);
    uint32_t m = LargeGatherSortedRuns<false, false, LV2_BSTR4>(M, r64, 0, nullptr);
    LargeScatterRuns<false, true, LV2_BSTR4>(c.wsSrc, c.wsDst, nullptr, oMy, m);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
  SyncAllCores();
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase4FastInvWrite(const LargeCtx& c) {
  __ubuf__ uint32_t* oBase = UbU32(LV2_OBASE);
  __ubuf__ uint32_t* oSize = UbU32(LV2_OSIZE);
  for (uint32_t ob = c.cid; ob < c.OB; ob += c.cores) {
    uint32_t lo = oBase[ob];
    uint32_t N = oSize[ob];
    if (N == 0u) continue;
    LoadB32(UbU8(LG_S), c.wsSrc + lo, N);
    LoadB32(UbU8(LG_D), c.wsDst + lo, N);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint32_t nPad = PadPow2Large(N);
    uint8_t r64 = static_cast<uint8_t>(AlignUp(N, 64u) >> 6);
    uint32_t baseOrig = ob << c.origShift;
    ResetMaskNorm();
    vector_dup(UbI32(LG_V), static_cast<int32_t>(0x7F7FFFFFu + baseOrig), r64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbI32(LG_K), UbI32(LG_V), UbI32(LG_S), r64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    PadTailZeroLarge(LG_K, N, nPad);
    uint32_t resOff = SortPow2Large(LG_K, LG_D, LG_PING, LG_PONG, nPad);
    vreducev2(UbU32(LG_K), UbU32(resOff), UbU32(LV2_DUMMY), static_cast<uint8_t>(nPad >> 5), 1, 2, 8, 0);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32(c.invGm + baseOrig, UbU8(LG_K), N);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  }
  pipe_barrier(PIPE_ALL);
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase4EmitOutSrcDst(
    const LargeCtx& c, uint32_t lo, uint32_t Ub, uint32_t gOutBase) {
  for (uint32_t uPos = 0u; uPos < Ub; uPos += 4096u) {
    uint32_t tk = (Ub - uPos) < 4096u ? (Ub - uPos) : 4096u;
    LoadB32(UbU8(0x00000u), c.wsSrc + lo + uPos, tk);
    LoadB32(UbU8(0x04400u), c.wsDst + lo + uPos, tk);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    StoreB32(c.outSrcGm + gOutBase + uPos, UbU8(0x00000u), tk);
    StoreB32(c.outDstGm + gOutBase + uPos, UbU8(0x04400u), tk);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void LargeFlushInvBatch(
    __gm__ int32_t* invGm, __ubuf__ const int32_t* ordUb, __ubuf__ int32_t* rk,
    uint32_t cnt, uint32_t rSl) {
  SetFlag<HardEvent::S_MTE3>(static_cast<event_t>(rSl));
  WaitFlag<HardEvent::S_MTE3>(static_cast<event_t>(rSl));
  for (uint32_t j = 0u; j < cnt; ++j) {
    uint32_t orig = static_cast<uint32_t>(ordUb[j]);
    copy_ubuf_to_gm_align_b32(invGm + orig, rk + (j << 3),
                              0, 1, 4u, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
  }
  SetFlag<HardEvent::MTE3_S>(static_cast<event_t>(rSl));
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase4SmallBucket(
    const LargeCtx& c, uint32_t lo, uint32_t b, uint32_t M, uint32_t Ub, uint32_t gOutBase) {
  LoadB32(UbU8(0x00000u), c.wsIdx + lo, M);
  LoadB32(UbU8(0x04400u), c.wsGrp + lo + b, Ub + 1u);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  __ubuf__ int32_t* ordUb = UbI32(0x00000u);
  __ubuf__ int32_t* gsUb = UbI32(0x04400u);
  uint32_t rkOffs[2] = {0x08800u, 0x10C00u};
  bool rkBusy[2] = {false, false};
  uint32_t rSl = 0u;
  uint32_t uCur = 0u;
  for (uint32_t rCur = 0u; rCur < M; rCur += 1024u) {
    uint32_t batchCnt = (M - rCur) < 1024u ? (M - rCur) : 1024u;
    if (rkBusy[rSl]) {
      WaitFlag<HardEvent::MTE3_S>(static_cast<event_t>(rSl));
      rkBusy[rSl] = false;
    }
    __ubuf__ int32_t* rk = UbI32(rkOffs[rSl]);
    for (uint32_t j = 0u; j < batchCnt; ++j) {
      uint32_t r = rCur + j;
      while (uCur + 1u < Ub && r >= static_cast<uint32_t>(gsUb[uCur + 1u])) ++uCur;
      rk[j << 3] = static_cast<int32_t>(gOutBase + uCur);
    }
    LargeFlushInvBatch(c.invGm, ordUb + rCur, rk, batchCnt, rSl);
    rkBusy[rSl] = true;
    rSl ^= 1u;
  }
  for (uint32_t s = 0u; s < 2u; ++s) {
    if (rkBusy[s]) WaitFlag<HardEvent::MTE3_S>(static_cast<event_t>(s));
  }
  if (c.d > 0u) StreamAttrGroups(c.attrGm, c.outAttrGm, ordUb, gsUb, 0u, Ub, c.d, gOutBase);
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase4WindowInv(
    const LargeCtx& c, uint32_t lo, uint32_t uWin, uint32_t uTake, uint32_t gOutBase,
    __ubuf__ int32_t* gsUb, uint32_t rStart, uint32_t rEnd) {
  uint32_t rkOffs[2] = {0x08800u, 0x10C00u};
  bool rkBusy[2] = {false, false};
  uint32_t rSl = 0u;
  uint32_t uScan = 0u;
  for (uint32_t rPos = rStart; rPos < rEnd; rPos += 1024u) {
    uint32_t rTk = (rEnd - rPos) < 1024u ? (rEnd - rPos) : 1024u;
    LoadB32(UbU8(0x00000u), c.wsIdx + lo + rPos, rTk);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    if (rkBusy[rSl]) {
      WaitFlag<HardEvent::MTE3_S>(static_cast<event_t>(rSl));
      rkBusy[rSl] = false;
    }
    __ubuf__ int32_t* rk = UbI32(rkOffs[rSl]);
    for (uint32_t j = 0u; j < rTk; ++j) {
      uint32_t absR = rPos + j;
      while (uScan + 1u < uTake && absR >= static_cast<uint32_t>(gsUb[uScan + 1u])) ++uScan;
      rk[j << 3] = static_cast<int32_t>(gOutBase + uWin + uScan);
    }
    LargeFlushInvBatch(c.invGm, UbI32(0x00000u), rk, rTk, rSl);
    rkBusy[rSl] = true;
    rSl ^= 1u;
  }
  for (uint32_t s = 0u; s < 2u; ++s) {
    if (rkBusy[s]) WaitFlag<HardEvent::MTE3_S>(static_cast<event_t>(s));
  }
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase4WindowAttr(
    const LargeCtx& c, uint32_t lo, uint32_t uWin, uint32_t uTake, uint32_t gOutBase,
    __ubuf__ int32_t* gsUb, uint32_t rStart, uint32_t rEnd) {
  if (rEnd - rStart <= SMALL4K_LIMIT) {
    LoadB32(UbU8(0x00000u), c.wsIdx + lo + rStart, rEnd - rStart);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    for (uint32_t i = 0u; i <= uTake; ++i) gsUb[i] -= static_cast<int32_t>(rStart);
    StreamAttrGroups(c.attrGm, c.outAttrGm, UbI32(0x00000u), gsUb, 0u, uTake, c.d, gOutBase + uWin);
    return;
  }
  uint32_t g = 0u;
  while (g < uTake) {
    uint32_t gLo = static_cast<uint32_t>(gsUb[g]);
    uint32_t gHi = static_cast<uint32_t>(gsUb[g + 1u]);
    if (gHi - gLo > SMALL4K_LIMIT) {
      LargeReduceGiantGroup(c.attrGm, c.outAttrGm, c.wsIdx + lo, gLo, gHi, c.d, gOutBase + uWin + g);
      ++g;
    } else {
      uint32_t gEnd = g + 1u;
      while (gEnd < uTake && (static_cast<uint32_t>(gsUb[gEnd + 1u]) - gLo) <= SMALL4K_LIMIT) {
        ++gEnd;
      }
      uint32_t rSubEnd = static_cast<uint32_t>(gsUb[gEnd]);
      LoadB32(UbU8(0x00000u), c.wsIdx + lo + gLo, rSubEnd - gLo);
      SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
      __ubuf__ int32_t* gsLoc = UbI32(0x06500u);
      for (uint32_t i = 0u; i <= (gEnd - g); ++i) gsLoc[i] = gsUb[g + i] - static_cast<int32_t>(gLo);
      StreamAttrGroups(c.attrGm, c.outAttrGm, UbI32(0x00000u), gsLoc, 0u, gEnd - g, c.d, gOutBase + uWin + g);
      g = gEnd;
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase4MediumBucket(
    const LargeCtx& c, uint32_t lo, uint32_t b, uint32_t Ub, uint32_t gOutBase) {
  constexpr uint32_t U_WIN = 2048u;
  for (uint32_t uWin = 0u; uWin < Ub; uWin += U_WIN) {
    uint32_t uTake = (Ub - uWin) < U_WIN ? (Ub - uWin) : U_WIN;
    LoadB32(UbU8(0x04400u), c.wsGrp + lo + b + uWin, uTake + 1u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    __ubuf__ int32_t* gsUb = UbI32(0x04400u);
    uint32_t rStart = static_cast<uint32_t>(gsUb[0]);
    uint32_t rEnd = static_cast<uint32_t>(gsUb[uTake]);
    LargePhase4WindowInv(c, lo, uWin, uTake, gOutBase, gsUb, rStart, rEnd);
    if (c.d > 0u) LargePhase4WindowAttr(c, lo, uWin, uTake, gOutBase, gsUb, rStart, rEnd);
  }
}

static __aicore__ __attribute__((always_inline)) inline void LargePhase4General(const LargeCtx& c) {
  __ubuf__ uint32_t* bBase = UbU32(LV2_BBASE);
  __ubuf__ uint32_t* bSize = UbU32(LV2_BSIZE);
  __ubuf__ uint32_t* bU = UbU32(LV2_BU);
  __ubuf__ uint32_t* bOut = UbU32(LV2_BOUT);
  for (uint32_t b = c.cid; b < c.B; b += c.cores) {
    uint32_t lo = bBase[b];
    uint32_t M = bSize[b];
    uint32_t Ub = bU[b];
    uint32_t gOutBase = bOut[b];
    if (M == 0u || Ub == 0u) continue;
    LargePhase4EmitOutSrcDst(c, lo, Ub, gOutBase);
    if (M <= SMALL4K_LIMIT) LargePhase4SmallBucket(c, lo, b, M, Ub, gOutBase);
    else LargePhase4MediumBucket(c, lo, b, Ub, gOutBase);
  }
  pipe_barrier(PIPE_ALL);
}

static __aicore__ __attribute__((always_inline)) inline void LargeInvokeRadixFallback(
    const LargeCtx& c, int32_t gMinS, int32_t gMaxS) {
  uint32_t maxNode = (c.p.nodes > 0u) ? (c.p.nodes - 1u) : 0u;
  RadixCtx rc = {c.srcGm, c.dstGm, c.attrGm, c.outSrcGm, c.outDstGm, c.outAttrGm, c.invGm,
                 c.wsGrp, c.wsHist, c.wsBu, c.k, c.d, c.cid, c.cores, c.cLo, c.cHi};
  RunLargeRadixFallback(rc, c.wsSrc, c.wsDst, static_cast<uint32_t>(gMinS),
                        static_cast<uint32_t>(gMaxS), 0u, maxNode);
}

static __aicore__ __attribute__((always_inline)) inline LargeCtx LargeInitCtx(
    GM_ADDR srcGmRaw, GM_ADDR dstGmRaw, GM_ADDR attrGmRaw,
    GM_ADDR outSrcGmRaw, GM_ADDR outDstGmRaw, GM_ADDR outAttrGmRaw,
    GM_ADDR invGmRaw, GM_ADDR wsRaw, LargePlan p) {
  LargeCtx c;
  c.srcGm = reinterpret_cast<__gm__ const int32_t*>(srcGmRaw);
  c.dstGm = reinterpret_cast<__gm__ const int32_t*>(dstGmRaw);
  c.attrGm = reinterpret_cast<__gm__ const float*>(attrGmRaw);
  c.outSrcGm = reinterpret_cast<__gm__ int32_t*>(outSrcGmRaw);
  c.outDstGm = reinterpret_cast<__gm__ int32_t*>(outDstGmRaw);
  c.outAttrGm = reinterpret_cast<__gm__ float*>(outAttrGmRaw);
  c.invGm = reinterpret_cast<__gm__ int32_t*>(invGmRaw);
  c.wsSrc = reinterpret_cast<__gm__ int32_t*>(wsRaw);
  c.wsDst = reinterpret_cast<__gm__ int32_t*>(wsRaw + p.offDst);
  c.wsIdx = reinterpret_cast<__gm__ int32_t*>(wsRaw + p.offIdx);
  c.wsGrp = reinterpret_cast<__gm__ int32_t*>(wsRaw + p.offGrp);
  c.wsSub = reinterpret_cast<__gm__ int32_t*>(wsRaw + p.offSub);
  c.wsMeta = reinterpret_cast<__gm__ int32_t*>(wsRaw + p.offMeta);
  c.wsRank = reinterpret_cast<__gm__ int32_t*>(wsRaw + p.offRank);
  c.p = p;
  c.cid = static_cast<uint32_t>(GetBlockIdx());
  c.cores = static_cast<uint32_t>(GetBlockNum());
  c.k = p.k;
  c.d = p.d;
  c.shift = p.shift;
  c.logB = p.metaPacked & 15u;
  c.origShift = (p.metaPacked >> 4) & 15u;
  c.OB = (p.metaPacked >> 8) & 1023u;
  c.B = 1u << c.logB;
  c.histStride = (c.B > 256u) ? c.B : 256u;
  c.wsHist = c.wsMeta;
  c.wsMinMax = c.wsHist + c.cores * c.histStride;
  c.wsBu = c.wsMinMax + c.cores * 8u;
  c.wsFlag = c.wsBu + c.histStride * 8u;
  c.wsPattr = reinterpret_cast<__gm__ float*>(c.wsFlag + 64u);
  uint32_t cPer = c.k / c.cores;
  uint32_t cRem = c.k % c.cores;
  c.cLo = c.cid * cPer + (c.cid < cRem ? c.cid : cRem);
  c.cHi = c.cLo + cPer + (c.cid < cRem ? 1u : 0u);
  c.myN = c.cHi - c.cLo;
  return c;
}

static __aicore__ __attribute__((always_inline)) inline void LargeApplyL2CacheAlter(
    uint32_t metaPacked, GM_ADDR& outSrcGmRaw, GM_ADDR& outDstGmRaw,
    GM_ADDR& outAttrGmRaw, GM_ADDR& invGmRaw) {
#if !defined(ASCENDC_CPU_DEBUG) && !defined(__DAV_C220_CUBE__)
  if ((metaPacked >> 31) != 0u) {
    if (outAttrGmRaw != nullptr) {
      outAttrGmRaw = AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::WRITE>(
          outAttrGmRaw, AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    outSrcGmRaw = AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::WRITE>(
        outSrcGmRaw, AscendC::CacheMode::CACHE_MODE_DISABLE);
    outDstGmRaw = AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::WRITE>(
        outDstGmRaw, AscendC::CacheMode::CACHE_MODE_DISABLE);
    invGmRaw = AscendC::L2CacheAlter<uint8_t, AscendC::CacheRwMode::WRITE>(
        invGmRaw, AscendC::CacheMode::CACHE_MODE_DISABLE);
  }
#else
  (void)metaPacked; (void)outSrcGmRaw; (void)outDstGmRaw; (void)outAttrGmRaw; (void)invGmRaw;
#endif
}

static __aicore__ __attribute__((always_inline)) inline void LargeComputeBucketUOffsets(const LargeCtx& c) {
  __ubuf__ uint32_t* bU = UbU32(LV2_BU);
  __ubuf__ uint32_t* bOut = UbU32(LV2_BOUT);
  uint32_t uPref = 0u;
  for (uint32_t b = 0u; b < c.B; ++b) {
    uint32_t u = static_cast<uint32_t>(UbI32(0x00400u)[b * 8u]);
    bU[b] = u;
    bOut[b] = uPref;
    uPref += u;
  }
  bOut[c.B] = uPref;
}

static __aicore__ __attribute__((always_inline)) inline void RunLargeKernel(
    GM_ADDR srcGmRaw, GM_ADDR dstGmRaw, GM_ADDR attrGmRaw,
    GM_ADDR outSrcGmRaw, GM_ADDR outDstGmRaw, GM_ADDR outAttrGmRaw,
    GM_ADDR invGmRaw, GM_ADDR wsRaw, LargePlan p) {
  LargeApplyL2CacheAlter(p.metaPacked, outSrcGmRaw, outDstGmRaw, outAttrGmRaw, invGmRaw);
  LargeCtx c = LargeInitCtx(srcGmRaw, dstGmRaw, attrGmRaw, outSrcGmRaw, outDstGmRaw,
                            outAttrGmRaw, invGmRaw, wsRaw, p);
  BuildIota4KLarge(LG_IOTA, LG_PREV);
  LargeResetHistAndGuard();
  bool singleChunk = (c.myN <= 4096u) && (c.B == 64u);
  int32_t minS = 0, maxS = 0, gMinS = 0, gMaxS = 0;
  uint32_t scM = 0u;
  LargePhase1HistSrc(c, singleChunk, minS, maxS, scM);
  LargeReduceGlobalMinMax(c, gMinS, gMaxS);
  bool bucketByDst = false;
  uint32_t actShift = c.shift;
  if (gMinS == gMaxS && LargePhase1HandleSingleSrc(c, gMinS, singleChunk, bucketByDst, actShift)) return;

  uint32_t csTot = (singleChunk && c.B == 64u) ? 0x08600u : 0x18600u;
  uint32_t csBef = (singleChunk && c.B == 64u) ? 0x08E00u : 0x18E00u;
  uint32_t maxBucket = ColSumAndPrefixLarge(c.wsHist, c.cores, c.cid, c.B, 0x00000u, csTot, csBef,
                                            LV2_BBASE, LV2_BSIZE, LV2_BMY);
  UbI32(LG_K - 4u)[0] = 0;
  SetFlag<HardEvent::S_V>(EVENT_ID3);
  WaitFlag<HardEvent::S_V>(EVENT_ID3);
  if (maxBucket > c.p.subCap) { LargeInvokeRadixFallback(c, gMinS, gMaxS); return; }
  LargePhase2Scatter(c, singleChunk, bucketByDst, actShift, scM);
  bool fastInvPath = (maxBucket <= SMALL4K_LIMIT) && (c.k <= 2097152u);
  if (LargePhase3SortBuckets(c, fastInvPath, actShift, bucketByDst)) {
    LargeInvokeRadixFallback(c, gMinS, gMaxS);
    return;
  }
  LargeComputeBucketUOffsets(c);
  if (fastInvPath) {
    LargePhase4FastInvHist(c);
    LargePhase4FastInvScatter(c);
    LargePhase4FastInvWrite(c);
  } else {
    LargePhase4General(c);
  }
}

} // namespace edge_v5
