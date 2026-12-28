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

#include "eic_large_bucket.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void MedEmitSingleGroup(
    const MedBucketCtx& ctx, uint32_t outPos, int32_t sVal, int32_t dVal, uint32_t grpStart) {
  UbI32(0x00000u)[0] = sVal;
  UbI32(0x00020u)[0] = dVal;
  UbI32(0x00040u)[0] = static_cast<int32_t>(grpStart);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  StoreB32(ctx.bSrc + outPos, UbU8(0x00000u), 1u);
  StoreB32(ctx.bDst + outPos, UbU8(0x00020u), 1u);
  StoreB32(ctx.bGrp + outPos, UbU8(0x00040u), 1u);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void MedCopySubIdxToBIdx(
    const MedBucketCtx& ctx, uint32_t sbLo, uint32_t sbN) {
  for (uint32_t o2 = 0u; o2 < sbN; o2 += MED_CH) {
    uint32_t tk = (sbN - o2) < MED_CH ? (sbN - o2) : MED_CH;
    LoadB32(UbU8(0x00000u), ctx.subIdx + sbLo + o2, tk);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    StoreB32(ctx.bIdx + sbLo + o2, UbU8(0x00000u), tk);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void MedLoadSubChunk(
    const MedBucketCtx& ctx, uint32_t baseOff, uint32_t tk, bool loadIdx) {
  LoadB32(UbU8(0x00000u), ctx.subSrc + baseOff, tk);
  LoadB32(UbU8(0x04000u), ctx.subDst + baseOff, tk);
  if (loadIdx) LoadB32(UbU8(0x08000u), ctx.subIdx + baseOff, tk);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void MedVoteMajority(
    const MedBucketCtx& ctx, uint32_t sbLo, uint32_t sbN, int32_t& candS, int32_t& candD) {
  candS = 0;
  candD = 0;
  uint32_t vote = 0u;
  for (uint32_t o2 = 0u; o2 < sbN; o2 += MED_CH) {
    uint32_t tk = (sbN - o2) < MED_CH ? (sbN - o2) : MED_CH;
    MedLoadSubChunk(ctx, sbLo + o2, tk, false);
    __ubuf__ int32_t* sp = UbI32(0x00000u);
    __ubuf__ int32_t* dp = UbI32(0x04000u);
    for (uint32_t i = 0u; i < tk; ++i) {
      int32_t sv = sp[i];
      int32_t dv = dp[i];
      if (vote == 0u) {
        candS = sv;
        candD = dv;
        vote = 1u;
      } else if (sv == candS && dv == candD) {
        ++vote;
      } else {
        --vote;
      }
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void MedCountPartition(
    const MedBucketCtx& ctx, uint32_t sbLo, uint32_t sbN, uint64_t candK,
    uint32_t& nLt, uint32_t& nEq, uint32_t& nGt) {
  nLt = 0u;
  nEq = 0u;
  nGt = 0u;
  uint64_t nNodes = static_cast<uint64_t>(ctx.nodes);
  for (uint32_t o2 = 0u; o2 < sbN; o2 += MED_CH) {
    uint32_t tk = (sbN - o2) < MED_CH ? (sbN - o2) : MED_CH;
    MedLoadSubChunk(ctx, sbLo + o2, tk, false);
    __ubuf__ int32_t* sp = UbI32(0x00000u);
    __ubuf__ int32_t* dp = UbI32(0x04000u);
    for (uint32_t i = 0u; i < tk; ++i) {
      uint64_t ck = static_cast<uint64_t>(static_cast<uint32_t>(sp[i])) * nNodes +
                    static_cast<uint64_t>(static_cast<uint32_t>(dp[i]));
      if (ck < candK) ++nLt;
      else if (ck == candK) ++nEq;
      else ++nGt;
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void MedCollectLtAndEq(
    const MedBucketCtx& ctx, uint32_t sbLo, uint32_t sbN, uint64_t candK, uint32_t eqPos) {
  uint64_t nNodes = static_cast<uint64_t>(ctx.nodes);
  uint32_t ltFill = 0u;
  __ubuf__ int32_t* ltS = UbI32(0x10000u);
  __ubuf__ int32_t* ltD = UbI32(0x14200u);
  __ubuf__ int32_t* ltI = UbI32(0x18400u);
  __ubuf__ int32_t* eqBuf = UbI32(0x0C000u);
  for (uint32_t o2 = 0u; o2 < sbN; o2 += MED_CH) {
    uint32_t tk = (sbN - o2) < MED_CH ? (sbN - o2) : MED_CH;
    MedLoadSubChunk(ctx, sbLo + o2, tk, true);
    __ubuf__ int32_t* sp = UbI32(0x00000u);
    __ubuf__ int32_t* dp = UbI32(0x04000u);
    __ubuf__ int32_t* ip = UbI32(0x08000u);
    uint32_t eqCnt = 0u;
    for (uint32_t i = 0u; i < tk; ++i) {
      int32_t sv = sp[i];
      int32_t dv = dp[i];
      int32_t iv = ip[i];
      uint64_t ck = static_cast<uint64_t>(static_cast<uint32_t>(sv)) * nNodes +
                    static_cast<uint64_t>(static_cast<uint32_t>(dv));
      if (ck < candK) {
        ltS[ltFill] = sv;
        ltD[ltFill] = dv;
        ltI[ltFill] = iv;
        ++ltFill;
      } else if (ck == candK) {
        eqBuf[eqCnt++] = iv;
      }
    }
    if (eqCnt > 0u) {
      SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
      StoreB32(ctx.bIdx + eqPos, UbU8(0x0C000u), eqCnt);
      SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
      eqPos += eqCnt;
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void MedCollectGt(
    const MedBucketCtx& ctx, uint32_t sbLo, uint32_t sbN, uint64_t candK) {
  uint64_t nNodes = static_cast<uint64_t>(ctx.nodes);
  uint32_t gtFill = 0u;
  __ubuf__ int32_t* gtS = UbI32(0x10000u);
  __ubuf__ int32_t* gtD = UbI32(0x14200u);
  __ubuf__ int32_t* gtI = UbI32(0x18400u);
  for (uint32_t o2 = 0u; o2 < sbN; o2 += MED_CH) {
    uint32_t tk = (sbN - o2) < MED_CH ? (sbN - o2) : MED_CH;
    MedLoadSubChunk(ctx, sbLo + o2, tk, true);
    __ubuf__ int32_t* sp = UbI32(0x00000u);
    __ubuf__ int32_t* dp = UbI32(0x04000u);
    __ubuf__ int32_t* ip = UbI32(0x08000u);
    for (uint32_t i = 0u; i < tk; ++i) {
      int32_t sv = sp[i];
      int32_t dv = dp[i];
      uint64_t ck = static_cast<uint64_t>(static_cast<uint32_t>(sv)) * nNodes +
                    static_cast<uint64_t>(static_cast<uint32_t>(dv));
      if (ck > candK) {
        gtS[gtFill] = sv;
        gtD[gtFill] = dv;
        gtI[gtFill] = ip[i];
        ++gtFill;
      }
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t MedSortAndStoreUbSlice(
    const MedBucketCtx& ctx, uint32_t nPart, uint32_t idxBase, uint32_t totalU) {
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  CopyUbI32(UbI32(U_SRC), UbI32(0x10000u), nPart);
  CopyUbI32(UbI32(U_DST), UbI32(0x14200u), nPart);
  CopyUbI32(UbI32(U_ATTRIN), UbI32(0x18400u), nPart);
  pipe_barrier(PIPE_V);
  bool partSorted = false;
  uint32_t partU = SortAndDedupUbRaw(nPart, ctx.nodes, true, false, partSorted);
  uint32_t pPad64 = AlignUp(nPart, 64u);
  ResetMaskNorm();
  vmuls(UbI32(U_PONG), UbI32(U_ORDER), 4, static_cast<uint8_t>(pPad64 >> 6), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  VGatherU32(UbU32(U_KEY), UbU32(U_PONG), U_ATTRIN, nPart);
  if (idxBase > 0u) {
    vadds(UbI32(U_GSTART), UbI32(U_GSTART), static_cast<int32_t>(idxBase),
          static_cast<uint8_t>(AlignUp(partU, 64u) >> 6), 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32(ctx.bSrc + totalU, UbU8(U_SSORT), partU);
  StoreB32(ctx.bDst + totalU, UbU8(U_DSORT), partU);
  StoreB32(ctx.bIdx + idxBase, UbU8(U_KEY), nPart);
  StoreB32(ctx.bGrp + totalU, UbU8(U_GSTART), partU);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  return partU;
}

static __aicore__ __attribute__((always_inline)) inline void MedHandleSmallSub(
    const MedBucketCtx& ctx, uint32_t sbLo, uint32_t sbN, uint32_t& totalU) {
  uint32_t subU = SortSliceInUb(ctx.subSrc + sbLo, ctx.subDst + sbLo, ctx.subIdx + sbLo,
                                ctx.bSrc + totalU, ctx.bDst + totalU, ctx.bIdx + sbLo,
                                ctx.bGrp + totalU, sbN, ctx.nodes);
  if (sbLo > 0u) {
    LoadB32(UbU8(0x00000u), ctx.bGrp + totalU, subU);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    uint32_t r64 = AlignUp(subU, 64u) >> 6;
    ResetMaskNorm();
    vadds(UbI32(0x00000u), UbI32(0x00000u), static_cast<int32_t>(sbLo),
          static_cast<uint8_t>(r64), 1, 1, 8, 8);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32(ctx.bGrp + totalU, UbU8(0x00000u), subU);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
  totalU += subU;
}

static __aicore__ __attribute__((always_inline)) inline bool MedHandleLargeSub(
    const MedBucketCtx& ctx, uint32_t sbLo, uint32_t sbN, uint32_t& totalU) {
  int32_t sMin = 0;
  int32_t sMax = 0;
  int32_t dMin = 0;
  int32_t dMax = 0;
  MedLoadSrcDstMinMax(ctx.subSrc + sbLo, ctx.subDst + sbLo, sbN, sMin, sMax, dMin, dMax);
  if (sMin == sMax && dMin == dMax) {
    MedCopySubIdxToBIdx(ctx, sbLo, sbN);
    MedEmitSingleGroup(ctx, totalU, sMin, dMin, sbLo);
    ++totalU;
    return true;
  }
  int32_t candS = 0;
  int32_t candD = 0;
  MedVoteMajority(ctx, sbLo, sbN, candS, candD);
  uint64_t nNodes = static_cast<uint64_t>(ctx.nodes);
  uint64_t candK = static_cast<uint64_t>(static_cast<uint32_t>(candS)) * nNodes +
                   static_cast<uint64_t>(static_cast<uint32_t>(candD));
  uint32_t nLt = 0u;
  uint32_t nEq = 0u;
  uint32_t nGt = 0u;
  MedCountPartition(ctx, sbLo, sbN, candK, nLt, nEq, nGt);
  if (nLt > SMALL4K_LIMIT || nGt > SMALL4K_LIMIT || nEq == 0u) return false;
  MedCollectLtAndEq(ctx, sbLo, sbN, candK, sbLo + nLt);
  if (nLt > 0u) totalU += MedSortAndStoreUbSlice(ctx, nLt, sbLo, totalU);
  MedEmitSingleGroup(ctx, totalU, candS, candD, sbLo + nLt);
  ++totalU;
  if (nGt > 0u) {
    MedCollectGt(ctx, sbLo, sbN, candK);
    totalU += MedSortAndStoreUbSlice(ctx, nGt, sbLo + nLt + nEq, totalU);
  }
  return true;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t SortMediumBucketPrivate(
    __gm__ int32_t* bSrc, __gm__ int32_t* bDst, __gm__ int32_t* bIdx, __gm__ int32_t* bGrp,
    __gm__ int32_t* subSrc, __gm__ int32_t* subDst, __gm__ int32_t* subIdx,
    uint32_t M, uint32_t nodes, uint32_t knownShift, bool knownByDst) {
  __ubuf__ uint32_t* cnt     = UbU32(L_UB_SUB);
  __ubuf__ uint32_t* baseOff = UbU32(L_UB_SUB + 128u);
  __ubuf__ uint32_t* curOff  = UbU32(L_UB_SUB + 288u);
  __ubuf__ uint32_t* stFill  = UbU32(L_UB_SUB + 416u);
  __ubuf__ uint8_t*  sbBank  = UbU8(L_UB_SUB + 544u);
  for (uint32_t b = 0u; b < MED_SUB_B; ++b) cnt[b] = 0u;

  MedBucketCtx ctx = {bSrc, bDst, bIdx, bGrp, subSrc, subDst, subIdx, M, nodes, 0u, 0u, knownByDst, false};
  if (MedPrepareSplit(ctx, knownShift, cnt)) return 1u;

  uint32_t acc = 0u;
  for (uint32_t b = 0u; b < MED_SUB_B; ++b) {
    baseOff[b] = acc;
    curOff[b] = acc;
    stFill[b] = 0u;
    sbBank[b] = 0u;
    acc += cnt[b];
  }
  baseOff[MED_SUB_B] = acc;
  MedScatterAllToSub(ctx, curOff, stFill, sbBank);

  uint32_t totalU = 0u;
  for (uint32_t sb = 0u; sb < MED_SUB_B; ++sb) {
    uint32_t sbLo = baseOff[sb];
    uint32_t sbN = cnt[sb];
    if (sbN == 0u) continue;
    if (sbN <= SMALL4K_LIMIT) {
      MedHandleSmallSub(ctx, sbLo, sbN, totalU);
    } else if (!MedHandleLargeSub(ctx, sbLo, sbN, totalU)) {
      return 0xFFFFFFFFu;
    }
  }
  UbI32(0x00000u)[0] = static_cast<int32_t>(M);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  StoreB32(bGrp + totalU, UbU8(0x00000u), 1u);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  return totalU;
}

} // namespace edge_v5
