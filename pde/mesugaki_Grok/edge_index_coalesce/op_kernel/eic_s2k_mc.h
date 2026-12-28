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

#include "eic_s2k_sort_rank.h"
#include "eic_small_attr_shared.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline bool Stream2kTryDup2Split(
    __gm__ uint8_t* attrU8, __gm__ float* outAttrGm, __ubuf__ const int32_t* ordP,
    uint32_t uLo, uint32_t U_c, uint32_t d, uint32_t pitch, uint32_t pitchBytes,
    uint32_t rowBytes, uint16_t rowBlks) {
  uint32_t u0 = ((U_c + 4u) >> 1) & ~3u;
  if (u0 == 0u || u0 >= U_c) u0 = U_c >> 1;
  uint32_t u1 = U_c - u0;
  uint32_t maxU = (u0 > u1) ? u0 : u1;
  if ((maxU << 1) * pitchBytes > 30720u) return false;
  constexpr uint32_t P_IN0 = 0x18000u, P_IN1 = 0x1F800u, P_OUT0 = 0x27100u, P_OUT1 = 0x2AD00u;
  LoadRowsFast2k(attrU8, ordP, u0 << 1, rowBytes, rowBlks, P_IN0);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  LoadRowsFast2k(attrU8, ordP + (u0 << 1), u1 << 1, rowBytes, rowBlks, P_IN1);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  ReduceAllDup2Ub(UbF32(P_OUT0), UbF32(P_IN0), u0, pitch);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreRowsF32(outAttrGm + static_cast<uint64_t>(uLo) * d, UbF32(P_OUT0), u0, d, pitch);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);

  WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
  ReduceAllDup2Ub(UbF32(P_OUT1), UbF32(P_IN1), u1, pitch);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreRowsF32(outAttrGm + static_cast<uint64_t>(uLo + u0) * d, UbF32(P_OUT1), u1, d, pitch);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1);

  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
  return true;
}

static __aicore__ __attribute__((always_inline)) inline void Stream2kEmitMixedHalf(
    __gm__ float* outAttrGm, uint32_t uOutBase, uint32_t uCnt, uint32_t rStart, uint32_t mCnt,
    uint32_t d, uint32_t pitch, uint32_t inOff, uint32_t outOff, event_t ev) {
  if (mCnt == uCnt) {
    WaitFlag<HardEvent::MTE2_MTE3>(ev);
    StoreRowsF32(outAttrGm + static_cast<uint64_t>(uOutBase) * d, UbF32(inOff), uCnt, d, pitch);
  } else {
    WaitFlag<HardEvent::MTE2_V>(ev);
    ReduceMixedMaskAt(U2_NEWM, UbF32(outOff), UbF32(inOff), rStart, mCnt, pitch);
    SetFlag<HardEvent::V_MTE3>(ev);
    WaitFlag<HardEvent::V_MTE3>(ev);
    StoreRowsF32(outAttrGm + static_cast<uint64_t>(uOutBase) * d, UbF32(outOff), uCnt, d, pitch);
  }
  SetFlag<HardEvent::MTE3_S>(ev);
}

static __aicore__ __attribute__((always_inline)) inline bool Stream2kTryMixedSplit(
    __gm__ uint8_t* attrU8, __gm__ float* outAttrGm, __ubuf__ const int32_t* ordP,
    __ubuf__ const int32_t* gStartUb, uint32_t uLo, uint32_t U_c, uint32_t rLo, uint32_t rHi,
    uint32_t d, uint32_t pitch, uint32_t pitchBytes, uint32_t rowBytes, uint16_t rowBlks) {
  uint32_t u0 = U_c >> 1, u1 = U_c - u0;
  uint32_t rMid = static_cast<uint32_t>(gStartUb[uLo + u0]);
  uint32_t m0 = rMid - rLo, m1 = rHi - rMid;
  if (m0 > 64u || m1 > 64u || m0 * pitchBytes > 24576u || m1 * pitchBytes > 24576u ||
      u0 * pitchBytes > 22528u || u1 * pitchBytes > 22528u) {
    return false;
  }
  constexpr uint32_t M_IN0 = 0x18000u, M_IN1 = 0x1E000u, M_OUT0 = 0x24100u, M_OUT1 = 0x29900u;
  LoadRowsFast2k(attrU8, ordP, m0, rowBytes, rowBlks, M_IN0);
  if (m0 == u0) SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
  else SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  LoadRowsFast2k(attrU8, ordP + m0, m1, rowBytes, rowBlks, M_IN1);
  if (m1 == u1) SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
  else SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

  Stream2kEmitMixedHalf(outAttrGm, uLo, u0, rLo, m0, d, pitch, M_IN0, M_OUT0, EVENT_ID0);
  Stream2kEmitMixedHalf(outAttrGm, uLo + u0, u1, rMid, m1, d, pitch, M_IN1, M_OUT1, EVENT_ID1);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
  return true;
}

static __aicore__ __attribute__((always_inline)) inline void Stream2kReduceAndStore(
    __gm__ float* outAttrGm, __ubuf__ const int32_t* gStartUb,
    uint32_t uLo, uint32_t U_c, uint32_t rLo, uint32_t M_c, uint32_t d, uint32_t pitch,
    bool allDup2, uint32_t ubIn, uint32_t ubOut) {
  if (M_c == U_c) {
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    StoreRowsF32(outAttrGm + static_cast<uint64_t>(uLo) * d, UbF32(ubIn), U_c, d, pitch);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    return;
  }
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  __ubuf__ float* inF = UbF32(ubIn);
  __ubuf__ float* outF = UbF32(ubOut);
  if (allDup2) ReduceAllDup2Ub(outF, inF, U_c, pitch);
  else if (pitch <= 64u) ReduceMixedSmallPitchCold2k(gStartUb, uLo, U_c, rLo, pitch, inF, outF);
  else ReduceMixedLargePitchUb(gStartUb, uLo, U_c, rLo, pitch, inF, outF);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreRowsF32(outAttrGm + static_cast<uint64_t>(uLo) * d, outF, U_c, d, pitch);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline bool Stream2kTryAlignedSplit(
    __gm__ uint8_t* attrU8, __gm__ float* outAttrGm, __ubuf__ const int32_t* ordP,
    __ubuf__ const int32_t* gStartUb, uint32_t uLo, uint32_t U_c, uint32_t rLo, uint32_t rHi,
    uint32_t d, uint32_t pitch, uint32_t pitchBytes, uint32_t rowBytes, uint16_t rowBlks,
    bool allUnique, bool allDup2) {
  if (U_c < 8u) return false;
  if (allDup2 && (rHi - rLo) * pitchBytes > 24576u) {
    return Stream2kTryDup2Split(attrU8, outAttrGm, ordP, uLo, U_c, d, pitch, pitchBytes, rowBytes, rowBlks);
  }
  if (!allUnique && !allDup2 && pitch >= 64u) {
    return Stream2kTryMixedSplit(attrU8, outAttrGm, ordP, gStartUb, uLo, U_c, rLo, rHi,
                                 d, pitch, pitchBytes, rowBytes, rowBlks);
  }
  return false;
}

static __aicore__ __attribute__((always_inline)) inline void StreamAttrLinear2k(
    __gm__ const float* attrGm, __gm__ float* outAttrGm,
    __ubuf__ const int32_t* orderUb, __ubuf__ const int32_t* gStartUb,
    uint32_t uLo, uint32_t uHi, uint32_t d, bool allUnique, bool allDup2) {
  if (uLo >= uHi || d == 0u) return;
  constexpr uint32_t UB_IN = 0x18000u, UB_OUT = 0x24100u;
  uint32_t pitch = AlignUp(d, 8u), pitchBytes = pitch << 2, U_c = uHi - uLo;
  uint32_t rLo = allUnique ? uLo : (allDup2 ? (uLo << 1) : static_cast<uint32_t>(gStartUb[uLo]));
  uint32_t rHi = allUnique ? uHi : (allDup2 ? (uHi << 1) : static_cast<uint32_t>(gStartUb[uHi]));
  uint32_t M_c = rHi - rLo;
  if (static_cast<uint64_t>(M_c) * static_cast<uint64_t>(pitchBytes) > 48128ULL ||
      static_cast<uint64_t>(U_c) * static_cast<uint64_t>(pitchBytes) > 48128ULL) {
    StreamAttrFallback2k(attrGm, outAttrGm, orderUb, gStartUb, uLo, uHi, d, allUnique);
    return;
  }
  bool alignedRow = ((d & 7u) == 0u) && ((reinterpret_cast<uint64_t>(attrGm) & 31ULL) == 0ULL);
  uint16_t rowBlks = static_cast<uint16_t>(d >> 3);
  uint32_t rowBytes = d << 2;
  __gm__ uint8_t* attrU8 = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(attrGm));
  __ubuf__ const int32_t* ordP = orderUb + rLo;
  if (alignedRow && Stream2kTryAlignedSplit(attrU8, outAttrGm, ordP, gStartUb, uLo, U_c, rLo, rHi,
                                            d, pitch, pitchBytes, rowBytes, rowBlks, allUnique, allDup2)) {
    return;
  }
  if (alignedRow) LoadRowsFast2k(attrU8, ordP, M_c, rowBytes, rowBlks, UB_IN);
  else LoadUnalignedLinearCold2k(attrGm, ordP, M_c, d, pitchBytes, UB_IN);
  Stream2kReduceAndStore(outAttrGm, gStartUb, uLo, U_c, rLo, M_c, d, pitch, allDup2, UB_IN, UB_OUT);
}

__attribute__((noinline)) __aicore__ inline void RunSmall2kAllSameCold(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm,
    uint32_t k, uint32_t d, int32_t s0, int32_t d0, uint32_t cid, uint32_t cores) {
  ResetMaskNorm();
  if (cid == 0u) {
    UbI32(U2_SRC)[0] = s0;
    UbI32(U2_DST)[0] = d0;
    DupI32(UbI32(U2_KEY), 0, AlignUp(k, 64u));
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32Small(outSrcGm, UbU8(U2_SRC), 1u);
    StoreB32Small(outDstGm, UbU8(U2_DST), 1u);
    StoreB32Small(invGm, UbU8(U2_KEY), k);
  }
  if (d > 0u && ((cores == 1u) || (cid == 1u))) {
    uint32_t maxRows = 98304u / (d << 2);
    if (maxRows == 0u) maxRows = 1u;
    uint32_t pitch = AlignUp(d, 8u);
    __ubuf__ float* acc = UbF32(U2_PING);
    DupF32(acc, 0.0f, pitch);
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0u; r < k; r += maxRows) {
      uint32_t take = (k - r) < maxRows ? (k - r) : maxRows;
      LoadB32(UbU8(U2_ATTRIN), reinterpret_cast<__gm__ const float*>(attrGm) + static_cast<uint64_t>(r) * d, take * d);
      SetFlag<HardEvent::MTE2_V>(EVENT_ID2); WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
      TreeSumTightInPlace(UbF32(U2_ATTRIN), take, d);
      VAddF32(acc, acc, UbF32(U2_ATTRIN), pitch);
      pipe_barrier(PIPE_V);
      SetFlag<HardEvent::V_MTE2>(EVENT_ID2); WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    StoreB32Small(outAttrGm, UbU8(U2_PING), d);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID2); WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
  }
  if (cid == 0u) {
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void S2kPreSeedIotaPrev(uint32_t kPad64, uint8_t reps64) {
  __ubuf__ int32_t* ioP = UbI32(U2_IOTA);
  __ubuf__ int32_t* prP = UbI32(U2_PREV);
  ResetMaskNorm();
  if (kPad64 > 64u) {
    vadds(ioP + 64, ioP, 64, 1, 1, 1, 8, 8);
    vadds(prP + 64, prP, 256, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  if (kPad64 > 128u) {
    uint32_t add2 = (kPad64 - 128u) < 128u ? (kPad64 - 128u) : 128u;
    vadds(ioP + 128, ioP, 128, static_cast<uint8_t>(add2 >> 6), 1, 1, 8, 8);
    vadds(prP + 128, prP, 512, static_cast<uint8_t>(add2 >> 6), 1, 1, 8, 8);
  }
  vector_dup(UbI32(U2_PONG), FLOAT_KEY_TOP, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline bool S2kMcLoadAndCheckSame(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm,
    GM_ADDR outAttrGm, GM_ADDR invGm, const SmallPlan& p, uint32_t cid, uint32_t cores, bool knownUGt1) {
  bool needMte2S = (!knownUGt1) || (p.nodes > KEY_MAX_NODE_1PASS);
  uint32_t kPad64 = AlignUp(p.k, 64u);
  LoadB32Fast512(UbU8(U2_SRC), srcGm, p.k);
  LoadB32Fast512(UbU8(U2_DST), dstGm, p.k);
  if (needMte2S) SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  SeedIotaPrev64AndCmp(UbI32(U2_IOTA), UbI32(U2_PREV), U2_KEY - 4u, U2_INV - 4u, U2_SCR, U2_NEWM);
  if (knownUGt1) S2kPreSeedIotaPrev(kPad64, static_cast<uint8_t>(kPad64 >> 6));
  if (needMte2S) WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (knownUGt1) return false;
  int32_t s0 = UbI32(U2_SRC)[0], d0 = UbI32(U2_DST)[0];
  if (!CheckAllSameUb(UbI32(U2_SRC), UbI32(U2_DST), U2_NEWM, U2_AUXM, p.k, s0, d0)) return false;
  RunSmall2kAllSameCold(attrGm, outSrcGm, outDstGm, outAttrGm, invGm, p.k, p.d, s0, d0, cid, cores);
  return true;
}

static __aicore__ __attribute__((always_inline)) inline void S2kMcRunAttr(
    GM_ADDR attrGm, GM_ADDR outAttrGm, uint32_t U, uint32_t d,
    uint32_t cid, uint32_t cores, uint32_t attrStart, bool outInSorted, bool allDup2) {
  uint32_t attrCores = (cores > attrStart) ? (cores - attrStart) : 1u;
  uint32_t attrCid = (cores > attrStart) ? (cid - attrStart) : 0u;
  uint32_t uLo = 0u, uHi = 0u;
  ComputeAlignedAttrRange(U, d, attrCid, attrCores, uLo, uHi);
  if (outInSorted) {
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
  }
  StreamAttrLinear2k(reinterpret_cast<__gm__ const float*>(attrGm), reinterpret_cast<__gm__ float*>(outAttrGm),
                     UbI32(U2_ORDER), UbI32(U2_GSTART), uLo, uHi, d, outInSorted, allDup2);
}

static __aicore__ __attribute__((always_inline)) inline void RunSmall2kMcKernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, SmallPlan p) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx()), cores = static_cast<uint32_t>(GetBlockNum());
  uint32_t invCores = p.mode & 15u, invStart = (p.mode >> 4) & 1u, attrStart = invStart + invCores;
  bool knownUGt1 = ((p.mode >> 6) & 1u) != 0u, knownAllUnique = ((p.mode >> 7) & 1u) != 0u;
  uint32_t nodeShift = (p.mode >> 8) & 31u;
  bool doMeta = (cid == 0u), doInv = (cid >= invStart) && (cid < attrStart);
  bool doAttr = (p.d > 0u) && ((cores == 1u) || (cid >= attrStart));
  if (S2kMcLoadAndCheckSame(srcGm, dstGm, attrGm, outSrcGm, outDstGm, outAttrGm, invGm, p, cid, cores, knownUGt1)) {
    return;
  }
  bool outInSorted = false, pairsReady = false;
  uint32_t U = SortAndDedup2k(p.k, p.nodes, nodeShift, p.outU, knownUGt1, knownAllUnique, doMeta, outInSorted, pairsReady);
  bool allDup2 = (!outInSorted) && CheckAllDup2Mask(U2_NEWM, p.k, U);
  bool overlapMetaWithInv = doMeta && doInv && (!doAttr);
  if (doMeta) {
    EmitMetaOnly2k(U, outInSorted, pairsReady, !overlapMetaWithInv, outSrcGm, outDstGm);
    if (!doInv && !doAttr) return;
  }
  if (doInv) {
    EmitInvPipeV2k(p.k, U, outInSorted, allDup2, cid - invStart, invCores, invGm);
    if (overlapMetaWithInv) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    if (!doAttr) return;
  }
  if (doAttr) S2kMcRunAttr(attrGm, outAttrGm, U, p.d, cid, cores, attrStart, outInSorted, allDup2);
}

}  // namespace edge_v5
