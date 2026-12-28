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

#include "eic_rank_pipe.h"
#include "eic_s512_rank_inv.h"

namespace edge_v5 {

constexpr uint32_t U2_SRC    = 0x00000u;
constexpr uint32_t U2_DST    = 0x02200u;
constexpr uint32_t U2_KEY    = 0x04400u;
constexpr uint32_t U2_ORDER  = 0x06600u;
constexpr uint32_t U2_IOTA   = 0x08800u;
constexpr uint32_t U2_PREV   = 0x0AA00u;
constexpr uint32_t U2_PING   = 0x0CC00u;
constexpr uint32_t U2_SSORT  = 0x0CC00u;
constexpr uint32_t U2_DSORT  = 0x0EE00u;
constexpr uint32_t U2_PONG   = 0x10E00u;
constexpr uint32_t U2_INV    = 0x10E00u;
constexpr uint32_t U2_SLTMP  = 0x12E00u;
constexpr uint32_t U2_GSTART = 0x15000u;
constexpr uint32_t U2_NEWM   = 0x17400u;
constexpr uint32_t U2_AUXM   = 0x17600u;
constexpr uint32_t U2_AUXM2  = 0x17800u;
constexpr uint32_t U2_DUMMY  = 0x17A00u;
constexpr uint32_t U2_SCR    = 0x17C00u;
constexpr uint32_t U2_ATTRIN = 0x18000u;

static __aicore__ __attribute__((always_inline)) inline uint32_t FixDstRebuildMask2k(
    uint32_t k, uint8_t reps64, uint8_t mReps, bool needOutPairs, bool& outInSorted) {
  UbI32(U2_INV - 4u)[0] = FLOAT_POS_BASE - 1;
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  ResetMaskNorm();
  vadds(UbI32(U2_INV), UbI32(U2_DSORT), FLOAT_POS_BASE, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vgather(UbU32(U2_GSTART), UbU32(U2_PREV), U2_INV - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  vcmpv_eq(UbU8(U2_NEWM), UbF32(U2_INV), UbF32(U2_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vand(UbU16(U2_NEWM), UbU16(U2_AUXM), UbU16(U2_NEWM), mReps, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vnot(UbU16(U2_NEWM), UbU16(U2_NEWM), mReps, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(U2_GSTART), UbU32(U2_IOTA), UbU32(U2_NEWM), 1, 1, 0, 8, 0);
  if (needOutPairs) {
    vreducev2(UbU32(U2_SRC), UbU32(U2_SSORT), UbU32(U2_NEWM), 1, 1, 0, 8, 0);
    vreducev2(UbU32(U2_DST), UbU32(U2_DSORT), UbU32(U2_NEWM), 1, 1, 0, 8, 0);
  }
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t U = static_cast<uint32_t>(get_rsvd_cnt());
  outInSorted = (U == k);
  UbI32(U2_GSTART)[U] = static_cast<int32_t>(k);
  if (needOutPairs) {
    uint8_t uReps = static_cast<uint8_t>(AlignUp(U, 64u) >> 6);
    vadds(UbI32(U2_SSORT), UbI32(U2_SRC), 0, uReps, 1, 1, 8, 8);
    vadds(UbI32(U2_DSORT), UbI32(U2_DST), 0, uReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  return U;
}

__attribute__((noinline)) __aicore__ inline uint32_t FixDstInversionsCold2k(
    uint32_t k, bool needOutPairs, bool& outInSorted) {
  ResetMaskNorm();
  uint32_t kPad64 = AlignUp(k, 64u);
  uint8_t reps64 = static_cast<uint8_t>(kPad64 >> 6);
  uint8_t mReps = static_cast<uint8_t>(AlignUp(kPad64 >> 3, 256u) >> 8);
  if (mReps == 0u) mReps = 1u;

  vadds(UbI32(U2_DSORT), UbI32(U2_INV), -FLOAT_POS_BASE, reps64, 1, 1, 8, 8);
  if (needOutPairs) {
    vshl(UbI32(U2_KEY), UbI32(U2_ORDER), 2u, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VGatherSmall(UbU32(U2_SSORT), UbU32(U2_KEY), U2_SRC, k);
  }
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  FixDstInversionScanAll(UbU64(U2_AUXM), UbU64(U2_AUXM2), UbI32(U2_DSORT), UbI32(U2_ORDER), k);
  return FixDstRebuildMask2k(k, reps64, mReps, needOutPairs, outInSorted);
}

static __aicore__ __attribute__((always_inline)) inline void S2kGrowIotaPrevStep(
    __ubuf__ int32_t* ioP, __ubuf__ int32_t* prP, uint32_t kPad64, uint32_t& built) {
  if (built >= kPad64) return;
  uint32_t addN = (kPad64 - built) < built ? (kPad64 - built) : built;
  uint8_t rB = static_cast<uint8_t>((addN + 63u) >> 6);
  vadds(ioP + built, ioP, static_cast<int32_t>(built), rB, 1, 1, 8, 8);
  vadds(prP + built, prP, static_cast<int32_t>(built << 2), rB, 1, 1, 8, 8);
  built += addN;
}

static __aicore__ __attribute__((always_inline)) inline void S2kEncodeKeys(
    uint32_t kPad64, uint8_t reps64, uint32_t nodes, uint32_t nodeShift,
    bool exact1Pass, bool sameSrcOnly, bool useKey30, bool iota256Ready) {
  ResetMaskNorm();
  __ubuf__ int32_t* ioP = UbI32(U2_IOTA);
  __ubuf__ int32_t* prP = UbI32(U2_PREV);
  uint32_t built = iota256Ready ? (kPad64 < 256u ? kPad64 : 256u) : 64u;
  if (!iota256Ready) {
    vector_dup(UbI32(U2_PONG), FLOAT_KEY_TOP, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  if (nodeShift > 0u) {
    vshl(UbI32(U2_KEY), UbI32(U2_SRC), nodeShift, reps64, 1, 1, 8, 8);
    vsub(UbI32(U2_PONG), UbI32(U2_PONG), UbI32(U2_DST), reps64, 1, 1, 1, 8, 8, 8);
    S2kGrowIotaPrevStep(ioP, prP, kPad64, built);
    pipe_barrier(PIPE_V);
    vsub(UbI32(U2_KEY), UbI32(U2_PONG), UbI32(U2_KEY), reps64, 1, 1, 1, 8, 8, 8);
    S2kGrowIotaPrevStep(ioP, prP, kPad64, built);
    pipe_barrier(PIPE_V);
  } else if (useKey30) {
    vshl(UbI32(U2_KEY), UbI32(U2_SRC), 10u, reps64, 1, 1, 8, 8);
    vshr(UbI32(U2_SLTMP), UbI32(U2_DST), 10, reps64, 1, 1, 8, 8, false);
    S2kGrowIotaPrevStep(ioP, prP, kPad64, built);
    pipe_barrier(PIPE_V);
    vsub(UbI32(U2_PONG), UbI32(U2_PONG), UbI32(U2_SLTMP), reps64, 1, 1, 1, 8, 8, 8);
    S2kGrowIotaPrevStep(ioP, prP, kPad64, built);
    pipe_barrier(PIPE_V);
    vsub(UbI32(U2_KEY), UbI32(U2_PONG), UbI32(U2_KEY), reps64, 1, 1, 1, 8, 8, 8);
    S2kGrowIotaPrevStep(ioP, prP, kPad64, built);
    pipe_barrier(PIPE_V);
  } else if (exact1Pass && !sameSrcOnly) {
    vmuls(UbI32(U2_KEY), UbI32(U2_SRC), -static_cast<int32_t>(nodes), reps64, 1, 1, 8, 8);
    vsub(UbI32(U2_PONG), UbI32(U2_PONG), UbI32(U2_DST), reps64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(U2_KEY), UbI32(U2_PONG), UbI32(U2_KEY), reps64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  } else {
    vsub(UbI32(U2_KEY), UbI32(U2_PONG), UbI32(sameSrcOnly ? U2_DST : U2_SRC), reps64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  while (built < kPad64) {
    S2kGrowIotaPrevStep(ioP, prP, kPad64, built);
    pipe_barrier(PIPE_V);
  }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t S2kCompactNewMask(
    uint32_t k, bool needOutPairs) {
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(U2_GSTART), UbU32(U2_IOTA), UbU32(U2_NEWM), 1, 1, 0, 8, 0);
  if (needOutPairs) vreducev2(UbU32(U2_KEY), UbU32(U2_ORDER), UbU32(U2_NEWM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  return static_cast<uint32_t>(get_rsvd_cnt());
}

static __aicore__ __attribute__((always_inline)) inline uint32_t S2kDedupCollision(
    uint32_t k, uint32_t kPad64, uint8_t reps64, bool needOutPairs,
    bool& outInSorted, bool& pairsAlreadyInSsort) {
  uint8_t mReps = static_cast<uint8_t>(AlignUp(kPad64 >> 3, 256u) >> 8);
  if (mReps == 0u) mReps = 1u;
  vshl(UbI32(U2_PONG), UbI32(U2_ORDER), 2u, reps64, 1, 1, 8, 8);
  vadds(UbI32(U2_SSORT), UbI32(U2_DST), FLOAT_POS_BASE, reps64, 1, 1, 8, 8);
  vgather(UbU32(U2_GSTART), UbU32(U2_PREV), U2_KEY - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  VGatherSmall(UbU32(U2_INV), UbU32(U2_PONG), U2_SSORT, k);
  vcmpv_ne(UbU8(U2_NEWM), UbF32(U2_KEY), UbF32(U2_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vgather(UbU32(U2_GSTART), UbU32(U2_PREV), U2_INV - 32u, 8, reps64);
  vnot(UbU16(U2_AUXM), UbU16(U2_NEWM), mReps, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vcmpv_ne(UbU8(U2_SLTMP), UbF32(U2_INV), UbF32(U2_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  vcmpv_lt(UbU8(U2_AUXM2), UbF32(U2_INV), UbF32(U2_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vor(UbU16(U2_NEWM), UbU16(U2_NEWM), UbU16(U2_SLTMP), mReps, 1, 1, 1, 8, 8, 8);
  vand(UbU16(U2_AUXM2), UbU16(U2_AUXM), UbU16(U2_AUXM2), mReps, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  uint32_t U = S2kCompactNewMask(k, needOutPairs);
  if (MaskAnyBitSet(U2_AUXM2, k)) {
    pairsAlreadyInSsort = true;
    return FixDstInversionsCold2k(k, needOutPairs, outInSorted);
  }
  outInSorted = (U == k);
  UbI32(U2_GSTART)[U] = static_cast<int32_t>(k);
  return U;
}

static __aicore__ __attribute__((always_inline)) inline bool S2kTryExactOrHintDedup(
    uint32_t k, uint32_t nPad, uint32_t sortedOff, uint8_t reps64,
    bool exact1Pass, uint32_t outUHint, bool needOutPairs, bool& outInSorted, uint32_t& outU) {
  vgather(UbU32(U2_GSTART), UbU32(U2_PREV), U2_KEY - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  vcmpv_ne(UbU8(U2_NEWM), UbF32(U2_KEY), UbF32(U2_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  uint32_t U = S2kCompactNewMask(k, needOutPairs);
  if (exact1Pass || U == outUHint) {
    outInSorted = (U == k);
    UbI32(U2_GSTART)[U] = static_cast<int32_t>(k);
    outU = U;
    return true;
  }
  if (needOutPairs) {
    vreducev2(UbU32(U2_KEY), UbU32(sortedOff), UbU32(U2_DUMMY), static_cast<uint8_t>(nPad >> 5), 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
  }
  return false;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t SortAndDedup2k(
    uint32_t k, uint32_t nodes, uint32_t nodeShift, uint32_t outUHint,
    bool iota256Ready, bool knownAllUnique, bool needOutPairs,
    bool& outInSorted, bool& pairsAlreadyInSsort) {
  outInSorted = false;
  pairsAlreadyInSsort = false;
  uint32_t kPad64 = AlignUp(k, 64u);
  uint8_t reps64 = static_cast<uint8_t>(kPad64 >> 6);
  bool exact1Pass = (nodes <= KEY_MAX_NODE_1PASS);
  bool sameSrcOnly = false;
  if (!exact1Pass) {
    sameSrcOnly = CheckAllSameSrcUb(UbI32(U2_SRC), U2_NEWM, k, UbI32(U2_SRC)[0]);
    if (sameSrcOnly) exact1Pass = true;
  }
  bool useKey30 = (!exact1Pass) && (nodes <= KEY30_MAX_NODES);
  S2kEncodeKeys(kPad64, reps64, nodes, nodeShift, exact1Pass, sameSrcOnly, useKey30, iota256Ready);

  uint32_t nPad = 0u;
  uint32_t sortedOff = HardwareSortPow2_2k(U2_KEY, U2_IOTA, U2_PING, U2_PONG, k, nPad);
  if (knownAllUnique && exact1Pass) {
    ResetMaskNorm();
    vreducev2(UbU32(U2_ORDER), UbU32(sortedOff), UbU32(U2_DUMMY), static_cast<uint8_t>(nPad >> 5), 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    outInSorted = true;
    return k;
  }
  DeinterleavePairsPat(sortedOff, U2_KEY, U2_ORDER, U2_DUMMY, nPad);

  uint32_t outU = 0u;
  if ((exact1Pass || outUHint > 0u) &&
      S2kTryExactOrHintDedup(k, nPad, sortedOff, reps64, exact1Pass, outUHint, needOutPairs, outInSorted, outU)) {
    return outU;
  }
  return S2kDedupCollision(k, kPad64, reps64, needOutPairs, outInSorted, pairsAlreadyInSsort);
}

__attribute__((noinline)) __aicore__ inline void ComputeRankPipeV2k(
    uint32_t k, bool doSliceFilter, uint32_t sliceShift, uint32_t sliceId) {
  constexpr RankPipeLayout L2K{
      0x00000u, 0x00020u, 0x02220u, 0x04400u, 0x04420u, 0x04600u, 0x04620u, 0x04800u,
      0x05000u, 0x05200u, U2_SCR, U2_INV, U2_PREV, U2_SLTMP, U2_ORDER, U2_AUXM};
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  RankPipeInitAndStep1(L2K, reps64, doSliceFilter, sliceShift, sliceId);
  RankPipeSteps24816(L2K, reps64);
  RankPipeStep32AndFinish(L2K, reps64, true);
}

static __aicore__ __attribute__((always_inline)) inline void EmitMetaOnly2k(
    uint32_t U, bool allUnique, bool pairsReady, bool waitDone, GM_ADDR outSrcGm, GM_ADDR outDstGm) {
  if (!pairsReady) {
    uint8_t uReps64 = static_cast<uint8_t>(AlignUp(U, 64u) >> 6);
    uint32_t idxOff = allUnique ? U2_ORDER : U2_KEY;
    ResetMaskNorm();
    vshl(UbI32(U2_SLTMP), UbI32(idxOff), 2u, uReps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VGatherSmall(UbU32(U2_SSORT), UbU32(U2_SLTMP), U2_SRC, U);
    VGatherSmall(UbU32(U2_DSORT), UbU32(U2_SLTMP), U2_DST, U);
  }
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32Small(outSrcGm, UbU8(U2_SSORT), U);
  StoreB32Small(outDstGm, UbU8(U2_DSORT), U);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  if (waitDone) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__attribute__((noinline)) __aicore__ inline void EmitInvSingleSlice2k(
    uint32_t k, uint32_t U, bool allUnique, bool allDup2, GM_ADDR invGm) {
  ResetMaskNorm();
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  constexpr uint32_t INV2_PING = 0x18000u, INV2_PONG = 0x1C000u;
  uint32_t rankOff = U2_IOTA;
  if (allDup2) {
    vshr(UbI32(U2_INV), UbI32(U2_IOTA), 1, reps64, 1, 1, 8, 8, false);
    rankOff = U2_INV;
  } else if (!allUnique) {
    if ((k - U) <= 48u) {
      ComputeRankFewDups(k, U2_NEWM, U2_IOTA, U2_INV);
      pipe_barrier(PIPE_V);
    } else {
      ComputeRankPipeV2k(k, false, 0u, 0u);
    }
    rankOff = U2_INV;
  }
  ResetMaskNorm();
  vector_dup(UbI32(0x00000u), FLOAT_KEY_TOP, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsub(UbI32(U2_KEY), UbI32(0x00000u), UbI32(U2_ORDER), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  uint32_t nPad = 0u;
  uint32_t sortedOff = HardwareSortPow2_2k(U2_KEY, rankOff, INV2_PING, INV2_PONG, k, nPad);
  ResetMaskNorm();
  vreducev2(UbU32(U2_KEY), UbU32(sortedOff), UbU32(U2_DUMMY), static_cast<uint8_t>(nPad >> 5), 1, 2, 8, 0);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32Small(invGm, UbU8(U2_KEY), k);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t PrepInvSliceRank2k(
    uint32_t k, uint32_t U, bool allUnique, bool allDup2,
    uint32_t sliceShift, uint32_t sliceId, uint8_t reps64, uint8_t cReps64) {
  if (allUnique || allDup2) {
    ResetMaskNorm();
    vshr(UbI32(U2_SLTMP), UbI32(U2_ORDER), static_cast<int32_t>(sliceShift), reps64, 1, 1, 8, 8, false);
    if (allDup2) vshr(UbI32(U2_INV), UbI32(U2_IOTA), 1, reps64, 1, 1, 8, 8, false);
    vector_dup(UbI32(0x00000u), FLOAT_KEY_TOP, cReps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(UbU8(U2_AUXM), UbI32(U2_SLTMP), static_cast<int32_t>(sliceId), reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    return allDup2 ? U2_INV : U2_IOTA;
  }
  if ((k - U) <= 48u) {
    ResetMaskNorm();
    vshr(UbI32(U2_SLTMP), UbI32(U2_ORDER), static_cast<int32_t>(sliceShift), reps64, 1, 1, 8, 8, false);
    vector_dup(UbI32(0x00000u), FLOAT_KEY_TOP, cReps64, 1, 1, 8, 8);
    ComputeRankFewDups(k, U2_NEWM, U2_IOTA, U2_INV);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(UbU8(U2_AUXM), UbI32(U2_SLTMP), static_cast<int32_t>(sliceId), reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    return U2_INV;
  }
  ComputeRankPipeV2k(k, true, sliceShift, sliceId);
  ResetMaskNorm();
  vector_dup(UbI32(0x00000u), FLOAT_KEY_TOP, cReps64, 1, 1, 8, 8);
  return U2_INV;
}

static __aicore__ __attribute__((always_inline)) inline void EmitInvPipeV2k(
    uint32_t k, uint32_t U, bool allUnique, bool allDup2,
    uint32_t sliceId, uint32_t numSlices, GM_ADDR invGm) {
  if (numSlices <= 1u) {
    EmitInvSingleSlice2k(k, U, allUnique, allDup2, invGm);
    return;
  }
  const uint32_t safeSlices = (numSlices > 0u) ? numSlices : 1u;
  uint32_t minSpan = (k + safeSlices - 1u) / safeSlices, sliceShift = 7u;
  while ((1u << sliceShift) < minSpan) ++sliceShift;
  uint32_t sliceSpan = 1u << sliceShift, lo = sliceId * sliceSpan;
  if (lo >= k) return;
  uint32_t cnt = ((lo + sliceSpan < k) ? (lo + sliceSpan) : k) - lo;
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  uint8_t cReps64 = static_cast<uint8_t>(AlignUp(cnt, 64u) >> 6);
  constexpr uint32_t INV2_PING = 0x18000u, INV2_PONG = 0x1C000u;

  uint32_t rankOff = PrepInvSliceRank2k(k, U, allUnique, allDup2, sliceShift, sliceId, reps64, cReps64);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(0x02200u), UbU32(U2_ORDER), UbU32(U2_AUXM), 1, 1, 0, 8, 0);
  vreducev2(UbU32(0x04400u), UbU32(rankOff), UbU32(U2_AUXM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
  vsub(UbI32(0x02200u), UbI32(0x00000u), UbI32(0x02200u), cReps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  uint32_t nPad = 0u;
  uint32_t sortedOff = HardwareSortPow2_2k(0x02200u, 0x04400u, INV2_PING, INV2_PONG, cnt, nPad);
  ResetMaskNorm();
  vreducev2(UbU32(0x02200u), UbU32(sortedOff), UbU32(U2_DUMMY), static_cast<uint8_t>(nPad >> 5), 1, 2, 8, 0);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(0x02200u), cnt);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

}  // namespace edge_v5
