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

#include "eic_small_shared.h"

namespace edge_v5 {

constexpr uint32_t U_SRC    = 0x00000u;
constexpr uint32_t U_DST    = 0x04200u;
constexpr uint32_t U_KEY    = 0x08400u;
constexpr uint32_t U_ORDER  = 0x0C600u;
constexpr uint32_t U_PING   = 0x10800u;
constexpr uint32_t U_SSORT  = 0x10800u;
constexpr uint32_t U_DSORT  = 0x14A00u;
constexpr uint32_t U_PONG   = 0x18C00u;
constexpr uint32_t U_INV    = 0x18C00u;
constexpr uint32_t U_GSTART = 0x1CE00u;
constexpr uint32_t U_NEWM   = 0x21000u;
constexpr uint32_t U_AUXM   = 0x21200u;
constexpr uint32_t U_AUXM2  = 0x21400u;
constexpr uint32_t U_IOTA64 = 0x21600u;
constexpr uint32_t U_PREV64 = 0x21700u;
constexpr uint32_t U_DUMMY  = 0x21800u;
constexpr uint32_t U_SCR    = 0x21900u;
constexpr uint32_t U_ATTRIN = 0x22000u;

static __aicore__ __attribute__((always_inline)) inline void BuildIotaAndPrevDual(
    __ubuf__ int32_t* ioDst, __ubuf__ int32_t* prDst,
    __ubuf__ int32_t* iota64, __ubuf__ int32_t* prev64, uint32_t nPad) {
  ResetMaskNorm();
  vadds(ioDst, iota64, 0, 1, 1, 1, 8, 8);
  vadds(prDst, prev64, 0, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  uint32_t built = 64u;
  while (built < nPad) {
    uint32_t addN = (nPad - built) < built ? (nPad - built) : built;
    uint8_t reps = static_cast<uint8_t>((addN + 63u) >> 6);
    vadds(ioDst + built, ioDst, static_cast<int32_t>(built), reps, 1, 1, 8, 8);
    vadds(prDst + built, prDst, static_cast<int32_t>(built << 2), reps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    built += addN;
  }
}

static __aicore__ __attribute__((always_inline)) inline void PreSeedDuringMte2(
    uint32_t offIota64, uint32_t offPrev64, uint32_t offKeySentinel, uint32_t offInvSentinel) {
  SeedIota64Only(UbI32(offIota64), UbI32(offPrev64), offKeySentinel, offInvSentinel);
}

static __aicore__ __attribute__((always_inline)) inline void S4kSortRunByDst(
    __ubuf__ int32_t* dp, __ubuf__ int32_t* op, uint32_t lo, uint32_t hi) {
  uint32_t runN = hi - lo;
  if (runN <= 24u || runN > 2048u) {
    ShellSortPairsByDst(dp, op, lo, hi);
    return;
  }
  uint32_t rPad = 0u;
  __ubuf__ int32_t* tk = UbI32(U_SRC);
  __ubuf__ uint32_t* ti = UbU32(U_DST);
  for (uint32_t i = 0u; i < runN; ++i) {
    tk[i] = FLOAT_KEY_TOP - dp[lo + i];
    ti[i] = static_cast<uint32_t>(op[lo + i]);
  }
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  uint32_t subOff = HardwareSortUbRaw(U_SRC, U_DST, U_KEY, U_PONG, runN, rPad);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  __ubuf__ int32_t* pairs = UbI32(subOff);
  for (uint32_t i = 0u; i < runN; ++i) {
    dp[lo + i] = FLOAT_KEY_TOP - pairs[i << 1];
    op[lo + i] = pairs[(i << 1) + 1u];
  }
}

static __aicore__ __attribute__((always_inline)) inline void S4kFixDstRun(
    __ubuf__ uint64_t* eq64, __ubuf__ int32_t* dp, __ubuf__ int32_t* op,
    uint32_t pos, uint32_t k, uint32_t& lastHi) {
  if (pos < lastHi) return;
  uint32_t lo = pos - 1u;
  while (lo > 0u && ((eq64[lo >> 6] >> (lo & 63u)) & 1ULL) != 0ULL) --lo;
  uint32_t hi = pos + 1u;
  while (hi < k && ((eq64[hi >> 6] >> (hi & 63u)) & 1ULL) != 0ULL) ++hi;
  S4kSortRunByDst(dp, op, lo, hi);
  lastHi = hi;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t S4kFixDstRebuildMask(
    uint32_t k, uint32_t kPad64, uint32_t reps64, uint32_t mReps, bool needOutPairs, bool& outInSorted) {
  UbI32(U_INV - 4u)[0] = FLOAT_POS_BASE - 1;
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  BuildPrevOffFromSeed(UbU32(U_KEY), UbI32(U_PREV64), kPad64);
  ResetMaskNorm();
  vadds(UbI32(U_INV), UbI32(U_DSORT), FLOAT_POS_BASE, static_cast<uint8_t>(reps64), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  VGatherU32(UbU32(U_GSTART), UbU32(U_KEY), U_INV - 32u, k);
  pipe_barrier(PIPE_V);
  ResetMaskNorm();
  vcmpv_eq(UbU8(U_NEWM), UbF32(U_INV), UbF32(U_GSTART), static_cast<uint8_t>(reps64), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vand(UbU16(U_NEWM), UbU16(U_AUXM), UbU16(U_NEWM), static_cast<uint8_t>(mReps), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vnot(UbU16(U_NEWM), UbU16(U_NEWM), static_cast<uint8_t>(mReps), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  BuildIotaFromSeed(UbU32(U_KEY), UbI32(U_IOTA64), kPad64);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(U_GSTART), UbU32(U_KEY), UbU32(U_NEWM), 1, 1, 0, 8, 0);
  if (needOutPairs) {
    vreducev2(UbU32(U_SRC), UbU32(U_SSORT), UbU32(U_NEWM), 1, 1, 0, 8, 0);
    vreducev2(UbU32(U_DST), UbU32(U_DSORT), UbU32(U_NEWM), 1, 1, 0, 8, 0);
  }
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t U = static_cast<uint32_t>(get_rsvd_cnt());
  outInSorted = (U == k);
  UbI32(U_GSTART)[U] = static_cast<int32_t>(k);
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  if (needOutPairs) {
    CopyUbI32(UbI32(U_SSORT), UbI32(U_SRC), U);
    CopyUbI32(UbI32(U_DSORT), UbI32(U_DST), U);
    pipe_barrier(PIPE_V);
  }
  return U;
}

__attribute__((noinline)) __aicore__ inline uint32_t FixDstInversionsCold(
    uint32_t k, bool needOutPairs, bool& outInSorted) {
  ResetMaskNorm();
  uint32_t kPad64 = AlignUp(k, 64u), reps64 = kPad64 >> 6;
  uint32_t mReps = AlignUp(kPad64 >> 3, 256u) >> 8;
  if (mReps == 0u) mReps = 1u;
  if (needOutPairs) {
    vmuls(UbI32(U_KEY), UbI32(U_ORDER), 4, static_cast<uint8_t>(reps64), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VGatherU32(UbU32(U_SSORT), UbU32(U_KEY), U_SRC, k);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
  }
  __ubuf__ uint64_t* eq64 = UbU64(U_AUXM);
  __ubuf__ uint64_t* inv64 = UbU64(U_AUXM2);
  __ubuf__ int32_t* dp = UbI32(U_DSORT);
  __ubuf__ int32_t* op = UbI32(U_ORDER);
  uint32_t nWords64 = (k + 63u) >> 6, lastHi = 0u;
  for (uint32_t w = 0u; w < nWords64; ++w) {
    uint64_t bits = inv64[w];
    if (w + 1u == nWords64 && (k & 63u) != 0u) bits &= (1ULL << (k & 63u)) - 1ULL;
    while (bits != 0ULL) {
      uint32_t b = Ctz64Fast(bits);
      bits &= bits - 1ULL;
      S4kFixDstRun(eq64, dp, op, (w << 6) + b, k, lastHi);
    }
  }
  return S4kFixDstRebuildMask(k, kPad64, reps64, mReps, needOutPairs, outInSorted);
}

static __aicore__ __attribute__((always_inline)) inline void S4kGrowIotaStep(
    __ubuf__ int32_t* dstP, uint32_t kPad64, uint32_t& built) {
  if (built >= kPad64) return;
  uint32_t addN = (kPad64 - built) < built ? (kPad64 - built) : built;
  vadds(dstP + built, dstP, static_cast<int32_t>(built), static_cast<uint8_t>((addN + 63u) >> 6), 1, 1, 8, 8);
  built += addN;
}

static __aicore__ __attribute__((always_inline)) inline void S4kEncodeKeys(
    uint32_t kPad64, uint8_t reps64, uint32_t nodes, bool exact1Pass, bool sameSrcOnly, bool useKey30) {
  ResetMaskNorm();
  __ubuf__ int32_t* ordP = UbI32(U_ORDER);
  vadds(ordP, UbI32(U_IOTA64), 0, 1, 1, 1, 8, 8);
  uint32_t built = 64u;
  if (sameSrcOnly || (!exact1Pass && !useKey30)) {
    vmuls(UbI32(U_KEY), UbI32(sameSrcOnly ? U_DST : U_SRC), -1, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    S4kGrowIotaStep(ordP, kPad64, built);
    vadds(UbI32(U_KEY), UbI32(U_KEY), FLOAT_KEY_TOP, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  } else if (exact1Pass) {
    vmuls(UbI32(U_KEY), UbI32(U_SRC), -static_cast<int32_t>(nodes), reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    S4kGrowIotaStep(ordP, kPad64, built);
    vadds(UbI32(U_KEY), UbI32(U_KEY), FLOAT_KEY_TOP, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    S4kGrowIotaStep(ordP, kPad64, built);
    vsub(UbI32(U_KEY), UbI32(U_KEY), UbI32(U_DST), reps64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  } else {
    vshr(UbI32(U_PONG), UbI32(U_DST), 10, reps64, 1, 1, 8, 8, false);
    vmuls(UbI32(U_KEY), UbI32(U_SRC), -1024, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    S4kGrowIotaStep(ordP, kPad64, built);
    vadds(UbI32(U_KEY), UbI32(U_KEY), FLOAT_KEY_TOP, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    S4kGrowIotaStep(ordP, kPad64, built);
    vsub(UbI32(U_KEY), UbI32(U_KEY), UbI32(U_PONG), reps64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  while (built < kPad64) {
    S4kGrowIotaStep(ordP, kPad64, built);
    pipe_barrier(PIPE_V);
  }
}

static __aicore__ __attribute__((always_inline)) inline void S4kFinishDedupPairs(
    uint32_t k, uint32_t U, bool needOutPairs, bool& outInSorted) {
  outInSorted = (U == k);
  UbI32(U_GSTART)[U] = static_cast<int32_t>(k);
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  if (needOutPairs) {
    uint32_t uReps64 = AlignUp(U, 64u) >> 6;
    vmuls(UbI32(U_PONG), UbI32(U_KEY), 4, static_cast<uint8_t>(uReps64), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VGatherU32(UbU32(U_SSORT), UbU32(U_PONG), U_SRC, U);
    VGatherU32(UbU32(U_DSORT), UbU32(U_PONG), U_DST, U);
    pipe_barrier(PIPE_V);
  }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t S4kDedupCollision(
    uint32_t k, uint32_t kPad64, uint8_t reps64, bool needOutPairs, bool& outInSorted) {
  ResetMaskNorm();
  vmuls(UbI32(U_PONG), UbI32(U_ORDER), 4, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  VGatherU32(UbU32(U_DSORT), UbU32(U_PONG), U_DST, k);
  pipe_barrier(PIPE_V);
  BuildPrevOffFromSeed(UbU32(U_SSORT), UbI32(U_PREV64), kPad64);
  ResetMaskNorm();
  vadds(UbI32(U_INV), UbI32(U_DSORT), FLOAT_POS_BASE, reps64, 1, 1, 8, 8);
  VGatherU32(UbU32(U_GSTART), UbU32(U_SSORT), U_KEY - 32u, k);
  pipe_barrier(PIPE_V);
  ResetMaskNorm();
  vcmpv_eq(UbU8(U_AUXM), UbF32(U_KEY), UbF32(U_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  VGatherU32(UbU32(U_GSTART), UbU32(U_SSORT), U_INV - 32u, k);
  pipe_barrier(PIPE_V);
  ResetMaskNorm();
  vcmpv_eq(UbU8(U_NEWM), UbF32(U_INV), UbF32(U_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  vcmpv_lt(UbU8(U_AUXM2), UbF32(U_INV), UbF32(U_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  __ubuf__ int32_t* ioP = UbI32(U_SSORT);
  vadds(ioP, UbI32(U_IOTA64), 0, 1, 1, 1, 8, 8);
  uint32_t ioBuilt = 64u;
  pipe_barrier(PIPE_V);

  uint8_t mReps = static_cast<uint8_t>(AlignUp(kPad64 >> 3, 256u) >> 8);
  if (mReps == 0u) mReps = 1u;
  vand(UbU16(U_NEWM), UbU16(U_AUXM), UbU16(U_NEWM), mReps, 1, 1, 1, 8, 8, 8);
  vand(UbU16(U_AUXM2), UbU16(U_AUXM), UbU16(U_AUXM2), mReps, 1, 1, 1, 8, 8, 8);
  S4kGrowIotaStep(ioP, kPad64, ioBuilt);
  pipe_barrier(PIPE_V);
  vnot(UbU16(U_NEWM), UbU16(U_NEWM), mReps, 1, 1, 8, 8);
  S4kGrowIotaStep(ioP, kPad64, ioBuilt);
  pipe_barrier(PIPE_V);
  while (ioBuilt < kPad64) { S4kGrowIotaStep(ioP, kPad64, ioBuilt); pipe_barrier(PIPE_V); }

  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(U_GSTART), UbU32(U_SSORT), UbU32(U_NEWM), 1, 1, 0, 8, 0);
  if (needOutPairs) vreducev2(UbU32(U_KEY), UbU32(U_ORDER), UbU32(U_NEWM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t U = static_cast<uint32_t>(get_rsvd_cnt());
  if (MaskAnyBitSet(U_AUXM2, k)) return FixDstInversionsCold(k, needOutPairs, outInSorted);
  S4kFinishDedupPairs(k, U, needOutPairs, outInSorted);
  return U;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t SortAndDedupUbRaw(
    uint32_t k, uint32_t nodes, bool needOutPairs, bool preSeeded, bool& outInSorted) {
  outInSorted = false;
  if (k == 1u) {
    if (needOutPairs) { UbI32(U_SSORT)[0] = UbI32(U_SRC)[0]; UbI32(U_DSORT)[0] = UbI32(U_DST)[0]; }
    UbI32(U_ORDER)[0] = 0; UbI32(U_GSTART)[0] = 0; UbI32(U_GSTART)[1] = 1; UbU8(U_NEWM)[0] = 1u;
    SetFlag<HardEvent::S_V>(EVENT_ID0); WaitFlag<HardEvent::S_V>(EVENT_ID0);
    outInSorted = true;
    return 1u;
  }
  uint32_t kPad64 = AlignUp(k, 64u);
  uint8_t reps64 = static_cast<uint8_t>(kPad64 >> 6);
  if (!preSeeded) SeedIota64Only(UbI32(U_IOTA64), UbI32(U_PREV64), U_KEY - 4u, U_INV - 4u);
  bool exact1Pass = (nodes <= KEY_MAX_NODE_1PASS), sameSrcOnly = false;
  if (!exact1Pass) {
    sameSrcOnly = CheckAllSameSrcUb(UbI32(U_SRC), U_NEWM, k, UbI32(U_SRC)[0]);
    if (sameSrcOnly) exact1Pass = true;
  }
  bool useKey30 = (!exact1Pass) && (nodes <= KEY30_MAX_NODES);
  S4kEncodeKeys(kPad64, reps64, nodes, exact1Pass, sameSrcOnly, useKey30);
  uint32_t nPad = 0u;
  uint32_t sortedOff = HardwareSortUbRaw(U_KEY, U_ORDER, U_PING, U_PONG, k, nPad);
  DeinterleavePairsPat(sortedOff, U_KEY, U_ORDER, U_DUMMY, nPad);
  if (!exact1Pass) return S4kDedupCollision(k, kPad64, reps64, needOutPairs, outInSorted);

  BuildIotaAndPrevDual(UbI32(U_SSORT), UbI32(U_PONG), UbI32(U_IOTA64), UbI32(U_PREV64), kPad64);
  VGatherU32(UbU32(U_GSTART), UbU32(U_PONG), U_KEY - 32u, k);
  pipe_barrier(PIPE_V);
  ResetMaskNorm();
  vcmpv_ne(UbU8(U_NEWM), UbF32(U_KEY), UbF32(U_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(U_GSTART), UbU32(U_SSORT), UbU32(U_NEWM), 1, 1, 0, 8, 0);
  if (needOutPairs) vreducev2(UbU32(U_KEY), UbU32(U_ORDER), UbU32(U_NEWM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t U = static_cast<uint32_t>(get_rsvd_cnt());
  S4kFinishDedupPairs(k, U, needOutPairs, outInSorted);
  return U;
}

}  // namespace edge_v5
