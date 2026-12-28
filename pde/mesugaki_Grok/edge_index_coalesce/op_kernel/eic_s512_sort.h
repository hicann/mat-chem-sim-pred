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

constexpr uint32_t S5_SRC    = 0x00000u;
constexpr uint32_t S5_DST    = 0x00A00u;
constexpr uint32_t S5_KEY    = 0x01400u;
constexpr uint32_t S5_ORDER  = 0x01E00u;
constexpr uint32_t S5_IOTA   = 0x02800u;
constexpr uint32_t S5_PREV   = 0x03200u;
constexpr uint32_t S5_PING   = 0x03C00u;
constexpr uint32_t S5_SSORT  = 0x03C00u;
constexpr uint32_t S5_DSORT  = 0x04600u;
constexpr uint32_t S5_PONG   = 0x05000u;
constexpr uint32_t S5_INV    = 0x05000u;
constexpr uint32_t S5_SLTMP  = 0x05A00u;
constexpr uint32_t S5_GSTART = 0x06400u;
constexpr uint32_t S5_NEWM   = 0x07000u;
constexpr uint32_t S5_AUXM   = 0x07200u;
constexpr uint32_t S5_AUXM2  = 0x07400u;
constexpr uint32_t S5_DUMMY  = 0x07600u;
constexpr uint32_t S5_SCR    = 0x07800u;
constexpr uint32_t S5_ATTRIN = 0x08000u;
constexpr uint32_t S5_BCAST  = 0x0C000u;
constexpr uint32_t S5_GOFF   = 0x10000u;
constexpr uint32_t S5_AOUT   = 0x18800u;
constexpr uint32_t S5_ATMP   = 0x20900u;
constexpr uint32_t S5_OFF0   = 0x28A00u;
constexpr uint32_t S5_OFF1   = 0x29200u;
constexpr uint32_t S5_GLEN   = 0x29A00u;
constexpr uint32_t S5_KMAX   = 0x2A200u;
constexpr uint32_t S5_ZOFF   = 0x2AA00u;
constexpr uint32_t S5_M2     = 0x2B200u;
constexpr uint32_t S5_M3     = 0x2B400u;
constexpr uint32_t S5_COL8   = 0x2B600u;
constexpr uint32_t S5_DMASK  = 0x2B800u;
constexpr uint32_t S5_CMP    = 0x2BA00u;

static __aicore__ __attribute__((always_inline)) inline uint32_t FixDstRebuildMask512(
    uint32_t k, uint8_t reps64, bool needOutPairs, bool& outInSorted) {
  UbI32(S5_INV - 4u)[0] = FLOAT_POS_BASE - 1;
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  ResetMaskNorm();
  vadds(UbI32(S5_INV), UbI32(S5_DSORT), FLOAT_POS_BASE, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_INV - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  vcmpv_eq(UbU8(S5_NEWM), UbF32(S5_INV), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vand(UbU16(S5_NEWM), UbU16(S5_AUXM), UbU16(S5_NEWM), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vnot(UbU16(S5_NEWM), UbU16(S5_NEWM), 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);

  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  if (needOutPairs) {
    vreducev2(UbU32(S5_SRC), UbU32(S5_SSORT), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
    vreducev2(UbU32(S5_DST), UbU32(S5_DSORT), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  }
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t U = static_cast<uint32_t>(get_rsvd_cnt());
  outInSorted = (U == k);
  UbI32(S5_GSTART)[U] = static_cast<int32_t>(k);
  if (needOutPairs) {
    uint8_t uReps = static_cast<uint8_t>(AlignUp(U, 64u) >> 6);
    vadds(UbI32(S5_SSORT), UbI32(S5_SRC), 0, uReps, 1, 1, 8, 8);
    vadds(UbI32(S5_DSORT), UbI32(S5_DST), 0, uReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  return U;
}

__attribute__((noinline)) __aicore__ inline uint32_t FixDstInversionsCold512(
    uint32_t k, bool needOutPairs, bool& outInSorted) {
  ResetMaskNorm();
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  vadds(UbI32(S5_DSORT), UbI32(S5_INV), -FLOAT_POS_BASE, reps64, 1, 1, 8, 8);
  if (needOutPairs) {
    vshl(UbI32(S5_KEY), UbI32(S5_ORDER), 2u, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VGatherSmall(UbU32(S5_SSORT), UbU32(S5_KEY), S5_SRC, k);
  }
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  FixDstInversionScanAll(UbU64(S5_AUXM), UbU64(S5_AUXM2), UbI32(S5_DSORT), UbI32(S5_ORDER), k);
  return FixDstRebuildMask512(k, reps64, needOutPairs, outInSorted);
}

__attribute__((noinline)) __aicore__ inline uint32_t DedupDstCollisionCold512(
    uint32_t k, bool needOutPairs, bool& outInSorted, bool& pairsAlreadyInSsort) {
  ResetMaskNorm();
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  vshl(UbI32(S5_PONG), UbI32(S5_ORDER), 2u, reps64, 1, 1, 8, 8);
  vadds(UbI32(S5_SSORT), UbI32(S5_DST), FLOAT_POS_BASE, reps64, 1, 1, 8, 8);
  vnot(UbU16(S5_AUXM), UbU16(S5_NEWM), 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  VGatherSmall(UbU32(S5_INV), UbU32(S5_PONG), S5_SSORT, k);
  pipe_barrier(PIPE_V);
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_INV - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  vcmpv_ne(UbU8(S5_SLTMP), UbF32(S5_INV), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  vcmpv_lt(UbU8(S5_AUXM2), UbF32(S5_INV), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vor(UbU16(S5_NEWM), UbU16(S5_NEWM), UbU16(S5_SLTMP), 1, 1, 1, 1, 8, 8, 8);
  vand(UbU16(S5_AUXM2), UbU16(S5_AUXM), UbU16(S5_AUXM2), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  if (needOutPairs) {
    vreducev2(UbU32(S5_KEY), UbU32(S5_ORDER), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  }
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);

  uint32_t U = static_cast<uint32_t>(get_rsvd_cnt());
  if (MaskAnyBitSet(S5_AUXM2, k)) {
    pairsAlreadyInSsort = true;
    return FixDstInversionsCold512(k, needOutPairs, outInSorted);
  }
  outInSorted = (U == k);
  UbI32(S5_GSTART)[U] = static_cast<int32_t>(k);
  return U;
}

__attribute__((noinline)) __aicore__ inline void ResolveMultiCollRunCold512(
    uint32_t lo, uint32_t hi, uint32_t& U, bool& ordMod, bool& mskMod) {
  __ubuf__ uint64_t* m64 = UbU64(S5_NEWM);
  __ubuf__ int32_t* ord = UbI32(S5_ORDER);
  __ubuf__ const int32_t* dstUb = UbI32(S5_DST);
  InsertSortOrdByDst(ord, dstUb, lo, hi, false, ordMod);
  int32_t prevD = dstUb[ord[lo]];
  for (uint32_t i = lo + 1u; i < hi; ++i) {
    int32_t curD = dstUb[ord[i]];
    if (curD != prevD) {
      m64[i >> 6] |= (1ULL << (i & 63u));
      ++U;
      mskMod = true;
      prevD = curD;
    }
  }
}

__attribute__((noinline)) __aicore__ inline void ResolveUniqueKey30Cold512(uint32_t k) {
  __ubuf__ uint64_t* m64 = UbU64(S5_NEWM);
  __ubuf__ int32_t* ord = UbI32(S5_ORDER);
  __ubuf__ const int32_t* dstUb = UbI32(S5_DST);
  uint32_t nW = (k + 63u) >> 6, tailBits = k & 63u;
  uint64_t lastMask = (tailBits == 0u) ? ~0ULL : ((1ULL << tailBits) - 1ULL);
  bool ordMod = false;
  uint32_t lastHi = 0u;
  for (uint32_t w = 0u; w < nW; ++w) {
    uint64_t zbits = ~m64[w];
    if (w + 1u == nW) zbits &= lastMask;
    while (zbits != 0ULL) {
      uint32_t pos = (w << 6) + Ctz64Fast(zbits);
      zbits &= zbits - 1ULL;
      if (pos < lastHi) continue;
      uint32_t lo = pos - 1u, hi = pos + 1u;
      while (hi < k && ((m64[hi >> 6] >> (hi & 63u)) & 1ULL) == 0ULL) ++hi;
      lastHi = hi;
      ShellSortOrdByDst(ord, dstUb, lo, hi, ordMod);
    }
  }
  if (ordMod) {
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void GrowIotaAndPad512(
    __ubuf__ int32_t* ioP, uint32_t k, uint32_t kPad64, uint32_t nPadTarget) {
  if (kPad64 > 256u) {
    vadds(ioP + 256, ioP, 256, static_cast<uint8_t>((kPad64 - 256u) >> 6), 1, 1, 8, 8);
  }
  if (k < nPadTarget) PadTailSmall(UbI32(S5_KEY), k, nPadTarget, 0);
  else if (kPad64 > 256u) pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void EncodeKeys512TwoStage(
    __ubuf__ int32_t* ioP, uint32_t k, uint32_t kPad64, uint32_t nPadTarget,
    uint8_t reps64, uint32_t nodes, uint32_t nodeShift, bool useKey30) {
  if (nodeShift > 0u) {
    vshl(UbI32(S5_KEY), UbI32(S5_SRC), nodeShift, reps64, 1, 1, 8, 8);
    vsub(UbI32(S5_PONG), UbI32(S5_PONG), UbI32(S5_DST), reps64, 1, 1, 1, 8, 8, 8);
    if (kPad64 > 64u) vadds(ioP + 64, ioP, 64, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbI32(S5_KEY), UbI32(S5_PONG), UbI32(S5_KEY), reps64, 1, 1, 1, 8, 8, 8);
  } else if (useKey30) {
    vshl(UbI32(S5_KEY), UbI32(S5_SRC), 10u, reps64, 1, 1, 8, 8);
    vshr(UbI32(S5_SLTMP), UbI32(S5_DST), 10, reps64, 1, 1, 8, 8, false);
    if (kPad64 > 64u) vadds(ioP + 64, ioP, 64, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbI32(S5_PONG), UbI32(S5_PONG), UbI32(S5_SLTMP), reps64, 1, 1, 1, 8, 8, 8);
    if (kPad64 > 128u) {
      uint32_t add2 = (kPad64 - 128u) < 128u ? (kPad64 - 128u) : 128u;
      vadds(ioP + 128, ioP, 128, static_cast<uint8_t>(add2 >> 6), 1, 1, 8, 8);
    }
    pipe_barrier(PIPE_V);
    vsub(UbI32(S5_KEY), UbI32(S5_PONG), UbI32(S5_KEY), reps64, 1, 1, 1, 8, 8, 8);
    if (kPad64 > 256u) vadds(ioP + 256, ioP, 256, static_cast<uint8_t>((kPad64 - 256u) >> 6), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    if (k < nPadTarget) PadTailSmall(UbI32(S5_KEY), k, nPadTarget, 0);
    return;
  } else {
    vmuls(UbI32(S5_KEY), UbI32(S5_SRC), -static_cast<int32_t>(nodes), reps64, 1, 1, 8, 8);
    vsub(UbI32(S5_PONG), UbI32(S5_PONG), UbI32(S5_DST), reps64, 1, 1, 1, 8, 8, 8);
    if (kPad64 > 64u) vadds(ioP + 64, ioP, 64, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(UbI32(S5_KEY), UbI32(S5_PONG), UbI32(S5_KEY), reps64, 1, 1, 1, 8, 8, 8);
  }
  if (kPad64 > 128u) {
    uint32_t add2 = (kPad64 - 128u) < 128u ? (kPad64 - 128u) : 128u;
    vadds(ioP + 128, ioP, 128, static_cast<uint8_t>(add2 >> 6), 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
  GrowIotaAndPad512(ioP, k, kPad64, nPadTarget);
}

static __aicore__ __attribute__((always_inline)) inline void EncodeKeys512SingleSrc(
    __ubuf__ int32_t* ioP, uint32_t valOff, uint32_t k, uint32_t kPad64, uint32_t nPadTarget, uint8_t reps64) {
  vsub(UbI32(S5_KEY), UbI32(S5_PONG), UbI32(valOff), reps64, 1, 1, 1, 8, 8, 8);
  if (kPad64 > 64u) vadds(ioP + 64, ioP, 64, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  if (kPad64 > 128u) {
    uint32_t add2 = (kPad64 - 128u) < 128u ? (kPad64 - 128u) : 128u;
    vadds(ioP + 128, ioP, 128, static_cast<uint8_t>(add2 >> 6), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  GrowIotaAndPad512(ioP, k, kPad64, nPadTarget);
}

static __aicore__ __attribute__((always_inline)) inline void ResolveSmallCollRun512(
    __ubuf__ uint64_t* m64, uint32_t pos, uint32_t k,
    uint32_t& lastHi, uint32_t& U, bool& ordMod, bool& mskMod) {
  if (pos < lastHi) return;
  uint32_t lo = pos - 1u, hi = pos + 1u;
  while (hi < k && ((m64[hi >> 6] >> (hi & 63u)) & 1ULL) == 0ULL) ++hi;
  lastHi = hi;
  if (hi == lo + 2u) {
    __ubuf__ int32_t* ord = UbI32(S5_ORDER);
    __ubuf__ const int32_t* dstUb = UbI32(S5_DST);
    int32_t o0 = ord[lo], o1 = ord[lo + 1u];
    int32_t d0 = dstUb[o0], d1 = dstUb[o1];
    if (d0 != d1) {
      if (d0 > d1) { ord[lo] = o1; ord[lo + 1u] = o0; ordMod = true; }
      m64[(lo + 1u) >> 6] |= (1ULL << ((lo + 1u) & 63u));
      ++U;
      mskMod = true;
    }
    return;
  }
  ResolveMultiCollRunCold512(lo, hi, U, ordMod, mskMod);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t ResolveSmallColl512(
    uint32_t k, uint32_t U, bool needOutPairs, bool& outInSorted) {
  __ubuf__ uint64_t* m64 = UbU64(S5_NEWM);
  uint32_t nW = (k + 63u) >> 6, tailBits = k & 63u;
  uint64_t lastMask = (tailBits == 0u) ? ~0ULL : ((1ULL << tailBits) - 1ULL);
  bool ordMod = false, mskMod = false;
  uint32_t lastHi = 0u;
  for (uint32_t w = 0u; w < nW; ++w) {
    uint64_t zbits = ~m64[w];
    if (w + 1u == nW) zbits &= lastMask;
    while (zbits != 0ULL) {
      uint32_t pos = (w << 6) + Ctz64Fast(zbits);
      zbits &= zbits - 1ULL;
      ResolveSmallCollRun512(m64, pos, k, lastHi, U, ordMod, mskMod);
    }
  }
  if (ordMod || mskMod) {
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
  }
  if (U == k) {
    outInSorted = true;
    return k;
  }
  if (mskMod || ordMod) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(k));
    vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
    if (needOutPairs) vreducev2(UbU32(S5_KEY), UbU32(S5_ORDER), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
    ResetMaskNorm();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
  }
  UbI32(S5_GSTART)[U] = static_cast<int32_t>(k);
  return U;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t SortAndDedup512Deinterleave(
    uint32_t k, uint32_t sortedOff, uint32_t nPad, uint8_t reps64,
    bool exact1Pass, bool knownAllUnique, bool needOutPairs,
    bool& outInSorted, bool& pairsAlreadyInSsort) {
  uint8_t deReps = static_cast<uint8_t>(nPad >> 5);
  ResetMaskNorm();
  if (knownAllUnique && exact1Pass) {
    vreducev2(UbU32(S5_ORDER), UbU32(sortedOff), UbU32(S5_DUMMY), deReps, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    outInSorted = true;
    return k;
  }
  vreducev2(UbU32(S5_KEY), UbU32(sortedOff), UbU32(S5_DUMMY), deReps, 1, 1, 8, 0);
  vreducev2(UbU32(S5_ORDER), UbU32(sortedOff), UbU32(S5_DUMMY), deReps, 1, 2, 8, 0);
  vshl(UbI32(S5_PREV), UbI32(S5_IOTA), 2u, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(UbI32(S5_PREV), UbI32(S5_PREV), 28, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  vcmpv_ne(UbU8(S5_NEWM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  if (needOutPairs && !knownAllUnique) {
    vreducev2(UbU32(S5_KEY), UbU32(S5_ORDER), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  }
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t U = static_cast<uint32_t>(get_rsvd_cnt());
  if (knownAllUnique) {
    if (U < k) ResolveUniqueKey30Cold512(k);
    outInSorted = true;
    return k;
  }
  if (exact1Pass || U == k) {
    outInSorted = (U == k);
    UbI32(S5_GSTART)[U] = static_cast<int32_t>(k);
    return U;
  }
  if ((k - U) <= 4u) return ResolveSmallColl512(k, U, needOutPairs, outInSorted);
  return DedupDstCollisionCold512(k, needOutPairs, outInSorted, pairsAlreadyInSsort);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t SortAndDedup512(
    uint32_t k, uint32_t nodes, uint32_t nodeShift, bool iota64Ready,
    bool knownAllUnique, bool needOutPairs, bool& outInSorted, bool& pairsAlreadyInSsort) {
  outInSorted = false;
  pairsAlreadyInSsort = false;
  uint32_t kPad64 = AlignUp(k, 64u);
  uint8_t reps64 = static_cast<uint8_t>(kPad64 >> 6);
  uint32_t nPadTarget = (k > 256u) ? 512u : ((k > 128u) ? 256u : ((k > 64u) ? 128u : ((k > 32u) ? 64u : 32u)));
  bool exact1Pass = (nodes <= KEY_MAX_NODE_1PASS);
  bool sameSrcOnly = false;
  if (!exact1Pass) {
    sameSrcOnly = CheckAllSameSrcUb(UbI32(S5_SRC), S5_NEWM, k, UbI32(S5_SRC)[0]);
    if (sameSrcOnly) exact1Pass = true;
  }
  bool useKey30 = (!exact1Pass) && (nodes <= KEY30_MAX_NODES);

  __ubuf__ int32_t* ioP = UbI32(S5_IOTA);
  if (!iota64Ready) {
    SeedIotaScalarsU64(ioP, S5_KEY - 4u, S5_INV - 4u, S5_SCR, S5_NEWM);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    GrowIotaOnly8To64(ioP);
    vector_dup(UbI32(S5_PONG), FLOAT_KEY_TOP, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  ResetMaskNorm();
  if (nodeShift > 0u || useKey30 || (exact1Pass && !sameSrcOnly)) {
    EncodeKeys512TwoStage(ioP, k, kPad64, nPadTarget, reps64, nodes, nodeShift, useKey30);
  } else {
    EncodeKeys512SingleSrc(ioP, sameSrcOnly ? S5_DST : S5_SRC, k, kPad64, nPadTarget, reps64);
  }
  uint32_t nPad = 0u;
  uint32_t sortedOff = HardwareSortPow2Small(S5_KEY, S5_IOTA, S5_PING, S5_PONG, k, nPad, true);
  return SortAndDedup512Deinterleave(
      k, sortedOff, nPad, reps64, exact1Pass, knownAllUnique, needOutPairs, outInSorted, pairsAlreadyInSsort);
}

}  // namespace edge_v5
