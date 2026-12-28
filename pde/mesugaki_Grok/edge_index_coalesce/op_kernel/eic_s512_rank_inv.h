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
#include "eic_s512_sort.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void ComputeRankPipeV512Inline(
    uint32_t k, bool doSliceFilter, uint32_t sliceShift, uint32_t sliceId) {
  constexpr RankPipeLayout L512{
      0x00000u, 0x00020u, 0x00A20u, 0x01400u, 0x01420u, 0x01600u, 0x01620u, 0x01800u,
      0x01A00u, 0x01C00u, S5_SCR, S5_INV, S5_PREV, S5_SLTMP, S5_ORDER, S5_AUXM};
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  RankPipeInitAndStep1(L512, reps64, doSliceFilter, sliceShift, sliceId);
  RankPipeSteps24816(L512, reps64);
  RankPipeStep32AndFinish(L512, reps64, false);
}

__attribute__((noinline)) __aicore__ inline void ComputeRankPipeV512(
    uint32_t k, bool doSliceFilter, uint32_t sliceShift, uint32_t sliceId) {
  ComputeRankPipeV512Inline(k, doSliceFilter, sliceShift, sliceId);
}

static __aicore__ __attribute__((always_inline)) inline void EmitMetaOnly512(
    uint32_t U, bool allUnique, bool pairsReady, bool waitDone, GM_ADDR outSrcGm, GM_ADDR outDstGm) {
  if (!pairsReady) {
    uint8_t uReps64 = static_cast<uint8_t>(AlignUp(U, 64u) >> 6);
    uint32_t idxOff = allUnique ? S5_ORDER : S5_KEY;
    ResetMaskNorm();
    vshl(UbI32(S5_PONG), UbI32(idxOff), 2u, uReps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VGatherSmall(UbU32(S5_SSORT), UbU32(S5_PONG), S5_SRC, U);
    VGatherSmall(UbU32(S5_DSORT), UbU32(S5_PONG), S5_DST, U);
  }
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32Small(outSrcGm, UbU8(S5_SSORT), U);
  StoreB32Small(outDstGm, UbU8(S5_DSORT), U);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  if (waitDone) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void EmitIntervalVAdds(
    __ubuf__ int32_t* invP, __ubuf__ int32_t* ioP,
    uint32_t lo, uint32_t hi, int32_t delta, uint32_t& prevBHi) {
  uint32_t bLo = lo >> 6, bHi = (hi - 1u) >> 6;
  if (bLo == prevBHi) pipe_barrier(PIPE_V);
  if (bLo == bHi) {
    uint32_t sBit = lo & 63u, eBit = (hi - 1u) & 63u;
    uint64_t hiM = (eBit == 63u) ? ~0ULL : ((1ULL << (eBit + 1u)) - 1ULL);
    uint64_t loM = (1ULL << sBit) - 1ULL;
    set_vector_mask(0ULL, hiM & ~loM);
    vadds(invP + (bLo << 6), ioP + (bLo << 6), delta, 1, 1, 1, 8, 8);
  } else {
    uint32_t sBit = lo & 63u, curB = bLo;
    if (sBit != 0u) {
      set_vector_mask(0ULL, ~((1ULL << sBit) - 1ULL));
      vadds(invP + (curB << 6), ioP + (curB << 6), delta, 1, 1, 1, 8, 8);
      ++curB;
    }
    uint32_t eBit = (hi - 1u) & 63u;
    uint32_t fullEnd = (eBit == 63u) ? (bHi + 1u) : bHi;
    if (fullEnd > curB) {
      set_vector_mask(~0ULL, ~0ULL);
      vadds(invP + (curB << 6), ioP + (curB << 6), delta, static_cast<uint8_t>(fullEnd - curB), 1, 1, 8, 8);
    }
    if (eBit != 63u) {
      set_vector_mask(0ULL, (1ULL << (eBit + 1u)) - 1ULL);
      vadds(invP + (bHi << 6), ioP + (bHi << 6), delta, 1, 1, 1, 8, 8);
    }
  }
  prevBHi = bHi;
}

static __aicore__ __attribute__((always_inline)) inline void ComputeRankFewDups(
    uint32_t k, uint32_t offNewm, uint32_t offIota, uint32_t offInv) {
  __ubuf__ const uint64_t* m64 = UbU64(offNewm);
  __ubuf__ int32_t* ioP = UbI32(offIota);
  __ubuf__ int32_t* invP = UbI32(offInv);
  uint32_t nW = (k + 63u) >> 6, tailBits = k & 63u;
  uint64_t lastMask = (tailBits == 0u) ? ~0ULL : ((1ULL << tailBits) - 1ULL);
  uint32_t lo = 0u, w = 0u, prevBHi = 0xFFFFFFFFu;
  int32_t delta = 0;
  uint64_t dupBits = 0ULL;
  set_mask_norm();
  while (lo < k) {
    while (dupBits == 0ULL && w < nW) {
      dupBits = ~m64[w];
      if (w + 1u == nW) dupBits &= lastMask;
      ++w;
    }
    uint32_t hi = k;
    bool isDup = (dupBits != 0ULL);
    if (isDup) {
      hi = ((w - 1u) << 6) + Ctz64Fast(dupBits);
      dupBits &= dupBits - 1ULL;
    }
    if (hi > lo) {
      EmitIntervalVAdds(invP, ioP, lo, hi, delta, prevBHi);
      lo = hi;
    }
    if (isDup) --delta;
  }
  ResetMaskNorm();
}

__attribute__((noinline)) __aicore__ inline void EmitInvSingleSlice512(
    uint32_t k, uint32_t U, bool allUnique, bool allDup2, GM_ADDR invGm) {
  ResetMaskNorm();
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  constexpr uint32_t INV_PING = 0x18800u, INV_PONG = 0x19800u;
  uint32_t rankOff = S5_IOTA;
  if (allDup2) {
    vshr(UbI32(S5_INV), UbI32(S5_IOTA), 1, reps64, 1, 1, 8, 8, false);
    rankOff = S5_INV;
  } else if (!allUnique) {
    if ((k - U) <= 4u) {
      ComputeRankFewDups(k, S5_NEWM, S5_IOTA, S5_INV);
      pipe_barrier(PIPE_V);
    } else {
      ComputeRankPipeV512(k, false, 0u, 0u);
    }
    rankOff = S5_INV;
  }
  ResetMaskNorm();
  vector_dup(UbI32(0x00000u), FLOAT_KEY_TOP, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsub(UbI32(S5_KEY), UbI32(0x00000u), UbI32(S5_ORDER), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  uint32_t nPad = 0u;
  uint32_t sortedOff = HardwareSortPow2Small(S5_KEY, rankOff, INV_PING, INV_PONG, k, nPad);
  ResetMaskNorm();
  vreducev2(UbU32(S5_KEY), UbU32(sortedOff), UbU32(S5_DUMMY), static_cast<uint8_t>(nPad >> 5), 1, 2, 8, 0);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32Small(invGm, UbU8(S5_KEY), k);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t PrepInvSliceRank512(
    uint32_t k, uint32_t U, bool allUnique, bool allDup2,
    uint32_t sliceShift, uint32_t sliceId, uint8_t reps64, uint8_t cReps64) {
  if (allUnique || allDup2) {
    ResetMaskNorm();
    vshr(UbI32(S5_SLTMP), UbI32(S5_ORDER), static_cast<int32_t>(sliceShift), reps64, 1, 1, 8, 8, false);
    if (allDup2) vshr(UbI32(S5_INV), UbI32(S5_IOTA), 1, reps64, 1, 1, 8, 8, false);
    vector_dup(UbI32(0x00000u), FLOAT_KEY_TOP, cReps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(UbU8(S5_AUXM), UbI32(S5_SLTMP), static_cast<int32_t>(sliceId), reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    return allDup2 ? S5_INV : S5_IOTA;
  }
  if ((k - U) <= 4u) {
    ResetMaskNorm();
    vshr(UbI32(S5_SLTMP), UbI32(S5_ORDER), static_cast<int32_t>(sliceShift), reps64, 1, 1, 8, 8, false);
    vector_dup(UbI32(0x00000u), FLOAT_KEY_TOP, cReps64, 1, 1, 8, 8);
    ComputeRankFewDups(k, S5_NEWM, S5_IOTA, S5_INV);
    pipe_barrier(PIPE_V);
    vcmpvs_eq(UbU8(S5_AUXM), UbI32(S5_SLTMP), static_cast<int32_t>(sliceId), reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    return S5_INV;
  }
  ComputeRankPipeV512(k, true, sliceShift, sliceId);
  ResetMaskNorm();
  vector_dup(UbI32(0x00000u), FLOAT_KEY_TOP, cReps64, 1, 1, 8, 8);
  return S5_INV;
}

static __aicore__ __attribute__((always_inline)) inline void EmitInvPipeV512(
    uint32_t k, uint32_t U, bool allUnique, bool allDup2,
    uint32_t sliceId, uint32_t numSlices, GM_ADDR invGm) {
  if (numSlices == 1u) {
    EmitInvSingleSlice512(k, U, allUnique, allDup2, invGm);
    return;
  }
  uint32_t sliceShift = (numSlices == 2u) ? 8u : 7u;
  uint32_t sliceSpan = 1u << sliceShift;
  uint32_t lo = sliceId << sliceShift;
  if (lo >= k) return;
  uint32_t cnt = ((lo + sliceSpan) < k ? (lo + sliceSpan) : k) - lo;
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  uint8_t cReps64 = static_cast<uint8_t>(AlignUp(cnt, 64u) >> 6);
  constexpr uint32_t INV_PING = 0x18800u, INV_PONG = 0x19800u;

  uint32_t rankOff = PrepInvSliceRank512(k, U, allUnique, allDup2, sliceShift, sliceId, reps64, cReps64);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(0x00A00u), UbU32(S5_ORDER), UbU32(S5_AUXM), 1, 1, 0, 8, 0);
  vreducev2(UbU32(0x01400u), UbU32(rankOff), UbU32(S5_AUXM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
  vsub(UbI32(0x00A00u), UbI32(0x00000u), UbI32(0x00A00u), cReps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  uint32_t nPad = 0u;
  uint32_t sortedOff = HardwareSortPow2Small(0x00A00u, 0x01400u, INV_PING, INV_PONG, cnt, nPad);
  ResetMaskNorm();
  vreducev2(UbU32(0x00A00u), UbU32(sortedOff), UbU32(S5_DUMMY), static_cast<uint8_t>(nPad >> 5), 1, 2, 8, 0);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(0x00A00u), cnt);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void S512RankPipeFilterInv128(
    uint32_t k, uint32_t targetBkt, uint32_t invKeyOff, uint32_t invValOff) {
  ComputeRankPipeV512Inline(k, true, 7u, targetBkt);
  ResetMaskNorm();
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(invKeyOff), UbU32(S5_ORDER), UbU32(S5_AUXM), 1, 1, 0, 8, 0);
  vreducev2(UbU32(invValOff), UbU32(S5_INV), UbU32(S5_AUXM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void S512SortAndStoreInv128(
    GM_ADDR invGm, uint32_t lo, uint32_t cnt,
    uint32_t invKeyOff, uint32_t invValOff, uint32_t invPingOff, uint32_t invPongOff) {
  Sort128InvIntoKey(invKeyOff, invValOff, invPingOff, invPongOff, S5_DUMMY);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(invKeyOff), cnt);
}

}  // namespace edge_v5
