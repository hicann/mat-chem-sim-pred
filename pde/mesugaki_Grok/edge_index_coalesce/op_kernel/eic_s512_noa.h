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

#include "eic_s512_rank_inv.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void S512NoaPreSortedInv(
    GM_ADDR invGm, uint32_t cid, uint32_t k, uint32_t outU, uint8_t reps64) {
  constexpr uint32_t INV_VAL = 0x18400u;
  uint32_t lo = (cid - 1u) << 7;
  if (lo >= k) return;
  uint32_t cnt = (lo + 128u <= k) ? 128u : (k - lo);
  uint32_t nDups = k - outU;
  if (nDups <= 24u) {
    vcmpv_eq(UbU8(S5_AUXM2), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(k));
    vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_AUXM2), 1, 1, 0, 8, 0);
    ResetMaskNorm();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    vadds(UbI32(INV_VAL), UbI32(S5_IOTA) + lo, 0, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    if (nDups > 0u) {
      constexpr uint32_t FD_T0 = 0x08000u, FD_ACC = 0x08800u;
      vector_dup(UbI32(FD_ACC), static_cast<int32_t>(nDups), 2, 1, 1, 8, 8);
      __ubuf__ const int32_t* dp = UbI32(S5_GSTART);
      for (uint32_t j = 0u; j < nDups; ++j) {
        vadds(UbI32(FD_T0), UbI32(INV_VAL), -dp[j], 2, 1, 1, 8, 8);
        pipe_barrier(PIPE_V);
        vshr(UbI32(FD_T0), UbI32(FD_T0), 31, 2, 1, 1, 8, 8, false);
        pipe_barrier(PIPE_V);
        vadd(UbI32(FD_ACC), UbI32(FD_ACC), UbI32(FD_T0), 2, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      }
      vsub(UbI32(INV_VAL), UbI32(INV_VAL), UbI32(FD_ACC), 2, 1, 1, 1, 8, 8, 8);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(INV_VAL), cnt);
    return;
  }
  vcmpv_ne(UbU8(S5_NEWM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  ComputeRankPipeV512Inline(k, false, 0u, 0u);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(S5_INV + (lo << 2)), cnt);
}

static __aicore__ __attribute__((always_inline)) inline bool S512NoaTryPreSorted(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR invGm,
    uint32_t cid, uint32_t k, uint32_t outU, uint8_t reps64) {
  __ubuf__ const int32_t* sPre = UbI32(S5_SRC);
  uint32_t mid = k >> 1;
  bool maybeSorted = (sPre[0] <= sPre[1] && sPre[1] <= sPre[2] && sPre[mid - 1u] <= sPre[mid] &&
                      sPre[mid] <= sPre[mid + 1u] && sPre[k - 2u] <= sPre[k - 1u]);
  if (!maybeSorted) return false;
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  vcmpv_lt(UbU8(S5_AUXM), UbF32(S5_GSTART), UbF32(S5_KEY), reps64, 1, 1, 1, 8, 8, 8);
  SetFlag<HardEvent::V_S>(EVENT_ID2);
  WaitFlag<HardEvent::V_S>(EVENT_ID2);
  __ubuf__ const uint64_t* d64 = UbU64(S5_AUXM);
  uint64_t anyDesc = (d64[0] & ~1ULL);
  uint32_t kFull = k >> 6, kTail = k & 63u;
  for (uint32_t w = 1u; w < kFull; ++w) anyDesc |= d64[w];
  if (kTail != 0u) anyDesc |= (d64[kFull] & ((1ULL << kTail) - 1ULL));
  if (anyDesc != 0ULL) return false;
  if (cid == 0u) {
    vcmpv_ne(UbU8(S5_NEWM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(k));
    vreducev2(UbU32(S5_SSORT), UbU32(S5_SRC), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
    vreducev2(UbU32(S5_DSORT), UbU32(S5_DST), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
    ResetMaskNorm();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    uint32_t Umeta = static_cast<uint32_t>(get_rsvd_cnt());
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32Small(outSrcGm, UbU8(S5_SSORT), Umeta);
    StoreB32Small(outDstGm, UbU8(S5_DSORT), Umeta);
    return true;
  }
  S512NoaPreSortedInv(invGm, cid, k, outU, reps64);
  return true;
}

static __aicore__ __attribute__((always_inline)) inline void S512NoaEmitMetaCore0(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, uint32_t k, uint8_t reps64) {
  vector_dup(UbI32(S5_KEY), 0, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(S5_KEY), UbU32(S5_ORDER), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  pipe_barrier(PIPE_V);
  vshl(UbI32(S5_PONG), UbI32(S5_KEY), 2u, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  VGatherSmall(UbU32(S5_SSORT), UbU32(S5_PONG), S5_SRC, k);
  VGatherSmall(UbU32(S5_DSORT), UbU32(S5_PONG), S5_DST, k);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t Umeta = static_cast<uint32_t>(get_rsvd_cnt());
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32Small(outSrcGm, UbU8(S5_SSORT), Umeta);
  StoreB32Small(outDstGm, UbU8(S5_DSORT), Umeta);
}

static __aicore__ __attribute__((always_inline)) inline void S512NoaEmitInvCore(
    GM_ADDR invGm, uint32_t sl, uint32_t k, uint32_t outU, uint8_t reps64) {
  constexpr uint32_t INV_KEY = 0x18000u, INV_VAL = 0x18400u, INV_PING = 0x18800u, INV_PONG = 0x19800u;
  uint32_t lo = sl << 7;
  if (lo >= k) return;
  uint32_t cnt = (lo + 128u <= k) ? 128u : (k - lo);
  uint32_t targetBkt = (0x7F7FFFFFu >> 7) - sl;
  if ((k - outU) <= 24u) {
    set_mask_count();
    set_vector_mask(0ULL, static_cast<uint64_t>(k));
    vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_AUXM2), 1, 1, 0, 8, 0);
    ResetMaskNorm();
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    FilterInvSlice128(S5_ORDER, S5_IOTA, S5_SLTMP, S5_AUXM, INV_KEY, INV_VAL,
                      k, reps64, static_cast<int32_t>(targetBkt));
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    ApplyFewDupRankAdjust128(INV_VAL, S5_GSTART, k - outU, true);
  } else {
    S512RankPipeFilterInv128(k, targetBkt, INV_KEY, INV_VAL);
  }
  S512SortAndStoreInv128(invGm, lo, cnt, INV_KEY, INV_VAL, INV_PING, INV_PONG);
}

static __aicore__ __attribute__((always_inline)) inline void RunSmall512NoaKernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR invGm, uint64_t meta) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
  uint32_t k = static_cast<uint32_t>(meta & 0x1FFFULL);
  uint32_t outU = static_cast<uint32_t>((meta >> 23) & 0x1FFFULL);
  uint32_t nodeShift = static_cast<uint32_t>((meta >> 36) & 0x1FULL);
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  bool useDesc = (cid != 0u);
  constexpr uint32_t INV_KEY = 0x18000u;

  LoadB32Fast512(UbU8(S5_SRC), srcGm, k);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
  LoadB32Fast512(UbU8(S5_DST), dstGm, k);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  SeedIotaDescPrev16(UbI32(S5_IOTA), UbI32(S5_SLTMP), UbI32(S5_PREV), useDesc, true,
                     S5_KEY - 4u, S5_INV - 4u, S5_SCR, S5_NEWM);
  GrowIotaDescPrev16To512(UbI32(S5_IOTA), UbI32(S5_SLTMP), UbI32(S5_PREV), S5_PONG, reps64,
                          useDesc, true, INV_KEY, useDesc ? 2u : 0u);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  KeyEncodePadTailFixed<true>(S5_SRC, S5_DST, S5_KEY, S5_PONG, S5_GSTART, k, nodeShift, 8u, reps64);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
  if (S512NoaTryPreSorted(outSrcGm, outDstGm, invGm, cid, k, outU, reps64)) return;

  Sort512IntoPing(S5_KEY, useDesc ? S5_SLTMP : S5_IOTA, S5_PING, S5_PONG);
  vreducev2(UbU32(S5_KEY), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 1, 8, 0);
  vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  if (cid == 0u || (k - outU) > 24u) {
    vcmpv_ne(UbU8(S5_NEWM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  }
  if (cid != 0u && (k - outU) <= 24u) {
    vcmpv_eq(UbU8(S5_AUXM2), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  }
  pipe_barrier(PIPE_V);
  if (cid == 0u) {
    S512NoaEmitMetaCore0(outSrcGm, outDstGm, k, reps64);
    return;
  }
  S512NoaEmitInvCore(invGm, cid - 1u, k, outU, reps64);
}

}  // namespace edge_v5
