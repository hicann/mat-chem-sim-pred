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

#include "eic_s512_ub.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline bool ColdResolveUkKey30Coll512(uint32_t pack) {
  uint32_t n = pack & 0xFFFFu;
  bool useDesc = ((pack >> 16) & 1u) != 0u;
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(n));
  vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_AUXM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID1);
  WaitFlag<HardEvent::V_S>(EVENT_ID1);
  uint32_t nColl = static_cast<uint32_t>(get_rsvd_cnt());
  if (nColl == 0u) return false;
  __ubuf__ const int32_t* posArr = UbI32(S5_GSTART);
  __ubuf__ int32_t* ord = UbI32(S5_ORDER);
  __ubuf__ const int32_t* dstUb = UbI32(S5_DST);
  bool mod = false;
  uint32_t idx = 0u;
  while (idx < nColl) {
    uint32_t p0 = static_cast<uint32_t>(posArr[idx]);
    uint32_t endIdx = idx + 1u;
    while (endIdx < nColl && static_cast<uint32_t>(posArr[endIdx]) == p0 + (endIdx - idx)) ++endIdx;
    InsertSortOrdByDst(ord, dstUb, p0 - 1u, p0 + (endIdx - idx), useDesc, mod);
    idx = endIdx;
  }
  if (!mod) return false;
  SetFlag<HardEvent::S_V>(EVENT_ID0);
  WaitFlag<HardEvent::S_V>(EVENT_ID0);
  return true;
}

static __aicore__ __attribute__((always_inline)) inline void S512UkGatherAndStoreAttr(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, uint32_t k, uint32_t d, bool buildColMask) {
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  if (d > 0u) {
    if (d == 8u || d == 16u || d == 32u) {
      uint32_t kPad8 = AlignUp(k, 8u);
      if (k < kPad8) PadTailSmall(UbI32(S5_OFF0), k, kPad8, 0);
      WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
      VGatherBlocksSmall(UbU32(S5_AOUT), UbU32(S5_OFF0), S5_ATTRIN, k, d);
    } else {
      if (buildColMask) BuildCol8AndMask512(d);
      uint8_t brcbReps = static_cast<uint8_t>((k + 7u) >> 3);
      ResetMaskNorm();
      vbrcb(UbU32(S5_BCAST), UbU32(S5_OFF0), 1, 8, brcbReps);
      pipe_barrier(PIPE_V);
      vadd(UbI32(S5_BCAST), UbI32(S5_BCAST), UbI32(S5_COL8), brcbReps, 1, 1, 1, 8, 8, 0);
      pipe_barrier(PIPE_V);
      set_mask_count();
      set_vector_mask(0ULL, static_cast<uint64_t>(k << 3));
      vreducev2(UbU32(S5_GOFF), UbU32(S5_BCAST), UbU32(S5_DMASK), 1, 1, 0, 8, 0);
      ResetMaskNorm();
      pipe_barrier(PIPE_V);
      WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
      VGatherSmall(UbU32(S5_AOUT), UbU32(S5_GOFF), S5_ATTRIN, k * d);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32Small(outSrcGm, UbU8(S5_SSORT), k);
    StoreB32Small(outDstGm, UbU8(S5_DSORT), k);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    StoreB32Small(outAttrGm, UbU8(S5_AOUT), k * d);
    return;
  }
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32Small(outSrcGm, UbU8(S5_SSORT), k);
  StoreB32Small(outDstGm, UbU8(S5_DSORT), k);
}

static __aicore__ __attribute__((always_inline)) inline void S512UkPrepOrderGathers(
    uint32_t k, uint32_t d, uint8_t reps64) {
  vshl(UbI32(S5_PONG), UbI32(S5_ORDER), 2u, reps64, 1, 1, 8, 8);
  if (d > 0u) {
    uint32_t shiftD = (d == 4u) ? 4u : ((d == 8u) ? 5u : ((d == 16u) ? 6u : 7u));
    vshl(UbI32(S5_OFF0), UbI32(S5_ORDER), shiftD, reps64, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
  VGatherSmall(UbU32(S5_SSORT), UbU32(S5_PONG), S5_SRC, k);
  VGatherSmall(UbU32(S5_DSORT), UbU32(S5_PONG), S5_DST, k);
}

static __attribute__((noinline)) __aicore__ void ColdUkKey30AttrFallback(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, uint32_t k, uint32_t d) {
  ResetMaskNorm();
  if (ColdResolveUkKey30Coll512(k)) {
    S512UkPrepOrderGathers(k, d, static_cast<uint8_t>(AlignUp(k, 64u) >> 6));
  }
  S512UkGatherAndStoreAttr(outSrcGm, outDstGm, outAttrGm, k, d, true);
}

static __attribute__((noinline)) __aicore__ void ColdUkKey30InvFallback(
    GM_ADDR invGm, uint32_t k, uint32_t lo, uint32_t cnt) {
  ResetMaskNorm();
  if (ColdResolveUkKey30Coll512(k | (1u << 16))) {
    __ubuf__ const int32_t* ordUb = UbI32(S5_ORDER);
    __ubuf__ int32_t* dstInv = UbI32(0x18000u);
    for (uint32_t i = 0u; i < k; ++i) {
      uint32_t o = 0x7F7FFFFFu - static_cast<uint32_t>(ordUb[i]);
      if (o >= lo && o < lo + cnt) dstInv[o - lo] = static_cast<int32_t>(i);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
  }
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(0x18000u), cnt);
}

static __aicore__ __attribute__((always_inline)) inline void S512UkEmitPreSorted(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm,
    uint32_t cid, uint32_t k, uint32_t d, bool isAttr) {
  if (isAttr) {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32Small(outSrcGm, UbU8(S5_SRC), k);
    StoreB32Small(outDstGm, UbU8(S5_DST), k);
    if (d > 0u) {
      WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
      SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
      StoreB32Small(outAttrGm, UbU8(S5_ATTRIN), k * d);
    }
    return;
  }
  uint32_t lo = (cid - 1u) << 7;
  if (lo >= k) return;
  uint32_t cnt = (lo + 128u <= k) ? 128u : (k - lo);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(S5_IOTA + (lo << 2)), cnt);
}

template <bool EXACT_SHIFT>
static __aicore__ __attribute__((always_inline)) inline bool S512UkTryPreSorted(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm,
    uint32_t cid, uint32_t k, uint32_t d, uint8_t reps64, bool isAttr) {
  __ubuf__ const int32_t* sPre = UbI32(S5_SRC);
  uint32_t mid = k >> 1;
  bool maybeSorted = (sPre[0] <= sPre[1] && sPre[1] <= sPre[2] && sPre[mid - 1u] <= sPre[mid] &&
                      sPre[mid] <= sPre[mid + 1u] && sPre[k - 2u] <= sPre[k - 1u]);
  if (!maybeSorted) return false;
  if constexpr (EXACT_SHIFT) {
    vshl(UbI32(S5_PREV), UbI32(S5_IOTA), 2u, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(UbI32(S5_PREV), UbI32(S5_PREV), 28, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  vcmpv_lt(UbU8(S5_AUXM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  SetFlag<HardEvent::V_S>(EVENT_ID2);
  WaitFlag<HardEvent::V_S>(EVENT_ID2);
  __ubuf__ const uint64_t* a64 = UbU64(S5_AUXM);
  uint64_t allAsc = (a64[0] | 1ULL);
  uint32_t kFull = k >> 6, kTail = k & 63u;
  for (uint32_t w = 1u; w < kFull; ++w) allAsc &= a64[w];
  if (kTail != 0u) allAsc &= (a64[kFull] | ~((1ULL << kTail) - 1ULL));
  if (allAsc != ~0ULL) return false;
  S512UkEmitPreSorted(outSrcGm, outDstGm, outAttrGm, invGm, cid, k, d, isAttr);
  return true;
}

template <bool EXACT_SHIFT>
static __aicore__ __attribute__((always_inline)) inline void S512UkRunAttrCore(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, uint32_t k, uint32_t d, uint8_t reps64) {
  if constexpr (EXACT_SHIFT) {
    vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    S512UkPrepOrderGathers(k, d, reps64);
  } else {
    vreducev2(UbU32(S5_KEY), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 1, 8, 0);
    vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, reps64);
    pipe_barrier(PIPE_V);
    vcmpv_eq(UbU8(S5_AUXM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    S512UkPrepOrderGathers(k, d, reps64);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    if (MaskAnyBitSet(S5_AUXM, k)) {
      ColdUkKey30AttrFallback(outSrcGm, outDstGm, outAttrGm, k, d);
      return;
    }
  }
  S512UkGatherAndStoreAttr(outSrcGm, outDstGm, outAttrGm, k, d, false);
}

template <bool EXACT_SHIFT>
static __aicore__ __attribute__((always_inline)) inline void S512UkRunInvCore(
    GM_ADDR invGm, uint32_t sl, uint32_t k, uint8_t reps64) {
  constexpr uint32_t INV_KEY = 0x18000u, INV_VAL = 0x18400u, INV_PING = 0x18800u, INV_PONG = 0x19800u;
  uint32_t lo = sl << 7;
  if (lo >= k) return;
  if constexpr (EXACT_SHIFT) {
    vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
  } else {
    vreducev2(UbU32(S5_KEY), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 1, 8, 0);
    vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 2, 8, 0);
    pipe_barrier(PIPE_V);
    vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, reps64);
    pipe_barrier(PIPE_V);
    vcmpv_eq(UbU8(S5_AUXM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
  }
  int32_t targetBkt = static_cast<int32_t>((0x7F7FFFFFu >> 7) - sl);
  FilterInvSlice128(S5_ORDER, S5_IOTA, S5_SLTMP, S5_AUXM2, INV_KEY, INV_VAL, k, reps64, targetBkt);
  Sort128InvIntoKey(INV_KEY, INV_VAL, INV_PING, INV_PONG, S5_DUMMY);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  uint32_t cnt = (lo + 128u <= k) ? 128u : (k - lo);
  if constexpr (!EXACT_SHIFT) {
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    bool anyColl = MaskAnyBitSet(S5_AUXM, k);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    if (anyColl) {
      ColdUkKey30InvFallback(invGm, k, lo, cnt);
      return;
    }
  } else {
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  }
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(INV_KEY), cnt);
}

template <bool EXACT_SHIFT>
static __aicore__ __attribute__((always_inline)) inline void RunSmall512UkKernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, uint64_t meta) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
  uint32_t k = static_cast<uint32_t>(meta & 0x1FFFULL);
  uint32_t d = static_cast<uint32_t>((meta >> 13) & 0x3FFULL);
  uint32_t nodeShift = static_cast<uint32_t>((meta >> 36) & 0x1FULL);
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  bool isAttr = (cid == 0u), useDesc = !isAttr;
  constexpr uint32_t INV_KEY = 0x18000u;

  LoadB32Fast512(UbU8(S5_SRC), srcGm, k);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID2);
  LoadB32Fast512(UbU8(S5_DST), dstGm, k);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (isAttr && d > 0u) {
    LoadB32Fast512(UbU8(S5_ATTRIN), attrGm, k * d);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
  }
  SeedIotaDescPrev16(UbI32(S5_IOTA), UbI32(S5_SLTMP), UbI32(S5_PREV), useDesc, !EXACT_SHIFT,
                     S5_KEY - 4u, S5_INV - 4u, S5_SCR, S5_NEWM);
  GrowIotaDescPrev16To512(UbI32(S5_IOTA), UbI32(S5_SLTMP), UbI32(S5_PREV), S5_PONG, reps64,
                          useDesc, !EXACT_SHIFT, INV_KEY, useDesc ? 2u : 0u);
  if (isAttr && d > 0u && d < 8u) BuildCol8AndMask512(d);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  KeyEncodePadTailFixed<EXACT_SHIFT>(S5_SRC, S5_DST, S5_KEY, S5_PONG, S5_GSTART, k, nodeShift, 8u, reps64);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID2);
  if (S512UkTryPreSorted<EXACT_SHIFT>(outSrcGm, outDstGm, outAttrGm, invGm, cid, k, d, reps64, isAttr)) return;

  Sort512IntoPing(S5_KEY, useDesc ? S5_SLTMP : S5_IOTA, S5_PING, S5_PONG);
  if (isAttr) {
    S512UkRunAttrCore<EXACT_SHIFT>(outSrcGm, outDstGm, outAttrGm, k, d, reps64);
    return;
  }
  S512UkRunInvCore<EXACT_SHIFT>(invGm, cid - 1u, k, reps64);
}

}  // namespace edge_v5
