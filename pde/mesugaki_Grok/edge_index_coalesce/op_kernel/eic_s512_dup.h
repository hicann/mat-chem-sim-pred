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

static __aicore__ __attribute__((always_inline)) inline void S512BuildNewMaskFromKey(
    uint8_t reps64) {
  ResetMaskNorm();
  vshl(UbI32(S5_PREV), UbI32(S5_IOTA), 2u, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(UbI32(S5_PREV), UbI32(S5_PREV), 28, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  vcmpv_ne(UbU8(S5_NEWM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void S512Dup2ColdAttrCore0(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, uint32_t k, uint32_t d) {
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(S5_KEY), UbU32(S5_ORDER), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t Ureal = static_cast<uint32_t>(get_rsvd_cnt());
  uint8_t uReps64 = static_cast<uint8_t>(AlignUp(Ureal, 64u) >> 6);
  uint32_t shiftD = (d == 8u) ? 5u : ((d == 16u) ? 6u : 7u);
  uint32_t uPad8 = AlignUp(Ureal, 8u);
  vshl(UbI32(S5_PONG), UbI32(S5_KEY), 2u, uReps64, 1, 1, 8, 8);
  vshl(UbI32(S5_OFF0), UbI32(S5_KEY), shiftD, uReps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  VGatherSmall(UbU32(S5_SSORT), UbU32(S5_PONG), S5_SRC, Ureal);
  VGatherSmall(UbU32(S5_DSORT), UbU32(S5_PONG), S5_DST, Ureal);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  if (Ureal < uPad8) PadTailSmall(UbI32(S5_OFF0), Ureal, uPad8, 0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
  VGatherBlocksSmall(UbU32(S5_AOUT), UbU32(S5_OFF0), S5_ATTRIN, Ureal, d);
  pipe_barrier(PIPE_V);
  S512AccumMaskDupsVec(k, d);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32Small(outSrcGm, UbU8(S5_SSORT), Ureal);
  StoreB32Small(outDstGm, UbU8(S5_DSORT), Ureal);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
  StoreB32Small(outAttrGm, UbU8(S5_AOUT), Ureal * d);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
}

static __attribute__((noinline)) __aicore__ void ColdSmall512Dup2Fallback(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm,
    uint32_t cid, uint32_t nAttr, uint32_t k, uint32_t d) {
  if (cid >= nAttr + 4u || (cid > 0u && cid < nAttr)) return;
  S512BuildNewMaskFromKey(static_cast<uint8_t>(AlignUp(k, 64u) >> 6));
  if (cid == 0u) {
    S512Dup2ColdAttrCore0(outSrcGm, outDstGm, outAttrGm, k, d);
    return;
  }
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t lo = (cid - nAttr) << 7;
  if (lo >= k) return;
  uint32_t cnt = (lo + 128u <= k) ? 128u : (k - lo);
  __ubuf__ const uint64_t* m64 = UbU64(S5_NEWM);
  __ubuf__ const int32_t* ord = UbI32(S5_ORDER);
  __ubuf__ int32_t* dstInv = UbI32(0x18800u);
  int32_t r = -1;
  for (uint32_t i = 0u; i < k; ++i) {
    r += static_cast<int32_t>((m64[i >> 6] >> (i & 63u)) & 1ULL);
    uint32_t o = 0x7F7FFFFFu - static_cast<uint32_t>(ord[i]);
    if (o >= lo && o < lo + cnt) dstInv[o - lo] = r;
  }
  SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(0x18800u), cnt);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void S512LoadSortCommon(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm, uint32_t k, uint32_t d,
    uint32_t nodeShift, uint8_t reps64, bool isAttr, bool doPrev) {
  constexpr uint32_t INV_KEY = 0x18000u;
  bool useDesc = !isAttr;
  LoadB32Fast512(UbU8(S5_SRC), srcGm, k);
  LoadB32Fast512(UbU8(S5_DST), dstGm, k);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (isAttr) {
    LoadB32Fast512(UbU8(S5_ATTRIN), attrGm, k * d);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
  }
  SeedIotaDescPrev16(UbI32(S5_IOTA), UbI32(S5_SLTMP), UbI32(S5_PREV), useDesc, doPrev,
                     S5_KEY - 4u, S5_INV - 4u, S5_SCR, S5_NEWM);
  GrowIotaDescPrev16To512(UbI32(S5_IOTA), UbI32(S5_SLTMP), UbI32(S5_PREV), S5_PONG, reps64,
                          useDesc, doPrev, INV_KEY, useDesc ? 2u : 0u);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  KeyEncodePadTailFixed<true>(S5_SRC, S5_DST, S5_KEY, S5_PONG, S5_GSTART, k, nodeShift, 8u, reps64);
  Sort512IntoPing(S5_KEY, useDesc ? S5_SLTMP : S5_IOTA, S5_PING, S5_PONG);
  vreducev2(UbU32(S5_KEY), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 1, 8, 0);
  vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void S512Dup2RunAttr(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm,
    uint32_t cid, uint32_t k, uint32_t U, uint32_t d, uint8_t reps32, uint8_t uReps64) {
  uint32_t shiftD = (d == 8u) ? 5u : ((d == 16u) ? 6u : 7u);
  uint32_t aPad8 = AlignUp(U, 8u);
  vreducev2(UbU32(S5_OFF0), UbU32(S5_ORDER), UbU32(S5_DUMMY), reps32, 1, 1, 8, 0);
  vreducev2(UbU32(S5_OFF1), UbU32(S5_ORDER), UbU32(S5_DUMMY), reps32, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  vshl(UbI32(S5_PONG), UbI32(S5_OFF0), 2u, uReps64, 1, 1, 8, 8);
  vshl(UbI32(S5_OFF0), UbI32(S5_OFF0), shiftD, uReps64, 1, 1, 8, 8);
  vshl(UbI32(S5_OFF1), UbI32(S5_OFF1), shiftD, uReps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  VGatherSmall(UbU32(S5_SSORT), UbU32(S5_PONG), S5_SRC, U);
  VGatherSmall(UbU32(S5_DSORT), UbU32(S5_PONG), S5_DST, U);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  if (!MaskAllBitsSet(S5_AUXM, U)) {
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    ColdSmall512Dup2Fallback(outSrcGm, outDstGm, outAttrGm, invGm, cid, 1u, k, d);
    return;
  }
  if (U < aPad8) {
    PadTailSmall(UbI32(S5_OFF0), U, aPad8, 0);
    PadTailSmall(UbI32(S5_OFF1), U, aPad8, 0);
  }
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
  VGatherBlocksSmall(UbU32(S5_AOUT), UbU32(S5_OFF0), S5_ATTRIN, U, d);
  VGatherBlocksSmall(UbU32(S5_ATMP), UbU32(S5_OFF1), S5_ATTRIN, U, d);
  pipe_barrier(PIPE_V);
  VAddF32(UbF32(S5_AOUT), UbF32(S5_AOUT), UbF32(S5_ATMP), U * d);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32Small(outSrcGm, UbU8(S5_SSORT), U);
  StoreB32Small(outDstGm, UbU8(S5_DSORT), U);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
  StoreB32Small(outAttrGm, UbU8(S5_AOUT), U * d);
}

static __aicore__ __attribute__((always_inline)) inline void RunSmall512Dup2Kernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, uint64_t meta) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
  uint32_t k = static_cast<uint32_t>(meta & 0x1FFFULL);
  uint32_t d = static_cast<uint32_t>((meta >> 13) & 0x3FFULL);
  uint32_t U = k >> 1, nodeShift = static_cast<uint32_t>((meta >> 36) & 0x1FULL);
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  bool isAttr = (cid == 0u);
  constexpr uint32_t INV_KEY = 0x18000u, INV_VAL = 0x18400u, INV_PING = 0x18800u, INV_PONG = 0x19800u;

  S512LoadSortCommon(srcGm, dstGm, attrGm, k, d, nodeShift, reps64, isAttr, false);
  uint8_t reps32 = static_cast<uint8_t>(AlignUp(U, 32u) >> 5);
  uint8_t uReps64 = static_cast<uint8_t>(AlignUp(U, 64u) >> 6);
  vreducev2(UbU32(S5_GSTART), UbU32(S5_KEY), UbU32(S5_DUMMY), reps32, 1, 1, 8, 0);
  vreducev2(UbU32(S5_SLTMP), UbU32(S5_KEY), UbU32(S5_DUMMY), reps32, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  vcmpv_eq(UbU8(S5_AUXM), UbF32(S5_GSTART), UbF32(S5_SLTMP), uReps64, 1, 1, 1, 8, 8, 8);
  SetFlag<HardEvent::V_S>(EVENT_ID0);

  if (isAttr) {
    S512Dup2RunAttr(outSrcGm, outDstGm, outAttrGm, invGm, cid, k, U, d, reps32, uReps64);
    return;
  }
  uint32_t sl = cid - 1u, lo = sl << 7;
  if (lo >= k) { WaitFlag<HardEvent::V_S>(EVENT_ID0); return; }
  uint32_t cnt = (lo + 128u <= k) ? 128u : (k - lo);
  int32_t tbPre = static_cast<int32_t>((0x7F7FFFFFu >> 7) - sl);
  FilterInvSlice128(S5_ORDER, S5_IOTA, S5_SLTMP, S5_AUXM2, INV_KEY, INV_VAL, k, reps64, tbPre);
  vshr(UbI32(INV_VAL), UbI32(INV_VAL), 1, 2, 1, 1, 8, 8, false);
  pipe_barrier(PIPE_V);
  Sort128InvIntoKey(INV_KEY, INV_VAL, INV_PING, INV_PONG, S5_DUMMY);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  bool allEq = MaskAllBitsSet(S5_AUXM, U);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  if (!allEq) {
    ColdSmall512Dup2Fallback(outSrcGm, outDstGm, outAttrGm, invGm, cid, 1u, k, d);
    return;
  }
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(INV_KEY), cnt);
}

static __aicore__ __attribute__((always_inline)) inline void S512FewDupAccumAndStore(
    GM_ADDR outAttrGm, uint32_t k, uint32_t U, uint32_t d) {
  uint32_t nDups = k - U;
  __ubuf__ const int32_t* dpos = UbI32(S5_GSTART);
  __ubuf__ const int32_t* dord = UbI32(S5_SLTMP);
  __ubuf__ float* aIn = UbF32(S5_ATTRIN);
  __ubuf__ float* aOut = UbF32(S5_AOUT);
  uint64_t dMask = (d == 32u) ? 0xFFFFFFFFULL : ((1ULL << d) - 1ULL);
  uint32_t prevU = 0xFFFFFFFFu;
  set_mask_norm();
  set_vector_mask(0ULL, dMask);
  for (uint32_t j = 0u; j < nDups; ++j) {
    uint32_t u = static_cast<uint32_t>(dpos[j]) - 1u - j;
    if (u == prevU) pipe_barrier(PIPE_V);
    vadd(aOut + u * d, aOut + u * d, aIn + static_cast<uint32_t>(dord[j]) * d, 1, 1, 1, 1, 8, 8, 8);
    prevU = u;
  }
  ResetMaskNorm();
  if (U > 0u) {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    StoreB32Small(outAttrGm, UbU8(S5_AOUT), U * d);
  }
}

static __aicore__ __attribute__((always_inline)) inline void S512FewDupRunAttr(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, uint32_t k, uint32_t d, uint8_t reps64) {
  vector_dup(UbI32(S5_KEY), 0, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_AUXM2), 1, 1, 0, 8, 0);
  vreducev2(UbU32(S5_SLTMP), UbU32(S5_ORDER), UbU32(S5_AUXM2), 1, 1, 0, 8, 0);
  vreducev2(UbU32(S5_KEY), UbU32(S5_ORDER), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  pipe_barrier(PIPE_V);
  uint32_t shiftD = (d == 8u) ? 5u : ((d == 16u) ? 6u : 7u);
  vshl(UbI32(S5_PONG), UbI32(S5_KEY), 2u, reps64, 1, 1, 8, 8);
  vshl(UbI32(S5_OFF0), UbI32(S5_KEY), shiftD, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  VGatherSmall(UbU32(S5_SSORT), UbU32(S5_PONG), S5_SRC, k);
  VGatherSmall(UbU32(S5_DSORT), UbU32(S5_PONG), S5_DST, k);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  pipe_barrier(PIPE_V);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t U = static_cast<uint32_t>(get_rsvd_cnt());
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
  if (U > 0u) {
    VGatherBlocksSmall(UbU32(S5_AOUT), UbU32(S5_OFF0), S5_ATTRIN, U, d);
    pipe_barrier(PIPE_V);
  }
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32Small(outSrcGm, UbU8(S5_SSORT), U);
  StoreB32Small(outDstGm, UbU8(S5_DSORT), U);
  S512FewDupAccumAndStore(outAttrGm, k, U, d);
}

static __aicore__ __attribute__((always_inline)) inline void RunSmall512FewDupKernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, uint64_t meta) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
  uint32_t k = static_cast<uint32_t>(meta & 0x1FFFULL);
  uint32_t d = static_cast<uint32_t>((meta >> 13) & 0x3FFULL);
  uint32_t nodeShift = static_cast<uint32_t>((meta >> 36) & 0x1FULL);
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  bool isAttr = (cid == 0u);
  constexpr uint32_t INV_KEY = 0x18000u, INV_VAL = 0x18400u, INV_PING = 0x18800u, INV_PONG = 0x19800u;

  S512LoadSortCommon(srcGm, dstGm, attrGm, k, d, nodeShift, reps64, isAttr, true);
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  if (isAttr) vcmpv_ne(UbU8(S5_NEWM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  vcmpv_eq(UbU8(S5_AUXM2), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  if (isAttr) {
    S512FewDupRunAttr(outSrcGm, outDstGm, outAttrGm, k, d, reps64);
    return;
  }
  uint32_t outU = static_cast<uint32_t>((meta >> 23) & 0x1FFFULL);
  uint32_t sl = cid - 1u, lo = sl << 7;
  if (lo >= k) return;
  uint32_t cnt = (lo + 128u <= k) ? 128u : (k - lo);
  uint32_t targetBkt = (0x7F7FFFFFu >> 7) - sl;
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_AUXM2), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  FilterInvSlice128(S5_ORDER, S5_IOTA, S5_SLTMP, S5_AUXM, INV_KEY, INV_VAL,
                    k, reps64, static_cast<int32_t>(targetBkt));
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  ApplyFewDupRankAdjust128(INV_VAL, S5_GSTART, k - outU, false);
  Sort128InvIntoKey(INV_KEY, INV_VAL, INV_PING, INV_PONG, S5_DUMMY);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(INV_KEY), cnt);
}

}  // namespace edge_v5
