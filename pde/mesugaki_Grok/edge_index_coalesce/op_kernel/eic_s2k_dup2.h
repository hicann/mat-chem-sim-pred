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

#include "eic_s2k_mc.h"

namespace edge_v5 {

static __attribute__((noinline)) __aicore__ void ColdSmall2kDup2InvFallback(GM_ADDR invGm, uint64_t pack) {
  uint32_t cid = static_cast<uint32_t>(pack & 0xFFULL);
  uint32_t nInv = static_cast<uint32_t>((pack >> 8) & 0xFFULL);
  uint32_t k = static_cast<uint32_t>((pack >> 16) & 0xFFFFULL);
  uint32_t nodeShift = static_cast<uint32_t>((pack >> 32) & 0x1FULL);
  __ubuf__ int32_t* ord = UbI32(U2_ORDER);
  __ubuf__ int32_t* gs = UbI32(U2_GSTART);
  if (nodeShift == 0u) ResolveKey30RunsScalar(UbI32(U2_KEY), ord, UbI32(U2_DST), k);
  uint32_t Ureal = CountUniqueSortedScalar(ord, UbI32(U2_SRC), UbI32(U2_DST), gs, k);
  uint32_t invSh = (nInv == 16u) ? 7u : ((nInv == 8u) ? 8u : 9u);
  uint32_t lo = cid << invSh;
  if (lo >= k) return;
  uint32_t slSz = 1u << invSh;
  uint32_t cnt = (lo + slSz <= k) ? slSz : (k - lo);
  __ubuf__ int32_t* dstInv = UbI32(0x18000u);
  for (uint32_t u = 0u; u < Ureal; ++u) {
    uint32_t s = static_cast<uint32_t>(gs[u]), e = static_cast<uint32_t>(gs[u + 1u]);
    for (uint32_t i = s; i < e; ++i) {
      uint32_t o = static_cast<uint32_t>(ord[i]);
      if (o >= lo && o < lo + cnt) dstInv[o - lo] = static_cast<int32_t>(u);
    }
  }
  SetFlag<HardEvent::S_MTE3>(EVENT_ID1); WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(0x18000u), cnt);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1); WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void Cold2kDup2ReduceOneGroupD32(
    __gm__ uint8_t* attrU8, __ubuf__ const int32_t* ord, uint32_t s, uint32_t e) {
  bool firstChunk = true;
  for (uint32_t p0 = s; p0 < e; p0 += 128u) {
    uint32_t tc = (p0 + 128u <= e) ? 128u : (e - p0);
    for (uint32_t j = 0u; j < tc; ++j) {
      copy_gm_to_ubuf(UbU8(0x18000u + (j << 7)),
                      attrU8 + (static_cast<uint32_t>(ord[p0 + j]) << 7), 0, 1, 4, 0, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    uint32_t jStart = 0u;
    if (firstChunk) {
      vadds(UbF32(0x23000u), UbF32(0x18000u), 0.0f, 1, 1, 1, 8, 8);
      jStart = 1u;
      firstChunk = false;
    }
    for (uint32_t j = jStart; j < tc; ++j) {
      pipe_barrier(PIPE_V);
      vadd(UbF32(0x23000u), UbF32(0x23000u), UbF32(0x18000u + (j << 7)), 1, 1, 1, 1, 8, 8, 8);
    }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
  }
}

static __attribute__((noinline)) __aicore__ void ColdSmall2kDup2AttrScan(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, uint64_t pack) {
  uint32_t cntN = static_cast<uint32_t>(pack & 0x1FFFULL);
  uint32_t sub = static_cast<uint32_t>((pack >> 13) & 0x3FULL);
  uint32_t nPart = static_cast<uint32_t>((pack >> 19) & 0x3FULL);
  bool fromEnd = (((pack >> 25) & 1ULL) != 0ULL);
  uint32_t outU = static_cast<uint32_t>((pack >> 26) & 0x3FFFULL);
  uint32_t nodeShift = static_cast<uint32_t>((pack >> 40) & 0x1FULL);
  __ubuf__ int32_t* ord = UbI32(U2_ORDER);
  __ubuf__ const int32_t* srcUb = UbI32(U2_SRC);
  __ubuf__ const int32_t* dstUb = UbI32(U2_DST);
  __ubuf__ int32_t* gs = UbI32(U2_GSTART);
  if (nodeShift == 0u) ResolveKey30RunsScalar(UbI32(U2_KEY), ord, dstUb, cntN);
  uint32_t uReal = CountUniqueSortedScalar(ord, srcUb, dstUb, gs, cntN);
  uint32_t baseU = fromEnd ? (outU - uReal) : 0u;
  if (sub == 0u && uReal > 0u) {
    __ubuf__ int32_t* osUb = UbI32(U2_SSORT);
    __ubuf__ int32_t* odUb = UbI32(U2_DSORT);
    for (uint32_t u = 0u; u < uReal; ++u) {
      int32_t oi = ord[gs[u]];
      osUb[u] = srcUb[oi];
      odUb[u] = dstUb[oi];
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreB32Small(reinterpret_cast<__gm__ int32_t*>(outSrcGm) + baseU, UbU8(U2_SSORT), uReal);
    StoreB32Small(reinterpret_cast<__gm__ int32_t*>(outDstGm) + baseU, UbU8(U2_DSORT), uReal);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0); WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
  uint32_t per = uReal / nPart, rem = uReal % nPart;
  uint32_t uLo = sub * per + (sub < rem ? sub : rem), uHi = uLo + per + (sub < rem ? 1u : 0u);
  __gm__ uint8_t* attrU8 = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(attrGm));
  set_mask_norm();
  set_vector_mask(0ULL, 0xFFFFFFFFULL);
  for (uint32_t u = uLo; u < uHi; ++u) {
    Cold2kDup2ReduceOneGroupD32(attrU8, ord, static_cast<uint32_t>(gs[u]), static_cast<uint32_t>(gs[u + 1u]));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    copy_ubuf_to_gm(outAttrGm + ((baseU + u) << 7), UbU8(0x23000u), 0, 1, 4, 0, 0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2); WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
  }
  ResetMaskNorm();
  SetFlag<HardEvent::MTE3_S>(EVENT_ID2); WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
}

static __attribute__((noinline)) __aicore__ void ColdSmall2kDup2AttrFullFallback(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, uint64_t pack) {
  uint32_t k = static_cast<uint32_t>(pack & 0x1FFFULL);
  ResetMaskNorm();
  if (k < 2048u) PadTailSmall(UbI32(U2_KEY), k, 2048u, 0);
  Sort2048IntoPong(U2_KEY, U2_IOTA, U2_PING, U2_PONG);
  vreducev2(UbU32(U2_KEY), UbU32(U2_PONG), UbU32(U2_DUMMY), 64, 1, 1, 8, 0);
  vreducev2(UbU32(U2_ORDER), UbU32(U2_PONG), UbU32(U2_DUMMY), 64, 1, 2, 8, 0);
  SetFlag<HardEvent::V_S>(EVENT_ID1);
  WaitFlag<HardEvent::V_S>(EVENT_ID1);
  ColdSmall2kDup2AttrScan(attrGm, outSrcGm, outDstGm, outAttrGm, pack);
}

static __aicore__ __attribute__((always_inline)) inline void S2kDup2SeedGrow(
    uint8_t reps64, bool isInv, bool needPrev) {
  constexpr uint32_t INV2_KEY = 0x18000u, BKT2_KEY = 0x18000u, BKT2_VAL = 0x1A000u;
  __ubuf__ int32_t* ioP = UbI32(U2_IOTA);
  __ubuf__ int32_t* prP = UbI32(U2_PREV);
  if (isInv) UbI32(U2_GSTART - 4u)[0] = 0;
  else UbI32(U2_PING - 4u)[0] = 0;
  SeedIotaDescPrev16(ioP, UbI32(U2_SLTMP), prP, false, needPrev, U2_KEY - 4u, U2_INV - 4u, U2_SCR, U2_NEWM);
  WaitFlag<HardEvent::S_V>(EVENT_ID3);
  set_mask_norm();
  set_vector_mask(0ULL, 0xFFFFULL);
  vadds(ioP + 16, ioP, 16, 1, 1, 1, 8, 8);
  if (needPrev) vadds(prP + 16, prP, 64, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFFFFFULL);
  vadds(ioP + 32, ioP, 32, 1, 1, 1, 8, 8);
  if (needPrev) vadds(prP + 32, prP, 128, 1, 1, 1, 8, 8);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
  vadds(ioP + 64, ioP, 64, 1, 1, 1, 8, 8);
  if (needPrev) vadds(prP + 64, prP, 256, 1, 1, 1, 8, 8);
  vector_dup(UbI32(U2_PONG), 0x7F7FFFFF, reps64, 1, 1, 8, 8);
  if (isInv) {
    vector_dup(UbI32(INV2_KEY), 0, 8, 1, 1, 8, 8);
  } else {
    vector_dup(UbI32(BKT2_KEY), 0, 20, 1, 1, 8, 8);
    vector_dup(UbI32(BKT2_VAL), 0, 20, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
  vadds(ioP + 128, ioP, 128, 2, 1, 1, 8, 8);
  if (needPrev) vadds(prP + 128, prP, 512, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(ioP + 256, ioP, 256, 4, 1, 1, 8, 8);
  if (needPrev) vadds(prP + 256, prP, 1024, 4, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(ioP + 512, ioP, 512, 8, 1, 1, 8, 8);
  if (needPrev) vadds(prP + 512, prP, 2048, 8, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(ioP + 1024, ioP, 1024, 16, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline bool S2kDup2InvVerifyAndSort(
    uint32_t cid, uint32_t k, uint32_t cnt, uint32_t nodeShift, uint8_t reps64) {
  constexpr uint32_t INV2_KEY = 0x18000u, INV2_VAL = 0x18800u, INV2_PING = 0x19000u, INV2_PONG = 0x1A000u;
  uint32_t U = k >> 1;
  uint8_t reps32 = static_cast<uint8_t>(AlignUp(U, 32u) >> 5);
  uint8_t uReps64 = static_cast<uint8_t>(AlignUp(U, 64u) >> 6);
  vreducev2(UbU32(U2_GSTART), UbU32(U2_KEY), UbU32(U2_DUMMY), reps32, 1, 1, 8, 0);
  vreducev2(UbU32(U2_PING), UbU32(U2_KEY), UbU32(U2_DUMMY), reps32, 1, 2, 8, 0);
  vshr(UbI32(U2_SLTMP), UbI32(U2_ORDER), 9, reps64, 1, 1, 8, 8, false);
  pipe_barrier(PIPE_V);
  vcmpv_eq(UbU8(U2_AUXM), UbF32(U2_GSTART), UbF32(U2_PING), uReps64, 1, 1, 1, 8, 8, 8);
  vcmpvs_eq(UbU8(U2_AUXM2), UbI32(U2_SLTMP), static_cast<int32_t>(cid), reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  if (nodeShift == 0u) vgather(UbU32(U2_PING), UbU32(U2_PREV), U2_GSTART - 32u, 8, uReps64);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(INV2_KEY), UbU32(U2_ORDER), UbU32(U2_AUXM2), 1, 1, 0, 8, 0);
  vreducev2(UbU32(INV2_VAL), UbU32(U2_IOTA), UbU32(U2_AUXM2), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
  if (nodeShift == 0u) vcmpv_ne(UbU8(U2_AUXM2), UbF32(U2_GSTART), UbF32(U2_PING), uReps64, 1, 1, 1, 8, 8, 8);
  vector_dup(UbI32(INV2_PING), 0x7F7FFFFF, 8, 1, 1, 8, 8);
  vshr(UbI32(INV2_VAL), UbI32(INV2_VAL), 1, 8, 1, 1, 8, 8, false);
  pipe_barrier(PIPE_V);
  if (nodeShift == 0u) vand(UbU16(U2_AUXM), UbU16(U2_AUXM), UbU16(U2_AUXM2), 1, 1, 1, 1, 8, 8, 8);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  vsub(UbI32(INV2_KEY), UbI32(INV2_PING), UbI32(INV2_KEY), 8, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  PadTailZeroAfterSub(INV2_KEY, cnt, 512u);
  Sort512IntoPing(INV2_KEY, INV2_VAL, INV2_PING, INV2_PONG);
  vreducev2(UbU32(INV2_KEY), UbU32(INV2_PING), UbU32(U2_DUMMY), 16, 1, 2, 8, 0);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  bool allEq = MaskAllBitsSet(U2_AUXM, U);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  return allEq;
}

static __aicore__ __attribute__((always_inline)) inline void S2kDup2InvCore(
    GM_ADDR invGm, uint32_t cid, uint32_t k, uint32_t nodeShift, uint8_t reps64) {
  constexpr uint32_t INV2_KEY = 0x18000u;
  if (nodeShift > 0u) KeyEncodePadTailFixed<true>(U2_SRC, U2_DST, U2_KEY, U2_PONG, U2_ORDER, k, nodeShift, 32u, reps64);
  else KeyEncodePadTailFixed<false>(U2_SRC, U2_DST, U2_KEY, U2_PONG, U2_ORDER, k, 0u, 32u, reps64);
  Sort2048IntoPong(U2_KEY, U2_IOTA, U2_PING, U2_PONG);
  vreducev2(UbU32(U2_KEY), UbU32(U2_PONG), UbU32(U2_DUMMY), 64, 1, 1, 8, 0);
  vreducev2(UbU32(U2_ORDER), UbU32(U2_PONG), UbU32(U2_DUMMY), 64, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  uint32_t lo = cid << 9, cnt = (lo + 512u <= k) ? 512u : (k - lo);
  if (S2kDup2InvVerifyAndSort(cid, k, cnt, nodeShift, reps64)) {
    StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(INV2_KEY), cnt);
    return;
  }
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint64_t pk = static_cast<uint64_t>(cid) | (4ULL << 8) |
                (static_cast<uint64_t>(k) << 16) | (static_cast<uint64_t>(nodeShift) << 32);
  ColdSmall2kDup2InvFallback(invGm, pk);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t S2kDup2PartitionBkt1280(
    uint32_t k, uint32_t nodeShift, uint8_t reps64, int32_t pivot, int32_t wantSign) {
  constexpr uint32_t BKT2_KEY = 0x18000u, BKT2_VAL = 0x1A000u;
  ResetMaskNorm();
  if (nodeShift > 0u) {
    vshl(UbI32(U2_KEY), UbI32(U2_SRC), nodeShift, reps64, 1, 1, 8, 8);
    vsub(UbI32(U2_PONG), UbI32(U2_PONG), UbI32(U2_DST), reps64, 1, 1, 1, 8, 8, 8);
    vadds(UbI32(U2_GSTART), UbI32(U2_SRC), -pivot, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbI32(U2_KEY), UbI32(U2_PONG), UbI32(U2_KEY), reps64, 1, 1, 1, 8, 8, 8);
    vshr(UbI32(U2_GSTART), UbI32(U2_GSTART), 31, reps64, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
  } else {
    vshl(UbI32(U2_KEY), UbI32(U2_SRC), 10u, reps64, 1, 1, 8, 8);
    vshr(UbI32(U2_ORDER), UbI32(U2_DST), 10, reps64, 1, 1, 8, 8, false);
    vadds(UbI32(U2_GSTART), UbI32(U2_SRC), -pivot, reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbI32(U2_PONG), UbI32(U2_PONG), UbI32(U2_ORDER), reps64, 1, 1, 1, 8, 8, 8);
    vshr(UbI32(U2_GSTART), UbI32(U2_GSTART), 31, reps64, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
    vsub(UbI32(U2_KEY), UbI32(U2_PONG), UbI32(U2_KEY), reps64, 1, 1, 1, 8, 8, 8);
  }
  vcmpvs_eq(UbU8(U2_AUXM), UbI32(U2_GSTART), wantSign, reps64, 1, 1, 8, 8);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(BKT2_KEY), UbU32(U2_KEY), UbU32(U2_AUXM), 1, 1, 0, 8, 0);
  vreducev2(UbU32(BKT2_VAL), UbU32(U2_IOTA), UbU32(U2_AUXM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
  Sort1280IntoPong(BKT2_KEY, BKT2_VAL, U2_PING, U2_PONG);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  return PopcntMaskBits(U2_AUXM, k);
}

static __aicore__ __attribute__((always_inline)) inline void S2kDup2VerifyPipeV(
    uint32_t uB, uint32_t sub, uint32_t nodeShift) {
  uint8_t r32 = static_cast<uint8_t>(AlignUp(uB, 32u) >> 5);
  uint8_t r64 = static_cast<uint8_t>(AlignUp(uB, 64u) >> 6);
  pipe_barrier(PIPE_V);
  vreducev2(UbU32(U2_PING), UbU32(U2_KEY), UbU32(U2_DUMMY), r32, 1, 1, 8, 0);
  vreducev2(UbU32(U2_DSORT), UbU32(U2_KEY), UbU32(U2_DUMMY), r32, 1, 2, 8, 0);
  if (nodeShift == 0u || sub <= 1u) vreducev2(UbU32(U2_PONG), UbU32(U2_ORDER), UbU32(U2_DUMMY), r32, 1, 1, 8, 0);
  if (nodeShift == 0u) vreducev2(UbU32(U2_GSTART), UbU32(U2_ORDER), UbU32(U2_DUMMY), r32, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  vcmpv_eq(UbU8(U2_AUXM), UbF32(U2_PING), UbF32(U2_DSORT), r64, 1, 1, 1, 8, 8, 8);
  if (nodeShift == 0u || sub <= 1u) vshl(UbI32(U2_PONG), UbI32(U2_PONG), 2u, r64, 1, 1, 8, 8);
  if (nodeShift == 0u) vshl(UbI32(U2_GSTART), UbI32(U2_GSTART), 2u, r64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vgather(UbU32(U2_DSORT), UbU32(U2_PREV), U2_PING - 32u, 8, r64);
  if (nodeShift > 0u && sub <= 1u) {
    VGatherSmall(UbU32(U2_SLTMP), UbU32(U2_PONG), (sub == 0u) ? U2_SRC : U2_DST, uB);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  }
  pipe_barrier(PIPE_V);
  vcmpv_ne(UbU8(U2_AUXM2), UbF32(U2_PING), UbF32(U2_DSORT), r64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vand(UbU16(U2_AUXM), UbU16(U2_AUXM), UbU16(U2_AUXM2), 1, 1, 1, 1, 8, 8, 8);
  if (nodeShift == 0u) {
    VGatherSmall(UbU32(U2_PING), UbU32(U2_PONG), U2_DST, uB);
    VGatherSmall(UbU32(U2_DSORT), UbU32(U2_GSTART), U2_DST, uB);
    pipe_barrier(PIPE_V);
    vsub(UbI32(U2_GSTART), UbI32(U2_PING), UbI32(U2_DSORT), r64, 1, 1, 1, 8, 8, 8);
    if (sub == 0u) {
      VGatherSmall(UbU32(U2_SLTMP), UbU32(U2_PONG), U2_SRC, uB);
      SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    } else if (sub == 1u) {
      SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    }
    pipe_barrier(PIPE_V);
    vcmpvs_eq(UbU8(U2_AUXM2), UbI32(U2_GSTART), 0, r64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(UbU16(U2_AUXM), UbU16(U2_AUXM), UbU16(U2_AUXM2), 1, 1, 1, 1, 8, 8, 8);
  }
  SetFlag<HardEvent::V_S>(EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void S2kDup2LoadPairsD32(
    __gm__ uint8_t* attrU8, __ubuf__ const int32_t* ordP, uint32_t& r, uint32_t rEnd, uint32_t& dstOff) {
  for (; r + 1u < rEnd; r += 2u) {
    uint64_t p0 = *reinterpret_cast<__ubuf__ const uint64_t*>(ordP + r);
    copy_gm_to_ubuf(UbU8(dstOff), attrU8 + (static_cast<uint32_t>(p0) << 7), 0, 1, 4, 0, 0);
    copy_gm_to_ubuf(UbU8(dstOff + 128u), attrU8 + (static_cast<uint32_t>(p0 >> 32) << 7), 0, 1, 4, 0, 0);
    dstOff += 256u;
  }
}

static __aicore__ __attribute__((always_inline)) inline void S2kDup2EmitAttrAndMeta(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm,
    uint32_t baseU, uint32_t uLoc, uint32_t uB, uint32_t U_c, uint32_t sub, uint32_t nodeShift) {
  if (sub <= 1u) {
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    uint32_t outOff = (nodeShift == 0u && sub == 1u) ? U2_PING : U2_SLTMP;
    StoreB32Small(reinterpret_cast<__gm__ int32_t*>((sub == 0u) ? outSrcGm : outDstGm) + baseU, UbU8(outOff), uB);
  }
  if (U_c == 0u) return;
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
  set_mask_norm();
  set_vector_mask(0ULL, 0xFFFFFFFFULL);
  if (U_c <= 255u) {
    vadd(UbF32(0x28000u), UbF32(0x18000u), UbF32(0x18000u) + 32u, static_cast<uint8_t>(U_c), 1, 1, 1, 4, 8, 8);
  } else {
    vadd(UbF32(0x28000u), UbF32(0x18000u), UbF32(0x18000u) + 32u, 255, 1, 1, 1, 4, 8, 8);
    vadd(UbF32(0x28000u) + 255u * 32u, UbF32(0x18000u) + 510u * 32u, UbF32(0x18000u) + 511u * 32u,
         static_cast<uint8_t>(U_c - 255u), 1, 1, 1, 4, 8, 8);
  }
  ResetMaskNorm();
  SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
  copy_ubuf_to_gm(outAttrGm + ((baseU + uLoc) << 7), UbU8(0x28000u), 0, 1, static_cast<uint16_t>(U_c << 2), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void S2kDup2LoadAndVerifyD32(
    GM_ADDR attrGm, uint32_t uB, uint32_t uLoc, uint32_t U_c, uint32_t sub, uint32_t nodeShift) {
  uint32_t M_c = U_c << 1;
  WaitFlag<HardEvent::V_S>(EVENT_ID1);
  __gm__ uint8_t* attrU8 = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(attrGm));
  __ubuf__ const int32_t* ordP = UbI32(U2_ORDER) + (uLoc << 1);
  uint32_t r = 0u, dstOff = 0x18000u;
  S2kDup2LoadPairsD32(attrU8, ordP, r, (M_c > 32u) ? 32u : M_c, dstOff);
  S2kDup2VerifyPipeV(uB, sub, nodeShift);
  S2kDup2LoadPairsD32(attrU8, ordP, r, M_c, dstOff);
  if (r < M_c) copy_gm_to_ubuf(UbU8(dstOff), attrU8 + (static_cast<uint32_t>(ordP[r]) << 7), 0, 1, 4, 0, 0);
  if (U_c > 0u) SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
  WaitFlag<HardEvent::V_S>(EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void S2kDup2AttrCore(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm,
    uint32_t cid, uint32_t k, uint32_t nodeShift, uint8_t reps64, int32_t pivot) {
  uint32_t bn = static_cast<uint32_t>(GetBlockNum()), attrN = bn - 4u, nAttrPerBkt = attrN >> 1;
  uint32_t ac = cid - 4u, bkt = (ac < nAttrPerBkt) ? 0u : 1u;
  uint32_t cntB = S2kDup2PartitionBkt1280(k, nodeShift, reps64, pivot, (bkt == 0u) ? -1 : 0);
  if (cntB > 1280u || (k - cntB) > 1280u || nAttrPerBkt == 0u) {
    uint64_t pk = static_cast<uint64_t>(k) | (static_cast<uint64_t>(ac) << 13) |
                  (static_cast<uint64_t>(attrN) << 19) | (static_cast<uint64_t>(k >> 1) << 26) |
                  (static_cast<uint64_t>(nodeShift) << 40);
    ColdSmall2kDup2AttrFullFallback(attrGm, outSrcGm, outDstGm, outAttrGm, pk);
    return;
  }
  vreducev2(UbU32(U2_ORDER), UbU32(U2_PONG), UbU32(U2_DUMMY), 40, 1, 2, 8, 0);
  SetFlag<HardEvent::V_S>(EVENT_ID1);
  vreducev2(UbU32(U2_KEY), UbU32(U2_PONG), UbU32(U2_DUMMY), 40, 1, 1, 8, 0);
  uint32_t sub = (bkt == 0u) ? ac : (ac - nAttrPerBkt);
  uint64_t scanPk = static_cast<uint64_t>(cntB) | (static_cast<uint64_t>(sub) << 13) |
                    (static_cast<uint64_t>(nAttrPerBkt) << 19) | ((bkt != 0u ? 1ULL : 0ULL) << 25) |
                    (static_cast<uint64_t>(k >> 1) << 26) | (static_cast<uint64_t>(nodeShift) << 40);
  if ((cntB & 1u) != 0u) {
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    ColdSmall2kDup2AttrScan(attrGm, outSrcGm, outDstGm, outAttrGm, scanPk);
    return;
  }
  uint32_t uB = cntB >> 1;
  if (uB == 0u) { WaitFlag<HardEvent::V_S>(EVENT_ID1); return; }
  uint32_t uLoc = 0u, U_c = 0u;
  ComputeSubBktRange(uB, sub, nAttrPerBkt, uLoc, U_c);
  S2kDup2LoadAndVerifyD32(attrGm, uB, uLoc, U_c, sub, nodeShift);
  if (!MaskAllBitsSet(U2_AUXM, uB)) {
    if (sub <= 1u) WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (U_c > 0u) WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    ColdSmall2kDup2AttrScan(attrGm, outSrcGm, outDstGm, outAttrGm, scanPk);
    return;
  }
  uint32_t baseU = (bkt != 0u) ? ((k >> 1) - uB) : 0u;
  S2kDup2EmitAttrAndMeta(outSrcGm, outDstGm, outAttrGm, baseU, uLoc, uB, U_c, sub, nodeShift);
}

static __aicore__ __attribute__((always_inline)) inline void RunSmall2kDup2Kernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, uint64_t meta) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
  uint32_t k = static_cast<uint32_t>(meta & 0x1FFFULL);
  uint32_t nodeShift = static_cast<uint32_t>((meta >> 36) & 0x1FULL);
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  bool isInv = (cid < 4u);
  if (isInv && (cid << 9) >= k) return;

  LoadB32Fast512(UbU8(U2_SRC), srcGm, k);
  LoadB32Fast512(UbU8(U2_DST), dstGm, k);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  S2kDup2SeedGrow(reps64, isInv, !isInv || nodeShift == 0u);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (isInv) {
    S2kDup2InvCore(invGm, cid, k, nodeShift, reps64);
    return;
  }
  int32_t pivot = static_cast<int32_t>(((meta >> 41) & 0x7FFFFFULL) >> 1);
  S2kDup2AttrCore(attrGm, outSrcGm, outDstGm, outAttrGm, cid, k, nodeShift, reps64, pivot);
}

}  // namespace edge_v5
