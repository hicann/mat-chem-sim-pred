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

#include "eic_s512_wide_dup2.h"

namespace edge_v5 {

static __attribute__((noinline)) __aicore__ void ColdWideD256FullFallback(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, uint64_t pack) {
  uint32_t k = static_cast<uint32_t>(pack & 0xFFFull);
  uint32_t ac = static_cast<uint32_t>((pack >> 12) & 0x3Full);
  uint32_t attrCores = static_cast<uint32_t>((pack >> 18) & 0x3Full);
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  ResetMaskNorm();
  if (k < 512u) PadTailSmall(UbI32(S5_KEY), k, 512u, 0);
  pipe_barrier(PIPE_V);
  Sort512IntoPing(S5_KEY, S5_IOTA, S5_PING, S5_PONG);
  vreducev2(UbU32(S5_KEY), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 1, 8, 0);
  vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, reps64);
  pipe_barrier(PIPE_V);
  vcmpv_ne(UbU8(S5_NEWM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  vreducev2(UbU32(S5_KEY), UbU32(S5_ORDER), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID1);
  WaitFlag<HardEvent::V_S>(EVENT_ID1);
  uint32_t U = static_cast<uint32_t>(get_rsvd_cnt());
  UbI32(S5_GSTART)[U] = static_cast<int32_t>(k);
  if ((ac == 0u || ac == 1u) && U > 0u) {
    uint8_t uReps64 = static_cast<uint8_t>(AlignUp(U, 64u) >> 6);
    vshl(UbI32(S5_PONG), UbI32(S5_KEY), 2u, uReps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VGatherSmall(UbU32(S5_SSORT), UbU32(S5_PONG), (ac == 0u) ? S5_SRC : S5_DST, U);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32Small(reinterpret_cast<__gm__ int32_t*>((ac == 0u) ? outSrcGm : outDstGm), UbU8(S5_SSORT), U);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0); WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
  uint32_t per = U / attrCores, rem = U % attrCores;
  uint32_t uLoc = ac * per + (ac < rem ? ac : rem), U_c = per + (ac < rem ? 1u : 0u);
  if (U_c > 0u) ColdWideD256SkewFallback(attrGm, outAttrGm, uLoc, uLoc + U_c, 0u);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideD256InvFewDup(
    uint32_t k, uint8_t reps64, uint32_t targetBkt, uint32_t invKeyOff, uint32_t invValOff) {
  vcmpv_eq(UbU8(S5_AUXM2), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_AUXM2), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  vshr(UbI32(S5_SLTMP), UbI32(S5_ORDER), 7, reps64, 1, 1, 8, 8, false);
  pipe_barrier(PIPE_V);
  vcmpvs_eq(UbU8(S5_AUXM), UbI32(S5_SLTMP), static_cast<int32_t>(targetBkt), reps64, 1, 1, 8, 8);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t nDups = static_cast<uint32_t>(get_rsvd_cnt());
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(invKeyOff), UbU32(S5_ORDER), UbU32(S5_AUXM), 1, 1, 0, 8, 0);
  vreducev2(UbU32(invValOff), UbU32(S5_IOTA), UbU32(S5_AUXM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
  ApplyFewDupRankAdjust128(invValOff, S5_GSTART, nDups, false);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideD256InvCore(
    GM_ADDR invGm, uint32_t cid, uint32_t k, uint32_t outU, uint32_t nodeShift, uint8_t reps64) {
  constexpr uint32_t INV_KEY = 0x18000u, INV_VAL = 0x18400u, INV_PING = 0x18800u, INV_PONG = 0x19800u;
  KeyEncodePadTailFixed<true>(S5_SRC, S5_DST, S5_KEY, S5_PONG, S5_GSTART, k, nodeShift, 8u, reps64);
  Sort512IntoPing(S5_KEY, S5_SLTMP, S5_PING, S5_PONG);
  vreducev2(UbU32(S5_KEY), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 1, 8, 0);
  vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, reps64);
  pipe_barrier(PIPE_V);

  uint32_t lo = cid << 7;
  if (lo >= k) return;
  uint32_t cnt = (lo + 128u <= k) ? 128u : (k - lo);
  uint32_t targetBkt = (0x7F7FFFFFu >> 7) - cid;
  if (outU == k) {
    ResetMaskNorm();
    FilterInvSlice128(S5_ORDER, S5_IOTA, S5_SLTMP, S5_AUXM, INV_KEY, INV_VAL,
                      k, reps64, static_cast<int32_t>(targetBkt));
  } else if ((k - outU) <= 8u) {
    S512WideD256InvFewDup(k, reps64, targetBkt, INV_KEY, INV_VAL);
  } else {
    vcmpv_ne(UbU8(S5_NEWM), UbF32(S5_KEY), UbF32(S5_GSTART), reps64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    S512RankPipeFilterInv128(k, targetBkt, INV_KEY, INV_VAL);
  }
  S512SortAndStoreInv128(invGm, lo, cnt, INV_KEY, INV_VAL, INV_PING, INV_PONG);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideD256LoadFastDups(
    GM_ADDR attrGm, uint32_t uLoc, uint32_t U_c, uint32_t nDups) {
  __gm__ uint8_t* attrU8 = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(attrGm));
  LoadAlignedRows8x<10u, 32u>(attrU8, UbI32(S5_KEY) + uLoc, U_c, 0x08000u);
  if (nDups == 0u) {
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
    return;
  }
  uint32_t rLo = static_cast<uint32_t>(UbI32(S5_GSTART)[uLoc]);
  uint32_t rHi = rLo + U_c + nDups;
  __ubuf__ const uint64_t* nm64 = UbU64(S5_NEWM);
  __ubuf__ const int32_t* ordAll = UbI32(S5_ORDER);
  __ubuf__ uint32_t* dupTarget = UbU32(0x28100u);
  uint32_t dc = 0u, wLo = rLo >> 6, wHi = (rHi - 1u) >> 6;
  for (uint32_t w = wLo; w <= wHi; ++w) {
    uint64_t z = ~nm64[w];
    if (w == wLo && (rLo & 63u) != 0u) z &= ~((1ULL << (rLo & 63u)) - 1ULL);
    if (w == wHi && (rHi & 63u) != 0u) z &= ((1ULL << (rHi & 63u)) - 1ULL);
    while (z != 0ULL) {
      uint32_t pos = (w << 6) + Ctz64Fast(z);
      z &= (z - 1ULL);
      copy_gm_to_ubuf(UbU8(0x18100u + (dc << 10)),
                      attrU8 + (static_cast<uint32_t>(ordAll[pos]) << 10), 0, 1, 32, 0, 0);
      dupTarget[dc] = (pos - rLo) - 1u - dc;
      ++dc;
    }
  }
  SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideD256FinishFastAttr(
    GM_ADDR outAttrGm, uint32_t baseU, uint32_t uLoc, uint32_t U_c, uint32_t nDups) {
  if (nDups == 0u) {
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
    copy_ubuf_to_gm(outAttrGm + ((baseU + uLoc) << 10), UbU8(0x08000u), 0, 1, static_cast<uint16_t>(U_c << 5), 0, 0);
    return;
  }
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
  ResetMaskNorm();
  __ubuf__ const uint32_t* dupTarget = UbU32(0x28100u);
  uint32_t prevU = 0xFFFFFFFFu;
  for (uint32_t j = 0u; j < nDups; ++j) {
    uint32_t uRel = dupTarget[j];
    if (uRel == prevU) pipe_barrier(PIPE_V);
    vadd(UbF32(0x08000u + (uRel << 10)), UbF32(0x08000u + (uRel << 10)),
         UbF32(0x18100u + (j << 10)), 4, 1, 1, 1, 8, 8, 8);
    prevU = uRel;
  }
  SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
  copy_ubuf_to_gm(outAttrGm + ((baseU + uLoc) << 10), UbU8(0x08000u), 0, 1, static_cast<uint16_t>(U_c << 5), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t S512WideD256DedupBkt(uint32_t cntB) {
  vreducev2(UbU32(S5_KEY), UbU32(S5_PING), UbU32(S5_DUMMY), 12, 1, 1, 8, 0);
  vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 12, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  vgather(UbU32(S5_GSTART), UbU32(S5_PREV), S5_KEY - 32u, 8, 6);
  pipe_barrier(PIPE_V);
  vcmpv_ne(UbU8(S5_NEWM), UbF32(S5_KEY), UbF32(S5_GSTART), 6, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(cntB));
  vreducev2(UbU32(S5_GSTART), UbU32(S5_IOTA), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  vreducev2(UbU32(S5_KEY), UbU32(S5_ORDER), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID1);
  WaitFlag<HardEvent::V_S>(EVENT_ID1);
  uint32_t uB = static_cast<uint32_t>(get_rsvd_cnt());
  UbI32(S5_GSTART)[uB] = static_cast<int32_t>(cntB);
  return uB;
}

static __aicore__ __attribute__((always_inline)) inline void S512WideD256EmitMeta(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, uint32_t baseU, uint32_t uB, uint32_t sub) {
  uint8_t uReps64 = static_cast<uint8_t>(AlignUp(uB, 64u) >> 6);
  vshl(UbI32(S5_PONG), UbI32(S5_KEY), 2u, uReps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  VGatherSmall(UbU32(S5_SSORT), UbU32(S5_PONG), (sub == 0u) ? S5_SRC : S5_DST, uB);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>((sub == 0u) ? outSrcGm : outDstGm) + baseU, UbU8(S5_SSORT), uB);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideD256RunAttrSlice(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm,
    uint32_t baseU, uint32_t uB, uint32_t uLoc, uint32_t U_c, uint32_t sub) {
  __ubuf__ const int32_t* gs = UbI32(S5_GSTART);
  uint32_t nDups = (U_c > 0u) ? (static_cast<uint32_t>(gs[uLoc + U_c] - gs[uLoc]) - U_c) : 0u;
  bool fastAttr = (U_c > 0u && U_c <= 64u && nDups <= 64u);
  if (fastAttr) S512WideD256LoadFastDups(attrGm, uLoc, U_c, nDups);
  if ((sub == 0u || sub == 1u) && uB > 0u) S512WideD256EmitMeta(outSrcGm, outDstGm, baseU, uB, sub);
  if (U_c == 0u) return;
  if (fastAttr) S512WideD256FinishFastAttr(outAttrGm, baseU, uLoc, U_c, nDups);
  else ColdWideD256SkewFallback(attrGm, outAttrGm, uLoc, uLoc + U_c, baseU);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideD256AttrCore(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm,
    uint32_t cid, uint32_t k, uint32_t outU, uint32_t nodeShift, uint8_t reps64, int32_t pivot15) {
  uint32_t bn = static_cast<uint32_t>(GetBlockNum()), attrCores = bn - 4u, nAttrPerBkt = attrCores >> 1;
  uint32_t ac = cid - 4u, bkt = (ac < nAttrPerBkt) ? 0u : 1u;
  uint32_t cntB = S512WidePartitionBkt384(k, nodeShift, reps64, pivot15, (bkt == 0u) ? -1 : 0);
  uint32_t cnt0 = (bkt == 0u) ? cntB : (k - cntB), cnt1 = k - cnt0;
  if (cnt0 > 384u || cnt1 > 384u || nAttrPerBkt == 0u) {
    uint64_t pk = static_cast<uint64_t>(k) | (static_cast<uint64_t>(ac) << 12) |
                  (static_cast<uint64_t>(attrCores) << 18);
    ColdWideD256FullFallback(attrGm, outSrcGm, outDstGm, outAttrGm, pk);
    return;
  }
  uint32_t uB = S512WideD256DedupBkt(cntB);
  uint32_t sub = (bkt == 0u) ? ac : (ac - nAttrPerBkt);
  uint32_t baseU = (bkt == 0u) ? 0u : (outU - uB);
  uint32_t uLoc = 0u, U_c = 0u;
  ComputeSubBktRange(uB, sub, nAttrPerBkt, uLoc, U_c);
  S512WideD256RunAttrSlice(attrGm, outSrcGm, outDstGm, outAttrGm, baseU, uB, uLoc, U_c, sub);
}

static __aicore__ __attribute__((always_inline)) inline void RunSmall512WideD256Kernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, uint64_t meta) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
  uint32_t k = static_cast<uint32_t>(meta & 0x1FFFULL);
  uint32_t outU = static_cast<uint32_t>((meta >> 23) & 0x1FFFULL);
  uint32_t nodeShift = static_cast<uint32_t>((meta >> 36) & 0x1FULL);
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  bool isInv = (cid < 4u);
  constexpr uint32_t INV_KEY = 0x18000u, BKT_KEY = 0x08000u;

  LoadB32Fast512(UbU8(S5_SRC), srcGm, k);
  LoadB32Fast512(UbU8(S5_DST), dstGm, k);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  SeedIotaDescPrev16(UbI32(S5_IOTA), UbI32(S5_SLTMP), UbI32(S5_PREV), isInv, true,
                     S5_KEY - 4u, S5_INV - 4u, S5_SCR, S5_NEWM);
  GrowIotaDescPrev16To512(UbI32(S5_IOTA), UbI32(S5_SLTMP), UbI32(S5_PREV), S5_PONG, reps64,
                          isInv, true, isInv ? INV_KEY : BKT_KEY, isInv ? 2u : 16u);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (isInv) {
    S512WideD256InvCore(invGm, cid, k, outU, nodeShift, reps64);
    return;
  }
  int32_t pivot15 = static_cast<int32_t>(((meta >> 41) & 0x7FFFFFULL) >> 1);
  S512WideD256AttrCore(attrGm, outSrcGm, outDstGm, outAttrGm, cid, k, outU, nodeShift, reps64, pivot15);
}

}  // namespace edge_v5
