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

#include "eic_s512_dup.h"

namespace edge_v5 {

static __attribute__((noinline)) __aicore__ void ColdSmall512WideDup2InvFallback(
    GM_ADDR invGm, uint32_t cid, uint32_t nInv, uint32_t k) {
  S512BuildNewMaskFromKey(static_cast<uint8_t>(AlignUp(k, 64u) >> 6));
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  __ubuf__ const uint64_t* m64 = UbU64(S5_NEWM);
  __ubuf__ const int32_t* ord = UbI32(S5_ORDER);
  uint32_t invSh = (nInv == 4u) ? 7u : 8u;
  uint32_t slSz = 1u << invSh, lo = cid << invSh;
  if (lo >= k) return;
  uint32_t cnt = (lo + slSz <= k) ? slSz : (k - lo);
  __ubuf__ int32_t* dstInv = UbI32(0x18800u);
  int32_t rv = -1;
  for (uint32_t i = 0u; i < k; ++i) {
    rv += static_cast<int32_t>((m64[i >> 6] >> (i & 63u)) & 1ULL);
    uint32_t o = static_cast<uint32_t>(ord[i]);
    if (o >= lo && o < lo + cnt) dstInv[o - lo] = rv;
  }
  SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(0x18800u), cnt);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

static __aicore__ __attribute__((always_inline)) inline void SkewReduceOneGroupD256(
    __gm__ uint8_t* attrU8, __ubuf__ const int32_t* ordAll, uint32_t s, uint32_t e) {
  bool firstChunk = true;
  for (uint32_t p0 = s; p0 < e; p0 += 32u) {
    uint32_t tc = (p0 + 32u <= e) ? 32u : (e - p0);
    for (uint32_t j = 0u; j < tc; ++j) {
      copy_gm_to_ubuf(UbU8(0x08000u + (j << 10)),
                      attrU8 + (static_cast<uint32_t>(ordAll[p0 + j]) << 10), 0, 1, 32, 0, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    uint32_t jStart = 0u;
    if (firstChunk) {
      vadds(UbF32(0x18100u), UbF32(0x08000u), 0.0f, 4, 1, 1, 8, 8);
      jStart = 1u;
      firstChunk = false;
    }
    for (uint32_t j = jStart; j < tc; ++j) {
      pipe_barrier(PIPE_V);
      vadd(UbF32(0x18100u), UbF32(0x18100u), UbF32(0x08000u + (j << 10)), 4, 1, 1, 1, 8, 8, 8);
    }
    SetFlag<HardEvent::V_MTE2>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
  }
}

static __attribute__((noinline)) __aicore__ void ColdWideD256SkewFallback(
    GM_ADDR attrGm, GM_ADDR outAttrGm, uint32_t uLo, uint32_t uHi, uint32_t baseU) {
  __ubuf__ const int32_t* gs = UbI32(S5_GSTART);
  __ubuf__ const int32_t* ordAll = UbI32(S5_ORDER);
  __gm__ uint8_t* attrU8 = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(attrGm));
  ResetMaskNorm();
  for (uint32_t u = uLo; u < uHi; ++u) {
    SkewReduceOneGroupD256(attrU8, ordAll, static_cast<uint32_t>(gs[u]), static_cast<uint32_t>(gs[u + 1u]));
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    copy_ubuf_to_gm(outAttrGm + ((baseU + u) << 10), UbU8(0x18100u), 0, 1, 32, 0, 0);
    SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
  }
  SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
}

static __attribute__((noinline)) __aicore__ void ColdSmall512WideDup2AttrScan(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, uint64_t pack) {
  uint32_t cntN = static_cast<uint32_t>(pack & 0xFFFull);
  uint32_t sub = static_cast<uint32_t>((pack >> 12) & 0x3Full);
  uint32_t nPart = static_cast<uint32_t>((pack >> 18) & 0x3Full);
  bool fromEnd = (((pack >> 24) & 1ULL) != 0ULL);
  uint32_t outU = static_cast<uint32_t>((pack >> 25) & 0xFFFull);
  __ubuf__ const int32_t* keyUb = UbI32(S5_KEY);
  __ubuf__ const int32_t* ordUb = UbI32(S5_ORDER);
  __ubuf__ const int32_t* srcUb = UbI32(S5_SRC);
  __ubuf__ const int32_t* dstUb = UbI32(S5_DST);
  __ubuf__ int32_t* gs = UbI32(S5_GSTART);
  uint32_t uReal = 0u;
  for (uint32_t i = 0u; i < cntN; ++i) {
    if (i == 0u || keyUb[i] != keyUb[i - 1u]) gs[uReal++] = static_cast<int32_t>(i);
  }
  gs[uReal] = static_cast<int32_t>(cntN);
  uint32_t baseU = fromEnd ? (outU - uReal) : 0u;
  if (sub == 0u && uReal > 0u) {
    __ubuf__ int32_t* osUb = UbI32(S5_SSORT);
    __ubuf__ int32_t* odUb = UbI32(S5_DSORT);
    for (uint32_t u = 0u; u < uReal; ++u) {
      uint32_t oi = static_cast<uint32_t>(ordUb[gs[u]]);
      osUb[u] = srcUb[oi];
      odUb[u] = dstUb[oi];
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0); WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreB32Small(reinterpret_cast<__gm__ int32_t*>(outSrcGm) + baseU, UbU8(S5_SSORT), uReal);
    StoreB32Small(reinterpret_cast<__gm__ int32_t*>(outDstGm) + baseU, UbU8(S5_DSORT), uReal);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0); WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
  uint32_t per = uReal / nPart, rem = uReal % nPart;
  uint32_t uLo = sub * per + (sub < rem ? sub : rem);
  uint32_t uHi = uLo + per + (sub < rem ? 1u : 0u);
  if (uLo < uHi) ColdWideD256SkewFallback(attrGm, outAttrGm, uLo, uHi, baseU);
}

static __attribute__((noinline)) __aicore__ void ColdSmall512WideDup2FullFallback(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, uint64_t pack) {
  uint32_t k = static_cast<uint32_t>(pack & 0xFFFull);
  ResetMaskNorm();
  if (k < 512u) PadTailSmall(UbI32(S5_KEY), k, 512u, 0);
  Sort512IntoPing(S5_KEY, S5_IOTA, S5_PING, S5_PONG);
  vreducev2(UbU32(S5_KEY), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 1, 8, 0);
  vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 2, 8, 0);
  SetFlag<HardEvent::V_S>(EVENT_ID1);
  WaitFlag<HardEvent::V_S>(EVENT_ID1);
  ColdSmall512WideDup2AttrScan(attrGm, outSrcGm, outDstGm, outAttrGm, pack);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t S512WidePartitionBkt384(
    uint32_t k, uint32_t nodeShift, uint8_t reps64, int32_t pivot, int32_t wantSign) {
  constexpr uint32_t BKT_KEY = 0x08000u, BKT_VAL = 0x08800u;
  ResetMaskNorm();
  vshl(UbI32(S5_KEY), UbI32(S5_SRC), nodeShift, reps64, 1, 1, 8, 8);
  vsub(UbI32(S5_PONG), UbI32(S5_PONG), UbI32(S5_DST), reps64, 1, 1, 1, 8, 8, 8);
  vadds(UbI32(S5_SLTMP), UbI32(S5_SRC), -pivot, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsub(UbI32(S5_KEY), UbI32(S5_PONG), UbI32(S5_KEY), reps64, 1, 1, 1, 8, 8, 8);
  vshr(UbI32(S5_SLTMP), UbI32(S5_SLTMP), 31, reps64, 1, 1, 8, 8, false);
  pipe_barrier(PIPE_V);
  vcmpvs_eq(UbU8(S5_AUXM), UbI32(S5_SLTMP), wantSign, reps64, 1, 1, 8, 8);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(BKT_KEY), UbU32(S5_KEY), UbU32(S5_AUXM), 1, 1, 0, 8, 0);
  vreducev2(UbU32(BKT_VAL), UbU32(S5_IOTA), UbU32(S5_AUXM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
  Sort384IntoPing(BKT_KEY, BKT_VAL, S5_PING, S5_PONG);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  return PopcntMaskBits(S5_AUXM, k);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideDup2InvCore(
    GM_ADDR invGm, uint32_t cid, uint32_t k, uint32_t nodeShift, uint8_t reps64) {
  constexpr uint32_t INV_KEY = 0x18000u, INV_VAL = 0x18400u, INV_PING = 0x18800u, INV_PONG = 0x19800u;
  KeyEncodePadTailFixed<true>(S5_SRC, S5_DST, S5_KEY, S5_PONG, S5_GSTART, k, nodeShift, 8u, reps64);
  Sort512IntoPing(S5_KEY, S5_IOTA, S5_PING, S5_PONG);
  vreducev2(UbU32(S5_KEY), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 1, 8, 0);
  vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 16, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  uint32_t U = k >> 1;
  uint8_t reps32 = static_cast<uint8_t>(AlignUp(U, 32u) >> 5);
  uint8_t uReps64 = static_cast<uint8_t>(AlignUp(U, 64u) >> 6);
  vreducev2(UbU32(S5_GSTART), UbU32(S5_KEY), UbU32(S5_DUMMY), reps32, 1, 1, 8, 0);
  vreducev2(UbU32(S5_SLTMP), UbU32(S5_KEY), UbU32(S5_DUMMY), reps32, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  vcmpv_eq(UbU8(S5_AUXM), UbF32(S5_GSTART), UbF32(S5_SLTMP), uReps64, 1, 1, 1, 8, 8, 8);
  SetFlag<HardEvent::V_S>(EVENT_ID0);

  uint32_t lo = cid << 7;
  if (lo >= k) { WaitFlag<HardEvent::V_S>(EVENT_ID0); return; }
  uint32_t cnt = (lo + 128u <= k) ? 128u : (k - lo);
  FilterInvSlice128(S5_ORDER, S5_IOTA, S5_SLTMP, S5_AUXM2, INV_KEY, INV_VAL,
                    k, reps64, static_cast<int32_t>(cid));
  vector_dup(UbI32(INV_PING), 0x7F7FFFFF, 2, 1, 1, 8, 8);
  vshr(UbI32(INV_VAL), UbI32(INV_VAL), 1, 2, 1, 1, 8, 8, false);
  pipe_barrier(PIPE_V);
  vsub(UbI32(INV_KEY), UbI32(INV_PING), UbI32(INV_KEY), 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  PadTailZeroAfterSub(INV_KEY, cnt, 128u);
  Sort128InvIntoKey(INV_KEY, INV_VAL, INV_PING, INV_PONG, S5_DUMMY);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  bool allEq = MaskAllBitsSet(S5_AUXM, U);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  if (!allEq) {
    ColdSmall512WideDup2InvFallback(invGm, cid, 4u, k);
    return;
  }
  StoreB32Small(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(INV_KEY), cnt);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideDup2LoadAndVerify(
    GM_ADDR attrGm, uint32_t uB, uint32_t uLoc, uint32_t U_c, uint32_t sub) {
  uint8_t reps32 = static_cast<uint8_t>(AlignUp(uB, 32u) >> 5);
  uint8_t uReps64 = static_cast<uint8_t>(AlignUp(uB, 64u) >> 6);
  WaitFlag<HardEvent::V_S>(EVENT_ID1);
  if (U_c > 0u) {
    uint32_t M_c = U_c << 1;
    __gm__ uint8_t* attrU8 = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(attrGm));
    __ubuf__ const int32_t* ordP = UbI32(S5_ORDER) + (uLoc << 1);
    uint32_t r = 0u, dstOff = 0x08000u;
    for (; r + 1u < M_c; r += 2u) {
      uint64_t p0 = *reinterpret_cast<__ubuf__ const uint64_t*>(ordP + r);
      copy_gm_to_ubuf(UbU8(dstOff), attrU8 + (static_cast<uint32_t>(p0) << 10), 0, 1, 32, 0, 0);
      copy_gm_to_ubuf(UbU8(dstOff + 1024u), attrU8 + (static_cast<uint32_t>(p0 >> 32) << 10), 0, 1, 32, 0, 0);
      dstOff += 2048u;
    }
    if (r < M_c) {
      copy_gm_to_ubuf(UbU8(dstOff), attrU8 + (static_cast<uint32_t>(ordP[r]) << 10), 0, 1, 32, 0, 0);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID2);
  }
  pipe_barrier(PIPE_V);
  vreducev2(UbU32(S5_GSTART), UbU32(S5_KEY), UbU32(S5_DUMMY), reps32, 1, 1, 8, 0);
  vreducev2(UbU32(S5_SLTMP), UbU32(S5_KEY), UbU32(S5_DUMMY), reps32, 1, 2, 8, 0);
  if (sub <= 1u) vreducev2(UbU32(S5_OFF0), UbU32(S5_ORDER), UbU32(S5_DUMMY), reps32, 1, 1, 8, 0);
  pipe_barrier(PIPE_V);
  vcmpv_eq(UbU8(S5_AUXM), UbF32(S5_GSTART), UbF32(S5_SLTMP), uReps64, 1, 1, 1, 8, 8, 8);
  if (sub <= 1u) vshl(UbI32(S5_PONG), UbI32(S5_OFF0), 2u, uReps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vgather(UbU32(S5_SLTMP), UbU32(S5_PREV), S5_GSTART - 32u, 8, uReps64);
  if (sub <= 1u) {
    VGatherSmall(UbU32(S5_SSORT), UbU32(S5_PONG), (sub == 0u) ? S5_SRC : S5_DST, uB);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  }
  pipe_barrier(PIPE_V);
  vcmpv_ne(UbU8(S5_AUXM2), UbF32(S5_GSTART), UbF32(S5_SLTMP), uReps64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vand(UbU16(S5_AUXM), UbU16(S5_AUXM), UbU16(S5_AUXM2), 1, 1, 1, 1, 8, 8, 8);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideDup2FinishAttr(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm,
    uint32_t baseU, uint32_t uLoc, uint32_t uB, uint32_t U_c, uint32_t sub) {
  if (sub <= 1u) {
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32Small(reinterpret_cast<__gm__ int32_t*>((sub == 0u) ? outSrcGm : outDstGm) + baseU, UbU8(S5_SSORT), uB);
  }
  if (U_c == 0u) return;
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
  ResetMaskNorm();
  for (uint32_t c = 0u; c < 4u; ++c) {
    vadd(UbF32(0x1E000u) + c * 64u, UbF32(0x08000u) + c * 64u, UbF32(0x08000u) + 256u + c * 64u,
         static_cast<uint8_t>(U_c), 1, 1, 1, 32, 64, 64);
  }
  SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
  copy_ubuf_to_gm(outAttrGm + ((baseU + uLoc) << 10), UbU8(0x1E000u), 0, 1, static_cast<uint16_t>(U_c << 5), 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideDup2AttrCore(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm,
    uint32_t cid, uint32_t k, uint32_t nodeShift, uint8_t reps64, int32_t pivot) {
  uint32_t bn = static_cast<uint32_t>(GetBlockNum()), nAttr = bn - 4u, nAttrPerBkt = nAttr >> 1;
  uint32_t ac = cid - 4u, bkt = (ac < nAttrPerBkt) ? 0u : 1u;
  uint32_t cntB = S512WidePartitionBkt384(k, nodeShift, reps64, pivot, (bkt == 0u) ? -1 : 0);
  uint32_t maxBkt = (nAttrPerBkt >= 6u) ? 384u : ((nAttrPerBkt >= 4u) ? 320u : 256u);
  if (cntB > maxBkt || (k - cntB) > maxBkt || nAttrPerBkt == 0u) {
    uint64_t pk = static_cast<uint64_t>(k) | (static_cast<uint64_t>(ac) << 12) |
                  (static_cast<uint64_t>(nAttr) << 18) | (static_cast<uint64_t>(k >> 1) << 25);
    ColdSmall512WideDup2FullFallback(attrGm, outSrcGm, outDstGm, outAttrGm, pk);
    return;
  }
  vreducev2(UbU32(S5_ORDER), UbU32(S5_PING), UbU32(S5_DUMMY), 12, 1, 2, 8, 0);
  SetFlag<HardEvent::V_S>(EVENT_ID1);
  vreducev2(UbU32(S5_KEY), UbU32(S5_PING), UbU32(S5_DUMMY), 12, 1, 1, 8, 0);
  uint32_t sub = (bkt == 0u) ? ac : (ac - nAttrPerBkt);
  uint64_t scanPk = static_cast<uint64_t>(cntB) | (static_cast<uint64_t>(sub) << 12) |
                    (static_cast<uint64_t>(nAttrPerBkt) << 18) | ((bkt != 0u ? 1ULL : 0ULL) << 24) |
                    (static_cast<uint64_t>(k >> 1) << 25);
  if ((cntB & 1u) != 0u) {
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID1);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    ColdSmall512WideDup2AttrScan(attrGm, outSrcGm, outDstGm, outAttrGm, scanPk);
    return;
  }
  uint32_t uB = cntB >> 1;
  if (uB == 0u) { WaitFlag<HardEvent::V_S>(EVENT_ID1); return; }
  uint32_t uLoc = 0u, U_c = 0u;
  ComputeSubBktRange(uB, sub, nAttrPerBkt, uLoc, U_c);
  S512WideDup2LoadAndVerify(attrGm, uB, uLoc, U_c, sub);
  if (!MaskAllBitsSet(S5_AUXM, uB)) {
    if (sub <= 1u) WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    if (U_c > 0u) WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
    ColdSmall512WideDup2AttrScan(attrGm, outSrcGm, outDstGm, outAttrGm, scanPk);
    return;
  }
  uint32_t baseU = (bkt != 0u) ? ((k >> 1) - uB) : 0u;
  S512WideDup2FinishAttr(outSrcGm, outDstGm, outAttrGm, baseU, uLoc, uB, U_c, sub);
}

static __aicore__ __attribute__((always_inline)) inline void RunSmall512WideDup2Kernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, uint64_t meta) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
  uint32_t k = static_cast<uint32_t>(meta & 0x1FFFULL);
  uint32_t nodeShift = static_cast<uint32_t>((meta >> 36) & 0x1FULL);
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  bool isInv = (cid < 4u);
  constexpr uint32_t INV_KEY = 0x18000u, BKT_KEY = 0x08000u;

  LoadB32Fast512(UbU8(S5_SRC), srcGm, k);
  LoadB32Fast512(UbU8(S5_DST), dstGm, k);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  UbI32(S5_GSTART - 4u)[0] = 0;
  SeedIotaDescPrev16(UbI32(S5_IOTA), UbI32(S5_SLTMP), UbI32(S5_PREV), false, !isInv,
                     S5_KEY - 4u, S5_INV - 4u, S5_SCR, S5_NEWM);
  GrowIotaDescPrev16To512(UbI32(S5_IOTA), UbI32(S5_SLTMP), UbI32(S5_PREV), S5_PONG, reps64,
                          false, !isInv, isInv ? INV_KEY : BKT_KEY, isInv ? 2u : 16u);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (isInv) {
    S512WideDup2InvCore(invGm, cid, k, nodeShift, reps64);
    return;
  }
  int32_t pivot = static_cast<int32_t>(((meta >> 41) & 0x7FFFFFULL) >> 1);
  S512WideDup2AttrCore(attrGm, outSrcGm, outDstGm, outAttrGm, cid, k, nodeShift, reps64, pivot);
}

}  // namespace edge_v5
