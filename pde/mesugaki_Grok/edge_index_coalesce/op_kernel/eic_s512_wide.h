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
#include "eic_s512_ub_run.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void StreamWide512ReduceAndStore(
    __gm__ float* outAttrGm, __ubuf__ const int32_t* gStartUb,
    uint32_t uLo, uint32_t U_c, uint32_t rLo, uint32_t M_c, uint32_t d, uint32_t pitch,
    bool allDup2, uint32_t wIn, uint32_t wOut) {
  if (M_c == U_c) {
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    StoreRowsF32(outAttrGm + static_cast<uint64_t>(uLo) * d, UbF32(wIn), U_c, d, pitch);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    return;
  }
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  __ubuf__ float* inF = UbF32(wIn);
  __ubuf__ float* outF = UbF32(wOut);
  if (allDup2) ReduceAllDup2Ub(outF, inF, U_c, pitch);
  else if (M_c <= 64u && pitch >= 64u) ReduceMixedMaskAt(S5_NEWM, outF, inF, rLo, M_c, pitch);
  else if (pitch <= 64u) ReduceMixedSmallPitchCold2k(gStartUb, uLo, U_c, rLo, pitch, inF, outF);
  else ReduceMixedLargePitchUb(gStartUb, uLo, U_c, rLo, pitch, inF, outF);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreRowsF32(outAttrGm + static_cast<uint64_t>(uLo) * d, outF, U_c, d, pitch);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void StreamAttrWide512(
    __gm__ const float* attrGm, __gm__ float* outAttrGm,
    uint32_t uLo, uint32_t uHi, uint32_t d, bool allUnique, bool allDup2) {
  if (uLo >= uHi || d == 0u) return;
  constexpr uint32_t W5_IN = 0x08000u, W5_OUT = 0x1A100u;
  __ubuf__ const int32_t* orderUb = UbI32(S5_ORDER);
  __ubuf__ const int32_t* gStartUb = UbI32(S5_GSTART);
  uint32_t pitch = AlignUp(d, 8u), pitchBytes = pitch << 2, U_c = uHi - uLo;
  uint32_t rLo = allUnique ? uLo : (allDup2 ? (uLo << 1) : static_cast<uint32_t>(gStartUb[uLo]));
  uint32_t rHi = allUnique ? uHi : (allDup2 ? (uHi << 1) : static_cast<uint32_t>(gStartUb[uHi]));
  uint32_t M_c = rHi - rLo;
  if (static_cast<uint64_t>(M_c) * static_cast<uint64_t>(pitchBytes) > 73728ULL ||
      static_cast<uint64_t>(U_c) * static_cast<uint64_t>(pitchBytes) > 73728ULL) {
    StreamAttrFallback2k(attrGm, outAttrGm, orderUb, gStartUb, uLo, uHi, d, allUnique);
    return;
  }
  bool alignedRow = ((d & 7u) == 0u) && ((reinterpret_cast<uint64_t>(attrGm) & 31ULL) == 0ULL);
  __gm__ uint8_t* attrU8 = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(attrGm));
  __ubuf__ const int32_t* ordP = orderUb + rLo;
  if (alignedRow) {
    uint32_t rowBytes = d << 2;
    if (rowBytes == 1024u) LoadAlignedRows8x<10u, 32u>(attrU8, ordP, M_c, W5_IN);
    else LoadRowsFast2k(attrU8, ordP, M_c, rowBytes, static_cast<uint16_t>(d >> 3), W5_IN);
  } else {
    LoadUnalignedLinearCold2k(attrGm, ordP, M_c, d, pitchBytes, W5_IN);
  }
  StreamWide512ReduceAndStore(outAttrGm, gStartUb, uLo, U_c, rLo, M_c, d, pitch, allDup2, W5_IN, W5_OUT);
}

static __aicore__ __attribute__((always_inline)) inline void S512WideComputeRange(
    const SmallPlan& p, uint32_t U, uint32_t attrCid, uint32_t attrCores,
    uint32_t& uLo, uint32_t& uHi) {
  if (p.uSplit != 0u && U == p.outU) {
    uint32_t per = p.uSplit >> 16, rem = p.uSplit & 0xFFFFu;
    uLo = attrCid * per + (attrCid < rem ? attrCid : rem);
    uHi = uLo + per + (attrCid < rem ? 1u : 0u);
    if (uLo > U) uLo = U;
    if (uHi > U) uHi = U;
    return;
  }
  ComputeAlignedAttrRange(U, p.d, attrCid, attrCores, uLo, uHi);
}

static __aicore__ __attribute__((always_inline)) inline bool S512WideLoadAndCheckSame(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm,
    GM_ADDR outAttrGm, GM_ADDR invGm, const SmallPlan& p, uint32_t cid, uint32_t cores, bool knownUGt1) {
  bool needMte2S = (!knownUGt1) || (p.nodes > KEY_MAX_NODE_1PASS);
  LoadB32Fast512(UbU8(S5_SRC), srcGm, p.k);
  LoadB32Fast512(UbU8(S5_DST), dstGm, p.k);
  if (needMte2S) SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (knownUGt1) S512PreSeedIotaAndPong(static_cast<uint8_t>(AlignUp(p.k, 64u) >> 6));
  if (needMte2S) WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (knownUGt1) return false;
  int32_t s0 = UbI32(S5_SRC)[0], d0 = UbI32(S5_DST)[0];
  if (!CheckAllSameUb(UbI32(S5_SRC), UbI32(S5_DST), S5_NEWM, S5_AUXM, p.k, s0, d0)) return false;
  RunSmall2kAllSameCold(attrGm, outSrcGm, outDstGm, outAttrGm, invGm, p.k, p.d, s0, d0, cid, cores);
  return true;
}

static __aicore__ __attribute__((always_inline)) inline void S512WideRunAttr(
    GM_ADDR attrGm, GM_ADDR outAttrGm, const SmallPlan& p, uint32_t U,
    uint32_t cid, uint32_t cores, uint32_t invCores, bool outInSorted, bool allDup2) {
  uint32_t attrCores = (cores > invCores) ? (cores - invCores) : 1u;
  uint32_t attrCid = (cores > invCores) ? (cid - invCores) : 0u;
  uint32_t uLo = 0u, uHi = 0u;
  S512WideComputeRange(p, U, attrCid, attrCores, uLo, uHi);
  if (outInSorted) {
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
  }
  StreamAttrWide512(reinterpret_cast<__gm__ const float*>(attrGm), reinterpret_cast<__gm__ float*>(outAttrGm),
                    uLo, uHi, p.d, outInSorted, allDup2);
}

static __aicore__ __attribute__((always_inline)) inline void RunSmall512WideKernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, SmallPlan p) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx()), cores = static_cast<uint32_t>(GetBlockNum());
  uint32_t invCores = p.mode & 15u, nodeShift = (p.mode >> 8) & 31u;
  bool knownUGt1 = ((p.mode >> 6) & 1u) != 0u, knownAllUnique = ((p.mode >> 7) & 1u) != 0u;
  bool doMeta = (cid == 0u), doInv = (cid < invCores);
  bool doAttr = (p.d > 0u) && ((cores == 1u) || (cid >= invCores));
  if (S512WideLoadAndCheckSame(srcGm, dstGm, attrGm, outSrcGm, outDstGm, outAttrGm, invGm, p, cid, cores, knownUGt1)) {
    return;
  }
  bool outInSorted = false, pairsReady = false;
  uint32_t U = SortAndDedup512(p.k, p.nodes, nodeShift, knownUGt1, knownAllUnique, doMeta, outInSorted, pairsReady);
  bool allDup2 = (!outInSorted) && CheckAllDup2Mask(S5_NEWM, p.k, U);
  bool overlapMetaWithInv = doMeta && doInv && (!doAttr);
  if (doMeta) {
    EmitMetaOnly512(U, outInSorted, pairsReady, !overlapMetaWithInv, outSrcGm, outDstGm);
    if (!doInv && !doAttr) return;
  }
  if (doInv) {
    EmitInvPipeV512(p.k, U, outInSorted, allDup2, cid, invCores, invGm);
    if (overlapMetaWithInv) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    if (!doAttr) return;
  }
  if (doAttr) S512WideRunAttr(attrGm, outAttrGm, p, U, cid, cores, invCores, outInSorted, allDup2);
}

}  // namespace edge_v5
