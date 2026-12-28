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

#include "eic_sort_prim.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void ShellSortPairsGap(
    __ubuf__ int32_t* dp, __ubuf__ int32_t* op, uint32_t lo, uint32_t hi, uint32_t gap) {
  for (uint32_t i = lo + gap; i < hi; ++i) {
    int32_t dv = dp[i], ov = op[i];
    uint32_t j = i;
    while (j >= lo + gap && dp[j - gap] > dv) {
      dp[j] = dp[j - gap];
      op[j] = op[j - gap];
      j -= gap;
    }
    dp[j] = dv;
    op[j] = ov;
  }
}

static __aicore__ __attribute__((always_inline)) inline void ShellSortPairsByDst(
    __ubuf__ int32_t* dp, __ubuf__ int32_t* op, uint32_t lo, uint32_t hi) {
  uint32_t runN = hi - lo;
  if (runN == 2u) {
    int32_t d0 = dp[lo]; dp[lo] = dp[lo + 1u]; dp[lo + 1u] = d0;
    int32_t o0 = op[lo]; op[lo] = op[lo + 1u]; op[lo + 1u] = o0;
    return;
  }
  for (uint32_t gap = (runN > 24u ? (runN >> 1) : 1u); gap > 0u; gap >>= 1) {
    ShellSortPairsGap(dp, op, lo, hi, gap);
  }
}

static __aicore__ __attribute__((always_inline)) inline void FixDstInversionRun(
    __ubuf__ uint64_t* eq64, __ubuf__ int32_t* dp, __ubuf__ int32_t* op,
    uint32_t pos, uint32_t k, uint32_t& lastHi) {
  if (pos < lastHi) return;
  uint32_t lo = pos - 1u;
  while (lo > 0u && ((eq64[lo >> 6] >> (lo & 63u)) & 1ULL) != 0ULL) --lo;
  uint32_t hi = pos + 1u;
  while (hi < k && ((eq64[hi >> 6] >> (hi & 63u)) & 1ULL) != 0ULL) ++hi;
  ShellSortPairsByDst(dp, op, lo, hi);
  lastHi = hi;
}

static __aicore__ __attribute__((always_inline)) inline void FixDstInversionScanAll(
    __ubuf__ uint64_t* eq64, __ubuf__ uint64_t* inv64,
    __ubuf__ int32_t* dp, __ubuf__ int32_t* op, uint32_t k) {
  uint32_t nWords64 = (k + 63u) >> 6;
  uint32_t lastHi = 0u;
  for (uint32_t w = 0u; w < nWords64; ++w) {
    uint64_t bits = inv64[w];
    if (w + 1u == nWords64 && (k & 63u) != 0u) bits &= (1ULL << (k & 63u)) - 1ULL;
    while (bits != 0ULL) {
      uint32_t b = Ctz64Fast(bits);
      bits &= bits - 1ULL;
      FixDstInversionRun(eq64, dp, op, (w << 6) + b, k, lastHi);
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void ShellSortOrdGap(
    __ubuf__ int32_t* ord, __ubuf__ const int32_t* dstUb,
    uint32_t lo, uint32_t hi, uint32_t gap, bool& ordMod) {
  for (uint32_t i = lo + gap; i < hi; ++i) {
    int32_t oi = ord[i], di = dstUb[oi];
    uint32_t j = i;
    while (j >= lo + gap && dstUb[ord[j - gap]] > di) {
      ord[j] = ord[j - gap];
      j -= gap;
      ordMod = true;
    }
    ord[j] = oi;
  }
}

static __aicore__ __attribute__((always_inline)) inline void ShellSortOrdByDst(
    __ubuf__ int32_t* ord, __ubuf__ const int32_t* dstUb,
    uint32_t lo, uint32_t hi, bool& ordMod) {
  uint32_t runN = hi - lo;
  if (runN == 2u) {
    int32_t o0 = ord[lo], o1 = ord[lo + 1u];
    if (dstUb[o0] > dstUb[o1]) {
      ord[lo] = o1; ord[lo + 1u] = o0; ordMod = true;
    }
    return;
  }
  for (uint32_t gap = (runN > 24u ? (runN >> 1) : 1u); gap > 0u; gap >>= 1) {
    ShellSortOrdGap(ord, dstUb, lo, hi, gap, ordMod);
  }
}

static __aicore__ __attribute__((always_inline)) inline void InsertSortOrdByDst(
    __ubuf__ int32_t* ord, __ubuf__ const int32_t* dstUb,
    uint32_t lo, uint32_t hi, bool useDesc, bool& mod) {
  for (uint32_t i = lo + 1u; i < hi; ++i) {
    int32_t oi = ord[i];
    int32_t di = dstUb[useDesc ? (0x7F7FFFFF - oi) : oi];
    uint32_t j = i;
    while (j > lo) {
      int32_t op = ord[j - 1u];
      if (dstUb[useDesc ? (0x7F7FFFFF - op) : op] <= di) break;
      ord[j] = op;
      --j;
      mod = true;
    }
    ord[j] = oi;
  }
}

static __aicore__ __attribute__((always_inline)) inline bool MaskAnyBitSet(uint32_t maskOff, uint32_t n) {
  __ubuf__ const uint64_t* m64 = UbU64(maskOff);
  uint32_t full = n >> 6, tail = n & 63u;
  uint64_t acc = 0ULL;
  for (uint32_t w = 0u; w < full; ++w) acc |= m64[w];
  if (tail != 0u) acc |= (m64[full] & ((1ULL << tail) - 1ULL));
  return acc != 0ULL;
}

static __aicore__ __attribute__((always_inline)) inline bool MaskAllBitsSet(uint32_t maskOff, uint32_t n) {
  __ubuf__ const uint64_t* m64 = UbU64(maskOff);
  uint32_t full = n >> 6, tail = n & 63u;
  uint64_t acc = ~0ULL;
  for (uint32_t w = 0u; w < full; ++w) acc &= m64[w];
  if (tail != 0u) acc &= (m64[full] | ~((1ULL << tail) - 1ULL));
  return acc == ~0ULL;
}

static __aicore__ __attribute__((always_inline)) inline void Sort512IntoPing(
    uint32_t keyOff, uint32_t valOff, uint32_t pingOff, uint32_t pongOff) {
  vbitsort(UbF32(pingOff), UbF32(keyOff), UbU32(valOff), 16);
  pipe_barrier(PIPE_V);
  MrgSort4Quad(pongOff, pingOff, 256u, 4u, 32u);
  pipe_barrier(PIPE_V);
  MrgSort4Quad(pingOff, pongOff, 1024u, 1u, 128u);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Sort128InvIntoKey(
    uint32_t invKeyOff, uint32_t invValOff, uint32_t invPingOff, uint32_t invPongOff, uint32_t dummyOff) {
  vbitsort(UbF32(invPingOff), UbF32(invKeyOff), UbU32(invValOff), 4);
  pipe_barrier(PIPE_V);
  MrgSort4Quad(invPongOff, invPingOff, 256u, 1u, 32u);
  pipe_barrier(PIPE_V);
  vreducev2(UbU32(invKeyOff), UbU32(invPongOff), UbU32(dummyOff), 4, 1, 2, 8, 0);
}

static __aicore__ __attribute__((always_inline)) inline void FewDupAccumQuad128(
    uint32_t invValOff, uint32_t fdT0, uint32_t fdAcc,
    int32_t d0, int32_t d1, int32_t d2, int32_t d3) {
  uint32_t fdT1 = fdT0 + 0x200u, fdT2 = fdT0 + 0x400u, fdT3 = fdT0 + 0x600u;
  vadds(UbI32(fdT0), UbI32(invValOff), -d0, 2, 1, 1, 8, 8);
  vadds(UbI32(fdT1), UbI32(invValOff), -d1, 2, 1, 1, 8, 8);
  vadds(UbI32(fdT2), UbI32(invValOff), -d2, 2, 1, 1, 8, 8);
  vadds(UbI32(fdT3), UbI32(invValOff), -d3, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vshr(UbI32(fdT0), UbI32(fdT0), 31, 2, 1, 1, 8, 8, false);
  vshr(UbI32(fdT1), UbI32(fdT1), 31, 2, 1, 1, 8, 8, false);
  vshr(UbI32(fdT2), UbI32(fdT2), 31, 2, 1, 1, 8, 8, false);
  vshr(UbI32(fdT3), UbI32(fdT3), 31, 2, 1, 1, 8, 8, false);
  pipe_barrier(PIPE_V);
  vadd(UbI32(fdT0), UbI32(fdT0), UbI32(fdT1), 2, 1, 1, 1, 8, 8, 8);
  vadd(UbI32(fdT2), UbI32(fdT2), UbI32(fdT3), 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(UbI32(fdT0), UbI32(fdT0), UbI32(fdT2), 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(UbI32(fdAcc), UbI32(fdAcc), UbI32(fdT0), 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void ApplyFewDupRankAdjust128(
    uint32_t invValOff, uint32_t dposOff, uint32_t nDups, bool fastPair2, uint32_t fdBase = 0x08000u) {
  if (nDups == 0u) return;
  uint32_t fdT0 = fdBase, fdT1 = fdBase + 0x200u, fdAcc = fdBase + 0x800u;
  __ubuf__ const int32_t* dp = UbI32(dposOff);
  if (fastPair2 && nDups == 2u) {
    vadds(UbI32(fdT0), UbI32(invValOff), -dp[0], 2, 1, 1, 8, 8);
    vadds(UbI32(fdT1), UbI32(invValOff), -dp[1], 2, 1, 1, 8, 8);
    vadds(UbI32(invValOff), UbI32(invValOff), -2, 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vshr(UbI32(fdT0), UbI32(fdT0), 31, 2, 1, 1, 8, 8, false);
    vshr(UbI32(fdT1), UbI32(fdT1), 31, 2, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
    vadd(UbI32(fdT0), UbI32(fdT0), UbI32(fdT1), 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vsub(UbI32(invValOff), UbI32(invValOff), UbI32(fdT0), 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    return;
  }
  vector_dup(UbI32(fdAcc), static_cast<int32_t>(nDups), 2, 1, 1, 8, 8);
  uint32_t j = 0u;
  for (; j + 3u < nDups; j += 4u) {
    FewDupAccumQuad128(invValOff, fdT0, fdAcc, dp[j], dp[j + 1u], dp[j + 2u], dp[j + 3u]);
  }
  for (; j < nDups; ++j) {
    vadds(UbI32(fdT0), UbI32(invValOff), -dp[j], 2, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vshr(UbI32(fdT0), UbI32(fdT0), 31, 2, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
    vadd(UbI32(fdAcc), UbI32(fdAcc), UbI32(fdT0), 2, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  vsub(UbI32(invValOff), UbI32(invValOff), UbI32(fdAcc), 2, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void FilterInvSlice128(
    uint32_t orderOff, uint32_t valSrcOff, uint32_t sltmpOff, uint32_t maskOff,
    uint32_t invKeyOff, uint32_t invValOff, uint32_t k, uint8_t reps64, int32_t targetBkt) {
  vshr(UbI32(sltmpOff), UbI32(orderOff), 7, reps64, 1, 1, 8, 8, false);
  pipe_barrier(PIPE_V);
  vcmpvs_eq(UbU8(maskOff), UbI32(sltmpOff), targetBkt, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(invKeyOff), UbU32(orderOff), UbU32(maskOff), 1, 1, 0, 8, 0);
  vreducev2(UbU32(invValOff), UbU32(valSrcOff), UbU32(maskOff), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Sort2048IntoPong(
    uint32_t keyOff, uint32_t valOff, uint32_t pingOff, uint32_t pongOff) {
  vbitsort(UbF32(pingOff), UbF32(keyOff), UbU32(valOff), 64);
  pipe_barrier(PIPE_V);
  MrgSort4Quad(pongOff, pingOff, 256u, 16u, 32u);
  pipe_barrier(PIPE_V);
  MrgSort4Quad(pingOff, pongOff, 1024u, 4u, 128u);
  pipe_barrier(PIPE_V);
  MrgSort4Quad(pongOff, pingOff, 4096u, 1u, 512u);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void ComputeAlignedAttrRange(
    uint32_t U, uint32_t d, uint32_t attrCid, uint32_t attrCores,
    uint32_t& uLo, uint32_t& uHi) {
  uint32_t rowBytes = d << 2;
  const uint32_t safeRowB = (rowBytes > 0u) ? rowBytes : 4u;
  const uint32_t safeAttrCores = (attrCores > 0u) ? attrCores : 1u;
  uint32_t alignU = 1u;
  if (rowBytes > 0u && rowBytes < 512u) {
    if ((rowBytes & (rowBytes - 1u)) == 0u) {
      alignU = 512u >> static_cast<uint32_t>(63 - clz(static_cast<uint64_t>(rowBytes)));
    } else if ((512u % safeRowB) == 0u) {
      alignU = 512u / safeRowB;
    }
  }
  const uint32_t safeAlignU = (alignU > 0u) ? alignU : 1u;
  uint32_t blocksU = (U + safeAlignU - 1u) / safeAlignU;
  uint32_t bPer = blocksU / safeAttrCores, bRem = blocksU % safeAttrCores;
  uint32_t bLo = attrCid * bPer + (attrCid < bRem ? attrCid : bRem);
  uint32_t bHi = bLo + bPer + (attrCid < bRem ? 1u : 0u);
  uLo = bLo * alignU;
  uHi = bHi * alignU;
  if (uLo > U) uLo = U;
  if (uHi > U) uHi = U;
}

static __aicore__ __attribute__((always_inline)) inline void ResolveKey30RunsScalar(
    __ubuf__ const int32_t* keyUb, __ubuf__ int32_t* ord, __ubuf__ const int32_t* dstUb, uint32_t n) {
  bool dummyMod = false;
  uint32_t pos = 0u;
  while (pos < n) {
    uint32_t hi = pos + 1u;
    while (hi < n && keyUb[hi] == keyUb[pos]) ++hi;
    if (hi - pos > 1u) ShellSortOrdByDst(ord, dstUb, pos, hi, dummyMod);
    pos = hi;
  }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t CountUniqueSortedScalar(
    __ubuf__ const int32_t* ord, __ubuf__ const int32_t* srcUb,
    __ubuf__ const int32_t* dstUb, __ubuf__ int32_t* gs, uint32_t n) {
  uint32_t uReal = 0u;
  int32_t prevS = -1, prevD = -1;
  for (uint32_t i = 0u; i < n; ++i) {
    int32_t oi = ord[i], si = srcUb[oi], di = dstUb[oi];
    if (i == 0u || si != prevS || di != prevD) {
      gs[uReal++] = static_cast<int32_t>(i);
      prevS = si;
      prevD = di;
    }
  }
  gs[uReal] = static_cast<int32_t>(n);
  return uReal;
}

template <uint32_t SHIFT, uint16_t BLKS>
static __aicore__ __attribute__((always_inline)) inline void LoadAlignedRows8x(
    __gm__ uint8_t* attrU8, __ubuf__ const int32_t* ordP, uint32_t count, uint32_t ubBase) {
  constexpr uint32_t STEP = 1u << SHIFT;
  uint32_t r = 0u, dstOff = ubBase;
  if (count > 0u && (reinterpret_cast<uint64_t>(ordP) & 7ULL) != 0ULL) {
    copy_gm_to_ubuf(UbU8(dstOff), attrU8 + (static_cast<uint32_t>(ordP[0]) << SHIFT), 0, 1, BLKS, 0, 0);
    r = 1u;
    dstOff += STEP;
  }
  for (; r + 7u < count; r += 8u) {
    __ubuf__ const uint64_t* o64 = reinterpret_cast<__ubuf__ const uint64_t*>(ordP + r);
    uint64_t p0 = o64[0], p1 = o64[1], p2 = o64[2], p3 = o64[3];
    copy_gm_to_ubuf(UbU8(dstOff), attrU8 + (static_cast<uint32_t>(p0) << SHIFT), 0, 1, BLKS, 0, 0);
    copy_gm_to_ubuf(UbU8(dstOff + STEP), attrU8 + (static_cast<uint32_t>(p0 >> 32) << SHIFT), 0, 1, BLKS, 0, 0);
    copy_gm_to_ubuf(UbU8(dstOff + STEP * 2u), attrU8 + (static_cast<uint32_t>(p1) << SHIFT), 0, 1, BLKS, 0, 0);
    copy_gm_to_ubuf(UbU8(dstOff + STEP * 3u), attrU8 + (static_cast<uint32_t>(p1 >> 32) << SHIFT), 0, 1, BLKS, 0, 0);
    copy_gm_to_ubuf(UbU8(dstOff + STEP * 4u), attrU8 + (static_cast<uint32_t>(p2) << SHIFT), 0, 1, BLKS, 0, 0);
    copy_gm_to_ubuf(UbU8(dstOff + STEP * 5u), attrU8 + (static_cast<uint32_t>(p2 >> 32) << SHIFT), 0, 1, BLKS, 0, 0);
    copy_gm_to_ubuf(UbU8(dstOff + STEP * 6u), attrU8 + (static_cast<uint32_t>(p3) << SHIFT), 0, 1, BLKS, 0, 0);
    copy_gm_to_ubuf(UbU8(dstOff + STEP * 7u), attrU8 + (static_cast<uint32_t>(p3 >> 32) << SHIFT), 0, 1, BLKS, 0, 0);
    dstOff += STEP * 8u;
  }
  for (; r < count; ++r) {
    copy_gm_to_ubuf(UbU8(dstOff), attrU8 + (static_cast<uint32_t>(ordP[r]) << SHIFT), 0, 1, BLKS, 0, 0);
    dstOff += STEP;
  }
}

static __aicore__ __attribute__((always_inline)) inline void ComputeSubBktRange(
    uint32_t uB, uint32_t sub, uint32_t nAttrPerBkt, uint32_t& uLoc, uint32_t& U_c) {
  uint32_t per = (nAttrPerBkt == 8u) ? (uB >> 3) : (uB / nAttrPerBkt);
  uint32_t rem = uB - per * nAttrPerBkt;
  uLoc = sub * per + (sub < rem ? sub : rem);
  U_c = per + (sub < rem ? 1u : 0u);
}

}  // namespace edge_v5
