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

#include "eic_s4k_attr.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void CoalesceFullUbSmallDGroup(
    __ubuf__ float* dstRow, __ubuf__ float* allF, __ubuf__ const int32_t* orderUb,
    uint32_t lo, uint32_t hi, uint32_t d) {
  uint32_t r0 = static_cast<uint32_t>(orderUb[lo]);
  if (hi == lo + 1u) {
    vadds(dstRow, allF + r0 * d, 0.0f, 1, 1, 1, 8, 8);
    return;
  }
  if (hi == lo + 2u) {
    vadd(dstRow, allF + r0 * d, allF + static_cast<uint32_t>(orderUb[lo + 1u]) * d, 1, 1, 1, 1, 8, 8, 8);
    return;
  }
  vadds(dstRow, allF + r0 * d, 0.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  for (uint32_t r = lo + 1u; r < hi; ++r) {
    vadd(dstRow, dstRow, allF + static_cast<uint32_t>(orderUb[r]) * d, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
}

static __aicore__ __attribute__((always_inline)) inline void CoalesceFullUbLargeDGroup(
    __ubuf__ float* dstRow, __ubuf__ float* allF, __ubuf__ const int32_t* orderUb,
    uint32_t lo, uint32_t hi, uint32_t d) {
  uint32_t r0 = static_cast<uint32_t>(orderUb[lo]);
  if (hi == lo + 1u) {
    CopyUbF32(dstRow, allF + r0 * d, d);
    return;
  }
  if (hi == lo + 2u) {
    VAddF32(dstRow, allF + r0 * d, allF + static_cast<uint32_t>(orderUb[lo + 1u]) * d, d);
    return;
  }
  CopyUbF32(dstRow, allF + r0 * d, d);
  pipe_barrier(PIPE_V);
  for (uint32_t r = lo + 1u; r < hi; ++r) {
    VAddF32(dstRow, dstRow, allF + static_cast<uint32_t>(orderUb[r]) * d, d);
    pipe_barrier(PIPE_V);
  }
}

static __aicore__ __attribute__((always_inline)) inline void CoalesceFullUbAlignedChunk(
    __ubuf__ float* allF, __ubuf__ float* outF, __ubuf__ const int32_t* orderUb,
    __ubuf__ const int32_t* gStartUb, uint32_t uBase, uint32_t uTake, uint32_t d, bool allUnique) {
  if (d <= 64u) {
    set_mask_norm();
    set_vector_mask(0ULL, (d == 64u) ? ~0ULL : ((1ULL << d) - 1ULL));
    for (uint32_t g = 0u; g < uTake; ++g) {
      uint32_t u = uBase + g;
      if (allUnique) {
        vadds(outF + g * d, allF + static_cast<uint32_t>(orderUb[u]) * d, 0.0f, 1, 1, 1, 8, 8);
      } else {
        CoalesceFullUbSmallDGroup(outF + g * d, allF, orderUb,
                                  static_cast<uint32_t>(gStartUb[u]), static_cast<uint32_t>(gStartUb[u + 1u]), d);
      }
    }
    ResetMaskNorm();
    return;
  }
  for (uint32_t g = 0u; g < uTake; ++g) {
    uint32_t u = uBase + g;
    if (allUnique) {
      CopyUbF32(outF + g * d, allF + static_cast<uint32_t>(orderUb[u]) * d, d);
    } else {
      CoalesceFullUbLargeDGroup(outF + g * d, allF, orderUb,
                                static_cast<uint32_t>(gStartUb[u]), static_cast<uint32_t>(gStartUb[u + 1u]), d);
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void CoalesceFullUbScalarGroup(
    __ubuf__ float* dstRow, __ubuf__ float* allF, __ubuf__ const int32_t* orderUb,
    uint32_t lo, uint32_t hi, uint32_t d) {
  __ubuf__ float* s0 = allF + static_cast<uint32_t>(orderUb[lo]) * d;
  for (uint32_t c = 0u; c < d; ++c) dstRow[c] = s0[c];
  for (uint32_t r = lo + 1u; r < hi; ++r) {
    __ubuf__ float* sr = allF + static_cast<uint32_t>(orderUb[r]) * d;
    for (uint32_t c = 0u; c < d; ++c) dstRow[c] += sr[c];
  }
}

static __aicore__ __attribute__((always_inline)) inline void CoalesceFullAttrInUb(
    __gm__ const float* attrGm, __gm__ float* outAttrGm,
    __ubuf__ const int32_t* orderUb, __ubuf__ const int32_t* gStartUb,
    uint32_t k, uint32_t uLo, uint32_t uHi, uint32_t d, bool allUnique) {
  if (uLo >= uHi || d == 0u) return;
  constexpr uint32_t UB_OUT = 0x08800u, UB_ALL = 0x10C00u;
  LoadB32(UbU8(UB_ALL), attrGm, k * d);
  uint32_t maxOutRows = 32768u / (d << 2);
  if (maxOutRows == 0u) maxOutRows = 1u;
  __ubuf__ float* allF = UbF32(UB_ALL);
  __ubuf__ float* outF = UbF32(UB_OUT);

  if ((d & 7u) == 0u) {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    for (uint32_t uBase = uLo; uBase < uHi; uBase += maxOutRows) {
      uint32_t uTake = (uHi - uBase) < maxOutRows ? (uHi - uBase) : maxOutRows;
      CoalesceFullUbAlignedChunk(allF, outF, orderUb, gStartUb, uBase, uTake, d, allUnique);
      pipe_barrier(PIPE_V);
      SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
      StoreB32(outAttrGm + static_cast<uint64_t>(uBase) * d, UbU8(UB_OUT), uTake * d);
      SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
    return;
  }
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  for (uint32_t uBase = uLo; uBase < uHi; uBase += maxOutRows) {
    uint32_t uTake = (uHi - uBase) < maxOutRows ? (uHi - uBase) : maxOutRows;
    for (uint32_t g = 0u; g < uTake; ++g) {
      uint32_t u = uBase + g;
      uint32_t lo = allUnique ? u : static_cast<uint32_t>(gStartUb[u]);
      uint32_t hi = allUnique ? (u + 1u) : static_cast<uint32_t>(gStartUb[u + 1u]);
      CoalesceFullUbScalarGroup(outF + g * d, allF, orderUb, lo, hi, d);
    }
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreB32(outAttrGm + static_cast<uint64_t>(uBase) * d, UbU8(UB_OUT), uTake * d);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void S4kEmitAllSame(
    GM_ADDR attrGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm,
    uint32_t k, uint32_t d, int32_t s0, int32_t d0, uint32_t cid, uint32_t cores) {
  if (cid == 0u) {
    UbI32(U_SRC)[0] = s0;
    UbI32(U_DST)[0] = d0;
    DupI32(UbI32(U_KEY), 0, AlignUp(k, 64u));
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32(outSrcGm, UbU8(U_SRC), 1u);
    StoreB32(outDstGm, UbU8(U_DST), 1u);
    StoreB32(invGm, UbU8(U_KEY), k);
  }
  if (d > 0u && ((cores == 1u) || (cid == 1u))) {
    uint32_t maxRows = 65536u / (d << 2);
    if (maxRows == 0u) maxRows = 1u;
    uint32_t pitch = AlignUp(d, 8u);
    __ubuf__ float* acc = UbF32(U_PING);
    DupF32(acc, 0.0f, pitch);
    pipe_barrier(PIPE_V);
    for (uint32_t r = 0u; r < k; r += maxRows) {
      uint32_t take = (k - r) < maxRows ? (k - r) : maxRows;
      LoadB32(UbU8(0x18C00u), reinterpret_cast<__gm__ const float*>(attrGm) + static_cast<uint64_t>(r) * d, take * d);
      SetFlag<HardEvent::MTE2_V>(EVENT_ID2); WaitFlag<HardEvent::MTE2_V>(EVENT_ID2);
      TreeSumTightInPlace(UbF32(0x18C00u), take, d);
      VAddF32(acc, acc, UbF32(0x18C00u), pitch);
      pipe_barrier(PIPE_V);
      SetFlag<HardEvent::V_MTE2>(EVENT_ID2); WaitFlag<HardEvent::V_MTE2>(EVENT_ID2);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2); WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    StoreB32(outAttrGm, UbU8(U_PING), d);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID2); WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
  }
  if (cid == 0u) { SetFlag<HardEvent::MTE3_S>(EVENT_ID0); WaitFlag<HardEvent::MTE3_S>(EVENT_ID0); }
}

static __aicore__ __attribute__((always_inline)) inline bool S4kHandleMetaAndInv(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR invGm,
    uint32_t cid, uint32_t cores, uint32_t invCores, uint32_t k, uint32_t U, bool outInSorted) {
  if (invCores >= 2u) {
    if (cid >= invCores) return false;
    bool hasPending = false;
    if (cid == 0u) {
      SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
      StoreB32(outSrcGm, UbU8(U_SSORT), U);
      StoreB32(outDstGm, UbU8(U_DSORT), U);
      SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
      hasPending = true;
    }
    BuildInverseSliceMc(k, outInSorted, cid, invCores, invGm, hasPending);
    return true;
  }
  if (cid != 0u) return false;
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0); WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32(outSrcGm, UbU8(U_SSORT), U);
  StoreB32(outDstGm, UbU8(U_DSORT), U);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
  bool mte3Pending = !BuildInverseSortRaw(k, outInSorted, true);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1); WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32(invGm, UbU8(U_KEY), k);
  if (mte3Pending) WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1); WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
  return cores >= 2u;
}

static __aicore__ __attribute__((always_inline)) inline void RunSmallMcKernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, SmallPlan p) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx()), cores = static_cast<uint32_t>(GetBlockNum());
  bool fullUbAttr = (p.mode & 1u) != 0u;
  uint32_t invCores = (p.mode >> 1);
  if (invCores > cores) invCores = cores;

  LoadB32(UbU8(U_SRC), srcGm, p.k);
  LoadB32(UbU8(U_DST), dstGm, p.k);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  PreSeedDuringMte2(U_IOTA64, U_PREV64, U_KEY - 4u, U_INV - 4u);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);

  int32_t s0 = UbI32(U_SRC)[0], d0 = UbI32(U_DST)[0];
  if (p.nodes <= 1u || CheckAllSameUb(UbI32(U_SRC), UbI32(U_DST), U_NEWM, U_AUXM, p.k, s0, d0)) {
    S4kEmitAllSame(attrGm, outSrcGm, outDstGm, outAttrGm, invGm, p.k, p.d, s0, d0, cid, cores);
    return;
  }
  bool outInSorted = false;
  uint32_t U = SortAndDedupUbRaw(p.k, p.nodes, cid == 0u, true, outInSorted);
  if (S4kHandleMetaAndInv(outSrcGm, outDstGm, invGm, cid, cores, invCores, p.k, U, outInSorted)) return;
  if (p.d == 0u) return;

  uint32_t attrCores = (invCores > 0u && cores > invCores) ? (cores - invCores) : cores;
  uint32_t attrCid = (invCores > 0u && cores > invCores) ? (cid - invCores) : cid;
  CopyUbI32(UbI32(0x00000u), UbI32(U_ORDER), AlignUp(p.k, 64u));
  if (!outInSorted) CopyUbI32(UbI32(0x04400u), UbI32(U_GSTART), AlignUp(U + 1u, 64u));
  else if (!fullUbAttr) BuildIotaFromSeed(UbU32(0x04400u), UbI32(U_IOTA64), AlignUp(U + 1u, 64u));
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);

  uint32_t uLo = 0u, uHi = 0u;
  ComputeAlignedAttrRange(U, p.d, attrCid, attrCores, uLo, uHi);
  if (fullUbAttr) {
    CoalesceFullAttrInUb(reinterpret_cast<__gm__ const float*>(attrGm), reinterpret_cast<__gm__ float*>(outAttrGm),
                         UbI32(0x00000u), UbI32(0x04400u), p.k, uLo, uHi, p.d, outInSorted);
  } else {
    StreamAttrGroups(reinterpret_cast<__gm__ const float*>(attrGm), reinterpret_cast<__gm__ float*>(outAttrGm),
                     UbI32(0x00000u), UbI32(0x04400u), uLo, uHi, p.d, 0u);
  }
}

}  // namespace edge_v5
