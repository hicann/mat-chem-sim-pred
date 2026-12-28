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

static __aicore__ __attribute__((always_inline)) inline void S512ColdTailVecGroup(
    uint32_t lo, uint32_t hi, __ubuf__ float* dstR,
    uint32_t d, uint32_t zeroRowByteOff, uint32_t shiftD, uint64_t dMask) {
  __ubuf__ const int32_t* ord = UbI32(S5_ORDER);
  __ubuf__ float* aIn = UbF32(S5_ATTRIN);
  if ((hi - lo) <= 12u) {
    set_mask_norm();
    set_vector_mask(0ULL, dMask);
    for (uint32_t r = lo; r < hi; ++r) {
      vadd(dstR, dstR, aIn + static_cast<uint32_t>(ord[r]) * d, 1, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
    ResetMaskNorm();
    return;
  }
  uint32_t maxTmpRows = (32768u / (d << 2)) & ~7u;
  for (uint32_t rp = lo; rp < hi; rp += maxTmpRows) {
    uint32_t rt = (hi - rp) < maxTmpRows ? (hi - rp) : maxTmpRows;
    uint32_t rtPad8 = AlignUp(rt, 8u);
    __ubuf__ uint32_t* tmpOff = UbU32(S5_OFF0);
    for (uint32_t j = 0u; j < rt; ++j) tmpOff[j] = static_cast<uint32_t>(ord[rp + j]) << shiftD;
    for (uint32_t j = rt; j < rtPad8; ++j) tmpOff[j] = zeroRowByteOff;
    SetFlag<HardEvent::S_V>(EVENT_ID3);
    WaitFlag<HardEvent::S_V>(EVENT_ID3);
    VGatherBlocksSmall(UbU32(S5_ATMP), tmpOff, S5_ATTRIN, rt, d);
    pipe_barrier(PIPE_V);
    TreeSumRowsInPlace(UbF32(S5_ATMP), rt, d);
    set_mask_norm();
    set_vector_mask(0ULL, dMask);
    vadd(dstR, dstR, UbF32(S5_ATMP), 1, 1, 1, 1, 8, 8, 8);
    ResetMaskNorm();
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
  }
}

static __aicore__ __attribute__((always_inline)) inline void S512ColdTailScalarGroup(
    uint32_t lo, uint32_t hi, __ubuf__ float* dstR, uint32_t d) {
  __ubuf__ const int32_t* ord = UbI32(S5_ORDER);
  __ubuf__ float* aIn = UbF32(S5_ATTRIN);
  for (uint32_t r = lo; r < hi; ++r) {
    __ubuf__ float* srcR = aIn + static_cast<uint32_t>(ord[r]) * d;
    for (uint32_t c = 0u; c < d; ++c) dstR[c] += srcR[c];
  }
}

__attribute__((noinline)) __aicore__ inline void CoalesceUbAttr512ColdTail(
    uint32_t uBase, uint32_t uTake, uint32_t d, uint32_t zeroRowByteOff,
    bool useBlockGather, uint32_t shiftD) {
  ResetMaskNorm();
  uint32_t nW = (uTake + 63u) >> 6, tb = uTake & 63u;
  uint64_t lm = (tb == 0u) ? ~0ULL : ((1ULL << tb) - 1ULL);
  __ubuf__ uint64_t* m3 = UbU64(S5_M3);
  __ubuf__ const int32_t* gs = UbI32(S5_GSTART);
  __ubuf__ float* aOut = UbF32(S5_AOUT);
  uint64_t dMask = (d == 32u) ? 0xFFFFFFFFULL : ((1ULL << d) - 1ULL);

  for (uint32_t w = 0u; w < nW; ++w) {
    uint64_t bits = m3[w];
    if (w + 1u == nW && tb != 0u) bits &= lm;
    while (bits != 0ULL) {
      uint32_t g = (w << 6) + Ctz64Fast(bits);
      bits &= bits - 1ULL;
      uint32_t lo = static_cast<uint32_t>(gs[uBase + g]) + 2u;
      uint32_t hi = static_cast<uint32_t>(gs[uBase + g + 1u]);
      if (useBlockGather) {
        S512ColdTailVecGroup(lo, hi, aOut + g * d, d, zeroRowByteOff, shiftD, dMask);
      } else {
        S512ColdTailScalarGroup(lo, hi, aOut + g * d, d);
      }
    }
  }
  if (useBlockGather) {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
  } else {
    SetFlag<HardEvent::S_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID2);
  }
}

static __aicore__ __attribute__((always_inline)) inline void GatherSmallD512(
    uint32_t dstOff, uint32_t rowOffBuf, uint32_t uTake, uint32_t d) {
  uint8_t brcbReps = static_cast<uint8_t>((uTake + 7u) >> 3);
  ResetMaskNorm();
  vbrcb(UbU32(S5_BCAST), UbU32(rowOffBuf), 1, 8, brcbReps);
  pipe_barrier(PIPE_V);
  vadd(UbI32(S5_BCAST), UbI32(S5_BCAST), UbI32(S5_COL8), brcbReps, 1, 1, 1, 8, 8, 0);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(uTake << 3));
  vreducev2(UbU32(S5_GOFF), UbU32(S5_BCAST), UbU32(S5_DMASK), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
  VGatherSmall(UbU32(dstOff), UbU32(S5_GOFF), S5_ATTRIN, uTake * d);
}

static __aicore__ __attribute__((always_inline)) inline void BuildCol8AndMask512(uint32_t d) {
  ResetMaskNorm();
  uint32_t dMaskWord = ((1u << d) - 1u) * 0x01010101u;
  vshl(UbI32(S5_COL8), UbI32(S5_IOTA), 2u, 1, 1, 1, 8, 8);
  vector_dup(UbI32(S5_CMP), 28, 1, 1, 1, 8, 8);
  vector_dup(UbI32(S5_DMASK), static_cast<int32_t>(dMaskWord), 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vand(UbU16(S5_COL8), UbU16(S5_COL8), UbU16(S5_CMP), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void S512GenInitZeroRow(
    uint32_t k, uint32_t d, uint32_t maxChunk, uint32_t zeroRowByteOff, bool useBlockGather) {
  uint8_t mReps = static_cast<uint8_t>(AlignUp(maxChunk, 64u) >> 6);
  ResetMaskNorm();
  vector_dup(UbI32(S5_KMAX), static_cast<int32_t>(k - 1u), mReps, 1, 1, 8, 8);
  vector_dup(UbI32(S5_ZOFF), static_cast<int32_t>(zeroRowByteOff) + FLOAT_POS_BASE, mReps, 1, 1, 8, 8);
  vector_dup(UbU32(S5_CMP), S5_M2, 1, 1, 1, 8, 0);
  if (useBlockGather) {
    uint64_t dMask = (d == 32u) ? 0xFFFFFFFFULL : ((1ULL << d) - 1ULL);
    set_vector_mask(0ULL, dMask);
    vector_dup(UbF32(S5_ATTRIN) + k * d, 0.0f, 1, 1, 1, 8, 8);
    ResetMaskNorm();
    SetFlag<HardEvent::S_V>(EVENT_ID2);
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
    pipe_barrier(PIPE_V);
  } else {
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    __ubuf__ float* aIn = UbF32(S5_ATTRIN);
    for (uint32_t c = 0u; c < d; ++c) aIn[k * d + c] = 0.0f;
    SetFlag<HardEvent::S_V>(EVENT_ID2);
    WaitFlag<HardEvent::S_V>(EVENT_ID2);
  }
  set_cmpmask(UbU32(S5_CMP));
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void S512GenBuildPairOffs(
    uint32_t uBase, uint32_t uTake, uint32_t uPad64, uint8_t r64,
    uint32_t dBytes, bool useBlockGather, uint32_t shiftD) {
  ResetMaskNorm();
  vadds(UbI32(S5_OFF1), UbI32(S5_IOTA), static_cast<int32_t>(uBase + 1u), r64, 1, 1, 8, 8);
  vshl(UbI32(S5_OFF0), UbI32(S5_GSTART + (uBase << 2)), 2u, r64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vshl(UbI32(S5_OFF1), UbI32(S5_OFF1), 2u, r64, 1, 1, 8, 8);
  VGatherSmall(UbU32(S5_OFF0), UbU32(S5_OFF0), S5_ORDER, uTake);
  pipe_barrier(PIPE_V);
  VGatherSmall(UbU32(S5_GLEN), UbU32(S5_OFF1), S5_GSTART, uTake);
  vadds(UbI32(S5_OFF1), UbI32(S5_GSTART + (uBase << 2)), 1, r64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsub(UbI32(S5_GLEN), UbI32(S5_GLEN), UbI32(S5_GSTART + (uBase << 2)), r64, 1, 1, 1, 8, 8, 8);
  vmin(UbI32(S5_OFF1), UbI32(S5_OFF1), UbI32(S5_KMAX), r64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  if (uTake < uPad64) PadTailSmall(UbI32(S5_GLEN), uTake, uPad64, 0);
  vconv_s322f32(UbF32(S5_GLEN), UbI32(S5_GLEN), r64, 1, 1, 8, 8);
  vshl(UbI32(S5_OFF1), UbI32(S5_OFF1), 2u, r64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vcmpvs_ge(UbU8(S5_M2), UbF32(S5_GLEN), 2.0f, r64, 1, 1, 8, 8);
  vcmpvs_ge(UbU8(S5_M3), UbF32(S5_GLEN), 3.0f, r64, 1, 1, 8, 8);
  VGatherSmall(UbU32(S5_OFF1), UbU32(S5_OFF1), S5_ORDER, uTake);
  pipe_barrier(PIPE_V);
  if (useBlockGather) {
    vshl(UbI32(S5_OFF0), UbI32(S5_OFF0), shiftD, r64, 1, 1, 8, 8);
    vshl(UbI32(S5_OFF1), UbI32(S5_OFF1), shiftD, r64, 1, 1, 8, 8);
  } else {
    vmuls(UbI32(S5_OFF0), UbI32(S5_OFF0), static_cast<int32_t>(dBytes), r64, 1, 1, 8, 8);
    vmuls(UbI32(S5_OFF1), UbI32(S5_OFF1), static_cast<int32_t>(dBytes), r64, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
  vadds(UbI32(S5_OFF1), UbI32(S5_OFF1), FLOAT_POS_BASE, r64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsel(UbF32(S5_OFF1), UbF32(S5_OFF1), UbF32(S5_ZOFF), r64, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
  pipe_barrier(PIPE_V);
  vadds(UbI32(S5_OFF1), UbI32(S5_OFF1), -FLOAT_POS_BASE, r64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void S512GatherPairAndAdd(
    uint32_t uTake, uint32_t d, bool useBlockGather, int32_t padVal) {
  uint32_t uPad8 = AlignUp(uTake, 8u);
  if (useBlockGather) {
    if (uTake < uPad8) {
      PadTailSmall(UbI32(S5_OFF0), uTake, uPad8, padVal);
      PadTailSmall(UbI32(S5_OFF1), uTake, uPad8, padVal);
    }
    VGatherBlocksSmall(UbU32(S5_AOUT), UbU32(S5_OFF0), S5_ATTRIN, uTake, d);
    VGatherBlocksSmall(UbU32(S5_ATMP), UbU32(S5_OFF1), S5_ATTRIN, uTake, d);
  } else if (d == 1u) {
    VGatherSmall(UbU32(S5_AOUT), UbU32(S5_OFF0), S5_ATTRIN, uTake);
    VGatherSmall(UbU32(S5_ATMP), UbU32(S5_OFF1), S5_ATTRIN, uTake);
  } else {
    GatherSmallD512(S5_AOUT, S5_OFF0, uTake, d);
    GatherSmallD512(S5_ATMP, S5_OFF1, uTake, d);
  }
  pipe_barrier(PIPE_V);
  VAddF32(UbF32(S5_AOUT), UbF32(S5_AOUT), UbF32(S5_ATMP), uTake * d);
}

__attribute__((noinline)) __aicore__ inline void CoalesceUbAttr512General(
    GM_ADDR outAttrGm, uint32_t k, uint32_t uLo, uint32_t uHi, uint32_t d,
    uint32_t maxChunk, bool useBlockGather, uint32_t shiftD) {
  uint32_t dBytes = d << 2, zeroRowByteOff = k * dBytes;
  S512GenInitZeroRow(k, d, maxChunk, zeroRowByteOff, useBlockGather);
  __gm__ float* outAttrF = reinterpret_cast<__gm__ float*>(outAttrGm);
  for (uint32_t uBase = uLo; uBase < uHi; uBase += maxChunk) {
    uint32_t uTake = (uHi - uBase) < maxChunk ? (uHi - uBase) : maxChunk;
    uint32_t uPad64 = AlignUp(uTake, 64u);
    uint8_t r64 = static_cast<uint8_t>(uPad64 >> 6);
    S512GenBuildPairOffs(uBase, uTake, uPad64, r64, dBytes, useBlockGather, shiftD);
    S512GatherPairAndAdd(uTake, d, useBlockGather, static_cast<int32_t>(zeroRowByteOff));
    SetFlag<HardEvent::V_S>(EVENT_ID2);
    WaitFlag<HardEvent::V_S>(EVENT_ID2);
    if (MaskAnyBitSet(S5_M3, uTake)) {
      CoalesceUbAttr512ColdTail(uBase, uTake, d, zeroRowByteOff, useBlockGather, shiftD);
    } else {
      SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    }
    StoreB32Small(outAttrF + static_cast<uint64_t>(uBase) * d, UbU8(S5_AOUT), uTake * d);
    if (uBase + maxChunk < uHi) {
      SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
      WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
  }
  SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void S512AccumMaskDupsVec(uint32_t k, uint32_t d) {
  __ubuf__ const uint64_t* m64 = UbU64(S5_NEWM);
  __ubuf__ const int32_t* ord = UbI32(S5_ORDER);
  __ubuf__ float* aIn = UbF32(S5_ATTRIN);
  __ubuf__ float* aOut = UbF32(S5_AOUT);
  uint32_t nW = (k + 63u) >> 6, tb = k & 63u;
  uint64_t lm = (tb == 0u) ? ~0ULL : ((1ULL << tb) - 1ULL);
  uint64_t dMask = (d == 32u) ? 0xFFFFFFFFULL : ((1ULL << d) - 1ULL);
  uint32_t dupCnt = 0u, prevU = 0xFFFFFFFFu;
  set_mask_norm();
  set_vector_mask(0ULL, dMask);
  for (uint32_t w = 0u; w < nW; ++w) {
    uint64_t bits = ~m64[w];
    if (w + 1u == nW) bits &= lm;
    while (bits != 0ULL) {
      uint32_t p = (w << 6) + Ctz64Fast(bits);
      bits &= bits - 1ULL;
      uint32_t u = p - 1u - dupCnt;
      ++dupCnt;
      if (u == prevU) pipe_barrier(PIPE_V);
      vadd(aOut + u * d, aOut + u * d, aIn + static_cast<uint32_t>(ord[p]) * d, 1, 1, 1, 1, 8, 8, 8);
      prevU = u;
    }
  }
  ResetMaskNorm();
}

static __aicore__ __attribute__((always_inline)) inline void S512CoalesceUniqueOrDup2Chunk(
    uint32_t uBase, uint32_t uTake, uint32_t d, uint32_t dBytes,
    bool useBlockGather, uint32_t shiftD, bool allUnique) {
  uint8_t r64 = static_cast<uint8_t>(AlignUp(uTake, 64u) >> 6);
  uint32_t uPad8 = AlignUp(uTake, 8u);
  ResetMaskNorm();
  if (allUnique) {
    if (useBlockGather) {
      vshl(UbI32(S5_OFF0), UbI32(S5_ORDER + (uBase << 2)), shiftD, r64, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      if (uTake < uPad8) PadTailSmall(UbI32(S5_OFF0), uTake, uPad8, 0);
      VGatherBlocksSmall(UbU32(S5_AOUT), UbU32(S5_OFF0), S5_ATTRIN, uTake, d);
    } else if (d == 1u) {
      vshl(UbI32(S5_OFF0), UbI32(S5_ORDER + (uBase << 2)), 2u, r64, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      VGatherSmall(UbU32(S5_AOUT), UbU32(S5_OFF0), S5_ATTRIN, uTake);
    } else {
      vmuls(UbI32(S5_OFF0), UbI32(S5_ORDER + (uBase << 2)), static_cast<int32_t>(dBytes), r64, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
      GatherSmallD512(S5_AOUT, S5_OFF0, uTake, d);
    }
    return;
  }
  uint8_t reps32 = static_cast<uint8_t>(AlignUp(uTake, 32u) >> 5);
  uint32_t ordBase = S5_ORDER + (uBase << 3);
  vreducev2(UbU32(S5_OFF0), UbU32(ordBase), UbU32(S5_DUMMY), reps32, 1, 1, 8, 0);
  vreducev2(UbU32(S5_OFF1), UbU32(ordBase), UbU32(S5_DUMMY), reps32, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  if (useBlockGather || d == 1u) {
    uint32_t sh = useBlockGather ? shiftD : 2u;
    vshl(UbI32(S5_OFF0), UbI32(S5_OFF0), sh, r64, 1, 1, 8, 8);
    vshl(UbI32(S5_OFF1), UbI32(S5_OFF1), sh, r64, 1, 1, 8, 8);
  } else {
    vmuls(UbI32(S5_OFF0), UbI32(S5_OFF0), static_cast<int32_t>(dBytes), r64, 1, 1, 8, 8);
    vmuls(UbI32(S5_OFF1), UbI32(S5_OFF1), static_cast<int32_t>(dBytes), r64, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
  S512GatherPairAndAdd(uTake, d, useBlockGather, 0);
}

static __aicore__ __attribute__((always_inline)) inline void S512CoalesceFewDupSingleChunk(
    GM_ADDR outAttrGm, uint32_t k, uint32_t U, uint32_t d, uint32_t shiftD) {
  uint8_t r64 = static_cast<uint8_t>(AlignUp(U, 64u) >> 6);
  uint32_t uPad8 = AlignUp(U, 8u);
  ResetMaskNorm();
  vshl(UbI32(S5_OFF0), UbI32(S5_KEY), shiftD, r64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  if (U < uPad8) PadTailSmall(UbI32(S5_OFF0), U, uPad8, 0);
  VGatherBlocksSmall(UbU32(S5_AOUT), UbU32(S5_OFF0), S5_ATTRIN, U, d);
  pipe_barrier(PIPE_V);
  S512AccumMaskDupsVec(k, d);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
  StoreB32Small(outAttrGm, UbU8(S5_AOUT), U * d);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline void S512CoalesceUniqueOrDup2Loop(
    GM_ADDR outAttrGm, uint32_t uLo, uint32_t uHi, uint32_t d, uint32_t dBytes,
    uint32_t maxChunk, bool useBlockGather, uint32_t shiftD, bool allUnique) {
  __gm__ float* outAttrF = reinterpret_cast<__gm__ float*>(outAttrGm);
  for (uint32_t uBase = uLo; uBase < uHi; uBase += maxChunk) {
    uint32_t uTake = (uHi - uBase) < maxChunk ? (uHi - uBase) : maxChunk;
    S512CoalesceUniqueOrDup2Chunk(uBase, uTake, d, dBytes, useBlockGather, shiftD, allUnique);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    StoreB32Small(outAttrF + static_cast<uint64_t>(uBase) * d, UbU8(S5_AOUT), uTake * d);
    if (uBase + maxChunk < uHi) {
      SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
      WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
    }
  }
  SetFlag<HardEvent::MTE3_S>(EVENT_ID2);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID2);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t S512AttrChunkSize(uint32_t dBytes) {
  uint32_t raw = 32768u / dBytes;
  uint32_t maxChunk = (raw > 512u ? 512u : raw) & ~7u;
  return (maxChunk < 8u) ? 8u : maxChunk;
}

static __aicore__ __attribute__((always_inline)) inline void CoalesceUbAttr512(
    GM_ADDR outAttrGm, uint32_t k, uint32_t U, uint32_t uLo, uint32_t uHi,
    uint32_t d, bool allUnique, bool allDup2, bool haveFirstKey) {
  if (uLo >= uHi || d == 0u) return;
  uint32_t dBytes = d << 2;
  bool useBlockGather = (d == 8u || d == 16u || d == 32u);
  uint32_t shiftD = (d == 8u) ? 5u : ((d == 16u) ? 6u : 7u);
  uint32_t maxChunk = S512AttrChunkSize(dBytes);
  if (!useBlockGather && d > 1u) BuildCol8AndMask512(d);
  if (!allUnique && !allDup2) {
    bool fastSingle = useBlockGather && haveFirstKey && uLo == 0u && uHi == U && U <= maxChunk && (k - U) <= 96u;
    if (fastSingle) S512CoalesceFewDupSingleChunk(outAttrGm, k, U, d, shiftD);
    else CoalesceUbAttr512General(outAttrGm, k, uLo, uHi, d, maxChunk, useBlockGather, shiftD);
    return;
  }
  S512CoalesceUniqueOrDup2Loop(outAttrGm, uLo, uHi, d, dBytes, maxChunk, useBlockGather, shiftD, allUnique);
}

}  // namespace edge_v5
