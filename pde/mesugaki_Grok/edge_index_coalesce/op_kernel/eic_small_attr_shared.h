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

#include "eic_small_shared.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void LoadSingleAttrRow(
    uint32_t ubOff, __gm__ const float* attrGm, __gm__ uint8_t* attrU8,
    uint32_t orig, uint32_t d, uint32_t rowBytes, uint16_t rowBlks, bool alignedRow) {
  if (alignedRow) {
    copy_gm_to_ubuf(UbU8(ubOff), attrU8 + orig * rowBytes, 0, 1, rowBlks, 0, 0);
  } else {
    copy_gm_to_ubuf_align_b32(UbI32(ubOff),
        const_cast<__gm__ int32_t*>(reinterpret_cast<__gm__ const int32_t*>(attrGm + orig * d)),
        0, 1, rowBytes, 0, 0, 0, 0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void FallbackGiantGroup2k(
    __gm__ const float* attrGm, __gm__ uint8_t* attrU8, __gm__ float* outAttrGm,
    __ubuf__ const int32_t* orderUb, uint32_t uCur, uint32_t lo0, uint32_t hi0,
    uint32_t d, uint32_t pitch, uint32_t pitchBytes, uint32_t maxRows,
    uint32_t rowBytes, uint16_t rowBlks, bool alignedRow) {
  constexpr uint32_t UB_OUT = 0x18000u, UB_EXT = 0x24000u;
  __ubuf__ float* acc = UbF32(UB_OUT);
  DupF32(acc, 0.0f, pitch);
  pipe_barrier(PIPE_V);
  for (uint32_t rp = lo0; rp < hi0; rp += maxRows) {
    uint32_t rt = (hi0 - rp) < maxRows ? (hi0 - rp) : maxRows;
    for (uint32_t j = 0u; j < rt; ++j) {
      LoadSingleAttrRow(UB_EXT + j * pitchBytes, attrGm, attrU8,
                        static_cast<uint32_t>(orderUb[rp + j]), d, rowBytes, rowBlks, alignedRow);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    TreeSumRowsInPlace(UbF32(UB_EXT), rt, pitch);
    VAddF32(acc, acc, UbF32(UB_EXT), pitch);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  }
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreRowsF32(outAttrGm + static_cast<uint64_t>(uCur) * d, acc, 1u, d, pitch);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t FallbackBatchGroups2k(
    __gm__ const float* attrGm, __gm__ uint8_t* attrU8, __gm__ float* outAttrGm,
    __ubuf__ const int32_t* orderUb, __ubuf__ const int32_t* gStartUb,
    uint32_t uCur, uint32_t uHi, uint32_t d, uint32_t pitch, uint32_t pitchBytes,
    uint32_t maxRows, uint32_t rowBytes, uint16_t rowBlks, bool alignedRow) {
  constexpr uint32_t UB_OUT = 0x18000u, UB_EXT = 0x24000u, UB_GRP = 0x00000u;
  __ubuf__ uint16_t* extGrp = UbU16(UB_GRP);
  uint32_t batchGroups = 0u, extCnt = 0u, outOff = 0u, extOff = 0u;
  uint32_t lo = static_cast<uint32_t>(gStartUb[uCur]);
  while (uCur + batchGroups < uHi && batchGroups < maxRows) {
    uint32_t hi = static_cast<uint32_t>(gStartUb[uCur + batchGroups + 1u]);
    if (extCnt + (hi - lo - 1u) > maxRows) break;
    LoadSingleAttrRow(UB_OUT + outOff, attrGm, attrU8,
                      static_cast<uint32_t>(orderUb[lo]), d, rowBytes, rowBlks, alignedRow);
    outOff += pitchBytes;
    for (uint32_t r = lo + 1u; r < hi; ++r) {
      LoadSingleAttrRow(UB_EXT + extOff, attrGm, attrU8,
                        static_cast<uint32_t>(orderUb[r]), d, rowBytes, rowBlks, alignedRow);
      extOff += pitchBytes;
      extGrp[extCnt++] = static_cast<uint16_t>(batchGroups);
    }
    lo = hi;
    ++batchGroups;
  }
  if (extCnt == 0u) {
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
  } else {
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    __ubuf__ float* outF = UbF32(UB_OUT);
    __ubuf__ float* extF = UbF32(UB_EXT);
    for (uint32_t e = 0u; e < extCnt; ++e) {
      uint32_t g = static_cast<uint32_t>(extGrp[e]);
      VAddF32(outF + g * pitch, outF + g * pitch, extF + e * pitch, pitch);
      if (e + 1u < extCnt && extGrp[e + 1u] == static_cast<uint16_t>(g)) pipe_barrier(PIPE_V);
    }
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  }
  StoreRowsF32(outAttrGm + static_cast<uint64_t>(uCur) * d, UbF32(UB_OUT), batchGroups, d, pitch);
  return batchGroups;
}

__attribute__((noinline)) __aicore__ inline void StreamAttrFallback2k(
    __gm__ const float* attrGm, __gm__ float* outAttrGm,
    __ubuf__ const int32_t* orderUb, __ubuf__ const int32_t* gStartUb,
    uint32_t uLo, uint32_t uHi, uint32_t d, bool allUnique) {
  ResetMaskNorm();
  constexpr uint32_t UB_OUT = 0x18000u;
  uint32_t pitch = AlignUp(d, 8u), pitchBytes = pitch << 2;
  uint32_t maxRows = 49152u / pitchBytes;
  maxRows = (maxRows == 0u) ? 1u : ((maxRows > 1536u) ? 1536u : maxRows);
  bool alignedRow = ((d & 7u) == 0u) && ((reinterpret_cast<uint64_t>(attrGm) & 31ULL) == 0ULL);
  uint16_t rowBlks = static_cast<uint16_t>(d >> 3);
  uint32_t rowBytes = d << 2;
  __gm__ uint8_t* attrU8 = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(attrGm));

  uint32_t uCur = uLo;
  while (uCur < uHi) {
    if (allUnique) {
      uint32_t take = (uHi - uCur) < maxRows ? (uHi - uCur) : maxRows;
      for (uint32_t g = 0u; g < take; ++g) {
        LoadSingleAttrRow(UB_OUT + g * pitchBytes, attrGm, attrU8,
                          static_cast<uint32_t>(orderUb[uCur + g]), d, rowBytes, rowBlks, alignedRow);
      }
      SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
      StoreRowsF32(outAttrGm + static_cast<uint64_t>(uCur) * d, UbF32(UB_OUT), take, d, pitch);
      uCur += take;
      if (uCur < uHi) { SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); }
      continue;
    }
    uint32_t lo0 = static_cast<uint32_t>(gStartUb[uCur]), hi0 = static_cast<uint32_t>(gStartUb[uCur + 1u]);
    if (hi0 - lo0 > maxRows + 1u) {
      FallbackGiantGroup2k(attrGm, attrU8, outAttrGm, orderUb, uCur, lo0, hi0,
                           d, pitch, pitchBytes, maxRows, rowBytes, rowBlks, alignedRow);
      ++uCur;
    } else {
      uCur += FallbackBatchGroups2k(attrGm, attrU8, outAttrGm, orderUb, gStartUb, uCur, uHi,
                                    d, pitch, pitchBytes, maxRows, rowBytes, rowBlks, alignedRow);
    }
    if (uCur < uHi) {
      SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0); WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
      SetFlag<HardEvent::MTE3_V>(EVENT_ID0); WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }
  }
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

__attribute__((noinline)) __aicore__ inline void LoadUnalignedLinearCold2k(
    __gm__ const float* attrGm, __ubuf__ const int32_t* ordP, uint32_t M_c,
    uint32_t d, uint32_t pitchBytes, uint32_t ubInOff) {
  uint32_t rowBytes = d << 2, dstOff = 0u;
  for (uint32_t r = 0u; r < M_c; ++r) {
    uint32_t oi = static_cast<uint32_t>(ordP[r]);
    copy_gm_to_ubuf_align_b32(UbI32(ubInOff + dstOff),
        const_cast<__gm__ int32_t*>(reinterpret_cast<__gm__ const int32_t*>(attrGm + oi * d)),
        0, 1, rowBytes, 0, 0, 0, 0);
    dstOff += pitchBytes;
  }
}

__attribute__((noinline)) __aicore__ inline void LoadRowsFast2k(
    __gm__ uint8_t* attrU8, __ubuf__ const int32_t* ordP,
    uint32_t M_c, uint32_t rowBytes, uint16_t rowBlks, uint32_t ubBase) {
  if (rowBytes == 1024u) {
    LoadAlignedRows8x<10u, 32u>(attrU8, ordP, M_c, ubBase);
    return;
  }
  if (rowBytes == 128u) {
    LoadAlignedRows8x<7u, 4u>(attrU8, ordP, M_c, ubBase);
    return;
  }
  uint32_t dstOff = ubBase;
  for (uint32_t r = 0u; r < M_c; ++r) {
    copy_gm_to_ubuf(UbU8(dstOff), attrU8 + static_cast<uint32_t>(ordP[r]) * rowBytes, 0, 1, rowBlks, 0, 0);
    dstOff += rowBytes;
  }
}

__attribute__((noinline)) __aicore__ inline void ReduceAllDup2Ub(
    __ubuf__ float* outF, __ubuf__ float* inF, uint32_t U_c, uint32_t pitch) {
  uint8_t dRep = static_cast<uint8_t>(pitch >> 3);
  uint8_t sRep = static_cast<uint8_t>(pitch >> 2);
  for (uint32_t g = 0u; g < U_c; g += 255u) {
    uint8_t take = static_cast<uint8_t>((U_c - g) < 255u ? (U_c - g) : 255u);
    __ubuf__ float* oBase = outF + g * pitch;
    __ubuf__ float* iBase = inF + (g << 1) * pitch;
    if (pitch <= 64u) {
      set_mask_norm();
      set_vector_mask(0ULL, (pitch == 64u) ? ~0ULL : ((1ULL << pitch) - 1ULL));
      vadd(oBase, iBase, iBase + pitch, take, 1, 1, 1, dRep, sRep, sRep);
      ResetMaskNorm();
      continue;
    }
    uint32_t full64 = pitch >> 6, tail = pitch & 63u;
    ResetMaskNorm();
    for (uint32_t c = 0u; c < full64; ++c) {
      uint32_t co = c << 6;
      vadd(oBase + co, iBase + co, iBase + pitch + co, take, 1, 1, 1, dRep, sRep, sRep);
    }
    if (tail > 0u) {
      uint32_t co = full64 << 6;
      set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
      vadd(oBase + co, iBase + co, iBase + pitch + co, take, 1, 1, 1, dRep, sRep, sRep);
      ResetMaskNorm();
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t AdvanceSingletonRun(
    __ubuf__ const int32_t* gStartUb, uint32_t uLo, uint32_t U_c, uint32_t& g, uint32_t& lo) {
  uint32_t gStart = g;
  while (g < U_c) {
    uint32_t hi2 = static_cast<uint32_t>(gStartUb[uLo + g + 1u]);
    if (hi2 - lo != 1u) break;
    lo = hi2;
    ++g;
  }
  return g - gStart;
}

__attribute__((noinline)) __aicore__ inline void ReduceMixedSmallPitchCold2k(
    __ubuf__ const int32_t* gStartUb, uint32_t uLo, uint32_t U_c, uint32_t rLo,
    uint32_t pitch, __ubuf__ float* inF, __ubuf__ float* outF) {
  ResetMaskNorm();
  uint64_t rMask = (pitch == 64u) ? ~0ULL : ((1ULL << pitch) - 1ULL);
  uint32_t lo = rLo, g = 0u;
  while (g < U_c) {
    uint32_t hi = static_cast<uint32_t>(gStartUb[uLo + g + 1u]);
    uint32_t gLen = hi - lo;
    if (gLen == 1u) {
      uint32_t gStart = g, loStart = lo;
      uint32_t nSing = AdvanceSingletonRun(gStartUb, uLo, U_c, g, lo);
      CopyUbF32(outF + gStart * pitch, inF + (loStart - rLo) * pitch, nSing * pitch);
      continue;
    }
    __ubuf__ float* oRow = outF + g * pitch;
    __ubuf__ float* iRow = inF + (lo - rLo) * pitch;
    if (gLen == 2u) {
      set_mask_norm();
      set_vector_mask(0ULL, rMask);
      vadd(oRow, iRow, iRow + pitch, 1, 1, 1, 1, 8, 8, 8);
      ResetMaskNorm();
    } else {
      TreeSumRowsInPlace(iRow, gLen, pitch);
      CopyUbF32(oRow, iRow, pitch);
    }
    lo = hi;
    ++g;
  }
}

static __aicore__ __attribute__((always_inline)) inline void ReduceMixedLargePitchUb(
    __ubuf__ const int32_t* gStartUb, uint32_t uLo, uint32_t U_c, uint32_t rLo,
    uint32_t pitch, __ubuf__ float* inF, __ubuf__ float* outF) {
  ResetMaskNorm();
  uint8_t rowReps = static_cast<uint8_t>(pitch >> 6);
  uint32_t rowTail = pitch & 63u;
  uint32_t lo = rLo, g = 0u;
  while (g < U_c) {
    uint32_t hi = static_cast<uint32_t>(gStartUb[uLo + g + 1u]);
    uint32_t gLen = hi - lo;
    if (gLen == 1u) {
      uint32_t gStart = g, loStart = lo;
      uint32_t nSing = AdvanceSingletonRun(gStartUb, uLo, U_c, g, lo);
      uint32_t cReps = nSing * static_cast<uint32_t>(rowReps);
      if (rowTail == 0u && cReps <= 255u) {
        vadds(outF + gStart * pitch, inF + (loStart - rLo) * pitch, 0.0f, static_cast<uint8_t>(cReps), 1, 1, 8, 8);
      } else {
        CopyUbF32(outF + gStart * pitch, inF + (loStart - rLo) * pitch, nSing * pitch);
      }
      continue;
    }
    __ubuf__ float* oRow = outF + g * pitch;
    __ubuf__ float* iRow = inF + (lo - rLo) * pitch;
    if (gLen == 2u) {
      if (rowTail == 0u) vadd(oRow, iRow, iRow + pitch, rowReps, 1, 1, 1, 8, 8, 8);
      else VAddF32(oRow, iRow, iRow + pitch, pitch);
    } else {
      TreeSumRowsInPlace(iRow, gLen, pitch);
      CopyUbF32(oRow, iRow, pitch);
    }
    lo = hi;
    ++g;
  }
}

static __aicore__ __attribute__((always_inline)) inline void CopyRowsFastOrUb(
    __ubuf__ float* dst, __ubuf__ float* src, uint32_t nRows, uint32_t pitch, uint32_t rowReps, bool fastV) {
  uint32_t cReps = nRows * rowReps;
  if (fastV && cReps <= 255u) {
    vadds(dst, src, 0.0f, static_cast<uint8_t>(cReps), 1, 1, 8, 8);
  } else {
    CopyUbF32(dst, src, nRows * pitch);
  }
}

static __aicore__ __attribute__((always_inline)) inline void ReduceMixedMaskAt(
    uint32_t offNewm, __ubuf__ float* outF, __ubuf__ float* inF, uint32_t rBase, uint32_t mCnt, uint32_t pitch) {
  ResetMaskNorm();
  uint32_t rowReps = pitch >> 6;
  bool fastV = ((pitch & 63u) == 0u && rowReps <= 255u);
  uint32_t wIdx = rBase >> 6, bitOff = rBase & 63u;
  __ubuf__ const uint64_t* m64 = UbU64(offNewm);
  uint64_t dupBits = (~m64[wIdx]) >> bitOff;
  if (bitOff + mCnt > 64u) dupBits |= (~m64[wIdx + 1u]) << (64u - bitOff);
  if (mCnt < 64u) dupBits &= ((1ULL << mCnt) - 1ULL);

  uint32_t curIn = 0u, curOut = 0u;
  while (dupBits != 0ULL) {
    uint32_t p = Ctz64Fast(dupBits), endP = p + 1u;
    while (endP < mCnt && ((dupBits >> endP) & 1ULL) != 0ULL) ++endP;
    dupBits &= ~((endP == 64u) ? (~0ULL << p) : (((1ULL << (endP - p)) - 1ULL) << p));
    uint32_t firstRow = p - 1u;
    if (firstRow > curIn) {
      CopyRowsFastOrUb(outF + curOut * pitch, inF + curIn * pitch, firstRow - curIn, pitch, rowReps, fastV);
      curOut += (firstRow - curIn);
    }
    uint32_t gLen = endP - firstRow;
    __ubuf__ float* oRow = outF + curOut * pitch;
    __ubuf__ float* iRow = inF + firstRow * pitch;
    if (gLen == 2u) {
      if (fastV) vadd(oRow, iRow, iRow + pitch, static_cast<uint8_t>(rowReps), 1, 1, 1, 8, 8, 8);
      else VAddF32(oRow, iRow, iRow + pitch, pitch);
    } else {
      TreeSumRowsInPlace(iRow, gLen, pitch);
      CopyRowsFastOrUb(oRow, iRow, 1u, pitch, rowReps, fastV);
    }
    ++curOut;
    curIn = endP;
  }
  if (curIn < mCnt) {
    CopyRowsFastOrUb(outF + curOut * pitch, inF + curIn * pitch, mCnt - curIn, pitch, rowReps, fastV);
  }
  ResetMaskNorm();
}

}  // namespace edge_v5
