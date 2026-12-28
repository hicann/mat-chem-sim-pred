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

#include "eic_s4k_inv.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void LoadAttrRows(
    __ubuf__ uint8_t* dstBuf, __gm__ const float* attrGm, __ubuf__ const int32_t* orderUb,
    uint32_t rStart, uint32_t rEnd, uint32_t d, uint32_t pitchBytes, bool alignedRow, uint16_t rowBlks) {
  uint32_t dstOff = 0u;
  if (alignedRow) {
    __gm__ uint8_t* aU8 = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(attrGm));
    uint64_t rowBytes64 = static_cast<uint64_t>(d) << 2;
    uint32_t r = rStart;
    if (r < rEnd && ((reinterpret_cast<uint64_t>(orderUb + r) & 7ULL) != 0ULL)) {
      uint64_t orig = static_cast<uint64_t>(static_cast<uint32_t>(orderUb[r]));
      copy_gm_to_ubuf(dstBuf + dstOff, aU8 + orig * rowBytes64, 0, 1, rowBlks, 0, 0);
      dstOff += pitchBytes;
      ++r;
    }
    for (; r + 1u < rEnd; r += 2u) {
      uint64_t p = *reinterpret_cast<__ubuf__ const uint64_t*>(orderUb + r);
      copy_gm_to_ubuf(dstBuf + dstOff, aU8 + static_cast<uint64_t>(static_cast<uint32_t>(p)) * rowBytes64, 0, 1, rowBlks, 0, 0);
      copy_gm_to_ubuf(dstBuf + dstOff + pitchBytes, aU8 + static_cast<uint64_t>(static_cast<uint32_t>(p >> 32)) * rowBytes64, 0, 1, rowBlks, 0, 0);
      dstOff += (pitchBytes << 1);
    }
    if (r < rEnd) {
      uint64_t orig = static_cast<uint64_t>(static_cast<uint32_t>(orderUb[r]));
      copy_gm_to_ubuf(dstBuf + dstOff, aU8 + orig * rowBytes64, 0, 1, rowBlks, 0, 0);
    }
    return;
  }
  uint32_t rowBytes = d << 2;
  for (uint32_t r = rStart; r < rEnd; ++r) {
    uint64_t orig = static_cast<uint64_t>(static_cast<uint32_t>(orderUb[r]));
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t*>(dstBuf + dstOff),
        const_cast<__gm__ int32_t*>(reinterpret_cast<__gm__ const int32_t*>(attrGm + orig * d)),
        0, 1, rowBytes, 0, 0, 0, 0);
    dstOff += pitchBytes;
  }
}

static __aicore__ __attribute__((always_inline)) inline void ReduceBatchRowsSmallPitch(
    __ubuf__ float* inF, __ubuf__ float* outF, __ubuf__ const int32_t* gStartUb,
    uint32_t uCur, uint32_t batchGroups, uint32_t rStart, uint32_t pitch) {
  set_mask_norm();
  uint64_t rMask = (pitch == 64u) ? ~0ULL : ((1ULL << pitch) - 1ULL);
  set_vector_mask(0ULL, rMask);
  for (uint32_t g = 0u; g < batchGroups; ++g) {
    uint32_t lo = static_cast<uint32_t>(gStartUb[uCur + g]) - rStart;
    uint32_t gLen = static_cast<uint32_t>(gStartUb[uCur + g + 1u]) - rStart - lo;
    __ubuf__ float* oRow = outF + g * pitch;
    __ubuf__ float* iRow = inF + lo * pitch;
    if (gLen == 1u) {
      vadds(oRow, iRow, 0.0f, 1, 1, 1, 8, 8);
    } else if (gLen == 2u) {
      vadd(oRow, iRow, iRow + pitch, 1, 1, 1, 1, 8, 8, 8);
    } else {
      ResetMaskNorm();
      TreeSumRowsInPlace(iRow, gLen, pitch);
      set_vector_mask(0ULL, rMask);
      vadds(oRow, iRow, 0.0f, 1, 1, 1, 8, 8);
    }
  }
  ResetMaskNorm();
}

static __aicore__ __attribute__((always_inline)) inline void ReduceBatchRowsLargePitch(
    __ubuf__ float* inF, __ubuf__ float* outF, __ubuf__ const int32_t* gStartUb,
    uint32_t uCur, uint32_t batchGroups, uint32_t rStart, uint32_t pitch) {
  ResetMaskNorm();
  uint8_t rowReps = static_cast<uint8_t>(pitch >> 6);
  uint32_t rowTail = pitch & 63u;
  for (uint32_t g = 0u; g < batchGroups; ++g) {
    uint32_t lo = static_cast<uint32_t>(gStartUb[uCur + g]) - rStart;
    uint32_t gLen = static_cast<uint32_t>(gStartUb[uCur + g + 1u]) - rStart - lo;
    __ubuf__ float* oRow = outF + g * pitch;
    __ubuf__ float* iRow = inF + lo * pitch;
    if (gLen == 1u) {
      if (rowTail == 0u) vadds(oRow, iRow, 0.0f, rowReps, 1, 1, 8, 8);
      else CopyUbF32(oRow, iRow, pitch);
    } else if (gLen == 2u) {
      if (rowTail == 0u) vadd(oRow, iRow, iRow + pitch, rowReps, 1, 1, 1, 8, 8, 8);
      else VAddF32(oRow, iRow, iRow + pitch, pitch);
    } else {
      TreeSumRowsInPlace(iRow, gLen, pitch);
      CopyUbF32(oRow, iRow, pitch);
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void ReduceBatchRows(
    __ubuf__ float* inF, __ubuf__ float* outF, __ubuf__ const int32_t* gStartUb,
    uint32_t uCur, uint32_t batchGroups, uint32_t rStart, uint32_t pitch) {
  if (pitch <= 64u) ReduceBatchRowsSmallPitch(inF, outF, gStartUb, uCur, batchGroups, rStart, pitch);
  else ReduceBatchRowsLargePitch(inF, outF, gStartUb, uCur, batchGroups, rStart, pitch);
  pipe_barrier(PIPE_V);
}

struct StreamAttrState {
  uint32_t inOffs[2];
  uint32_t outOffs[2];
  bool outUsed[2];
  bool inUsed[2];
  bool inMte3[2];
  bool prefetched;
  bool pfAllOne;
  uint32_t pfU;
  uint32_t pfUEnd;
  uint32_t pfSlot;
  uint32_t pitch;
  uint32_t pitchBytes;
  uint32_t maxInRows;
  uint32_t maxOutRows;
  uint32_t d;
  uint32_t globalOutBase;
  bool alignedRow;
  uint16_t rowBlks;
};

static __aicore__ __attribute__((always_inline)) inline void StreamAttrAcquireInSlot(
    StreamAttrState& st, uint32_t sl) {
  if (st.inUsed[sl]) {
    WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(sl));
    st.inUsed[sl] = false;
  }
  if (st.inMte3[sl]) {
    WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(sl));
    st.inMte3[sl] = false;
  }
}

static __aicore__ __attribute__((always_inline)) inline void StreamAttrGiantGroup(
    StreamAttrState& st, __gm__ const float* attrGm, __gm__ float* outAttrGm,
    __ubuf__ const int32_t* orderUb, uint32_t uCur, uint32_t lo0, uint32_t hi0, uint32_t slot) {
  if (st.outUsed[slot]) {
    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
    st.outUsed[slot] = false;
  }
  __ubuf__ float* accPtr = UbF32(st.outOffs[slot]);
  DupF32(accPtr, 0.0f, st.pitch);
  pipe_barrier(PIPE_V);
  uint32_t inSlot = slot;
  for (uint32_t pos = lo0; pos < hi0; pos += st.maxInRows) {
    StreamAttrAcquireInSlot(st, inSlot);
    uint32_t take = (hi0 - pos) < st.maxInRows ? (hi0 - pos) : st.maxInRows;
    LoadAttrRows(UbU8(st.inOffs[inSlot]), attrGm, orderUb, pos, pos + take,
                 st.d, st.pitchBytes, st.alignedRow, st.rowBlks);
    SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(inSlot));
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(inSlot));
    __ubuf__ float* inF = UbF32(st.inOffs[inSlot]);
    TreeSumRowsInPlace(inF, take, st.pitch);
    VAddF32(accPtr, accPtr, inF, st.pitch);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(inSlot));
    st.inUsed[inSlot] = true;
    inSlot ^= 1u;
  }
  SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
  WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(slot));
  StoreRowsF32(outAttrGm + static_cast<uint64_t>(st.globalOutBase + uCur) * st.d, accPtr, 1u, st.d, st.pitch);
  SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(slot));
  st.outUsed[slot] = true;
}

static __aicore__ __attribute__((always_inline)) inline void StreamAttrPrefetchBatch(
    StreamAttrState& st, __gm__ const float* attrGm, __ubuf__ const int32_t* orderUb,
    __ubuf__ const int32_t* gStartUb, uint32_t uStart, uint32_t uHi, uint32_t sl) {
  uint32_t uEnd = uStart, totalIn = 0u;
  while (uEnd < uHi && (uEnd - uStart) < st.maxOutRows) {
    uint32_t gLen = static_cast<uint32_t>(gStartUb[uEnd + 1u] - gStartUb[uEnd]);
    if (totalIn + gLen > st.maxInRows) break;
    totalIn += gLen;
    ++uEnd;
  }
  StreamAttrAcquireInSlot(st, sl);
  LoadAttrRows(UbU8(st.inOffs[sl]), attrGm, orderUb, static_cast<uint32_t>(gStartUb[uStart]),
               static_cast<uint32_t>(gStartUb[uEnd]), st.d, st.pitchBytes, st.alignedRow, st.rowBlks);
  bool allOne = (totalIn == (uEnd - uStart));
  if (allOne) SetFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(sl));
  else SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(sl));
  st.pfU = uStart;
  st.pfUEnd = uEnd;
  st.pfSlot = sl;
  st.pfAllOne = allOne;
  st.prefetched = true;
}

static __aicore__ __attribute__((always_inline)) inline void StreamAttrDrainSlot(
    StreamAttrState& st, __gm__ float* outAttrGm, __ubuf__ const int32_t* gStartUb,
    uint32_t curU, uint32_t curEnd, uint32_t curSlot, bool curAllOne) {
  uint32_t batchGroups = curEnd - curU;
  if (curAllOne) {
    WaitFlag<HardEvent::MTE2_MTE3>(static_cast<event_t>(curSlot));
    StoreRowsF32(outAttrGm + static_cast<uint64_t>(st.globalOutBase + curU) * st.d,
                 UbF32(st.inOffs[curSlot]), batchGroups, st.d, st.pitch);
    SetFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(curSlot));
    st.inMte3[curSlot] = true;
    return;
  }
  WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(curSlot));
  if (st.outUsed[curSlot]) {
    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(curSlot));
    st.outUsed[curSlot] = false;
  }
  ReduceBatchRows(UbF32(st.inOffs[curSlot]), UbF32(st.outOffs[curSlot]),
                  gStartUb, curU, batchGroups, static_cast<uint32_t>(gStartUb[curU]), st.pitch);
  SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(curSlot));
  st.inUsed[curSlot] = true;
  SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(curSlot));
  WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(curSlot));
  StoreRowsF32(outAttrGm + static_cast<uint64_t>(st.globalOutBase + curU) * st.d,
               UbF32(st.outOffs[curSlot]), batchGroups, st.d, st.pitch);
  SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(curSlot));
  st.outUsed[curSlot] = true;
}

static __aicore__ __attribute__((always_inline)) inline void StreamAttrGroups(
    __gm__ const float* attrGm, __gm__ float* outAttrGm,
    __ubuf__ const int32_t* orderUb, __ubuf__ const int32_t* gStartUb,
    uint32_t uLo, uint32_t uHi, uint32_t d, uint32_t globalOutBase) {
  if (uLo >= uHi || d == 0u) return;
  uint32_t pitch = AlignUp(d, 8u), pitchBytes = pitch << 2;
  uint32_t maxIn = 32768u / pitchBytes, maxOut = 24576u / pitchBytes;
  StreamAttrState st{
      {0x08800u, 0x10C00u}, {0x19000u, 0x1F400u}, {false, false}, {false, false}, {false, false},
      false, false, 0u, 0u, 0u, pitch, pitchBytes, (maxIn == 0u ? 1u : maxIn), (maxOut == 0u ? 1u : maxOut),
      d, globalOutBase, ((d & 7u) == 0u) && ((reinterpret_cast<uint64_t>(attrGm) & 31ULL) == 0ULL),
      static_cast<uint16_t>(d >> 3)};
  uint32_t slot = 0u, uCur = uLo;
  while (uCur < uHi) {
    if (!st.prefetched) {
      uint32_t lo0 = static_cast<uint32_t>(gStartUb[uCur]), hi0 = static_cast<uint32_t>(gStartUb[uCur + 1u]);
      if (hi0 - lo0 > st.maxInRows) {
        StreamAttrGiantGroup(st, attrGm, outAttrGm, orderUb, uCur, lo0, hi0, slot);
        slot ^= 1u;
        ++uCur;
        continue;
      }
      StreamAttrPrefetchBatch(st, attrGm, orderUb, gStartUb, uCur, uHi, slot);
    }
    uint32_t curU = st.pfU, curEnd = st.pfUEnd, curSlot = st.pfSlot;
    bool curAllOne = st.pfAllOne;
    uint32_t nxtSlot = curSlot ^ 1u;
    st.prefetched = false;
    if (curEnd < uHi && static_cast<uint32_t>(gStartUb[curEnd + 1u] - gStartUb[curEnd]) <= st.maxInRows) {
      StreamAttrPrefetchBatch(st, attrGm, orderUb, gStartUb, curEnd, uHi, nxtSlot);
    }
    StreamAttrDrainSlot(st, outAttrGm, gStartUb, curU, curEnd, curSlot, curAllOne);
    slot = nxtSlot;
    uCur = curEnd;
  }
  for (uint32_t s = 0u; s < 2u; ++s) {
    if (st.inUsed[s]) WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
    if (st.inMte3[s]) WaitFlag<HardEvent::MTE3_MTE2>(static_cast<event_t>(s));
    if (st.outUsed[s]) WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(s));
  }
  SetFlag<HardEvent::MTE3_S>(EVENT_ID3);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID3);
}

}  // namespace edge_v5
