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

#include "eic_base.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void TreeSumRowsInPlace(
    __ubuf__ float* rowsBuf, uint32_t rows, uint32_t pitch) {
  if (rows <= 1u) return;
  ResetMaskNorm();
  uint32_t rem = rows;
  while (rem > 1u) {
    uint32_t half = rem >> 1;
    VAddF32(rowsBuf, rowsBuf, rowsBuf + (rem - half) * pitch, half * pitch);
    pipe_barrier(PIPE_V);
    rem -= half;
  }
}

static __aicore__ __attribute__((always_inline)) inline void ScalarAccumRows(
    __ubuf__ float* dst, __ubuf__ const float* src, uint32_t nRows, uint32_t d, bool intoRow0) {
  for (uint32_t r = 0u; r < nRows; ++r) {
    uint32_t dOff = intoRow0 ? 0u : (r * d);
    uint32_t sOff = r * d;
    for (uint32_t c = 0u; c < d; ++c) {
      dst[dOff + c] += src[sOff + c];
    }
  }
}

__attribute__((noinline)) __aicore__ inline void TreeSumTightColdScalar(
    __ubuf__ float* buf, uint32_t rows, uint32_t d, uint32_t g, uint32_t fullBlks) {
  uint32_t blkElems = g * d;
  uint32_t tailRows = rows - fullBlks * g;
  if (fullBlks > 0u) {
    if (tailRows > 0u) {
      ScalarAccumRows(buf, buf + fullBlks * blkElems, tailRows, d, false);
    }
    if (g > 1u) {
      ScalarAccumRows(buf, buf + d, g - 1u, d, true);
    }
    return;
  }
  if (rows > 1u) {
    ScalarAccumRows(buf, buf + d, rows - 1u, d, true);
  }
}

__attribute__((noinline)) __aicore__ inline void TreeSumTightFoldGeneralCold(
    __ubuf__ float* buf, uint32_t fullBlks, uint32_t p2, uint32_t blkElems) {
  if (fullBlks > p2) {
    VAddF32(buf, buf, buf + p2 * blkElems, (fullBlks - p2) * blkElems);
    pipe_barrier(PIPE_V);
  }
  uint32_t cur = p2;
  ResetMaskNorm();
  while (cur > 1u) {
    uint32_t half = cur >> 1;
    uint32_t elems = half * blkElems;
    if (elems >= 64u && (elems & 63u) == 0u && (elems >> 6) <= 255u) {
      vadd(buf, buf, buf + elems, static_cast<uint8_t>(elems >> 6), 1, 1, 1, 8, 8, 8);
    } else if (elems < 64u) {
      set_vector_mask(0ULL, (1ULL << elems) - 1ULL);
      vadd(buf, buf, buf + elems, 1, 1, 1, 1, 8, 8, 8);
      ResetMaskNorm();
    } else {
      VAddF32(buf, buf, buf + elems, elems);
    }
    pipe_barrier(PIPE_V);
    cur = half;
  }
}

static __aicore__ __attribute__((always_inline)) inline void TreeFoldBlk8Rem(
    __ubuf__ float* buf, uint32_t fullBlks, uint32_t p2) {
  if (fullBlks <= p2) return;
  uint32_t remElems = (fullBlks - p2) << 3;
  uint32_t full64 = remElems >> 6;
  uint32_t tail64 = remElems & 63u;
  uint32_t src2 = p2 << 3;
  if (full64 > 0u) {
    vadd(buf, buf, buf + src2, static_cast<uint8_t>(full64), 1, 1, 1, 8, 8, 8);
  }
  if (tail64 > 0u) {
    uint32_t off = full64 << 6;
    set_vector_mask(0ULL, (1ULL << tail64) - 1ULL);
    vadd(buf + off, buf + off, buf + src2 + off, 1, 1, 1, 1, 8, 8, 8);
    ResetMaskNorm();
  }
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t TreeFoldBlk8High(
    __ubuf__ float* buf, uint32_t cur) {
  if (cur == 4096u) {
    vadd(buf, buf, buf + 16384, 128, 1, 1, 1, 8, 8, 8);
    vadd(buf + 8192, buf + 8192, buf + 24576, 128, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    cur = 2048u;
  }
  if (cur == 2048u) { vadd(buf, buf, buf + 8192, 128, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); cur = 1024u; }
  if (cur == 1024u) { vadd(buf, buf, buf + 4096, 64, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); cur = 512u; }
  if (cur == 512u) { vadd(buf, buf, buf + 2048, 32, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); cur = 256u; }
  return cur;
}

static __aicore__ __attribute__((always_inline)) inline void TreeFoldBlk8Low(
    __ubuf__ float* buf, uint32_t cur) {
  if (cur == 256u) { vadd(buf, buf, buf + 1024, 16, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); cur = 128u; }
  if (cur == 128u) { vadd(buf, buf, buf + 512, 8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); cur = 64u; }
  if (cur == 64u) { vadd(buf, buf, buf + 256, 4, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); cur = 32u; }
  if (cur == 32u) { vadd(buf, buf, buf + 128, 2, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); cur = 16u; }
  if (cur == 16u) { vadd(buf, buf, buf + 64, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); cur = 8u; }
  if (cur == 8u) { set_vector_mask(0ULL, 0xFFFFFFFFULL); vadd(buf, buf, buf + 32, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); cur = 4u; }
  if (cur == 4u) { set_vector_mask(0ULL, 0xFFFFULL); vadd(buf, buf, buf + 16, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); cur = 2u; }
  if (cur == 2u) { set_vector_mask(0ULL, 0xFFULL); vadd(buf, buf, buf + 8, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V); }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t CalcGroupShift(uint32_t d) {
  if ((d & 7u) == 0u) return 0u;
  if ((d & 3u) == 0u) return 1u;
  return ((d & 1u) == 0u) ? 2u : 3u;
}

static __aicore__ __attribute__((always_inline)) inline bool TreeSumTightFast(
    __ubuf__ float* buf, uint32_t rows, uint32_t d) {
  if (rows <= 1u) return false;
  uint32_t gShift = CalcGroupShift(d);
  uint32_t g = 1u << gShift;
  uint32_t blkElems = d << gShift;
  uint32_t fullBlks = rows >> gShift;
  uint32_t tailRows = rows & (g - 1u);
  if (fullBlks > 1u) {
    uint32_t p2 = 1u << static_cast<uint32_t>(63 - clz(static_cast<uint64_t>(fullBlks)));
    if (blkElems == 8u && p2 <= 256u) {
      ResetMaskNorm();
      TreeFoldBlk8Rem(buf, fullBlks, p2);
      TreeFoldBlk8Low(buf, p2);
      ResetMaskNorm();
    } else {
      TreeSumTightFoldGeneralCold(buf, fullBlks, p2, blkElems);
    }
  }
  if (fullBlks > 0u && tailRows == 0u && g == 1u) return false;
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  if (fullBlks > 0u && tailRows == 0u && g == 2u && d == 4u) {
    buf[0] += buf[4]; buf[1] += buf[5]; buf[2] += buf[6]; buf[3] += buf[7];
    return true;
  }
  TreeSumTightColdScalar(buf, rows, d, g, fullBlks);
  return true;
}

static __aicore__ __attribute__((always_inline)) inline void TreeSumTightInPlace(
    __ubuf__ float* buf, uint32_t rows, uint32_t d) {
  if (TreeSumTightFast(buf, rows, d)) {
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
  }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t PadTailLeadBlk(
    __ubuf__ int32_t* buf, uint32_t k, uint32_t kPad, int32_t padVal) {
  uint32_t blkStart = k & ~63u;
  uint32_t offInBlk = k & 63u;
  if (offInBlk > 0u) {
    uint32_t endInBlk = (kPad - blkStart) < 64u ? (kPad - blkStart) : 64u;
    uint64_t hiMask = (endInBlk == 64u) ? ~0ULL : ((1ULL << endInBlk) - 1ULL);
    uint64_t loMask = (1ULL << offInBlk) - 1ULL;
    set_mask_norm();
    set_vector_mask(0ULL, hiMask & ~loMask);
    vector_dup(buf + blkStart, padVal, 1, 1, 1, 8, 8);
    blkStart += 64u;
  }
  return blkStart;
}

template <bool MULTI_CHUNK>
static __aicore__ __attribute__((always_inline)) inline void PadTailImpl(
    __ubuf__ int32_t* buf, uint32_t k, uint32_t kPad, int32_t padVal) {
  if (k >= kPad) return;
  uint32_t off = PadTailLeadBlk(buf, k, kPad, padVal);
  if (off < kPad) {
    ResetMaskNorm();
    uint32_t rem = kPad - off;
    uint32_t full = rem >> 6;
    uint32_t tail = rem & 63u;
    if constexpr (MULTI_CHUNK) {
      while (full > 0u) {
        uint32_t r = full > 255u ? 255u : full;
        vector_dup(buf + off, padVal, static_cast<uint8_t>(r), 1, 1, 8, 8);
        off += r << 6;
        full -= r;
      }
    } else if (full > 0u) {
      vector_dup(buf + off, padVal, static_cast<uint8_t>(full), 1, 1, 8, 8);
      off += full << 6;
    }
    if (tail > 0u) {
      set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
      vector_dup(buf + off, padVal, 1, 1, 1, 8, 8);
    }
  }
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void PadTailSmall(
    __ubuf__ int32_t* buf, uint32_t k, uint32_t kPad, int32_t padVal) {
  PadTailImpl<false>(buf, k, kPad, padVal);
}

static __aicore__ __attribute__((always_inline)) inline void PadTailPipeV(
    __ubuf__ int32_t* buf, uint32_t k, uint32_t kPad, int32_t padVal) {
  PadTailImpl<true>(buf, k, kPad, padVal);
}

static __aicore__ __attribute__((always_inline)) inline void PadTailZeroAfterSub(
    uint32_t off, uint32_t cnt, uint32_t slSz) {
  if (cnt >= slSz) return;
  uint32_t base = cnt & ~63u, rem = cnt & 63u;
  if (rem != 0u) {
    set_mask_norm();
    set_vector_mask(0ULL, ~((1ULL << rem) - 1ULL));
    vector_dup(UbI32(off) + base, 0, 1, 1, 1, 8, 8);
    ResetMaskNorm();
  }
  uint32_t nextBlk = base + ((rem != 0u) ? 64u : 0u);
  if (nextBlk < slSz) {
    vector_dup(UbI32(off) + nextBlk, 0, static_cast<uint8_t>((slSz - nextBlk) >> 6), 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
}

}  // namespace edge_v5
