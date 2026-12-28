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

#include "eic_large_radix.h"

namespace edge_v5 {

constexpr uint32_t LG_S      = 0x00000u; // 16 KiB
constexpr uint32_t LG_D      = 0x04000u; // 16 KiB
constexpr uint32_t LG_K      = 0x08600u; // 16 KiB (guard at 0x085FC strictly above wsGrp 0x04400..0x08404)
constexpr uint32_t LG_V      = 0x0C600u; // 16 KiB
constexpr uint32_t LG_PING   = 0x10600u; // 32 KiB
constexpr uint32_t LG_PONG   = 0x18600u; // 32 KiB
constexpr uint32_t LG_PREV   = 0x20600u; // 16 KiB
constexpr uint32_t LG_IOTA   = 0x24600u; // 16 KiB -> 0x28600
constexpr uint32_t LV2_MASK  = 0x28600u; // 512 B
constexpr uint32_t LV2_DUMMY = 0x28800u; // 256 B
constexpr uint32_t LV2_BBASE = 0x28900u; // 2112 B (513 u32)
constexpr uint32_t LV2_BSIZE = 0x29180u; // 2048 B (512 u32)
constexpr uint32_t LV2_BMY   = 0x29980u; // 2112 B (reused as LV2_BU in Phase 4A/4B)
constexpr uint32_t LV2_BU    = 0x29980u;
constexpr uint32_t LV2_BOUT  = 0x2A200u; // 2112 B (reused as LV2_BSTR in Phase 1/2)
constexpr uint32_t LV2_BSTR  = 0x2A200u;
constexpr uint32_t LV2_LHIST = 0x2AA80u; // 2048 B (reused as LV2_OMY in Phase 4B/4C)
constexpr uint32_t LV2_OMY   = 0x2AA80u;
constexpr uint32_t LV2_BKEY  = 0x2B300u; // 2048 B
constexpr uint32_t LV2_BSTR4 = 0x2BB00u; // 2112 B
constexpr uint32_t LV2_OBASE = 0x2C380u; // 2112 B
constexpr uint32_t LV2_OSIZE = 0x2CC00u; // 2048 B -> ends 0x2D400 < 0x2D800

struct LargeCtx {
  __gm__ const int32_t* srcGm;
  __gm__ const int32_t* dstGm;
  __gm__ const float* attrGm;
  __gm__ int32_t* outSrcGm;
  __gm__ int32_t* outDstGm;
  __gm__ float* outAttrGm;
  __gm__ int32_t* invGm;
  __gm__ int32_t* wsSrc;
  __gm__ int32_t* wsDst;
  __gm__ int32_t* wsIdx;
  __gm__ int32_t* wsGrp;
  __gm__ int32_t* wsSub;
  __gm__ int32_t* wsMeta;
  __gm__ int32_t* wsRank;
  __gm__ int32_t* wsHist;
  __gm__ int32_t* wsMinMax;
  __gm__ int32_t* wsBu;
  __gm__ int32_t* wsFlag;
  __gm__ float* wsPattr;
  LargePlan p;
  uint32_t cid;
  uint32_t cores;
  uint32_t k;
  uint32_t d;
  uint32_t shift;
  uint32_t logB;
  uint32_t origShift;
  uint32_t OB;
  uint32_t B;
  uint32_t histStride;
  uint32_t cLo;
  uint32_t cHi;
  uint32_t myN;
};

static __aicore__ __attribute__((always_inline)) inline void BuildIota4KLarge(uint32_t ioOff, uint32_t prevOff) {
  __ubuf__ uint64_t* p = UbU64(ioOff);
  p[0] = 0x0000000100000000ULL; p[1] = 0x0000000300000002ULL;
  p[2] = 0x0000000500000004ULL; p[3] = 0x0000000700000006ULL;
  p[4] = 0x0000000900000008ULL; p[5] = 0x0000000B0000000AULL;
  p[6] = 0x0000000D0000000CULL; p[7] = 0x0000000F0000000EULL;
  SetFlag<HardEvent::S_V>(EVENT_ID3);
  WaitFlag<HardEvent::S_V>(EVENT_ID3);
  __ubuf__ int32_t* io = UbI32(ioOff);
  set_mask_norm();
  set_vector_mask(0ULL, 0xFFFFULL);
  vadds(io + 16, io, 16, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFFFFFULL);
  vadds(io + 32, io, 32, 1, 1, 1, 8, 8);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
  vadds(io + 64, io, 64, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vadds(io + 128, io, 128, 2, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vadds(io + 256, io, 256, 4, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vadds(io + 512, io, 512, 8, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vadds(io + 1024, io, 1024, 16, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vadds(io + 2048, io, 2048, 32, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vshl(UbI32(prevOff), io, 2, 64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vadds(UbI32(prevOff), UbI32(prevOff), 28, 64, 1, 1, 8, 8); pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t PadPow2Large(uint32_t n) {
  if (n <= 32u) return 32u;
  if (n <= 64u) return 64u;
  if (n <= 128u) return 128u;
  if (n <= 256u) return 256u;
  if (n <= 512u) return 512u;
  if (n <= 1024u) return 1024u;
  if (n <= 2048u) return 2048u;
  return 4096u;
}

static __aicore__ __attribute__((always_inline)) inline void PadTailZeroLarge(
    uint32_t keyOff, uint32_t n, uint32_t nPad) {
  if (n >= nPad) return;
  __ubuf__ int32_t* kp = UbI32(keyOff);
  uint32_t bStart = n & ~63u;
  uint32_t rem = n & 63u;
  if (rem != 0u) {
    set_mask_norm();
    set_vector_mask(0ULL, ~((1ULL << rem) - 1ULL));
    vector_dup(kp + bStart, 0, 1, 1, 1, 8, 8);
    ResetMaskNorm();
    bStart += 64u;
  }
  if (bStart < nPad) {
    vector_dup(kp + bStart, 0, static_cast<uint8_t>((nPad - bStart) >> 6), 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void MrgSort2Pair(
    uint32_t dstOff, uint32_t srcOff, uint32_t runBytes, uint16_t runLen) {
  __ubuf__ float* s[4] = {UbF32(srcOff), UbF32(srcOff + runBytes), UbF32(srcOff), UbF32(srcOff)};
  vmrgsort4(UbF32(dstOff), s, 1, runLen, runLen, 0, 0, false, 0x3u);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t SortPow2Large(
    uint32_t keyOff, uint32_t valOff, uint32_t pingOff, uint32_t pongOff, uint32_t nPad) {
  vbitsort(UbF32(pingOff), UbF32(keyOff), UbU32(valOff), static_cast<uint8_t>(nPad >> 5));
  pipe_barrier(PIPE_V);
  if (nPad == 32u) return pingOff;
  if (nPad == 64u) {
    MrgSort2Pair(pongOff, pingOff, 256u, 32u);
    return pongOff;
  }
  MrgSort4Quad(pongOff, pingOff, 256u, static_cast<uint8_t>(nPad >> 7), 32u);
  pipe_barrier(PIPE_V);
  if (nPad == 128u) return pongOff;
  if (nPad == 256u) {
    MrgSort2Pair(pingOff, pongOff, 1024u, 128u);
    return pingOff;
  }
  MrgSort4Quad(pingOff, pongOff, 1024u, static_cast<uint8_t>(nPad >> 9), 128u);
  pipe_barrier(PIPE_V);
  if (nPad == 512u) return pingOff;
  if (nPad == 1024u) {
    MrgSort2Pair(pongOff, pingOff, 4096u, 512u);
    return pongOff;
  }
  MrgSort4Quad(pongOff, pingOff, 4096u, static_cast<uint8_t>(nPad >> 11), 512u);
  pipe_barrier(PIPE_V);
  if (nPad == 2048u) return pongOff;
  MrgSort2Pair(pingOff, pongOff, 16384u, 2048u);
  return pingOff;
}

static __aicore__ __attribute__((always_inline)) inline void UpdateMinMax1Vec(
    uint32_t arrOff, uint32_t tmpOff, uint32_t n, int32_t& minV, int32_t& maxV) {
  if (n == 0u) return;
  uint32_t full = n & ~63u;
  if (full >= 64u) {
    ResetMaskNorm();
    vadds(UbI32(tmpOff), UbI32(arrOff), 0, 1, 1, 1, 8, 8);
    vadds(UbI32(tmpOff + 256u), UbI32(arrOff), 0, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (uint32_t off = 64u; off < full; off += 64u) {
      vmin(UbI32(tmpOff), UbI32(tmpOff), UbI32(arrOff) + off, 1, 1, 1, 1, 8, 8, 8);
      vmax(UbI32(tmpOff + 256u), UbI32(tmpOff + 256u), UbI32(arrOff) + off, 1, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
    set_vector_mask(0ULL, 0xFFFFFFFFULL);
    vmin(UbI32(tmpOff), UbI32(tmpOff), UbI32(tmpOff) + 32, 1, 1, 1, 1, 8, 8, 8);
    vmax(UbI32(tmpOff + 256u), UbI32(tmpOff + 256u), UbI32(tmpOff + 256u) + 32, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFFFULL);
    vmin(UbI32(tmpOff), UbI32(tmpOff), UbI32(tmpOff) + 16, 1, 1, 1, 1, 8, 8, 8);
    vmax(UbI32(tmpOff + 256u), UbI32(tmpOff + 256u), UbI32(tmpOff + 256u) + 16, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    set_vector_mask(0ULL, 0xFFULL);
    vmin(UbI32(tmpOff), UbI32(tmpOff), UbI32(tmpOff) + 8, 1, 1, 1, 1, 8, 8, 8);
    vmax(UbI32(tmpOff + 256u), UbI32(tmpOff + 256u), UbI32(tmpOff + 256u) + 8, 1, 1, 1, 1, 8, 8, 8);
    ResetMaskNorm();
    SetFlag<HardEvent::V_S>(EVENT_ID3);
    WaitFlag<HardEvent::V_S>(EVENT_ID3);
    __ubuf__ int32_t* p0 = UbI32(tmpOff);
    __ubuf__ int32_t* p1 = UbI32(tmpOff + 256u);
    for (uint32_t i = 0u; i < 8u; ++i) {
      if (p0[i] < minV) minV = p0[i];
      if (p1[i] > maxV) maxV = p1[i];
    }
  }
  for (uint32_t i = full; i < n; ++i) {
    int32_t v = UbI32(arrOff)[i];
    if (v < minV) minV = v;
    if (v > maxV) maxV = v;
  }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t ColSumAndPrefixLarge(
    __gm__ const int32_t* wsHist, uint32_t cores, uint32_t cid, uint32_t B,
    uint32_t allHOff, uint32_t totOff, uint32_t befOff,
    uint32_t bBaseOff, uint32_t bSizeOff, uint32_t myOffOff) {
  LoadB32(UbU8(allHOff), wsHist, cores * B);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  ResetMaskNorm();
  uint8_t rB = static_cast<uint8_t>(B >> 6);
  vector_dup(UbI32(totOff), 0, rB, 1, 1, 8, 8);
  vector_dup(UbI32(befOff), 0, rB, 1, 1, 8, 8);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  __ubuf__ int32_t* allH = UbI32(allHOff);
  __ubuf__ int32_t* tot = UbI32(totOff);
  __ubuf__ int32_t* bef = UbI32(befOff);
  for (uint32_t c = 0u; c < cores; ++c) {
    vadd(tot, tot, allH + c * B, rB, 1, 1, 1, 8, 8, 8);
    if (c < cid) vadd(bef, bef, allH + c * B, rB, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  __ubuf__ uint32_t* bBase = UbU32(bBaseOff);
  __ubuf__ uint32_t* bSize = UbU32(bSizeOff);
  __ubuf__ uint32_t* myOff = UbU32(myOffOff);
  uint32_t pref = 0u;
  uint32_t maxBucket = 0u;
  for (uint32_t b = 0u; b < B; ++b) {
    uint32_t t = static_cast<uint32_t>(tot[b]);
    uint32_t bf = static_cast<uint32_t>(bef[b]);
    bBase[b] = pref;
    bSize[b] = t;
    myOff[b] = pref + bf;
    if (t > maxBucket) maxBucket = t;
    pref += t;
  }
  bBase[B] = pref;
  return maxBucket;
}

template <bool NEED_VAL, uint32_t BSTR_OFF>
static __aicore__ __attribute__((always_inline)) inline uint8_t LargeSortBucketRuns(
    uint32_t keySrcOff, uint32_t sh, uint32_t n) {
  uint32_t nPad = PadPow2Large(n);
  uint8_t r64 = static_cast<uint8_t>(AlignUp(n, 64u) >> 6);
  ResetMaskNorm();
  vector_dup(UbI32(LG_V), 0x7F7FFFFF, r64, 1, 1, 8, 8);
  vshr(UbI32(LG_K), UbI32(keySrcOff), static_cast<int32_t>(sh), r64, 1, 1, 8, 8, false);
  pipe_barrier(PIPE_V);
  vsub(UbI32(LG_K), UbI32(LG_V), UbI32(LG_K), r64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  PadTailZeroLarge(LG_K, n, nPad);
  uint32_t resOff = SortPow2Large(LG_K, LG_IOTA, LG_PING, LG_PONG, nPad);
  uint8_t r32 = static_cast<uint8_t>(nPad >> 5);
  vreducev2(UbU32(LG_K), UbU32(resOff), UbU32(LV2_DUMMY), r32, 1, 1, 8, 0);
  if (NEED_VAL) {
    vreducev2(UbU32(LG_V), UbU32(resOff), UbU32(LV2_DUMMY), r32, 1, 2, 8, 0);
  }
  pipe_barrier(PIPE_V);
  vgather(UbU32(LG_PING), UbU32(LG_PREV), LG_K - 32u, 8, r64);
  pipe_barrier(PIPE_V);
  vcmpv_ne(UbU8(LV2_MASK), UbF32(LG_K), UbF32(LG_PING), r64, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(n));
  vreducev2(UbU32(BSTR_OFF), UbU32(LG_IOTA), UbU32(LV2_MASK), 1, 1, 0, 8, 0);
  vreducev2(UbU32(LV2_BKEY), UbU32(LG_K), UbU32(LV2_MASK), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  return r64;
}

template <uint32_t BSTR_OFF, event_t EV>
static __aicore__ __attribute__((always_inline)) inline void LargeAccumBucketHist(
    uint32_t n, __ubuf__ uint32_t* lHist) {
  SetFlag<HardEvent::V_S>(EV);
  WaitFlag<HardEvent::V_S>(EV);
  uint32_t m = static_cast<uint32_t>(get_rsvd_cnt());
  __ubuf__ int32_t* bs = UbI32(BSTR_OFF);
  __ubuf__ int32_t* bk = UbI32(LV2_BKEY);
  bs[m] = static_cast<int32_t>(n);
  for (uint32_t j = 0u; j < m; ++j) {
    uint32_t b = 0x7F7FFFFFu - static_cast<uint32_t>(bk[j]);
    lHist[b] += static_cast<uint32_t>(bs[j + 1u] - bs[j]);
  }
}

template <bool WITH_IDX, bool RECORD_HIST, uint32_t BSTR_OFF>
static __aicore__ __attribute__((always_inline)) inline uint32_t LargeGatherSortedRuns(
    uint32_t n, uint8_t r64, int32_t posBase, __ubuf__ uint32_t* lHist) {
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  pipe_barrier(PIPE_V);
  vshl(UbI32(LG_K), UbI32(LG_V), 2, r64, 1, 1, 8, 8);
  if (WITH_IDX) {
    vadds(UbI32(LG_PONG), UbI32(LG_V), posBase, r64, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
  vgather(UbU32(LG_PING), UbU32(LG_K), LG_S, 8, r64);
  vgather(UbU32(LG_PING + 0x4000u), UbU32(LG_K), LG_D, 8, r64);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  uint32_t m = static_cast<uint32_t>(get_rsvd_cnt());
  __ubuf__ int32_t* bs = UbI32(BSTR_OFF);
  bs[m] = static_cast<int32_t>(n);
  if (RECORD_HIST) {
    __ubuf__ int32_t* bk = UbI32(LV2_BKEY);
    for (uint32_t j = 0u; j < m; ++j) {
      uint32_t b = 0x7F7FFFFFu - static_cast<uint32_t>(bk[j]);
      lHist[b] = static_cast<uint32_t>(bs[j + 1u] - bs[j]);
    }
  }
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  return m;
}

template <bool THREE_ARRAYS>
static __aicore__ __attribute__((always_inline)) inline void LargeScatterSmallUnaligned(
    __gm__ int32_t* dst0, __gm__ int32_t* dst1, __gm__ int32_t* dst2,
    uint32_t s, uint32_t cnt, uint32_t dstPos, uint32_t& stSl, bool stBusy[2]) {
  if (stBusy[stSl]) {
    WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(stSl));
    stBusy[stSl] = false;
  }
  uint32_t baseU = stSl * (THREE_ARRAYS ? 0x3000u : 0x2000u);
  uint8_t cR64 = static_cast<uint8_t>(AlignUp(cnt, 64u) >> 6);
  ResetMaskNorm();
  vadds(UbI32(LG_V), UbI32(LG_PREV), static_cast<int32_t>(s << 2) - 28, cR64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vgather(UbU32(baseU), UbU32(LG_V), LG_PING, 8, cR64);
  vgather(UbU32(baseU + 0x1000u), UbU32(LG_V), LG_PING + 0x4000u, 8, cR64);
  if (THREE_ARRAYS) vgather(UbU32(baseU + 0x2000u), UbU32(LG_V), LG_PONG, 8, cR64);
  SetFlag<HardEvent::V_MTE3>(static_cast<event_t>(stSl));
  WaitFlag<HardEvent::V_MTE3>(static_cast<event_t>(stSl));
  StoreB32(dst0 + dstPos, UbU8(baseU), cnt);
  StoreB32(dst1 + dstPos, UbU8(baseU + 0x1000u), cnt);
  if (THREE_ARRAYS) StoreB32(dst2 + dstPos, UbU8(baseU + 0x2000u), cnt);
  SetFlag<HardEvent::MTE3_V>(static_cast<event_t>(stSl));
  stBusy[stSl] = true;
  stSl ^= 1u;
}

template <bool THREE_ARRAYS>
static __aicore__ __attribute__((always_inline)) inline void LargeScatterBigUnaligned(
    __gm__ int32_t* dst0, __gm__ int32_t* dst1, __gm__ int32_t* dst2,
    uint32_t s, uint32_t cnt, uint32_t dstPos, bool stBusy[2]) {
  for (uint32_t z = 0u; z < 2u; ++z) {
    if (stBusy[z]) {
      WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(z));
      stBusy[z] = false;
    }
  }
  uint8_t cR64 = static_cast<uint8_t>(AlignUp(cnt, 64u) >> 6);
  ResetMaskNorm();
  vadds(UbI32(LG_V), UbI32(LG_PREV), static_cast<int32_t>(s << 2) - 28, cR64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vgather(UbU32(LG_S), UbU32(LG_V), LG_PING, 8, cR64);
  vgather(UbU32(LG_D), UbU32(LG_V), LG_PING + 0x4000u, 8, cR64);
  if (THREE_ARRAYS) vgather(UbU32(LG_K), UbU32(LG_V), LG_PONG, 8, cR64);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
  StoreB32(dst0 + dstPos, UbU8(LG_S), cnt);
  StoreB32(dst1 + dstPos, UbU8(LG_D), cnt);
  if (THREE_ARRAYS) StoreB32(dst2 + dstPos, UbU8(LG_K), cnt);
  SetFlag<HardEvent::MTE3_V>(EVENT_ID2);
  WaitFlag<HardEvent::MTE3_V>(EVENT_ID2);
}

template <bool THREE_ARRAYS, bool UPDATE_MYOFF, uint32_t BSTR_OFF>
static __aicore__ __attribute__((always_inline)) inline void LargeScatterRuns(
    __gm__ int32_t* dst0, __gm__ int32_t* dst1, __gm__ int32_t* dst2,
    __ubuf__ uint32_t* myOff, uint32_t m) {
  __ubuf__ int32_t* bs = UbI32(BSTR_OFF);
  __ubuf__ int32_t* bk = UbI32(LV2_BKEY);
  uint32_t stSl = 0u;
  bool stBusy[2] = {false, false};
  for (uint32_t j = 0u; j < m; ++j) {
    uint32_t b = 0x7F7FFFFFu - static_cast<uint32_t>(bk[j]);
    uint32_t s = static_cast<uint32_t>(bs[j]);
    uint32_t cnt = static_cast<uint32_t>(bs[j + 1u]) - s;
    uint32_t dstPos = myOff[b];
    if ((s & 7u) == 0u) {
      StoreB32(dst0 + dstPos, UbU8(LG_PING + (s << 2)), cnt);
      StoreB32(dst1 + dstPos, UbU8(LG_PING + 0x4000u + (s << 2)), cnt);
      if (THREE_ARRAYS) StoreB32(dst2 + dstPos, UbU8(LG_PONG + (s << 2)), cnt);
    } else if (cnt <= 1024u) {
      LargeScatterSmallUnaligned<THREE_ARRAYS>(dst0, dst1, dst2, s, cnt, dstPos, stSl, stBusy);
    } else {
      LargeScatterBigUnaligned<THREE_ARRAYS>(dst0, dst1, dst2, s, cnt, dstPos, stBusy);
    }
    if (UPDATE_MYOFF) myOff[b] = dstPos + cnt;
  }
  for (uint32_t z = 0u; z < 2u; ++z) {
    if (stBusy[z]) WaitFlag<HardEvent::MTE3_V>(static_cast<event_t>(z));
  }
}

} // namespace edge_v5
