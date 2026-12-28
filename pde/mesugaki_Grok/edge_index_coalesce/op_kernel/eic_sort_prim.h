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

#include "eic_reduce_pad.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void SeedIotaScalarsU64(
    __ubuf__ int32_t* ioDst, uint32_t offKeySentinel, uint32_t offInvSentinel,
    uint32_t offScr, uint32_t cmpMaskAddr) {
  __ubuf__ uint64_t* io64 = reinterpret_cast<__ubuf__ uint64_t*>(ioDst);
  io64[0] = 0x0000000100000000ULL;
  io64[1] = 0x0000000300000002ULL;
  io64[2] = 0x0000000500000004ULL;
  io64[3] = 0x0000000700000006ULL;
  UbI32(offKeySentinel)[0] = 0;
  UbI32(offInvSentinel)[0] = FLOAT_POS_BASE - 1;
  __ubuf__ uint64_t* scr64 = UbU64(offScr);
  scr64[0] = static_cast<uint64_t>(cmpMaskAddr);
  scr64[1] = 0ULL;
  SetFlag<HardEvent::S_V>(EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void SeedIotaDescPrev16(
    __ubuf__ int32_t* ioDst, __ubuf__ int32_t* descDst, __ubuf__ int32_t* prDst,
    bool doDesc, bool doPrev, uint32_t offKeySentinel, uint32_t offInvSentinel,
    uint32_t offScr, uint32_t cmpMaskAddr) {
  __ubuf__ uint64_t* io64 = reinterpret_cast<__ubuf__ uint64_t*>(ioDst);
  io64[0] = 0x0000000100000000ULL; io64[1] = 0x0000000300000002ULL;
  io64[2] = 0x0000000500000004ULL; io64[3] = 0x0000000700000006ULL;
  io64[4] = 0x0000000900000008ULL; io64[5] = 0x0000000B0000000AULL;
  io64[6] = 0x0000000D0000000CULL; io64[7] = 0x0000000F0000000EULL;
  if (doDesc) {
    __ubuf__ uint64_t* d64 = reinterpret_cast<__ubuf__ uint64_t*>(descDst);
    d64[0] = 0x7F7FFFFE7F7FFFFFULL; d64[1] = 0x7F7FFFFC7F7FFFFDULL;
    d64[2] = 0x7F7FFFFA7F7FFFFBULL; d64[3] = 0x7F7FFFF87F7FFFF9ULL;
    d64[4] = 0x7F7FFFF67F7FFFF7ULL; d64[5] = 0x7F7FFFF47F7FFFF5ULL;
    d64[6] = 0x7F7FFFF27F7FFFF3ULL; d64[7] = 0x7F7FFFF07F7FFFF1ULL;
  }
  if (doPrev) {
    __ubuf__ uint64_t* pr64 = reinterpret_cast<__ubuf__ uint64_t*>(prDst);
    pr64[0] = 0x000000200000001CULL; pr64[1] = 0x0000002800000024ULL;
    pr64[2] = 0x000000300000002CULL; pr64[3] = 0x0000003800000034ULL;
    pr64[4] = 0x000000400000003CULL; pr64[5] = 0x0000004800000044ULL;
    pr64[6] = 0x000000500000004CULL; pr64[7] = 0x0000005800000054ULL;
  }
  UbI32(offKeySentinel)[0] = 0;
  UbI32(offInvSentinel)[0] = FLOAT_POS_BASE - 1;
  __ubuf__ uint64_t* scr64 = UbU64(offScr);
  scr64[0] = static_cast<uint64_t>(cmpMaskAddr);
  scr64[1] = 0ULL;
  SetFlag<HardEvent::S_V>(EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void GrowIotaDescPrev16To512(
    __ubuf__ int32_t* ioP, __ubuf__ int32_t* descP, __ubuf__ int32_t* prP,
    uint32_t pongOff, uint8_t reps64, bool doDesc, bool doPrev,
    uint32_t preZeroOff, uint8_t preZeroReps) {
  WaitFlag<HardEvent::S_V>(EVENT_ID3);
  set_mask_norm();
  set_vector_mask(0ULL, 0xFFFFULL);
  vadds(ioP + 16, ioP, 16, 1, 1, 1, 8, 8);
  if (doDesc) vadds(descP + 16, descP, -16, 1, 1, 1, 8, 8);
  if (doPrev) vadds(prP + 16, prP, 64, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFFFFFULL);
  vadds(ioP + 32, ioP, 32, 1, 1, 1, 8, 8);
  if (doDesc) vadds(descP + 32, descP, -32, 1, 1, 1, 8, 8);
  if (doPrev) vadds(prP + 32, prP, 128, 1, 1, 1, 8, 8);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
  vadds(ioP + 64, ioP, 64, 1, 1, 1, 8, 8);
  if (doDesc) vadds(descP + 64, descP, -64, 1, 1, 1, 8, 8);
  if (doPrev) vadds(prP + 64, prP, 256, 1, 1, 1, 8, 8);
  vector_dup(UbI32(pongOff), 0x7F7FFFFF, reps64, 1, 1, 8, 8);
  if (preZeroReps > 0u) {
    vector_dup(UbI32(preZeroOff), 0, preZeroReps, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
  vadds(ioP + 128, ioP, 128, 2, 1, 1, 8, 8);
  if (doDesc) vadds(descP + 128, descP, -128, 2, 1, 1, 8, 8);
  if (doPrev) vadds(prP + 128, prP, 512, 2, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(ioP + 256, ioP, 256, 4, 1, 1, 8, 8);
  if (doDesc) vadds(descP + 256, descP, -256, 4, 1, 1, 8, 8);
  if (doPrev) vadds(prP + 256, prP, 1024, 4, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}

template <bool EXACT_SHIFT>
static __aicore__ __attribute__((always_inline)) inline void KeyEncodePadTailFixed(
    uint32_t srcOff, uint32_t dstOff, uint32_t keyOff, uint32_t pongOff, uint32_t tmpOff,
    uint32_t k, uint32_t nodeShift, uint32_t padBlks, uint8_t reps64) {
  ResetMaskNorm();
  if constexpr (EXACT_SHIFT) {
    vshl(UbI32(keyOff), UbI32(srcOff), nodeShift, reps64, 1, 1, 8, 8);
    vsub(UbI32(pongOff), UbI32(pongOff), UbI32(dstOff), reps64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  } else {
    vshl(UbI32(keyOff), UbI32(srcOff), 10u, reps64, 1, 1, 8, 8);
    vshr(UbI32(tmpOff), UbI32(dstOff), 10, reps64, 1, 1, 8, 8, false);
    pipe_barrier(PIPE_V);
    vsub(UbI32(pongOff), UbI32(pongOff), UbI32(tmpOff), reps64, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  uint32_t full64 = k >> 6, rem = k & 63u;
  if (full64 > 0u) {
    vsub(UbI32(keyOff), UbI32(pongOff), UbI32(keyOff), static_cast<uint8_t>(full64), 1, 1, 1, 8, 8, 8);
  }
  uint32_t nextBlk = full64;
  if (rem > 0u) {
    uint64_t loM = (1ULL << rem) - 1ULL;
    uint32_t bOff = full64 << 6;
    set_vector_mask(0ULL, loM);
    vsub(UbI32(keyOff) + bOff, UbI32(pongOff) + bOff, UbI32(keyOff) + bOff, 1, 1, 1, 1, 8, 8, 8);
    set_vector_mask(0ULL, ~loM);
    vector_dup(UbI32(keyOff) + bOff, 0, 1, 1, 1, 8, 8);
    ++nextBlk;
  }
  if (nextBlk < padBlks) {
    ResetMaskNorm();
    vector_dup(UbI32(keyOff) + (nextBlk << 6), 0, static_cast<uint8_t>(padBlks - nextBlk), 1, 1, 8, 8);
  }
  ResetMaskNorm();
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void GrowIotaOnly8To64(__ubuf__ int32_t* ioDst) {
  set_mask_norm();
  set_vector_mask(0ULL, 0xFFULL);
  vadds(ioDst + 8, ioDst, 8, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFULL);
  vadds(ioDst + 16, ioDst, 16, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFFFFFULL);
  vadds(ioDst + 32, ioDst, 32, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  ResetMaskNorm();
}

static __aicore__ __attribute__((always_inline)) inline void SeedIotaPrevScalarsOnly(
    __ubuf__ int32_t* ioDst, __ubuf__ int32_t* prDst, uint32_t offKeySentinel,
    uint32_t offInvSentinel, uint32_t offScr, uint32_t cmpMaskAddr) {
  __ubuf__ uint64_t* io64 = reinterpret_cast<__ubuf__ uint64_t*>(ioDst);
  __ubuf__ uint64_t* pr64 = reinterpret_cast<__ubuf__ uint64_t*>(prDst);
  io64[0] = 0x0000000100000000ULL; io64[1] = 0x0000000300000002ULL;
  io64[2] = 0x0000000500000004ULL; io64[3] = 0x0000000700000006ULL;
  pr64[0] = 0x000000200000001CULL; pr64[1] = 0x0000002800000024ULL;
  pr64[2] = 0x000000300000002CULL; pr64[3] = 0x0000003800000034ULL;
  UbI32(offKeySentinel)[0] = 0;
  UbI32(offInvSentinel)[0] = FLOAT_POS_BASE - 1;
  __ubuf__ uint64_t* scr64 = UbU64(offScr);
  scr64[0] = static_cast<uint64_t>(cmpMaskAddr);
  scr64[1] = 0ULL;
  SetFlag<HardEvent::S_V>(EVENT_ID3);
}

static __aicore__ __attribute__((always_inline)) inline void GrowIotaPrev8To64(
    __ubuf__ int32_t* ioDst, __ubuf__ int32_t* prDst) {
  set_mask_norm();
  set_vector_mask(0ULL, 0xFFULL);
  vadds(ioDst + 8, ioDst, 8, 1, 1, 1, 8, 8);
  vadds(prDst + 8, prDst, 32, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFULL);
  vadds(ioDst + 16, ioDst, 16, 1, 1, 1, 8, 8);
  vadds(prDst + 16, prDst, 64, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFFFFFULL);
  vadds(ioDst + 32, ioDst, 32, 1, 1, 1, 8, 8);
  vadds(prDst + 32, prDst, 128, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  ResetMaskNorm();
}

static __aicore__ __attribute__((always_inline)) inline void SeedIotaPrev64AndCmp(
    __ubuf__ int32_t* ioDst, __ubuf__ int32_t* prDst, uint32_t offKeySentinel,
    uint32_t offInvSentinel, uint32_t offScr, uint32_t cmpMaskAddr) {
  SeedIotaPrevScalarsOnly(ioDst, prDst, offKeySentinel, offInvSentinel, offScr, cmpMaskAddr);
  WaitFlag<HardEvent::S_V>(EVENT_ID3);
  GrowIotaPrev8To64(ioDst, prDst);
}

static __aicore__ __attribute__((always_inline)) inline void SeedIota64Only(
    __ubuf__ int32_t* iota64, __ubuf__ int32_t* prev64,
    uint32_t offKeySentinel, uint32_t offInvSentinel) {
  iota64[0] = 0;  iota64[1] = 1;  iota64[2] = 2;  iota64[3] = 3;
  iota64[4] = 4;  iota64[5] = 5;  iota64[6] = 6;  iota64[7] = 7;
  prev64[0] = 28; prev64[1] = 32; prev64[2] = 36; prev64[3] = 40;
  prev64[4] = 44; prev64[5] = 48; prev64[6] = 52; prev64[7] = 56;
  UbI32(offKeySentinel)[0] = 0;
  UbI32(offInvSentinel)[0] = FLOAT_POS_BASE - 1;
  SetFlag<HardEvent::S_V>(EVENT_ID3);
  WaitFlag<HardEvent::S_V>(EVENT_ID3);
  GrowIotaPrev8To64(iota64, prev64);
}

template <uint32_t STRIDE_SHIFT>
static __aicore__ __attribute__((always_inline)) inline void BuildSteppedFromSeed(
    __ubuf__ uint32_t* dst, __ubuf__ int32_t* seed64, uint32_t nPad) {
  __ubuf__ int32_t* p = reinterpret_cast<__ubuf__ int32_t*>(dst);
  ResetMaskNorm();
  vadds(p, seed64, 0, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  uint32_t built = 64u;
  while (built < nPad) {
    uint32_t addN = (nPad - built) < built ? (nPad - built) : built;
    uint32_t reps = (addN + 63u) >> 6;
    int32_t delta = static_cast<int32_t>(built << STRIDE_SHIFT);
    uint32_t off = 0u;
    while (reps > 0u) {
      uint32_t r = reps > 255u ? 255u : reps;
      vadds(p + built + off, p + off, delta, static_cast<uint8_t>(r), 1, 1, 8, 8);
      off += r << 6;
      reps -= r;
    }
    pipe_barrier(PIPE_V);
    built += addN;
  }
}

static __aicore__ __attribute__((always_inline)) inline void BuildIotaFromSeed(
    __ubuf__ uint32_t* dst, __ubuf__ int32_t* iota64, uint32_t nPad) {
  BuildSteppedFromSeed<0u>(dst, iota64, nPad);
}

static __aicore__ __attribute__((always_inline)) inline void BuildPrevOffFromSeed(
    __ubuf__ uint32_t* dst, __ubuf__ int32_t* prev64, uint32_t nPad) {
  BuildSteppedFromSeed<2u>(dst, prev64, nPad);
}

static __aicore__ __attribute__((always_inline)) inline bool CheckMaskAllOnes(uint32_t offM0, uint32_t k) {
  uint32_t nWords64 = (k + 63u) >> 6;
  __ubuf__ uint64_t* m64 = UbU64(offM0);
  uint32_t tailBits = k & 63u;
  uint64_t lastMask = (tailBits == 0u) ? ~0ULL : ((1ULL << tailBits) - 1ULL);
  uint64_t allOnes = ~0ULL;
  if (nWords64 == 8u) {
    allOnes = (m64[0] & m64[1] & m64[2] & m64[3]) &
              (m64[4] & m64[5] & m64[6] & (m64[7] | ~lastMask));
  } else {
    for (uint32_t w = 0u; w + 1u < nWords64; ++w) allOnes &= m64[w];
    allOnes &= (m64[nWords64 - 1u] | ~lastMask);
  }
  return allOnes == ~0ULL;
}

static __aicore__ __attribute__((always_inline)) inline bool CheckAllSameUb(
    __ubuf__ int32_t* srcUb, __ubuf__ int32_t* dstUb,
    uint32_t offM0, uint32_t offM1, uint32_t k, int32_t s0, int32_t d0) {
  if (k <= 1u) return true;
  if (srcUb[k - 1u] != s0 || dstUb[k - 1u] != d0) return false;
  if (srcUb[k >> 1] != s0 || dstUb[k >> 1] != d0) return false;
  uint32_t kPad = AlignUp(k, 64u);
  uint32_t reps = kPad >> 6;
  uint32_t mReps = AlignUp(kPad >> 3, 256u) >> 8;
  if (mReps == 0u) mReps = 1u;
  ResetMaskNorm();
  vcmpvs_eq(UbU8(offM0), srcUb, s0, static_cast<uint8_t>(reps), 1, 1, 8, 8);
  vcmpvs_eq(UbU8(offM1), dstUb, d0, static_cast<uint8_t>(reps), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vand(UbU16(offM0), UbU16(offM0), UbU16(offM1), static_cast<uint8_t>(mReps), 1, 1, 1, 8, 8, 8);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  return CheckMaskAllOnes(offM0, k);
}

static __aicore__ __attribute__((always_inline)) inline bool CheckAllSameSrcUb(
    __ubuf__ int32_t* srcUb, uint32_t offM0, uint32_t k, int32_t s0) {
  if (k <= 1u) return true;
  if (srcUb[k - 1u] != s0 || srcUb[k >> 1] != s0) return false;
  uint32_t q1 = k >> 2;
  if (srcUb[q1] != s0 || srcUb[k - 1u - q1] != s0) return false;
  uint32_t kPad = AlignUp(k, 64u);
  ResetMaskNorm();
  vcmpvs_eq(UbU8(offM0), srcUb, s0, static_cast<uint8_t>(kPad >> 6), 1, 1, 8, 8);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  return CheckMaskAllOnes(offM0, k);
}

static __aicore__ __attribute__((always_inline)) inline bool CheckAllDup2Mask(
    uint32_t offNewm, uint32_t k, uint32_t U) {
  if ((k & 1u) != 0u || U != (k >> 1) || k == 0u) return false;
  uint32_t nWords64 = (k + 63u) >> 6;
  __ubuf__ uint64_t* m64 = UbU64(offNewm);
  constexpr uint64_t PAT = 0x5555555555555555ULL;
  uint64_t diff = 0ULL;
  uint32_t w = 0u;
  for (; w + 4u < nWords64; w += 4u) {
    uint64_t a0 = m64[w] ^ PAT, a1 = m64[w + 1u] ^ PAT;
    uint64_t a2 = m64[w + 2u] ^ PAT, a3 = m64[w + 3u] ^ PAT;
    diff |= (a0 | a1) | (a2 | a3);
  }
  for (; w + 1u < nWords64; ++w) diff |= (m64[w] ^ PAT);
  uint32_t tailBits = k & 63u;
  uint64_t lastMask = (tailBits == 0u) ? ~0ULL : ((1ULL << tailBits) - 1ULL);
  diff |= ((m64[nWords64 - 1u] ^ PAT) & lastMask);
  return diff == 0ULL;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t HardwareSortPow2Small(
    uint32_t offKey, uint32_t offVal, uint32_t offPing, uint32_t offPong,
    uint32_t n, uint32_t& outPad, bool alreadyPadded = false) {
  ResetMaskNorm();
  uint32_t nPad = (n > 256u) ? 512u : ((n > 128u) ? 256u : ((n > 64u) ? 128u : ((n > 32u) ? 64u : 32u)));
  outPad = nPad;
  if (!alreadyPadded && n < nPad) PadTailSmall(UbI32(offKey), n, nPad, 0);
  uint32_t blocks = nPad >> 5;
  ResetMaskNorm();
  vbitsort(UbF32(offPing), UbF32(offKey), UbU32(offVal), static_cast<uint8_t>(blocks));
  pipe_barrier(PIPE_V);
  if (blocks == 1u) return offPing;
  if (blocks == 2u) {
    __ubuf__ float* s[4] = {UbF32(offPing), UbF32(offPing + 256u), UbF32(offPing), UbF32(offPing)};
    vmrgsort4(UbF32(offPong), s, 1u, 32u, 32u, 0u, 0u, false, 0x3u);
    pipe_barrier(PIPE_V);
    return offPong;
  }
  MrgSort4Quad(offPong, offPing, 256u, static_cast<uint8_t>(blocks >> 2), 32u);
  pipe_barrier(PIPE_V);
  if (blocks == 4u) return offPong;
  if (blocks == 8u) {
    __ubuf__ float* s[4] = {UbF32(offPong), UbF32(offPong + 1024u), UbF32(offPong), UbF32(offPong)};
    vmrgsort4(UbF32(offPing), s, 1u, 128u, 128u, 0u, 0u, false, 0x3u);
    pipe_barrier(PIPE_V);
    return offPing;
  }
  MrgSort4Quad(offPing, offPong, 1024u, 1u, 128u);
  pipe_barrier(PIPE_V);
  return offPing;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t HardwareSortPow2_2k(
    uint32_t offKey, uint32_t offVal, uint32_t offPing, uint32_t offPong,
    uint32_t n, uint32_t& outPad) {
  if (n <= 512u) return HardwareSortPow2Small(offKey, offVal, offPing, offPong, n, outPad);
  ResetMaskNorm();
  uint32_t nPad = (n > 1024u) ? 2048u : 1024u;
  outPad = nPad;
  if (n < nPad) PadTailSmall(UbI32(offKey), n, nPad, 0);
  uint32_t blocks = nPad >> 5;
  ResetMaskNorm();
  vbitsort(UbF32(offPing), UbF32(offKey), UbU32(offVal), static_cast<uint8_t>(blocks));
  pipe_barrier(PIPE_V);
  MrgSort4Quad(offPong, offPing, 256u, static_cast<uint8_t>(blocks >> 2), 32u);
  pipe_barrier(PIPE_V);
  MrgSort4Quad(offPing, offPong, 1024u, static_cast<uint8_t>(blocks >> 4), 128u);
  pipe_barrier(PIPE_V);
  if (blocks == 32u) {
    __ubuf__ float* s[4] = {UbF32(offPing), UbF32(offPing + 4096u), UbF32(offPing), UbF32(offPing)};
    vmrgsort4(UbF32(offPong), s, 1u, 512u, 512u, 0u, 0u, false, 0x3u);
    pipe_barrier(PIPE_V);
    return offPong;
  }
  MrgSort4Quad(offPong, offPing, 4096u, 1u, 512u);
  pipe_barrier(PIPE_V);
  return offPong;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t MergeSortFullQuads(
    uint32_t curOff, uint32_t nxtOff, uint32_t runLen, uint32_t lastRunLen,
    uint32_t fullQuads, uint32_t remRuns) {
  uint32_t runBytes = runLen << 3;
  uint32_t nextLast = runLen << 2;
  bool tailDiff = (remRuns == 0u) && (lastRunLen != runLen);
  uint32_t eqQuads = tailDiff ? (fullQuads - 1u) : fullQuads;
  if (eqQuads > 0u) {
    MrgSort4Quad(nxtOff, curOff, runBytes, static_cast<uint8_t>(eqQuads), static_cast<uint16_t>(runLen));
  }
  if (tailDiff) {
    uint32_t bOff = eqQuads * (runBytes << 2);
    __ubuf__ float* s[4] = {
      UbF32(curOff + bOff), UbF32(curOff + bOff + runBytes),
      UbF32(curOff + bOff + (runBytes << 1)), UbF32(curOff + bOff + runBytes * 3u)
    };
    vmrgsort4(UbF32(nxtOff + bOff), s, 1u, static_cast<uint16_t>(runLen),
              static_cast<uint16_t>(runLen), static_cast<uint16_t>(runLen),
              static_cast<uint16_t>(lastRunLen), false, 0xFu);
    nextLast = runLen * 3u + lastRunLen;
  }
  return nextLast;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t MergeSortRemRuns(
    uint32_t curOff, uint32_t nxtOff, uint32_t runLen, uint32_t lastRunLen,
    uint32_t fullQuads, uint32_t remRuns) {
  uint32_t runBytes = runLen << 3;
  uint32_t bOff = fullQuads * (runBytes << 2);
  if (remRuns == 1u) {
    CopyUbF32(UbF32(nxtOff + bOff), UbF32(curOff + bOff), lastRunLen << 1);
    return lastRunLen;
  }
  if (remRuns == 2u) {
    __ubuf__ float* s[4] = {
      UbF32(curOff + bOff), UbF32(curOff + bOff + runBytes),
      UbF32(curOff + bOff), UbF32(curOff + bOff)
    };
    vmrgsort4(UbF32(nxtOff + bOff), s, 1u, static_cast<uint16_t>(runLen),
              static_cast<uint16_t>(lastRunLen), 0u, 0u, false, 0x3u);
    return runLen + lastRunLen;
  }
  __ubuf__ float* s[4] = {
    UbF32(curOff + bOff), UbF32(curOff + bOff + runBytes),
    UbF32(curOff + bOff + (runBytes << 1)), UbF32(curOff + bOff)
  };
  vmrgsort4(UbF32(nxtOff + bOff), s, 1u, static_cast<uint16_t>(runLen),
            static_cast<uint16_t>(runLen), static_cast<uint16_t>(lastRunLen), 0u, false, 0x7u);
  return (runLen << 1) + lastRunLen;
}

static __aicore__ __attribute__((always_inline)) inline uint32_t HardwareSortUbRaw(
    uint32_t offKey, uint32_t offIdx, uint32_t offPing, uint32_t offPong,
    uint32_t n, uint32_t& outPad) {
  ResetMaskNorm();
  uint32_t nPad = AlignUp(n, 32u);
  uint32_t p2 = 64u;
  while (p2 < nPad && p2 < 4096u) p2 <<= 1;
  if (p2 >= 512u && nPad <= p2 && (p2 - nPad) <= (p2 >> 4)) nPad = p2;
  outPad = nPad;
  if (n < nPad) PadTailPipeV(UbI32(offKey), n, nPad, 0);
  uint32_t blocks = nPad >> 5;
  ResetMaskNorm();
  vbitsort(UbF32(offPing), UbF32(offKey), UbU32(offIdx), static_cast<uint8_t>(blocks));
  pipe_barrier(PIPE_V);
  if (blocks == 1u) return offPing;

  uint32_t curOff = offPing, nxtOff = offPong, runLen = 32u, numRuns = blocks, lastRunLen = 32u;
  while (numRuns > 1u) {
    uint32_t fullQuads = numRuns >> 2, remRuns = numRuns & 3u;
    uint32_t nextLast = runLen << 2;
    if (fullQuads > 0u) nextLast = MergeSortFullQuads(curOff, nxtOff, runLen, lastRunLen, fullQuads, remRuns);
    if (remRuns > 0u) nextLast = MergeSortRemRuns(curOff, nxtOff, runLen, lastRunLen, fullQuads, remRuns);
    pipe_barrier(PIPE_V);
    uint32_t tmp = curOff; curOff = nxtOff; nxtOff = tmp;
    runLen <<= 2;
    numRuns = fullQuads + (remRuns > 0u ? 1u : 0u);
    lastRunLen = nextLast;
  }
  ResetMaskNorm();
  return curOff;
}

static __aicore__ __attribute__((always_inline)) inline void DeinterleavePairsPat(
    uint32_t pairsOff, uint32_t keysOff, uint32_t valsOff, uint32_t dummyOff, uint32_t nPad) {
  uint8_t reps = static_cast<uint8_t>(nPad >> 5);
  ResetMaskNorm();
  vreducev2(UbU32(keysOff), UbU32(pairsOff), UbU32(dummyOff), reps, 1, 1, 8, 0);
  vreducev2(UbU32(valsOff), UbU32(pairsOff), UbU32(dummyOff), reps, 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
}

}  // namespace edge_v5
