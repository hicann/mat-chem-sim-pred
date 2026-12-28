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

#include "eic_s4k_sort.h"
#include "eic_s4k_inv.h"
#include "eic_s4k_attr.h"

namespace edge_v5 {

constexpr uint32_t L_UB_HIST  = 0x2D800u; // 1024 B (256 u32)
constexpr uint32_t L_UB_BBASE = 0x2DC00u; // 1088 B (257 u32)
constexpr uint32_t L_UB_BSIZE = 0x2E040u; // 1024 B (256 u32)
constexpr uint32_t L_UB_MYOFF = 0x2E440u; // 1088 B (257 u32)
constexpr uint32_t L_UB_SUB   = 0x2E880u; // 1024 B
constexpr uint32_t L_UB_BANK  = 0x2EC80u; // 256 B (256 u8 bank selector)

constexpr uint32_t MED_CH     = 2048u;
constexpr uint32_t MED_SUB_B  = 32u;
constexpr uint32_t MED_ST_CAP = 32u;
constexpr uint32_t MED_ST_S0  = 0x0C000u;
constexpr uint32_t MED_ST_D0  = 0x0D000u;
constexpr uint32_t MED_ST_I0  = 0x0E000u;
constexpr uint32_t MED_ST_S1  = 0x0F000u;
constexpr uint32_t MED_ST_D1  = 0x10000u;
constexpr uint32_t MED_ST_I1  = 0x11000u;

struct MedBucketCtx {
  __gm__ int32_t* bSrc;
  __gm__ int32_t* bDst;
  __gm__ int32_t* bIdx;
  __gm__ int32_t* bGrp;
  __gm__ int32_t* subSrc;
  __gm__ int32_t* subDst;
  __gm__ int32_t* subIdx;
  uint32_t M;
  uint32_t nodes;
  uint32_t loVal;
  uint32_t subShift;
  bool splitByDst;
  bool useMask31;
};

static __aicore__ __attribute__((always_inline)) inline void LargeReduceGiantGroup(
    __gm__ const float* attrGm, __gm__ float* outAttrGm, __gm__ const int32_t* idxGm,
    uint32_t gLo, uint32_t gHi, uint32_t d, uint32_t outRow) {
  uint32_t pitch = AlignUp(d, 8u);
  uint32_t pitchBytes = pitch << 2;
  uint32_t maxInRows = 40960u / pitchBytes;
  if (maxInRows == 0u) maxInRows = 1u;
  __ubuf__ float* acc = UbF32(0x1D000u);
  DupF32(acc, 0.0f, pitch);
  pipe_barrier(PIPE_V);
  for (uint32_t rp = gLo; rp < gHi; rp += maxInRows) {
    uint32_t rt = (gHi - rp) < maxInRows ? (gHi - rp) : maxInRows;
    LoadB32(UbU8(0x00000u), idxGm + rp, rt);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    __ubuf__ int32_t* op = UbI32(0x00000u);
    for (uint32_t j = 0u; j < rt; ++j) {
      uint64_t oi = static_cast<uint64_t>(static_cast<uint32_t>(op[j]));
      LoadB32(UbU8(0x08800u + j * pitchBytes), attrGm + oi * d, d);
    }
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    TreeSumRowsInPlace(UbF32(0x08800u), rt, pitch);
    VAddF32(acc, acc, UbF32(0x08800u), pitch);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
  }
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreRowsF32(outAttrGm + static_cast<uint64_t>(outRow) * d, acc, 1u, d, pitch);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void SortSliceSingleElem(
    __gm__ int32_t* outSrcSlice, __gm__ int32_t* outDstSlice,
    __gm__ int32_t* outIdxSlice, __gm__ int32_t* outGrpSlice) {
  UbI32(U_GSTART)[0] = 0;
  UbI32(U_GSTART)[1] = 1;
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  StoreB32(outSrcSlice, UbU8(U_SRC), 1u);
  StoreB32(outDstSlice, UbU8(U_DST), 1u);
  StoreB32(outIdxSlice, UbU8(U_ATTRIN), 1u);
  StoreB32(outGrpSlice, UbU8(U_GSTART), 2u);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t SortSliceInUb(
    __gm__ const int32_t* srcSlice, __gm__ const int32_t* dstSlice, __gm__ const int32_t* idxSlice,
    __gm__ int32_t* outSrcSlice, __gm__ int32_t* outDstSlice, __gm__ int32_t* outIdxSlice,
    __gm__ int32_t* outGrpSlice, uint32_t M, uint32_t nodes, __gm__ int32_t* outRankSlice = nullptr) {
  if (M == 0u) return 0u;
  LoadB32(UbU8(U_SRC), srcSlice, M);
  LoadB32(UbU8(U_DST), dstSlice, M);
  LoadB32(UbU8(U_ATTRIN), idxSlice, M);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (M == 1u) {
    SortSliceSingleElem(outSrcSlice, outDstSlice, outIdxSlice, outGrpSlice);
    return 1u;
  }
  bool outInSorted = false;
  uint32_t Ub = SortAndDedupUbRaw(M, nodes, true, false, outInSorted);
  uint32_t mPad64 = AlignUp(M, 64u);
  ResetMaskNorm();
  vmuls(UbI32(U_PONG), UbI32(U_ORDER), 4, static_cast<uint8_t>(mPad64 >> 6), 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  VGatherU32(UbU32(U_KEY), UbU32(U_PONG), U_ATTRIN, M);
  pipe_barrier(PIPE_V);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  StoreB32(outSrcSlice, UbU8(U_SSORT), Ub);
  StoreB32(outDstSlice, UbU8(U_DSORT), Ub);
  StoreB32(outIdxSlice, UbU8(U_KEY), M);
  StoreB32(outGrpSlice, UbU8(U_GSTART), Ub + 1u);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  if (outRankSlice != nullptr && Ub < M) {
    ComputeRankPipeV(M, false);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    StoreB32(outRankSlice, UbU8(U_INV), M);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
  }
  return Ub;
}

static __aicore__ __attribute__((always_inline)) inline void MedLoadSrcDstMinMax(
    __gm__ const int32_t* sGm, __gm__ const int32_t* dGm, uint32_t n,
    int32_t& minS, int32_t& maxS, int32_t& minD, int32_t& maxD) {
  minS = 0x7FFFFFFF;
  maxS = -1;
  minD = 0x7FFFFFFF;
  maxD = -1;
  for (uint32_t off = 0u; off < n; off += MED_CH) {
    uint32_t take = (n - off) < MED_CH ? (n - off) : MED_CH;
    LoadB32(UbU8(0x00000u), sGm + off, take);
    LoadB32(UbU8(0x04000u), dGm + off, take);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    __ubuf__ int32_t* sp = UbI32(0x00000u);
    __ubuf__ int32_t* dp = UbI32(0x04000u);
    for (uint32_t i = 0u; i < take; ++i) {
      int32_t sv = sp[i];
      int32_t dv = dp[i];
      if (sv < minS) minS = sv;
      if (sv > maxS) maxS = sv;
      if (dv < minD) minD = dv;
      if (dv > maxD) maxD = dv;
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void MedCountSubBuckets(
    const MedBucketCtx& ctx, __ubuf__ uint32_t* cnt) {
  __gm__ const int32_t* keyGm = ctx.splitByDst ? ctx.bDst : ctx.bSrc;
  for (uint32_t off = 0u; off < ctx.M; off += MED_CH) {
    uint32_t take = (ctx.M - off) < MED_CH ? (ctx.M - off) : MED_CH;
    LoadB32(UbU8(0x00000u), keyGm + off, take);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    __ubuf__ int32_t* kp = UbI32(0x00000u);
    for (uint32_t i = 0u; i < take; ++i) {
      uint32_t kv = static_cast<uint32_t>(kp[i]);
      uint32_t sb = ctx.useMask31 ? ((kv >> ctx.subShift) & 31u) : ((kv - ctx.loVal) >> ctx.subShift);
      cnt[sb] += 1u;
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline bool MedPrepareSplit(
    MedBucketCtx& ctx, uint32_t knownShift, __ubuf__ uint32_t* cnt) {
  if (knownShift >= 5u) {
    ctx.subShift = knownShift - 5u;
    ctx.useMask31 = true;
    MedCountSubBuckets(ctx, cnt);
    return false;
  }
  int32_t minS = 0;
  int32_t maxS = 0;
  int32_t minD = 0;
  int32_t maxD = 0;
  MedLoadSrcDstMinMax(ctx.bSrc, ctx.bDst, ctx.M, minS, maxS, minD, maxD);
  if (minS == maxS && minD == maxD) {
    UbI32(0x00000u)[0] = minS;
    UbI32(0x00020u)[0] = minD;
    UbI32(0x00040u)[0] = 0;
    UbI32(0x00040u)[1] = static_cast<int32_t>(ctx.M);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreB32(ctx.bSrc, UbU8(0x00000u), 1u);
    StoreB32(ctx.bDst, UbU8(0x00020u), 1u);
    StoreB32(ctx.bGrp, UbU8(0x00040u), 2u);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    return true;
  }
  ctx.splitByDst = (minS == maxS);
  ctx.loVal = static_cast<uint32_t>(ctx.splitByDst ? minD : minS);
  uint32_t span = static_cast<uint32_t>(ctx.splitByDst ? (maxD - minD) : (maxS - minS));
  uint32_t bits = 0u;
  uint32_t tmp = span;
  while (tmp != 0u) {
    tmp >>= 1;
    ++bits;
  }
  ctx.subShift = (bits > 5u) ? (bits - 5u) : 0u;
  MedCountSubBuckets(ctx, cnt);
  return false;
}

static __aicore__ __attribute__((always_inline)) inline void MedFlushSubBank(
    const MedBucketCtx& ctx, uint32_t sb, uint32_t bk, uint32_t dstPos, uint32_t count) {
  uint32_t ubByte = sb << 7;
  StoreB32(ctx.subSrc + dstPos, UbU8((bk == 0u ? MED_ST_S0 : MED_ST_S1) + ubByte), count);
  StoreB32(ctx.subDst + dstPos, UbU8((bk == 0u ? MED_ST_D0 : MED_ST_D1) + ubByte), count);
  StoreB32(ctx.subIdx + dstPos, UbU8((bk == 0u ? MED_ST_I0 : MED_ST_I1) + ubByte), count);
}

static __aicore__ __attribute__((always_inline)) inline void MedFlushFullSub(
    const MedBucketCtx& ctx, uint32_t sb, uint32_t bk,
    __ubuf__ uint32_t* curOff, __ubuf__ uint8_t* sbBank, uint32_t inFlight[2]) {
  uint32_t dstPos = curOff[sb];
  SetFlag<HardEvent::S_MTE3>(static_cast<event_t>(bk));
  WaitFlag<HardEvent::S_MTE3>(static_cast<event_t>(bk));
  MedFlushSubBank(ctx, sb, bk, dstPos, MED_ST_CAP);
  inFlight[bk] |= (1u << sb);
  uint32_t nxt = bk ^ 1u;
  if ((inFlight[nxt] & (1u << sb)) != 0u) {
    SetFlag<HardEvent::MTE3_S>(static_cast<event_t>(nxt));
    WaitFlag<HardEvent::MTE3_S>(static_cast<event_t>(nxt));
    inFlight[nxt] = 0u;
  }
  sbBank[sb] = static_cast<uint8_t>(nxt);
  curOff[sb] = dstPos + MED_ST_CAP;
}

static __aicore__ __attribute__((always_inline)) inline void MedScatterChunkToSub(
    const MedBucketCtx& ctx, uint32_t off, uint32_t take,
    __ubuf__ uint32_t* curOff, __ubuf__ uint32_t* stFill, __ubuf__ uint8_t* sbBank, uint32_t inFlight[2]) {
  LoadB32(UbU8(0x00000u), ctx.bSrc + off, take);
  LoadB32(UbU8(0x04000u), ctx.bDst + off, take);
  LoadB32(UbU8(0x08000u), ctx.bIdx + off, take);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  __ubuf__ int32_t* sp = UbI32(0x00000u);
  __ubuf__ int32_t* dp = UbI32(0x04000u);
  __ubuf__ int32_t* ip = UbI32(0x08000u);
  for (uint32_t i = 0u; i < take; ++i) {
    int32_t sv = sp[i];
    int32_t dv = dp[i];
    int32_t iv = ip[i];
    uint32_t keyV = static_cast<uint32_t>(ctx.splitByDst ? dv : sv);
    uint32_t sb = ctx.useMask31 ? ((keyV >> ctx.subShift) & 31u) : ((keyV - ctx.loVal) >> ctx.subShift);
    uint32_t bk = static_cast<uint32_t>(sbBank[sb]);
    uint32_t f = stFill[sb];
    uint32_t stOff = (sb << 5) + f;
    UbI32(bk == 0u ? MED_ST_S0 : MED_ST_S1)[stOff] = sv;
    UbI32(bk == 0u ? MED_ST_D0 : MED_ST_D1)[stOff] = dv;
    UbI32(bk == 0u ? MED_ST_I0 : MED_ST_I1)[stOff] = iv;
    ++f;
    if (f == MED_ST_CAP) {
      MedFlushFullSub(ctx, sb, bk, curOff, sbBank, inFlight);
      f = 0u;
    }
    stFill[sb] = f;
  }
}

static __aicore__ __attribute__((always_inline)) inline void MedScatterAllToSub(
    const MedBucketCtx& ctx, __ubuf__ uint32_t* curOff, __ubuf__ uint32_t* stFill, __ubuf__ uint8_t* sbBank) {
  uint32_t inFlight[2] = {0u, 0u};
  for (uint32_t off = 0u; off < ctx.M; off += MED_CH) {
    uint32_t take = (ctx.M - off) < MED_CH ? (ctx.M - off) : MED_CH;
    MedScatterChunkToSub(ctx, off, take, curOff, stFill, sbBank, inFlight);
  }
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  for (uint32_t sb = 0u; sb < MED_SUB_B; ++sb) {
    uint32_t f = stFill[sb];
    if (f > 0u) {
      uint32_t dstPos = curOff[sb];
      MedFlushSubBank(ctx, sb, static_cast<uint32_t>(sbBank[sb]), dstPos, f);
      curOff[sb] = dstPos + f;
    }
  }
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

} // namespace edge_v5
