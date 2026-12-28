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

#include "eic_large_medium.h"

namespace edge_v5 {

constexpr uint32_t RDX_CH      = 2048u;
constexpr uint32_t RDX_GCH_KEY = 512u;
constexpr uint32_t RDX_GCH_GRP = 256u;
constexpr uint32_t RDX_ST_BASE = 0x1C000u;
constexpr uint32_t RDX_ST_N    = 16u;

struct RadixCtx {
  __gm__ const int32_t* srcGm;
  __gm__ const int32_t* dstGm;
  __gm__ const float* attrGm;
  __gm__ int32_t* outSrcGm;
  __gm__ int32_t* outDstGm;
  __gm__ float* outAttrGm;
  __gm__ int32_t* invGm;
  __gm__ int32_t* wsStarts;
  __gm__ int32_t* wsHist;
  __gm__ int32_t* wsBu;
  uint32_t k;
  uint32_t d;
  uint32_t cid;
  uint32_t cores;
  uint32_t cLo;
  uint32_t cHi;
};

static __aicore__ __attribute__((always_inline)) inline void RadixInitOrder(
    const RadixCtx& c, __gm__ int32_t* orderA) {
  for (uint32_t pos = c.cLo; pos < c.cHi; pos += RDX_CH) {
    uint32_t take = (c.cHi - pos) < RDX_CH ? (c.cHi - pos) : RDX_CH;
    __ubuf__ int32_t* p = UbI32(0x00000u);
    for (uint32_t i = 0u; i < take; ++i) p[i] = static_cast<int32_t>(pos + i);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreB32(orderA + pos, UbU8(0x00000u), take);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
  SyncAllCores();
}

static __aicore__ __attribute__((always_inline)) inline void RadixGatherKeys(
    __gm__ const int32_t* keyGm, __ubuf__ const int32_t* op, uint32_t g, uint32_t gt) {
  for (uint32_t i = 0u; i < gt; ++i) {
    uint32_t idx = static_cast<uint32_t>(op[g + i]);
    copy_gm_to_ubuf_align_b32(UbI32(0x04000u + (i << 5)),
                              const_cast<__gm__ int32_t*>(keyGm + idx), 0, 1, 4u, 0, 0, 0, 0);
  }
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void RadixPushStage(
    uint32_t b, int32_t val, __gm__ int32_t* nxtOrd, __ubuf__ uint32_t* wOff, __ubuf__ uint32_t* stF) {
  __ubuf__ int32_t* stP = UbI32(RDX_ST_BASE);
  uint32_t f = stF[b];
  stP[(b << 4) + f] = val;
  ++f;
  if (f == RDX_ST_N) {
    uint32_t wo = wOff[b];
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreB32(nxtOrd + wo, UbU8(RDX_ST_BASE + (b << 6)), RDX_ST_N);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    wOff[b] = wo + RDX_ST_N;
    f = 0u;
  }
  stF[b] = f;
}

template <bool DO_SCATTER>
static __aicore__ __attribute__((always_inline)) inline void RadixProcessGatheredChunk(
    __gm__ const int32_t* keyGm, __gm__ const int32_t* curOrd, __gm__ int32_t* nxtOrd,
    uint32_t pos, uint32_t take, uint32_t sh, __ubuf__ uint32_t* bufA, __ubuf__ uint32_t* bufB) {
  LoadB32(UbU8(0x00000u), curOrd + pos, take);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  __ubuf__ int32_t* op = UbI32(0x00000u);
  for (uint32_t g = 0u; g < take; g += RDX_GCH_KEY) {
    uint32_t gt = (take - g) < RDX_GCH_KEY ? (take - g) : RDX_GCH_KEY;
    RadixGatherKeys(keyGm, op, g, gt);
    for (uint32_t i = 0u; i < gt; ++i) {
      uint32_t b = (static_cast<uint32_t>(UbI32(0x04000u + (i << 5))[0]) >> sh) & 255u;
      if (DO_SCATTER) RadixPushStage(b, op[g + i], nxtOrd, bufA, bufB);
      else bufA[b] += 1u;
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void RadixBuildPassHist(
    const RadixCtx& c, __gm__ const int32_t* keyGm, __gm__ const int32_t* curOrd,
    uint32_t sh, bool firstPass) {
  __ubuf__ uint32_t* lHist = UbU32(L_UB_HIST);
  DupU32(lHist, 0u, 256u);
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  for (uint32_t pos = c.cLo; pos < c.cHi; pos += RDX_CH) {
    uint32_t take = (c.cHi - pos) < RDX_CH ? (c.cHi - pos) : RDX_CH;
    if (firstPass) {
      LoadB32(UbU8(0x04000u), keyGm + pos, take);
      SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
      __ubuf__ int32_t* kp = UbI32(0x04000u);
      for (uint32_t i = 0u; i < take; ++i) {
        lHist[(static_cast<uint32_t>(kp[i]) >> sh) & 255u] += 1u;
      }
    } else {
      RadixProcessGatheredChunk<false>(keyGm, curOrd, nullptr, pos, take, sh, lHist, nullptr);
    }
  }
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  StoreB32(c.wsHist + c.cid * 256u, UbU8(L_UB_HIST), 256u);
  SyncAllCores();
}

static __aicore__ __attribute__((always_inline)) inline void RadixPrefixHist(const RadixCtx& c) {
  __ubuf__ uint32_t* wOff = UbU32(L_UB_MYOFF);
  __ubuf__ uint32_t* stF = UbU32(L_UB_BSIZE);
  LoadB32(UbU8(0x10000u), c.wsHist, c.cores * 256u);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  __ubuf__ int32_t* allH = UbI32(0x10000u);
  uint32_t prefix = 0u;
  for (uint32_t b = 0u; b < 256u; ++b) {
    uint32_t beforeMe = 0u;
    uint32_t bTotal = 0u;
    for (uint32_t ci = 0u; ci < c.cores; ++ci) {
      uint32_t v = static_cast<uint32_t>(allH[ci * 256u + b]);
      if (ci < c.cid) beforeMe += v;
      bTotal += v;
    }
    wOff[b] = prefix + beforeMe;
    stF[b] = 0u;
    prefix += bTotal;
  }
}

static __aicore__ __attribute__((always_inline)) inline void RadixScatterPass(
    const RadixCtx& c, __gm__ const int32_t* keyGm, __gm__ const int32_t* curOrd,
    __gm__ int32_t* nxtOrd, uint32_t sh, bool firstPass) {
  __ubuf__ uint32_t* wOff = UbU32(L_UB_MYOFF);
  __ubuf__ uint32_t* stF = UbU32(L_UB_BSIZE);
  for (uint32_t pos = c.cLo; pos < c.cHi; pos += RDX_CH) {
    uint32_t take = (c.cHi - pos) < RDX_CH ? (c.cHi - pos) : RDX_CH;
    if (firstPass) {
      LoadB32(UbU8(0x04000u), keyGm + pos, take);
      SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
      __ubuf__ int32_t* kp = UbI32(0x04000u);
      for (uint32_t i = 0u; i < take; ++i) {
        uint32_t b = (static_cast<uint32_t>(kp[i]) >> sh) & 255u;
        RadixPushStage(b, static_cast<int32_t>(pos + i), nxtOrd, wOff, stF);
      }
    } else {
      RadixProcessGatheredChunk<true>(keyGm, curOrd, nxtOrd, pos, take, sh, wOff, stF);
    }
  }
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  for (uint32_t b = 0u; b < 256u; ++b) {
    if (stF[b] > 0u) StoreB32(nxtOrd + wOff[b], UbU8(RDX_ST_BASE + (b << 6)), stF[b]);
  }
  SyncAllCores();
}

static __aicore__ __attribute__((always_inline)) inline void RadixLoadPrevBoundary(
    const RadixCtx& c, __gm__ const int32_t* curOrd, int32_t& prevS, int32_t& prevD) {
  prevS = -1;
  prevD = -1;
  if (c.cLo == 0u || c.cLo >= c.cHi) return;
  LoadB32(UbU8(0x00000u), curOrd + c.cLo - 1u, 1u);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  uint32_t pIdx = static_cast<uint32_t>(UbI32(0x00000u)[0]);
  copy_gm_to_ubuf_align_b32(UbI32(0x00020u), const_cast<__gm__ int32_t*>(c.srcGm + pIdx), 0, 1, 4u, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(UbI32(0x00040u), const_cast<__gm__ int32_t*>(c.dstGm + pIdx), 0, 1, 4u, 0, 0, 0, 0);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  prevS = UbI32(0x00020u)[0];
  prevD = UbI32(0x00040u)[0];
}

static __aicore__ __attribute__((always_inline)) inline void RadixLoadSrcDstChunk(
    const RadixCtx& c, __gm__ const int32_t* curOrd, uint32_t pos, uint32_t take) {
  LoadB32(UbU8(0x00000u), curOrd + pos, take);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  __ubuf__ int32_t* op = UbI32(0x00000u);
  for (uint32_t i = 0u; i < take; ++i) {
    uint32_t idx = static_cast<uint32_t>(op[i]);
    copy_gm_to_ubuf_align_b32(UbI32(0x02000u + (i << 5)), const_cast<__gm__ int32_t*>(c.srcGm + idx),
                              0, 1, 4u, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(UbI32(0x04000u + (i << 5)), const_cast<__gm__ int32_t*>(c.dstGm + idx),
                              0, 1, 4u, 0, 0, 0, 0);
  }
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void RadixCountAndPrefixGroups(
    const RadixCtx& c, __gm__ const int32_t* curOrd, uint32_t& myOutBase, uint32_t& totalU) {
  uint32_t myGroups = 0u;
  int32_t prevS = -1;
  int32_t prevD = -1;
  RadixLoadPrevBoundary(c, curOrd, prevS, prevD);
  for (uint32_t pos = c.cLo; pos < c.cHi; pos += RDX_GCH_GRP) {
    uint32_t take = (c.cHi - pos) < RDX_GCH_GRP ? (c.cHi - pos) : RDX_GCH_GRP;
    RadixLoadSrcDstChunk(c, curOrd, pos, take);
    for (uint32_t i = 0u; i < take; ++i) {
      int32_t sv = UbI32(0x02000u + (i << 5))[0];
      int32_t dv = UbI32(0x04000u + (i << 5))[0];
      if ((pos + i) == 0u || sv != prevS || dv != prevD) {
        ++myGroups;
        prevS = sv;
        prevD = dv;
      }
    }
  }
  UbI32(0x00000u)[0] = static_cast<int32_t>(myGroups);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  StoreB32(c.wsBu + c.cid * 8u, UbU8(0x00000u), 1u);
  SyncAllCores();

  LoadB32(UbU8(0x00000u), c.wsBu, c.cores * 8u);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  myOutBase = 0u;
  totalU = 0u;
  for (uint32_t ci = 0u; ci < c.cores; ++ci) {
    uint32_t v = static_cast<uint32_t>(UbI32(0x00000u)[ci * 8u]);
    if (ci < c.cid) myOutBase += v;
    totalU += v;
  }
  if (c.cid == 0u) {
    UbI32(0x00000u)[0] = static_cast<int32_t>(c.k);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    StoreB32(c.wsStarts + totalU, UbU8(0x00000u), 1u);
    SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void RadixFlushGroupChunk(
    const RadixCtx& c, __ubuf__ const int32_t* op, __ubuf__ int32_t* rkB,
    uint32_t nNew, uint32_t take, uint32_t& emitBase) {
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  if (nNew > 0u) {
    StoreB32(c.outSrcGm + emitBase, UbU8(0x08000u), nNew);
    StoreB32(c.outDstGm + emitBase, UbU8(0x09000u), nNew);
    StoreB32(c.wsStarts + emitBase, UbU8(0x0A000u), nNew);
    emitBase += nNew;
  }
  for (uint32_t i = 0u; i < take; ++i) {
    uint32_t orig = static_cast<uint32_t>(op[i]);
    copy_ubuf_to_gm_align_b32(c.invGm + orig, rkB + (i << 3), 0, 1, 4u,
                              static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
  }
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void RadixEmitGroupsAndInv(
    const RadixCtx& c, __gm__ const int32_t* curOrd, uint32_t myOutBase) {
  int32_t prevS = -1, prevD = -1;
  RadixLoadPrevBoundary(c, curOrd, prevS, prevD);
  uint32_t curRank = myOutBase, emitBase = myOutBase;
  for (uint32_t pos = c.cLo; pos < c.cHi; pos += RDX_GCH_GRP) {
    uint32_t take = (c.cHi - pos) < RDX_GCH_GRP ? (c.cHi - pos) : RDX_GCH_GRP;
    RadixLoadSrcDstChunk(c, curOrd, pos, take);
    __ubuf__ int32_t* osB = UbI32(0x08000u);
    __ubuf__ int32_t* odB = UbI32(0x09000u);
    __ubuf__ int32_t* stB = UbI32(0x0A000u);
    __ubuf__ int32_t* rkB = UbI32(0x0B000u);
    uint32_t nNew = 0u;
    for (uint32_t i = 0u; i < take; ++i) {
      int32_t sv = UbI32(0x02000u + (i << 5))[0];
      int32_t dv = UbI32(0x04000u + (i << 5))[0];
      if ((pos + i) == 0u || sv != prevS || dv != prevD) {
        osB[nNew] = sv;
        odB[nNew] = dv;
        stB[nNew] = static_cast<int32_t>(pos + i);
        ++nNew;
        prevS = sv;
        prevD = dv;
        ++curRank;
      }
      rkB[i << 3] = static_cast<int32_t>(curRank - 1u);
    }
    RadixFlushGroupChunk(c, UbI32(0x00000u), rkB, nNew, take, emitBase);
  }
  SyncAllCores();
}

static __aicore__ __attribute__((always_inline)) inline void RadixEmitAttrs(
    const RadixCtx& c, __gm__ const int32_t* curOrd, uint32_t totalU) {
  if (c.d == 0u || totalU == 0u) return;
  uint32_t uPer = totalU / c.cores;
  uint32_t uRem = totalU % c.cores;
  uint32_t uLo = c.cid * uPer + (c.cid < uRem ? c.cid : uRem);
  uint32_t uHi = uLo + uPer + (c.cid < uRem ? 1u : 0u);
  constexpr uint32_t U_CH = 1024u;
  for (uint32_t uBase = uLo; uBase < uHi; uBase += U_CH) {
    uint32_t uTake = (uHi - uBase) < U_CH ? (uHi - uBase) : U_CH;
    LoadB32(UbU8(0x04400u), c.wsStarts + uBase, uTake + 1u);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
    __ubuf__ int32_t* gs = UbI32(0x04400u);
    uint32_t r0 = static_cast<uint32_t>(gs[0]);
    uint32_t rEndAll = static_cast<uint32_t>(gs[uTake]);
    if (rEndAll - r0 <= 4096u) {
      LoadB32(UbU8(0x00000u), curOrd + r0, rEndAll - r0);
      SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
      for (uint32_t i = 0u; i <= uTake; ++i) gs[i] -= static_cast<int32_t>(r0);
      StreamAttrGroups(c.attrGm, c.outAttrGm, UbI32(0x00000u), gs, 0u, uTake, c.d, uBase);
    } else {
      for (uint32_t g = 0u; g < uTake; ++g) {
        LargeReduceGiantGroup(c.attrGm, c.outAttrGm, curOrd,
                              static_cast<uint32_t>(gs[g]), static_cast<uint32_t>(gs[g + 1u]),
                              c.d, uBase + g);
      }
    }
  }
}

static __aicore__ __attribute__((always_inline)) inline void RunLargeRadixFallback(
    const RadixCtx& c, __gm__ int32_t* orderA, __gm__ int32_t* orderB,
    uint32_t minS, uint32_t maxS, uint32_t minD, uint32_t maxD) {
  RadixInitOrder(c, orderA);
  __gm__ int32_t* curOrd = orderA;
  __gm__ int32_t* nxtOrd = orderB;
  bool firstPass = true;
  for (uint32_t phase = 0u; phase < 6u; ++phase) {
    bool isSrc = (phase >= 3u);
    uint32_t sh = (phase % 3u) * 8u;
    uint32_t loV = isSrc ? minS : minD;
    uint32_t hiV = isSrc ? maxS : maxD;
    if (loV == hiV || (sh > 0u && (hiV >> sh) == 0u && (loV >> sh) == 0u)) continue;
    __gm__ const int32_t* keyGm = isSrc ? c.srcGm : c.dstGm;
    RadixBuildPassHist(c, keyGm, curOrd, sh, firstPass);
    RadixPrefixHist(c);
    RadixScatterPass(c, keyGm, curOrd, nxtOrd, sh, firstPass);
    __gm__ int32_t* tmpPtr = curOrd;
    curOrd = nxtOrd;
    nxtOrd = tmpPtr;
    firstPass = false;
  }
  uint32_t myOutBase = 0u;
  uint32_t totalU = 0u;
  RadixCountAndPrefixGroups(c, curOrd, myOutBase, totalU);
  RadixEmitGroupsAndInv(c, curOrd, myOutBase);
  RadixEmitAttrs(c, curOrd, totalU);
}

} // namespace edge_v5
