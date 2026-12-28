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

static __aicore__ __attribute__((always_inline)) inline void U1LargeEmitOutPair(
    GM_ADDR srcGmRaw, GM_ADDR dstGmRaw, GM_ADDR outSrcGmRaw, GM_ADDR outDstGmRaw,
    bool isNodes1, uint32_t off0, uint32_t off1, event_t ev, bool setDoneFlag) {
  if (isNodes1) {
    UbI32(off0)[0] = 0;
    UbI32(off1)[0] = 0;
    SetFlag<HardEvent::S_MTE3>(ev);
    WaitFlag<HardEvent::S_MTE3>(ev);
  } else {
    LoadB32(UbU8(off0), srcGmRaw, 1u);
    LoadB32(UbU8(off1), dstGmRaw, 1u);
    SetFlag<HardEvent::MTE2_MTE3>(ev);
    WaitFlag<HardEvent::MTE2_MTE3>(ev);
  }
  StoreB32(outSrcGmRaw, UbU8(off0), 1u);
  StoreB32(outDstGmRaw, UbU8(off1), 1u);
  if (setDoneFlag) SetFlag<HardEvent::MTE3_S>(ev);
}

static __aicore__ __attribute__((always_inline)) inline void U1LargeZeroInvRange(
    __gm__ int32_t* invGm, uint32_t lo, uint32_t hi, event_t ev, bool waitDone) {
  DupI32(UbI32(0x00000u), 0, 8192u);
  SetFlag<HardEvent::V_MTE3>(ev);
  WaitFlag<HardEvent::V_MTE3>(ev);
  for (uint32_t pos = lo; pos < hi; pos += 8192u) {
    uint32_t take = (hi - pos) < 8192u ? (hi - pos) : 8192u;
    StoreB32(invGm + pos, UbU8(0x00000u), take);
  }
  if (waitDone) {
    SetFlag<HardEvent::MTE3_S>(ev);
    WaitFlag<HardEvent::MTE3_S>(ev);
  }
}

static __aicore__ __attribute__((always_inline)) inline void U1LargeReduceAttrRange(
    __gm__ const float* attrGm, uint32_t lo, uint32_t hi, uint32_t d,
    uint32_t pitch, uint32_t ubAcc, uint32_t ubA0, uint32_t ubA1) {
  uint32_t maxRows = 65536u / (d << 2);
  if (maxRows == 0u) maxRows = 1u;
  uint32_t aOffs[2] = {ubA0, ubA1};
  DupF32(UbF32(ubAcc), 0.0f, pitch);
  pipe_barrier(PIPE_V);
  if (lo >= hi) return;
  uint32_t tk0 = (hi - lo) < maxRows ? (hi - lo) : maxRows;
  LoadB32(UbU8(aOffs[0]), attrGm + static_cast<uint64_t>(lo) * d, tk0 * d);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  uint32_t sl = 0u;
  bool vBusy[2] = {false, false};
  for (uint32_t pos = lo; pos < hi; pos += maxRows) {
    uint32_t take = (hi - pos) < maxRows ? (hi - pos) : maxRows;
    uint32_t nPos = pos + maxRows;
    uint32_t nSl = sl ^ 1u;
    if (nPos < hi) {
      if (vBusy[nSl]) {
        WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(nSl));
        vBusy[nSl] = false;
      }
      uint32_t nTk = (hi - nPos) < maxRows ? (hi - nPos) : maxRows;
      LoadB32(UbU8(aOffs[nSl]), attrGm + static_cast<uint64_t>(nPos) * d, nTk * d);
      SetFlag<HardEvent::MTE2_V>(static_cast<event_t>(nSl));
    }
    WaitFlag<HardEvent::MTE2_V>(static_cast<event_t>(sl));
    TreeSumTightInPlace(UbF32(aOffs[sl]), take, d);
    VAddF32(UbF32(ubAcc), UbF32(ubAcc), UbF32(aOffs[sl]), pitch);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(static_cast<event_t>(sl));
    vBusy[sl] = true;
    sl = nSl;
  }
  for (uint32_t s = 0u; s < 2u; ++s) {
    if (vBusy[s]) WaitFlag<HardEvent::V_MTE2>(static_cast<event_t>(s));
  }
}

static __aicore__ __attribute__((always_inline)) inline void RunU1LargeNoMallocKernel(
    GM_ADDR srcGmRaw, GM_ADDR dstGmRaw, GM_ADDR attrGmRaw,
    GM_ADDR outSrcGmRaw, GM_ADDR outDstGmRaw, GM_ADDR outAttrGmRaw,
    GM_ADDR invGmRaw, uint64_t kdFlags) {
  uint32_t k = static_cast<uint32_t>(kdFlags & 0xFFFFFFFFULL);
  uint32_t d = static_cast<uint32_t>((kdFlags >> 32) & 0x7FFFFFFFULL);
  bool isNodes1 = ((kdFlags >> 63) & 1ULL) != 0ULL;
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
  uint32_t cores = static_cast<uint32_t>(GetBlockNum());
  __gm__ int32_t* invGm = reinterpret_cast<__gm__ int32_t*>(invGmRaw);

  if (cid == 0u) {
    U1LargeEmitOutPair(srcGmRaw, dstGmRaw, outSrcGmRaw, outDstGmRaw, isNodes1, 0x00000u, 0x00020u, EVENT_ID0, true);
    if (d > 0u) {
      constexpr uint32_t UB_ACC = 0x04000u;
      U1LargeReduceAttrRange(reinterpret_cast<__gm__ const float*>(attrGmRaw), 0u, k, d,
                             AlignUp(d, 8u), UB_ACC, 0x08000u, 0x18000u);
      SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
      StoreB32(outAttrGmRaw, UbU8(UB_ACC), d);
      SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
      WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
    }
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    if (d > 0u && cores > 1u) return;
  }
  uint32_t invCores = (d > 0u && cores > 1u) ? (cores - 1u) : cores;
  const uint32_t safeInvCores = (invCores > 0u) ? invCores : 1u;
  uint32_t invCid = (d > 0u && cores > 1u) ? (cid - 1u) : cid;
  uint32_t per = k / safeInvCores, rem = k % safeInvCores;
  uint32_t lo = invCid * per + (invCid < rem ? invCid : rem);
  uint32_t hi = lo + per + (invCid < rem ? 1u : 0u);
  if (lo < hi) U1LargeZeroInvRange(invGm, lo, hi, EVENT_ID2, true);
}

static __aicore__ __attribute__((always_inline)) inline void RunU1LargeMcKernel(
    GM_ADDR srcGmRaw, GM_ADDR dstGmRaw, GM_ADDR attrGmRaw,
    GM_ADDR outSrcGmRaw, GM_ADDR outDstGmRaw, GM_ADDR outAttrGmRaw,
    GM_ADDR invGmRaw, GM_ADDR wsRaw, uint64_t kdFlags) {
  uint32_t k = static_cast<uint32_t>(kdFlags & 0xFFFFFFFFULL);
  uint32_t d = static_cast<uint32_t>((kdFlags >> 32) & 0x7FFFFFFFULL);
  bool isNodes1 = ((kdFlags >> 63) & 1ULL) != 0ULL;
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
  uint32_t cores = static_cast<uint32_t>(GetBlockNum());
  const uint32_t safeCores = (cores > 0u) ? cores : 1u;
  __gm__ float* wsPattr = reinterpret_cast<__gm__ float*>(wsRaw);

  uint32_t cPer = k / safeCores, cRem = k % safeCores;
  uint32_t cLo = cid * cPer + (cid < cRem ? cid : cRem);
  uint32_t cHi = cLo + cPer + (cid < cRem ? 1u : 0u);
  U1LargeZeroInvRange(reinterpret_cast<__gm__ int32_t*>(invGmRaw), cLo, cHi, EVENT_ID0, false);
  if (cid == 0u) {
    U1LargeEmitOutPair(srcGmRaw, dstGmRaw, outSrcGmRaw, outDstGmRaw, isNodes1, 0x08400u, 0x08420u, EVENT_ID1, false);
  }
  if (d > 0u) {
    uint32_t pitch = AlignUp(d, 8u);
    constexpr uint32_t UB_ACC = 0x09000u;
    U1LargeReduceAttrRange(reinterpret_cast<__gm__ const float*>(attrGmRaw), cLo, cHi, d,
                           pitch, UB_ACC, 0x0A000u, 0x1A000u);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID2);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID2);
    StoreB32(wsPattr + cid * 256u, UbU8(UB_ACC), pitch);
    SyncAllCores();
    if (cid == 0u) {
      LoadB32(UbU8(0x0A000u), wsPattr, cores * 256u);
      SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
      TreeSumRowsInPlace(UbF32(0x0A000u), cores, 256u);
      SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
      StoreB32(outAttrGmRaw, UbU8(0x0A000u), d);
      SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
  }
  pipe_barrier(PIPE_ALL);
}

}  // namespace edge_v5
