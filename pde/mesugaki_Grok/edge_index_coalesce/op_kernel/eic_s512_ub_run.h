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

#include "eic_s512_ub.h"

namespace edge_v5 {

struct S512UbRole {
  uint32_t cid;
  uint32_t cores;
  uint32_t invCores;
  uint32_t metaAttrCo;
  uint32_t invCid;
  uint32_t attrCores;
  uint32_t attrCid;
  uint32_t nodeShift;
  bool knownUGt1;
  bool knownAllUnique;
  bool doMeta;
  bool doInv;
  bool doAttr;
};

static __aicore__ __attribute__((always_inline)) inline S512UbRole DecodeS512UbRole(const SmallPlan& p) {
  S512UbRole r{};
  r.cid = static_cast<uint32_t>(GetBlockIdx());
  r.cores = static_cast<uint32_t>(GetBlockNum());
  r.invCores = p.mode & 15u;
  uint32_t dedicatedMeta = (p.mode >> 4) & 1u;
  r.metaAttrCo = (p.mode >> 5) & 1u;
  r.knownUGt1 = ((p.mode >> 6) & 1u) != 0u;
  r.knownAllUnique = ((p.mode >> 7) & 1u) != 0u;
  r.nodeShift = (p.mode >> 8) & 31u;
  uint32_t invStart = (r.metaAttrCo != 0u) ? 1u : dedicatedMeta;
  uint32_t attrStart = invStart + r.invCores;
  r.doMeta = (r.cid == 0u);
  r.doInv = (r.cid >= invStart) && (r.cid < attrStart);
  r.doAttr = (p.d > 0u) && ((r.cores == 1u) || ((r.metaAttrCo != 0u) ? (r.cid == 0u) : (r.cid >= attrStart)));
  r.invCid = (r.cid >= invStart) ? (r.cid - invStart) : 0u;
  r.attrCores = (r.metaAttrCo != 0u) ? 1u : ((r.cores > attrStart) ? (r.cores - attrStart) : 1u);
  r.attrCid = (r.metaAttrCo != 0u) ? 0u : ((r.cores > attrStart) ? (r.cid - attrStart) : 0u);
  return r;
}

static __aicore__ __attribute__((always_inline)) inline void S512PreSeedIotaAndPong(uint8_t reps64) {
  __ubuf__ int32_t* ioP = UbI32(S5_IOTA);
  SeedIotaScalarsU64(ioP, S5_KEY - 4u, S5_INV - 4u, S5_SCR, S5_NEWM);
  WaitFlag<HardEvent::S_V>(EVENT_ID3);
  set_mask_norm();
  set_vector_mask(0ULL, 0xFFULL);
  vadds(ioP + 8, ioP, 8, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFULL);
  vadds(ioP + 16, ioP, 16, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFFFFFULL);
  vadds(ioP + 32, ioP, 32, 1, 1, 1, 8, 8);
  ResetMaskNorm();
  vector_dup(UbI32(S5_PONG), FLOAT_KEY_TOP, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline bool S512CheckAllSameFast(
    uint32_t k, uint8_t reps64, bool doSameMeta) {
  int32_t s0 = UbI32(S5_SRC)[0], d0 = UbI32(S5_DST)[0];
  if (k <= 1u) {
    if (doSameMeta) { ResetMaskNorm(); vector_dup(UbI32(S5_KEY), 0, 1, 1, 1, 8, 8); }
    return true;
  }
  if (UbI32(S5_SRC)[k - 1u] != s0 || UbI32(S5_DST)[k - 1u] != d0) return false;
  ResetMaskNorm();
  vcmpvs_eq(UbU8(S5_NEWM), UbI32(S5_SRC), s0, reps64, 1, 1, 8, 8);
  vcmpvs_eq(UbU8(S5_AUXM), UbI32(S5_DST), d0, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vand(UbU16(S5_NEWM), UbU16(S5_NEWM), UbU16(S5_AUXM), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(S5_GSTART), UbU32(S5_SRC), UbU32(S5_NEWM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  SetFlag<HardEvent::V_S>(EVENT_ID0);
  if (doSameMeta) vector_dup(UbI32(S5_KEY), 0, reps64, 1, 1, 8, 8);
  WaitFlag<HardEvent::V_S>(EVENT_ID0);
  return static_cast<uint32_t>(get_rsvd_cnt()) == k;
}

static __aicore__ __attribute__((always_inline)) inline void S512EmitAllSameUb(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm,
    uint32_t k, uint32_t d, bool doSameMeta, bool doAttr, uint32_t attrCid) {
  if (doSameMeta) {
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32Small(outSrcGm, UbU8(S5_SRC), 1u);
    StoreB32Small(outDstGm, UbU8(S5_DST), 1u);
    StoreB32Small(invGm, UbU8(S5_KEY), k);
  }
  if (doAttr) {
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    if (attrCid == 0u) {
      if (TreeSumTightFast(UbF32(S5_ATTRIN), k, d)) {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
      } else {
        SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
      }
      StoreB32Small(outAttrGm, UbU8(S5_ATTRIN), d);
      SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
      WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
    }
  }
  if (doSameMeta) {
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void S512UbEmitAttrSlice(
    GM_ADDR outAttrGm, const S512UbRole& r, uint32_t k, uint32_t d, uint32_t U,
    bool outInSorted, bool allDup2, bool pairsReady, bool overlapMetaWithAttr) {
  uint32_t uLo = 0u, uHi = U;
  if (r.attrCores > 1u) {
    uint32_t per = AlignUp((U + r.attrCores - 1u) / r.attrCores, 8u);
    uLo = (r.attrCid * per > U) ? U : (r.attrCid * per);
    uHi = (uLo + per > U) ? U : (uLo + per);
  }
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
  CoalesceUbAttr512(outAttrGm, k, U, uLo, uHi, d, outInSorted, allDup2, r.doMeta && !pairsReady);
  if (overlapMetaWithAttr) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void S512UbLoadInputs(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm, const SmallPlan& p,
    const S512UbRole& r, uint8_t reps64) {
  bool needMte2S = (!r.knownUGt1) || (p.nodes > KEY_MAX_NODE_1PASS);
  LoadB32Fast512(UbU8(S5_SRC), srcGm, p.k);
  LoadB32Fast512(UbU8(S5_DST), dstGm, p.k);
  if (needMte2S) SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (r.doAttr) {
    LoadB32Fast512(UbU8(S5_ATTRIN), attrGm, p.k * p.d);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
  }
  if (r.knownUGt1) S512PreSeedIotaAndPong(reps64);
  if (needMte2S) WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
}

static __aicore__ __attribute__((always_inline)) inline void RunSmall512UbKernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, SmallPlan p) {
  S512UbRole r = DecodeS512UbRole(p);
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(p.k, 64u) >> 6);
  S512UbLoadInputs(srcGm, dstGm, attrGm, p, r, reps64);
  if (!r.knownUGt1) {
    bool doSameMeta = (r.metaAttrCo != 0u && r.cores >= 2u) ? (r.cid == 1u) : r.doMeta;
    if (S512CheckAllSameFast(p.k, reps64, doSameMeta)) {
      S512EmitAllSameUb(outSrcGm, outDstGm, outAttrGm, invGm, p.k, p.d, doSameMeta, r.doAttr, r.attrCid);
      return;
    }
  }
  bool outInSorted = false, pairsReady = false;
  uint32_t U = SortAndDedup512(p.k, p.nodes, r.nodeShift, r.knownUGt1, r.knownAllUnique, r.doMeta, outInSorted, pairsReady);
  bool allDup2 = (!outInSorted) && CheckAllDup2Mask(S5_NEWM, p.k, U);
  bool overlapMetaWithAttr = r.doMeta && r.doAttr && (!r.doInv);
  if (r.doMeta) {
    EmitMetaOnly512(U, outInSorted, pairsReady, !overlapMetaWithAttr, outSrcGm, outDstGm);
    if (!r.doInv && !r.doAttr) return;
  }
  if (r.doInv) {
    EmitInvPipeV512(p.k, U, outInSorted, allDup2, r.invCid, r.invCores, invGm);
    if (!r.doAttr) return;
  }
  if (r.doAttr) {
    S512UbEmitAttrSlice(outAttrGm, r, p.k, p.d, U, outInSorted, allDup2, pairsReady, overlapMetaWithAttr);
  }
}

}  // namespace edge_v5
