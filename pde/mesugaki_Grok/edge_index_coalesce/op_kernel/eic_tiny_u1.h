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

#include "eic_sort_prim.h"

namespace edge_v5 {

static __aicore__ __attribute__((always_inline)) inline void TinySortOrder(
    __ubuf__ const int32_t* s, __ubuf__ const int32_t* t,
    __ubuf__ int32_t* ord, __ubuf__ uint64_t* keys, uint32_t k) {
  for (uint32_t i = 0u; i < k; ++i) {
    keys[i] = (static_cast<uint64_t>(static_cast<uint32_t>(s[i])) << 32) |
              static_cast<uint64_t>(static_cast<uint32_t>(t[i]));
    ord[i] = static_cast<int32_t>(i);
  }
  for (uint32_t i = 1u; i < k; ++i) {
    int32_t oi = ord[i];
    uint64_t ki = keys[oi];
    uint32_t j = i;
    while (j > 0u) {
      int32_t op = ord[j - 1u];
      uint64_t kp = keys[op];
      if (kp < ki || (kp == ki && op < oi)) break;
      ord[j] = op;
      --j;
    }
    ord[j] = oi;
  }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t TinyCoalesceSorted(
    __ubuf__ const int32_t* s, __ubuf__ const int32_t* t, __ubuf__ const float* ai,
    __ubuf__ const int32_t* ord, __ubuf__ const uint64_t* keys,
    __ubuf__ int32_t* os, __ubuf__ int32_t* od, __ubuf__ float* ao, __ubuf__ int32_t* inv,
    uint32_t k, uint32_t d) {
  uint32_t U = 0u;
  uint64_t prevK = 0ULL;
  for (uint32_t r = 0u; r < k; ++r) {
    uint32_t idx = static_cast<uint32_t>(ord[r]);
    uint64_t ck = keys[idx];
    if (r == 0u || ck != prevK) {
      os[U] = s[idx]; od[U] = t[idx];
      for (uint32_t c = 0u; c < d; ++c) ao[U * d + c] = ai[idx * d + c];
      ++U;
      prevK = ck;
    } else {
      for (uint32_t c = 0u; c < d; ++c) ao[(U - 1u) * d + c] += ai[idx * d + c];
    }
    inv[idx] = static_cast<int32_t>(U - 1u);
  }
  return U;
}

__attribute__((noinline)) __aicore__ inline void RunTinyCold(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm,
    uint32_t k, uint32_t d) {
  constexpr uint32_t T_SRC = 0x0000u, T_DST = 0x0200u, T_OSRC = 0x0400u, T_ODST = 0x0600u;
  constexpr uint32_t T_INV = 0x0800u, T_ORD = 0x0A00u, T_KEYS = 0x0C00u;
  constexpr uint32_t T_AIN = 0x1000u, T_AOUT = 0x5000u;

  TinySortOrder(UbI32(T_SRC), UbI32(T_DST), UbI32(T_ORD), UbU64(T_KEYS), k);
  uint32_t U = TinyCoalesceSorted(UbI32(T_SRC), UbI32(T_DST), UbF32(T_AIN),
      UbI32(T_ORD), UbU64(T_KEYS), UbI32(T_OSRC), UbI32(T_ODST), UbF32(T_AOUT), UbI32(T_INV), k, d);
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  StoreB32Small(outSrcGm, UbU8(T_OSRC), U);
  StoreB32Small(outDstGm, UbU8(T_ODST), U);
  StoreB32Small(invGm, UbU8(T_INV), k);
  if (d > 0u) StoreB32Small(outAttrGm, UbU8(T_AOUT), U * d);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
}

struct Tiny4State {
  uint64_t kv[4];
  float a[4];
  uint32_t o[4];
};

static __aicore__ __attribute__((always_inline)) inline void Tiny4SwapIf(
    Tiny4State& st, uint32_t i, uint32_t j) {
  if (st.kv[j] < st.kv[i]) {
    uint64_t tk = st.kv[i]; st.kv[i] = st.kv[j]; st.kv[j] = tk;
    float ta = st.a[i]; st.a[i] = st.a[j]; st.a[j] = ta;
    uint32_t to = st.o[i]; st.o[i] = st.o[j]; st.o[j] = to;
  }
}

static __aicore__ __attribute__((always_inline)) inline uint32_t Tiny4SortAndCoalesce(
    uint32_t k, uint32_t offSrc, uint32_t offDst, uint32_t offAi,
    __ubuf__ int32_t* os, __ubuf__ int32_t* od, __ubuf__ float* ao, __ubuf__ int32_t* inv) {
  __ubuf__ const float* ai = UbF32(offAi);
  uint64_t sp0 = UbU64(offSrc)[0], tp0 = UbU64(offDst)[0];
  Tiny4State st{};
  st.kv[0] = ((sp0 & 0xFFFFFFFFULL) << 32) | (tp0 & 0xFFFFFFFFULL);
  st.kv[1] = (sp0 & 0xFFFFFFFF00000000ULL) | (tp0 >> 32);
  st.a[0] = ai[0]; st.a[1] = ai[1];
  st.o[0] = 0u; st.o[1] = 1u; st.o[2] = 2u; st.o[3] = 3u;
  Tiny4SwapIf(st, 0u, 1u);
  if (k >= 3u) {
    uint64_t sp1 = UbU64(offSrc)[1], tp1 = UbU64(offDst)[1];
    st.kv[2] = ((sp1 & 0xFFFFFFFFULL) << 32) | (tp1 & 0xFFFFFFFFULL);
    st.a[2] = ai[2];
    Tiny4SwapIf(st, 1u, 2u);
    Tiny4SwapIf(st, 0u, 1u);
    if (k == 4u) {
      st.kv[3] = (sp1 & 0xFFFFFFFF00000000ULL) | (tp1 >> 32);
      st.a[3] = ai[3];
      Tiny4SwapIf(st, 2u, 3u);
      Tiny4SwapIf(st, 1u, 2u);
      Tiny4SwapIf(st, 0u, 1u);
    }
  }
  os[0] = static_cast<int32_t>(st.kv[0] >> 32);
  od[0] = static_cast<int32_t>(st.kv[0]);
  float curA = st.a[0];
  inv[st.o[0]] = 0;
  uint32_t U = 1u;
  for (uint32_t i = 1u; i < k; ++i) {
    if (st.kv[i] != st.kv[i - 1u]) {
      ao[U - 1u] = curA;
      os[U] = static_cast<int32_t>(st.kv[i] >> 32);
      od[U] = static_cast<int32_t>(st.kv[i]);
      curA = st.a[i];
      ++U;
    } else {
      curA += st.a[i];
    }
    inv[st.o[i]] = static_cast<int32_t>(U - 1u);
  }
  ao[U - 1u] = curA;
  return U;
}

static __aicore__ __attribute__((always_inline)) inline void RunTinyLeafKernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, uint64_t kd) {
  uint32_t k = static_cast<uint32_t>(kd & 0xFFFFFFFFULL);
  if (k == 0u) return;
  constexpr uint32_t T_SRC = 0x0000u, T_DST = 0x0200u, T_OSRC = 0x0400u, T_ODST = 0x0600u;
  constexpr uint32_t T_INV = 0x0800u, T_AIN = 0x1000u, T_AOUT = 0x1200u;

  uint32_t kBytes = k << 2;
  if (((reinterpret_cast<uint64_t>(srcGm) | reinterpret_cast<uint64_t>(dstGm) | reinterpret_cast<uint64_t>(attrGm)) & 31ULL) == 0ULL) {
    copy_gm_to_ubuf(UbU8(T_SRC), srcGm, 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(UbU8(T_DST), dstGm, 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(UbU8(T_AIN), attrGm, 0, 1, 1, 0, 0);
  } else {
    copy_gm_to_ubuf_align_b32(UbI32(T_SRC), reinterpret_cast<__gm__ int32_t*>(srcGm), 0, 1, kBytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(UbI32(T_DST), reinterpret_cast<__gm__ int32_t*>(dstGm), 0, 1, kBytes, 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(UbI32(T_AIN), reinterpret_cast<__gm__ int32_t*>(attrGm), 0, 1, kBytes, 0, 0, 0, 0);
  }
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  __ubuf__ int32_t* os = UbI32(T_OSRC);
  __ubuf__ int32_t* od = UbI32(T_ODST);
  __ubuf__ int32_t* inv = UbI32(T_INV);
  __ubuf__ float* ao = UbF32(T_AOUT);
  uint32_t U = 1u;
  if (k == 1u) {
    os[0] = UbI32(T_SRC)[0]; od[0] = UbI32(T_DST)[0]; ao[0] = UbF32(T_AIN)[0]; inv[0] = 0;
  } else {
    U = Tiny4SortAndCoalesce(k, T_SRC, T_DST, T_AIN, os, od, ao, inv);
  }
  SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
  WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
  uint32_t uBytes = U << 2;
  copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outSrcGm), os, 0, 1, uBytes, 0, 0, 0, 0);
  copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outDstGm), od, 0, 1, uBytes, 0, 0, 0, 0);
  copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(invGm), inv, 0, 1, kBytes, 0, 0, 0, 0);
  copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outAttrGm), reinterpret_cast<__ubuf__ int32_t*>(ao), 0, 1, uBytes, 0, 0, 0, 0);
}

static __aicore__ __attribute__((always_inline)) inline void RunTinyColdKernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, uint64_t kd) {
  uint32_t k = static_cast<uint32_t>(kd & 0xFFFFFFFFULL);
  if (k == 0u) return;
  constexpr uint32_t T_SRC = 0x0000u, T_DST = 0x0200u, T_INV = 0x0800u, T_AIN = 0x1000u;
  uint32_t d = static_cast<uint32_t>(kd >> 32);
  uint32_t kBytes = k << 2;
  copy_gm_to_ubuf_align_b32(UbI32(T_SRC), reinterpret_cast<__gm__ int32_t*>(srcGm), 0, 1, kBytes, 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(UbI32(T_DST), reinterpret_cast<__gm__ int32_t*>(dstGm), 0, 1, kBytes, 0, 0, 0, 0);
  if (d > 0u) LoadB32Small(UbU8(T_AIN), attrGm, k * d);
  SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
  WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
  if (k == 1u) {
    UbI32(T_INV)[0] = 0;
    SetFlag<HardEvent::S_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::S_MTE3>(EVENT_ID0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outSrcGm), UbI32(T_SRC), 0, 1, 4u, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outDstGm), UbI32(T_DST), 0, 1, 4u, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(invGm), UbI32(T_INV), 0, 1, 4u, 0, 0, 0, 0);
    if (d > 0u) StoreB32Small(outAttrGm, UbU8(T_AIN), d);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    return;
  }
  RunTinyCold(outSrcGm, outDstGm, outAttrGm, invGm, k, d);
}

__attribute__((noinline)) __aicore__ inline void RunU1StreamCold(
    GM_ADDR attrGm, GM_ADDR outAttrGm, uint32_t k, uint32_t d) {
  constexpr uint32_t N1_ACC = 0x04400u, N1_ATTR = 0x05000u;
  uint32_t pitch = AlignUp(d, 8u);
  uint32_t maxRows = 131072u / (d << 2);
  if (maxRows == 0u) maxRows = 1u;
  DupF32(UbF32(N1_ACC), 0.0f, pitch);
  pipe_barrier(PIPE_V);
  for (uint32_t r = 0u; r < k; r += maxRows) {
    uint32_t take = (k - r) < maxRows ? (k - r) : maxRows;
    LoadB32(UbU8(N1_ATTR), reinterpret_cast<__gm__ const float*>(attrGm) + static_cast<uint64_t>(r) * d, take * d);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
    TreeSumTightInPlace(UbF32(N1_ATTR), take, d);
    VAddF32(UbF32(N1_ACC), UbF32(N1_ACC), UbF32(N1_ATTR), d);
    pipe_barrier(PIPE_V);
    SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
  }
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32Small(outAttrGm, UbU8(N1_ACC), d);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

template <bool NODES1>
static __aicore__ __attribute__((always_inline)) inline void U1SingleCorePrepMeta(
    GM_ADDR srcGm, GM_ADDR dstGm, uint32_t k) {
  constexpr uint32_t N1_ZERO = 0x00000u, N1_SD0 = 0x04000u, N1_SD1 = 0x04020u;
  if constexpr (!NODES1) {
    copy_gm_to_ubuf(UbU8(N1_SD0), srcGm, 0, 1, 1, 0, 0);
    copy_gm_to_ubuf(UbU8(N1_SD1), dstGm, 0, 1, 1, 0, 0);
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
  }
  ResetMaskNorm();
  vector_dup(UbI32(N1_ZERO), 0, static_cast<uint8_t>(AlignUp(k, 64u) >> 6), 1, 1, 8, 8);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
}

template <bool NODES1>
static __aicore__ __attribute__((always_inline)) inline void U1EmitMetaCore1(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR invGm, uint32_t k) {
  constexpr uint32_t N1_ZERO = 0x00000u, N1_SD0 = 0x04000u, N1_SD1 = 0x04020u;
  U1SingleCorePrepMeta<NODES1>(srcGm, dstGm, k);
  if constexpr (!NODES1) {
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outSrcGm), UbI32(N1_SD0), 0, 1, 4u, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outDstGm), UbI32(N1_SD1), 0, 1, 4u, 0, 0, 0, 0);
  }
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  if constexpr (NODES1) {
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outSrcGm), UbI32(N1_ZERO), 0, 1, 4u, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outDstGm), UbI32(N1_ZERO), 0, 1, 4u, 0, 0, 0, 0);
  }
  StoreB32Small(invGm, UbU8(N1_ZERO), k);
}

template <bool NODES1>
static __aicore__ __attribute__((always_inline)) inline void U1SingleCoreStoreMeta(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR invGm, uint32_t k, bool preAttrWait) {
  constexpr uint32_t N1_ZERO = 0x00000u, N1_SD0 = 0x04000u, N1_SD1 = 0x04020u;
  if (preAttrWait) {
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32Small(invGm, UbU8(N1_ZERO), k);
    if constexpr (!NODES1) {
      WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID2);
      copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outSrcGm), UbI32(N1_SD0), 0, 1, 4u, 0, 0, 0, 0);
      copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outDstGm), UbI32(N1_SD1), 0, 1, 4u, 0, 0, 0, 0);
    }
    return;
  }
  if constexpr (NODES1) {
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outSrcGm), UbI32(N1_SD0), 0, 1, 4u, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outDstGm), UbI32(N1_SD0), 0, 1, 4u, 0, 0, 0, 0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void U1FoldD4Tail(
    __ubuf__ float* buf, uint32_t fullBlks, uint32_t tailRows,
    uint32_t n1Attr, uint32_t n1Goff, uint32_t n1Tmp) {
  set_vector_mask(0ULL, 0xFULL);
  if (tailRows != 0u) {
    vadd(buf, buf, buf + (fullBlks << 3), 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  WaitFlag<HardEvent::S_V>(EVENT_ID2);
  vgather(UbU32(n1Tmp), UbU32(n1Goff), n1Attr, 8, 1);
  pipe_barrier(PIPE_V);
  vadd(buf, buf, UbF32(n1Tmp), 1, 1, 1, 1, 8, 8, 8);
}

template <bool NODES1>
static __aicore__ __attribute__((always_inline)) inline void RunU1LeafKernelImpl(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, uint64_t kd) {
  uint32_t cid = static_cast<uint32_t>(GetBlockIdx());
  uint32_t bn = static_cast<uint32_t>(GetBlockNum());
  uint32_t k = static_cast<uint32_t>(kd & 0xFFFFFFFFULL);
  uint32_t d = static_cast<uint32_t>(kd >> 32);
  constexpr uint32_t N1_SD0 = 0x04000u, N1_GOFF = 0x04100u, N1_TMP = 0x04200u, N1_ATTR = 0x05000u;

  if (cid == 1u) {
    U1EmitMetaCore1<NODES1>(srcGm, dstGm, outSrcGm, outDstGm, invGm, k);
    return;
  }
  LoadB32Fast512(UbU8(N1_ATTR), attrGm, k * d);
  SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  if (bn == 1u) U1SingleCorePrepMeta<NODES1>(srcGm, dstGm, k);
  if (d == 4u) {
    UbU64(N1_GOFF)[0] = 0x0000001400000010ULL;
    UbU64(N1_GOFF)[1] = 0x0000001C00000018ULL;
    SetFlag<HardEvent::S_V>(EVENT_ID2);
  }
  uint32_t gShift = (d == 4u) ? 1u : 0u;
  uint32_t fullBlks = k >> gShift, tailRows = k & ((1u << gShift) - 1u);
  uint32_t p2 = 1u << static_cast<uint32_t>(63 - clz(static_cast<uint64_t>(fullBlks)));
  __ubuf__ float* buf = UbF32(N1_ATTR);

  WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
  ResetMaskNorm();
  TreeFoldBlk8Rem(buf, fullBlks, p2);
  TreeFoldBlk8Low(buf, TreeFoldBlk8High(buf, p2));
  if (d == 4u) U1FoldD4Tail(buf, fullBlks, tailRows, N1_ATTR, N1_GOFF, N1_TMP);
  ResetMaskNorm();
  if (bn == 1u && NODES1) vector_dup(UbI32(N1_SD0), 0, 1, 1, 1, 8, 8);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  if (bn == 1u) U1SingleCoreStoreMeta<NODES1>(outSrcGm, outDstGm, invGm, k, true);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  if (bn == 1u) U1SingleCoreStoreMeta<NODES1>(outSrcGm, outDstGm, invGm, k, false);
  StoreB32Small(outAttrGm, UbU8(N1_ATTR), d);
}

static __aicore__ __attribute__((always_inline)) inline void U1GeneralEmitMeta(
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR invGm, uint32_t k, bool nodes1) {
  constexpr uint32_t N1_ZERO = 0x00000u, N1_SD0 = 0x04000u, N1_SD1 = 0x04020u;
  ResetMaskNorm();
  vector_dup(UbI32(N1_ZERO), 0, static_cast<uint8_t>(AlignUp(k, 64u) >> 6), 1, 1, 8, 8);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
  if (!nodes1) {
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outSrcGm), UbI32(N1_SD0), 0, 1, 4u, 0, 0, 0, 0);
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outDstGm), UbI32(N1_SD1), 0, 1, 4u, 0, 0, 0, 0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    StoreB32Small(invGm, UbU8(N1_ZERO), k);
    return;
  }
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
  copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outSrcGm), UbI32(N1_ZERO), 0, 1, 4u, 0, 0, 0, 0);
  copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(outDstGm), UbI32(N1_ZERO), 0, 1, 4u, 0, 0, 0, 0);
  StoreB32Small(invGm, UbU8(N1_ZERO), k);
}

static __aicore__ __attribute__((always_inline)) inline void RunU1GeneralKernel(
    GM_ADDR srcGm, GM_ADDR dstGm, GM_ADDR attrGm,
    GM_ADDR outSrcGm, GM_ADDR outDstGm, GM_ADDR outAttrGm, GM_ADDR invGm, uint64_t kd) {
  bool nodes1 = (kd >> 63) != 0ULL;
  uint32_t k = static_cast<uint32_t>(kd & 0xFFFFFFFFULL);
  uint32_t d = static_cast<uint32_t>((kd >> 32) & 0x7FFFFFFFULL);
  constexpr uint32_t N1_SD0 = 0x04000u, N1_SD1 = 0x04020u, N1_ATTR = 0x05000u;
  uint32_t attrWords = k * d;
  bool fitAll = (d > 0u) && (((attrWords + 127u) & ~127u) <= 32768u);

  if (!nodes1) {
    if (k >= 8u && ((reinterpret_cast<uint64_t>(srcGm) | reinterpret_cast<uint64_t>(dstGm)) & 31ULL) == 0ULL) {
      copy_gm_to_ubuf(UbU8(N1_SD0), srcGm, 0, 1, 1, 0, 0);
      copy_gm_to_ubuf(UbU8(N1_SD1), dstGm, 0, 1, 1, 0, 0);
    } else {
      LoadB32Small(UbU8(N1_SD0), srcGm, 1u);
      LoadB32Small(UbU8(N1_SD1), dstGm, 1u);
    }
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID1);
  }
  if (fitAll) {
    LoadB32Fast512(UbU8(N1_ATTR), attrGm, attrWords);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
  }
  U1GeneralEmitMeta(outSrcGm, outDstGm, invGm, k, nodes1);
  if (d == 0u) return;
  if (fitAll) {
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    if (TreeSumTightFast(UbF32(N1_ATTR), k, d)) {
      SetFlag<HardEvent::S_MTE3>(EVENT_ID1);
      WaitFlag<HardEvent::S_MTE3>(EVENT_ID1);
    } else {
      SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
      WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
    }
    StoreB32Small(outAttrGm, UbU8(N1_ATTR), d);
    return;
  }
  RunU1StreamCold(attrGm, outAttrGm, k, d);
}

}  // namespace edge_v5
