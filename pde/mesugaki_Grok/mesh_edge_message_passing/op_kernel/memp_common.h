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

#include "kernel_operator.h"
#include "mesh_edge_message_passing_tiling.h"

#define MESH_NOINLINE __attribute__((noinline)) __aicore__ inline
#define MESH_INLINE static __aicore__ __attribute__((always_inline)) inline

namespace mesh_v7 {
using namespace AscendC;

using ::TinyArgs;
using ::SmallArgs;
using ::DestArgs;
using ::MeshArgs;

__aicore__ inline int32_t Align8(int32_t x) { return (x + 7) & ~7; }
__aicore__ inline int32_t Align16(int32_t x) { return (x + 15) & ~15; }
__aicore__ inline int32_t Align64(int32_t x) { return (x + 63) & ~63; }

__aicore__ inline void PartitionRange(int32_t id, int32_t base, int32_t rem, int32_t& out0, int32_t& out1) {
  int32_t add = (id < rem) ? id : rem;
  out0 = id * base + add;
  out1 = out0 + base + ((id < rem) ? 1 : 0);
}

MESH_INLINE event_t AivEv23(int32_t sl) { return (sl == 0) ? EVENT_ID2 : EVENT_ID3; }
MESH_INLINE event_t AivEv45(int32_t sl) { return (sl == 0) ? EVENT_ID4 : EVENT_ID5; }
MESH_INLINE event_t AivEv67(int32_t sl) { return (sl == 0) ? EVENT_ID6 : EVENT_ID7; }

struct MempGmPtrs {
  const __gm__ float* node;
  const __gm__ int32_t* ei;
  const __gm__ float* ea;
  const __gm__ float* We;
  const __gm__ float* Wn;
  __gm__ float* nodeOut;
  __gm__ float* edgeOut;
  __gm__ float* pSrc;
  __gm__ float* pDst;
  __gm__ float* agg;
};

MESH_INLINE MempGmPtrs MakeMempGmPtrs(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR wnGm,
    GM_ADDR nodeOutGm, GM_ADDR edgeOutGm, GM_ADDR pSrcGm, GM_ADDR pDstGm, GM_ADDR aggGm) {
  MempGmPtrs p{};
  p.node = reinterpret_cast<const __gm__ float*>(nodeGm);
  p.ei = reinterpret_cast<const __gm__ int32_t*>(eiGm);
  p.ea = reinterpret_cast<const __gm__ float*>(eaGm);
  p.We = reinterpret_cast<const __gm__ float*>(weGm);
  p.Wn = reinterpret_cast<const __gm__ float*>(wnGm);
  p.nodeOut = reinterpret_cast<__gm__ float*>(nodeOutGm);
  p.edgeOut = reinterpret_cast<__gm__ float*>(edgeOutGm);
  p.pSrc = reinterpret_cast<__gm__ float*>(pSrcGm);
  p.pDst = reinterpret_cast<__gm__ float*>(pDstGm);
  p.agg = reinterpret_cast<__gm__ float*>(aggGm);
  return p;
}

}  // namespace mesh_v7
