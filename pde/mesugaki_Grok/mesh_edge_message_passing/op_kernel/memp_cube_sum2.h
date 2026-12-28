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

#include "memp_cube_gemm.h"

#if defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE void CubeDualTileStep(
    __gm__ float* dst1Gm, int32_t dst1Stride, __gm__ float* dst2Gm, int32_t dst2Stride,
    __cbuf__ float* l1A[2], __ca__ float* l0a[2], __cb__ float* l0b1, __cb__ float* l0b2,
    __cc__ float* l0c1, __cc__ float* l0c2, const __gm__ float* aGm, int32_t aStride,
    int32_t rStart, int32_t rEnd, int32_t K, int32_t O,
    int32_t kcP8, int32_t ncP16, int32_t t, int32_t numTiles) {
  int32_t slot = t & 1;
  int32_t r0 = rStart + (t << 7);
  int32_t mr = CubeMin(rEnd - r0, 128);
  int32_t mrP16 = Align16(mr);
  CubePrefetchNextA(l1A[slot ^ 1], aGm, aStride, rStart, rEnd, t, numTiles, K, kcP8, slot ^ 1);
  CubeMoveA1ToL0a(l0a[slot], l1A[slot], t, slot, kcP8, mrP16);
  if (t >= 1) {
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
  }
  mad(l0c1, l0a[slot], l0b1, mrP16, kcP8, ncP16, 0, false, false, true);
  mad(l0c2, l0a[slot], l0b2, mrP16, kcP8, ncP16, 0, false, false, true);
  set_flag(PIPE_M, PIPE_MTE1, CubeEv01(slot));
  set_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
  wait_flag(PIPE_M, PIPE_FIX, EVENT_ID2);
  CubeFixpipeOut(dst1Gm + static_cast<int64_t>(r0) * dst1Stride, l0c1, O, mr, dst1Stride, mrP16);
  CubeFixpipeOut(dst2Gm + static_cast<int64_t>(r0) * dst2Stride, l0c2, O, mr, dst2Stride, mrP16);
  set_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
}

__aicore__ inline void CubeGemmDualSmallKO(
    __gm__ float* dst1Gm, int32_t dst1Stride,
    __gm__ float* dst2Gm, int32_t dst2Stride,
    const __gm__ float* aGm, int32_t aStride,
    __cbuf__ float* l1B1, __cbuf__ float* l1B2,
    int32_t rStart, int32_t rEnd, int32_t K, int32_t O) {
  int32_t totalRows = rEnd - rStart;
  if (totalRows <= 0) {
    return;
  }
  __cbuf__ float* l1A[2] = {reinterpret_cast<__cbuf__ float*>(0x00000), reinterpret_cast<__cbuf__ float*>(0x10000)};
  __ca__ float* l0a[2] = {reinterpret_cast<__ca__ float*>(0x0000), reinterpret_cast<__ca__ float*>(0x8000)};
  __cb__ float* l0b1 = reinterpret_cast<__cb__ float*>(0x0000);
  __cb__ float* l0b2 = reinterpret_cast<__cb__ float*>(0x4000);
  __cc__ float* l0c1 = reinterpret_cast<__cc__ float*>(0x00000);
  __cc__ float* l0c2 = reinterpret_cast<__cc__ float*>(0x08000);
  int32_t kcP8 = Align8(K);
  int32_t kcP16 = Align16(K);
  int32_t ncP16 = Align16(O);
  set_fmatrix_b(static_cast<uint32_t>(kcP16) | (1u << 16));
  CubeL1ToL0b(l0b1, l1B1, ncP16, kcP8);
  CubeL1ToL0b(l0b2, l1B2, ncP16, kcP8);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
  int32_t numTiles = (totalRows + 127) >> 7;
  int32_t mr0 = CubeMin(totalRows, 128);
  LoadGmToL1Nz(l1A[0], aGm + static_cast<int64_t>(rStart) * aStride, mr0, K, aStride, Align16(mr0), kcP8, false);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  for (int32_t t = 0; t < numTiles; ++t) {
    CubeDualTileStep(
        dst1Gm, dst1Stride, dst2Gm, dst2Stride, l1A, l0a, l0b1, l0b2, l0c1, l0c2,
        aGm, aStride, rStart, rEnd, K, O, kcP8, ncP16, t, numTiles);
  }
  int32_t drain = CubeMin(numTiles, 2);
  for (int32_t d = 0; d < drain; ++d) {
    int32_t slot = (numTiles - drain + d) & 1;
    wait_flag(PIPE_MTE1, PIPE_MTE2, CubeEv01(slot));
    wait_flag(PIPE_M, PIPE_MTE1, CubeEv01(slot));
  }
  wait_flag(PIPE_FIX, PIPE_M, EVENT_ID2);
  pipe_barrier(PIPE_ALL);
}

struct CubeSum2Desc {
  __gm__ float* outGm;
  int32_t outStride;
  int32_t ringSlotF;
  const __gm__ float* a1Gm;
  int32_t a1Stride;
  int32_t k1;
  int32_t k1P8;
  const __gm__ float* a2Gm;
  int32_t a2Stride;
  int32_t k2;
  int32_t k2P8;
  int32_t rStart;
  int32_t rEnd;
  int32_t O;
  int32_t oP16;
  bool hasA2;
  bool signalAiv;
  int32_t flagBase;
};

MESH_INLINE void CubeSum2PrefetchAndL0a(
    const CubeSum2Desc& d, __cbuf__ float* l1A1[2], __cbuf__ float* l1A2[2],
    __ca__ float* l0a1, __ca__ float* l0a2, int32_t t, int32_t numTiles, int32_t mrP16) {
  int32_t slot = t & 1;
  int32_t nsl = slot ^ 1;
  if (t + 1 < numTiles) {
    int32_t rN = d.rStart + ((t + 1) << 7);
    int32_t mrN = CubeMin(d.rEnd - rN, 128);
    int32_t mrP16N = Align16(mrN);
    if (t >= 1) {
      wait_flag(PIPE_MTE1, PIPE_MTE2, CubeEv01(nsl));
    }
    LoadGmToL1Nz(l1A1[nsl], d.a1Gm + static_cast<int64_t>(rN) * d.a1Stride, mrN, d.k1, d.a1Stride, mrP16N, d.k1P8, false);
    if (d.hasA2) {
      LoadGmToL1Nz(l1A2[nsl], d.a2Gm + static_cast<int64_t>(rN) * d.a2Stride, mrN, d.k2, d.a2Stride, mrP16N, d.k2P8, false);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, CubeEv01(nsl));
  }
  wait_flag(PIPE_MTE2, PIPE_MTE1, CubeEv01(slot));
  if (t >= 1) {
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  }
  set_fmatrix(static_cast<uint32_t>(mrP16) | (1u << 16));
  CubeL1ToL0a(l0a1, l1A1[slot], d.k1P8, mrP16);
  if (d.hasA2) {
    CubeL1ToL0a(l0a2, l1A2[slot], d.k2P8, mrP16);
  }
  set_flag(PIPE_MTE1, PIPE_MTE2, CubeEv01(slot));
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
}

template <bool RingOut, bool A2First>
MESH_INLINE void CubeSum2TileStep(
    const CubeSum2Desc& d,
    __cbuf__ float* l1A1[2], __cbuf__ float* l1A2[2],
    __ca__ float* l0a1, __ca__ float* l0a2, __cb__ float* l0b1, __cb__ float* l0b2,
    __cc__ float* l0c[2], int32_t t, int32_t numTiles) {
  int32_t slot = t & 1;
  int32_t r0 = d.rStart + (t << 7);
  int32_t mr = CubeMin(d.rEnd - r0, 128);
  int32_t mrP16 = Align16(mr);
  CubeSum2PrefetchAndL0a(d, l1A1, l1A2, l0a1, l0a2, t, numTiles, mrP16);
  if (t >= 2) {
    wait_flag(PIPE_FIX, PIPE_M, CubeEv23(slot));
    if (d.signalAiv) {
      wait_flag_dev(d.flagBase + 2 + slot);
    }
  }
  if constexpr (A2First) {
    if (d.hasA2) {
      mad(l0c[slot], l0a2, l0b2, mrP16, d.k2P8, d.oP16, 0, false, false, true);
      pipe_barrier(PIPE_M);
      mad(l0c[slot], l0a1, l0b1, mrP16, d.k1P8, d.oP16, 0, false, false, false);
    } else {
      mad(l0c[slot], l0a1, l0b1, mrP16, d.k1P8, d.oP16, 0, false, false, true);
    }
  } else {
    mad(l0c[slot], l0a1, l0b1, mrP16, d.k1P8, d.oP16, 0, false, false, true);
    pipe_barrier(PIPE_M);
    mad(l0c[slot], l0a2, l0b2, mrP16, d.k2P8, d.oP16, 0, false, false, false);
  }
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_M, PIPE_FIX, CubeEv23(slot));
  wait_flag(PIPE_M, PIPE_FIX, CubeEv23(slot));
  __gm__ float* tileDst = RingOut
      ? (d.outGm + static_cast<int64_t>(slot) * d.ringSlotF)
      : (d.outGm + static_cast<int64_t>(r0) * d.outStride);
  CubeFixpipeOut(tileDst, l0c[slot], d.O, mr, d.outStride, mrP16);
  if (d.signalAiv) {
    ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x2, d.flagBase + slot));
  }
  set_flag(PIPE_FIX, PIPE_M, CubeEv23(slot));
}

MESH_INLINE void CubeSum2PinWeights(
    const CubeSum2Desc& d, __cbuf__ float* l1B1, __cbuf__ float* l1B2,
    __cb__ float* l0b1, __cb__ float* l0b2,
    bool loadB1, const __gm__ float* b1Gm, int32_t b1Stride,
    bool loadB2, const __gm__ float* b2Gm, int32_t b2Stride) {
  int32_t k1P16 = Align16(d.k1);
  int32_t k2P16 = Align16(d.k2);
  if (loadB1) {
    LoadGmToL1Nz(l1B1, b1Gm, d.k1, d.O, b1Stride, k1P16, d.oP16, CubeNeedPadB(d.k1, d.O));
  }
  if (d.hasA2 && loadB2) {
    LoadGmToL1Nz(l1B2, b2Gm, d.k2, d.O, b2Stride, k2P16, d.oP16, CubeNeedPadB(d.k2, d.O));
  }
  if (loadB1 || (d.hasA2 && loadB2)) {
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
  }
  set_fmatrix_b(static_cast<uint32_t>(k1P16) | (1u << 16));
  CubeL1ToL0b(l0b1, l1B1, d.oP16, d.k1P8);
  if (d.hasA2) {
    set_fmatrix_b(static_cast<uint32_t>(k2P16) | (1u << 16));
    CubeL1ToL0b(l0b2, l1B2, d.oP16, d.k2P8);
  }
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
}

template <bool RingOut, bool A2First>
MESH_INLINE void CubeGemmSum2SmallKOImpl(
    const CubeSum2Desc& d,
    __cbuf__ float* l1B1Pre, const __gm__ float* b1Gm, int32_t b1Stride,
    __cbuf__ float* l1B2Pre, const __gm__ float* b2Gm, int32_t b2Stride) {
  int32_t totalRows = d.rEnd - d.rStart;
  if (totalRows <= 0) { return; }
  __cbuf__ float* l1A1[2] = {reinterpret_cast<__cbuf__ float*>(0x00000), reinterpret_cast<__cbuf__ float*>(0x10000)};
  __cbuf__ float* l1A2[2] = {reinterpret_cast<__cbuf__ float*>(RingOut ? 0x20000 : 0x08000), reinterpret_cast<__cbuf__ float*>(RingOut ? 0x30000 : 0x18000)};
  __cbuf__ float* l1B1 = (l1B1Pre != nullptr) ? l1B1Pre : reinterpret_cast<__cbuf__ float*>(0x40000);
  __cbuf__ float* l1B2 = (l1B2Pre != nullptr) ? l1B2Pre : reinterpret_cast<__cbuf__ float*>(0x44000);
  __ca__ float* l0a1 = reinterpret_cast<__ca__ float*>(0x0000);
  __ca__ float* l0a2 = reinterpret_cast<__ca__ float*>(0x8000);
  __cb__ float* l0b1 = reinterpret_cast<__cb__ float*>(0x0000);
  __cb__ float* l0b2 = reinterpret_cast<__cb__ float*>(0x4000);
  __cc__ float* l0c[2] = {reinterpret_cast<__cc__ float*>(0x00000), reinterpret_cast<__cc__ float*>(RingOut ? 0x10000 : 0x08000)};
  CubeSum2PinWeights(d, l1B1, l1B2, l0b1, l0b2, l1B1Pre == nullptr, b1Gm, b1Stride, l1B2Pre == nullptr, b2Gm, b2Stride);
  int32_t numTiles = (totalRows + 127) >> 7;
  int32_t mr0 = CubeMin(totalRows, 128), mr0P16 = Align16(mr0);
  LoadGmToL1Nz(l1A1[0], d.a1Gm + static_cast<int64_t>(d.rStart) * d.a1Stride, mr0, d.k1, d.a1Stride, mr0P16, d.k1P8, false);
  if (d.hasA2) { LoadGmToL1Nz(l1A2[0], d.a2Gm + static_cast<int64_t>(d.rStart) * d.a2Stride, mr0, d.k2, d.a2Stride, mr0P16, d.k2P8, false); }
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  for (int32_t t = 0; t < numTiles; ++t) {
    CubeSum2TileStep<RingOut, A2First>(d, l1A1, l1A2, l0a1, l0a2, l0b1, l0b2, l0c, t, numTiles);
  }
  int32_t drain = CubeMin(numTiles, 2);
  for (int32_t k = 0; k < drain; ++k) {
    int32_t slot = (numTiles - drain + k) & 1;
    wait_flag(PIPE_MTE1, PIPE_MTE2, CubeEv01(slot));
    wait_flag(PIPE_FIX, PIPE_M, CubeEv23(slot));
    if (d.signalAiv) { wait_flag_dev(d.flagBase + 2 + slot); }
  }
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  pipe_barrier(PIPE_ALL);
}

__aicore__ inline void CubeGemmSum2RangeSmallKO(
    __gm__ float* dstGm, int32_t dstStride,
    const __gm__ float* a1Gm, int32_t a1Stride,
    __cbuf__ float* l1B1Pre, const __gm__ float* b1Gm, int32_t b1Stride, int32_t K1,
    const __gm__ float* a2Gm, int32_t a2Stride,
    __cbuf__ float* l1B2Pre, const __gm__ float* b2Gm, int32_t b2Stride, int32_t K2,
    int32_t rStart, int32_t rEnd, int32_t O, bool hasA2, bool signalAivPerTile) {
  CubeSum2Desc d{
      dstGm, dstStride, 0, a1Gm, a1Stride, K1, Align8(K1), a2Gm, a2Stride, K2, Align8(K2),
      rStart, rEnd, O, Align16(O), hasA2, signalAivPerTile, 0};
  CubeGemmSum2SmallKOImpl<false, true>(d, l1B1Pre, b1Gm, b1Stride, l1B2Pre, b2Gm, b2Stride);
}

__aicore__ inline void CubeGemmDualAccumRangeRingSmallKO(
    __gm__ float* ringGm, int32_t ringSlotF, int32_t ringStride,
    const __gm__ float* hGm, int32_t hStride,
    const __gm__ float* gGm, int32_t gStride,
    __cbuf__ float* l1WnH, __cbuf__ float* l1WnG,
    int32_t rStart, int32_t rEnd, int32_t dn, int32_t de, int32_t O, int32_t flagBase) {
  CubeSum2Desc d{
      ringGm, ringStride, ringSlotF, hGm, hStride, dn, Align8(dn), gGm, gStride, de, Align8(de),
      rStart, rEnd, O, Align16(O), true, true, flagBase};
  CubeGemmSum2SmallKOImpl<true, false>(d, l1WnH, nullptr, 0, l1WnG, nullptr, 0);
}

}  // namespace mesh_v7
#endif  // __DAV_C220_CUBE__
