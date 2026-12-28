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

#include "memp_common.h"

#if defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

alignas(64) static constexpr __gm__ float g_zero_tile[64 * 64] = {};

MESH_INLINE event_t CubeEv01(int32_t slot) { return (slot == 0) ? EVENT_ID0 : EVENT_ID1; }
MESH_INLINE event_t CubeEv23(int32_t slot) { return (slot == 0) ? EVENT_ID2 : EVENT_ID3; }
MESH_INLINE int32_t CubeMin(int32_t a, int32_t b) { return (a < b) ? a : b; }
MESH_INLINE bool CubeNeedPadB(int32_t k, int32_t o) { return ((k & 7) != 0) || ((o & 15) != 0); }

__aicore__ inline void LoadGmToL1Nz(
    __cbuf__ float* l1Dst, const __gm__ float* gmSrc,
    int32_t rows, int32_t cols, int32_t srcStride,
    int32_t rowsP16, int32_t colsP16, bool zeroPad) {
  if (zeroPad) {
    int32_t totalBlks = (rowsP16 * colsP16) >> 3;
    int32_t off = 0;
    while (totalBlks > 0) {
      int32_t chunk = CubeMin(totalBlks, 512);
      copy_gm_to_cbuf(
          reinterpret_cast<__cbuf__ void*>(l1Dst + off),
          const_cast<__gm__ void*>(reinterpret_cast<const __gm__ void*>(g_zero_tile)),
          (int8_t)0, (uint16_t)1, static_cast<uint16_t>(chunk),
          (uint16_t)0, (uint16_t)0, (pad_t)0);
      off += chunk << 3;
      totalBlks -= chunk;
    }
    pipe_barrier(PIPE_MTE2);
  }
  copy_gm_to_cbuf_multi_nd2nz_b32s(
      l1Dst, const_cast<__gm__ float*>(gmSrc), 0, 1,
      static_cast<uint16_t>(rows), static_cast<uint16_t>(cols), 0,
      static_cast<uint16_t>(srcStride), static_cast<uint16_t>(rowsP16), 1, 1);
}

MESH_INLINE void CubeL1ToL0a(__ca__ float* l0a, __cbuf__ float* l1A, int32_t kcP8, int32_t mrP16) {
  img2colv2_cbuf_to_ca(l0a, l1A, kcP8, mrP16, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, false, kcP8);
}

MESH_INLINE void CubeL1ToL0b(__cb__ float* l0b, __cbuf__ float* l1B, int32_t ncP16, int32_t kcP8) {
  img2colv2_cbuf_to_cb(l0b, l1B, ncP16, kcP8, 0, 0, 1, 1, 1, 1, 1, 1, false, false, false, true, ncP16);
}

MESH_INLINE void CubeFixpipeOut(
    __gm__ float* dstGm, __cc__ float* l0c, int32_t o, int32_t mr, int32_t dstStride, int32_t mrP16) {
  copy_matrix_cc_to_gm(
      dstGm, l0c, 0, static_cast<uint16_t>(o), static_cast<uint16_t>(mr),
      static_cast<uint32_t>(dstStride), static_cast<uint16_t>(mrP16),
      0, QuantMode_t::NoQuant, 0, false, true);
}

MESH_INLINE void CubePinBToL0b(
    __cb__ float* l0b, __cbuf__ float* l1B, const __gm__ float* bGm, int32_t bStride,
    int32_t K, int32_t O, bool needGmLoad) {
  int32_t kcP8 = Align8(K);
  int32_t kcP16 = Align16(K);
  int32_t ncP16 = Align16(O);
  if (needGmLoad) {
    LoadGmToL1Nz(l1B, bGm, K, O, bStride, kcP16, ncP16, CubeNeedPadB(K, O));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
  }
  set_fmatrix_b(static_cast<uint32_t>(kcP16) | (1u << 16));
  CubeL1ToL0b(l0b, l1B, ncP16, kcP8);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID4);
}

MESH_INLINE void CubeSingleKStep(
    __cbuf__ float* l1A, __cbuf__ float* l1B,
    __ca__ float* l0a, __cb__ float* l0b, __cc__ float* l0c,
    const __gm__ float* aGm, int32_t aStride, const __gm__ float* bGm, int32_t bStride,
    int32_t mr, int32_t mrP16, int32_t kc, int32_t nc, int32_t ncP16, bool initC) {
  int32_t kcP8 = Align8(kc);
  int32_t kcP16 = Align16(kc);
  LoadGmToL1Nz(l1A, aGm, mr, kc, aStride, mrP16, kcP8, false);
  LoadGmToL1Nz(l1B, bGm, kc, nc, bStride, kcP16, ncP16, CubeNeedPadB(kc, nc));
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  set_fmatrix(static_cast<uint32_t>(mrP16) | (1u << 16));
  set_fmatrix_b(static_cast<uint32_t>(kcP16) | (1u << 16));
  CubeL1ToL0a(l0a, l1A, kcP8, mrP16);
  CubeL1ToL0b(l0b, l1B, ncP16, kcP8);
  set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
  mad(l0c, l0a, l0b, mrP16, kcP8, ncP16, 0, false, false, initC);
  set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
  set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
}

__aicore__ inline void CubeGemmSingle(
    __gm__ float* dstGm, int32_t dstStride,
    const __gm__ float* aGm, int32_t aStride,
    const __gm__ float* bGm, int32_t bStride,
    int32_t mr, int32_t K, int32_t O) {
  if (mr <= 0 || K <= 0 || O <= 0) {
    return;
  }
  __cbuf__ float* l1A = reinterpret_cast<__cbuf__ float*>(0x00000);
  __cbuf__ float* l1B = reinterpret_cast<__cbuf__ float*>(0x40000);
  __ca__ float* l0a = reinterpret_cast<__ca__ float*>(0x0000);
  __cb__ float* l0b = reinterpret_cast<__cb__ float*>(0x0000);
  __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000);
  int32_t mrP16 = Align16(mr);
  for (int32_t n0 = 0; n0 < O; n0 += 64) {
    int32_t nc = CubeMin(O - n0, 64);
    int32_t ncP16 = Align16(nc);
    for (int32_t k0 = 0; k0 < K; k0 += 64) {
      int32_t kc = CubeMin(K - k0, 64);
      CubeSingleKStep(
          l1A, l1B, l0a, l0b, l0c, aGm + k0, aStride,
          bGm + static_cast<int64_t>(k0) * bStride + n0, bStride,
          mr, mrP16, kc, nc, ncP16, (k0 == 0));
    }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    CubeFixpipeOut(dstGm + n0, l0c, nc, mr, dstStride, mrP16);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  }
}

MESH_INLINE void CubeSum2KBlock(
    __cbuf__ float* l1ABase, __cbuf__ float* l1B,
    __ca__ float* l0a, __cb__ float* l0b, __cc__ float* l0c,
    const __gm__ float* bGm, int32_t bStride, int32_t K,
    int32_t n0, int32_t nc, int32_t ncP16, int32_t mrP16, bool& firstK) {
  for (int32_t k0 = 0; k0 < K; k0 += 64) {
    int32_t kc = CubeMin(K - k0, 64);
    int32_t kcP8 = Align8(kc);
    int32_t kcP16 = Align16(kc);
    LoadGmToL1Nz(
        l1B, bGm + static_cast<int64_t>(k0) * bStride + n0,
        kc, nc, bStride, kcP16, ncP16, CubeNeedPadB(kc, nc));
    set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
    set_fmatrix_b(static_cast<uint32_t>(kcP16) | (1u << 16));
    CubeL1ToL0a(l0a, l1ABase + (k0 >> 6) * 8192, kcP8, mrP16);
    CubeL1ToL0b(l0b, l1B, ncP16, kcP8);
    set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    mad(l0c, l0a, l0b, mrP16, kcP8, ncP16, 0, false, false, firstK);
    firstK = false;
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
  }
}

MESH_INLINE void CubeLoadATilesL1(__cbuf__ float* l1A, const __gm__ float* aGm, int32_t aStride, int32_t mr, int32_t mrP16, int32_t K) {
  for (int32_t k0 = 0; k0 < K; k0 += 64) {
    int32_t kc = CubeMin(K - k0, 64);
    LoadGmToL1Nz(l1A + (k0 >> 6) * 8192, aGm + k0, mr, kc, aStride, mrP16, Align8(kc), false);
  }
}

__aicore__ inline void CubeGemmSum2Tile(
    __gm__ float* dstGm, int32_t dstStride,
    const __gm__ float* a1Gm, int32_t a1Stride,
    const __gm__ float* b1Gm, int32_t b1Stride, int32_t K1,
    const __gm__ float* a2Gm, int32_t a2Stride,
    const __gm__ float* b2Gm, int32_t b2Stride, int32_t K2,
    int32_t mr, int32_t O, bool hasA2) {
  if (mr <= 0 || O <= 0) { return; }
  __cbuf__ float* l1A1 = reinterpret_cast<__cbuf__ float*>(0x00000);
  __cbuf__ float* l1A2 = reinterpret_cast<__cbuf__ float*>(0x20000);
  __cbuf__ float* l1B = reinterpret_cast<__cbuf__ float*>(0x40000);
  __ca__ float* l0a = reinterpret_cast<__ca__ float*>(0x0000);
  __cb__ float* l0b = reinterpret_cast<__cb__ float*>(0x0000);
  __cc__ float* l0c = reinterpret_cast<__cc__ float*>(0x00000);
  int32_t mrP16 = Align16(mr);
  CubeLoadATilesL1(l1A1, a1Gm, a1Stride, mr, mrP16, K1);
  if (hasA2) { CubeLoadATilesL1(l1A2, a2Gm, a2Stride, mr, mrP16, K2); }
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
  wait_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID4);
  pipe_barrier(PIPE_MTE2);
  set_fmatrix(static_cast<uint32_t>(mrP16) | (1u << 16));
  for (int32_t n0 = 0; n0 < O; n0 += 64) {
    int32_t nc = CubeMin(O - n0, 64), ncP16 = Align16(nc);
    bool firstK = true;
    CubeSum2KBlock(l1A1, l1B, l0a, l0b, l0c, b1Gm, b1Stride, K1, n0, nc, ncP16, mrP16, firstK);
    if (hasA2) { CubeSum2KBlock(l1A2, l1B, l0a, l0b, l0c, b2Gm, b2Stride, K2, n0, nc, ncP16, mrP16, firstK); }
    set_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    wait_flag(PIPE_M, PIPE_FIX, EVENT_ID0);
    CubeFixpipeOut(dstGm + n0, l0c, nc, mr, dstStride, mrP16);
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID0);
  }
  pipe_barrier(PIPE_ALL);
}

MESH_INLINE void CubePrefetchNextA(
    __cbuf__ float* l1ANext, const __gm__ float* aGm, int32_t aStride,
    int32_t rStart, int32_t rEnd, int32_t t, int32_t numTiles, int32_t K, int32_t kcP8, int32_t nsl) {
  if (t + 1 < numTiles) {
    int32_t rN = rStart + ((t + 1) << 7);
    int32_t mrN = CubeMin(rEnd - rN, 128);
    if (t >= 1) {
      wait_flag(PIPE_MTE1, PIPE_MTE2, CubeEv01(nsl));
    }
    LoadGmToL1Nz(l1ANext, aGm + static_cast<int64_t>(rN) * aStride, mrN, K, aStride, Align16(mrN), kcP8, false);
    set_flag(PIPE_MTE2, PIPE_MTE1, CubeEv01(nsl));
  }
}

MESH_INLINE void CubeMoveA1ToL0a(
    __ca__ float* l0aSlot, __cbuf__ float* l1ASlot,
    int32_t t, int32_t slot, int32_t kcP8, int32_t mrP16) {
  event_t ev01 = CubeEv01(slot);
  wait_flag(PIPE_MTE2, PIPE_MTE1, ev01);
  if (t >= 2) {
    wait_flag(PIPE_M, PIPE_MTE1, ev01);
  }
  set_fmatrix(static_cast<uint32_t>(mrP16) | (1u << 16));
  CubeL1ToL0a(l0aSlot, l1ASlot, kcP8, mrP16);
  set_flag(PIPE_MTE1, PIPE_MTE2, ev01);
  set_flag(PIPE_MTE1, PIPE_M, ev01);
  wait_flag(PIPE_MTE1, PIPE_M, ev01);
}

template <int32_t OutMode>
MESH_INLINE void CubeRangeEmitTile(
    __gm__ float* outGm, __cc__ float* l0cSlot,
    int32_t outStride, int32_t ringSlotF, int32_t r0, int32_t O, int32_t mr, int32_t mrP16,
    int32_t t, int32_t slot, bool signalAiv, int32_t flagBase) {
  if constexpr (OutMode == 0) {
    CubeFixpipeOut(outGm + static_cast<int64_t>(r0) * outStride, l0cSlot, O, mr, outStride, mrP16);
    if (signalAiv) {
      ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x2, slot));
    }
  } else if constexpr (OutMode == 1) {
    CubeFixpipeOut(outGm + static_cast<int64_t>(slot) * ringSlotF, l0cSlot, O, mr, outStride, mrP16);
    ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x2, flagBase + slot));
  } else {
    int32_t sl4 = t & 3;
    if (t >= 4) {
      wait_flag_dev(4 + sl4);
    }
    CubeFixpipeOut(outGm + static_cast<int64_t>(sl4) * ringSlotF, l0cSlot, O, mr, outStride, mrP16);
    ffts_cross_core_sync(PIPE_FIX, AscendC::GetffstMsg(0x2, sl4));
  }
}

template <int32_t OutMode>
MESH_INLINE void CubeRangeTileBody(
    __gm__ float* outGm, int32_t outStride, int32_t ringSlotF,
    __cbuf__ float* l1A[2], __ca__ float* l0a[2], __cb__ float* l0b, __cc__ float* l0c[2],
    const __gm__ float* aGm, int32_t aStride,
    int32_t rStart, int32_t rEnd, int32_t K, int32_t O,
    int32_t kcP8, int32_t ncP16, int32_t t, int32_t numTiles,
    bool signalAiv, int32_t flagBase) {
  int32_t slot = t & 1;
  int32_t r0 = rStart + (t << 7);
  int32_t mr = CubeMin(rEnd - r0, 128);
  int32_t mrP16 = Align16(mr);
  CubePrefetchNextA(l1A[slot ^ 1], aGm, aStride, rStart, rEnd, t, numTiles, K, kcP8, slot ^ 1);
  CubeMoveA1ToL0a(l0a[slot], l1A[slot], t, slot, kcP8, mrP16);
  event_t ev01 = CubeEv01(slot);
  event_t ev23 = CubeEv23(slot);
  if (t >= 2) {
    wait_flag(PIPE_FIX, PIPE_M, ev23);
    if constexpr (OutMode == 0) {
      if (signalAiv) {
        wait_flag_dev(2 + slot);
      }
    } else if constexpr (OutMode == 1) {
      wait_flag_dev(flagBase + 2 + slot);
    }
  }
  mad(l0c[slot], l0a[slot], l0b, mrP16, kcP8, ncP16, 0, false, false, true);
  set_flag(PIPE_M, PIPE_MTE1, ev01);
  set_flag(PIPE_M, PIPE_FIX, ev23);
  wait_flag(PIPE_M, PIPE_FIX, ev23);
  CubeRangeEmitTile<OutMode>(outGm, l0c[slot], outStride, ringSlotF, r0, O, mr, mrP16, t, slot, signalAiv, flagBase);
  set_flag(PIPE_FIX, PIPE_M, ev23);
}

template <int32_t OutMode>
MESH_INLINE void CubeRangeDrain(int32_t numTiles, bool signalAiv, int32_t flagBase) {
  int32_t drain = CubeMin(numTiles, 2);
  for (int32_t d = 0; d < drain; ++d) {
    int32_t slot = (numTiles - drain + d) & 1;
    wait_flag(PIPE_MTE1, PIPE_MTE2, CubeEv01(slot));
    wait_flag(PIPE_M, PIPE_MTE1, CubeEv01(slot));
    wait_flag(PIPE_FIX, PIPE_M, CubeEv23(slot));
    if constexpr (OutMode == 0) {
      if (signalAiv) {
        wait_flag_dev(2 + slot);
      }
    } else if constexpr (OutMode == 1) {
      wait_flag_dev(flagBase + 2 + slot);
    }
  }
  if constexpr (OutMode == 2) {
    int32_t drain4 = CubeMin(numTiles, 4);
    for (int32_t d = 0; d < drain4; ++d) {
      wait_flag_dev(4 + ((numTiles - drain4 + d) & 3));
    }
  }
  pipe_barrier(PIPE_ALL);
}

template <int32_t OutMode>
MESH_INLINE void CubeGemmRangeSmallKOImpl(
    __gm__ float* outGm, int32_t outStride, int32_t ringSlotF,
    const __gm__ float* aGm, int32_t aStride,
    const __gm__ float* bGm, int32_t bStride, __cbuf__ float* l1BPre,
    int32_t rStart, int32_t rEnd, int32_t K, int32_t O,
    bool signalAiv, int32_t flagBase) {
  int32_t totalRows = rEnd - rStart;
  if (totalRows <= 0) {
    return;
  }
  __cbuf__ float* l1A[2] = {reinterpret_cast<__cbuf__ float*>(0x00000), reinterpret_cast<__cbuf__ float*>(0x10000)};
  __cbuf__ float* defL1B = reinterpret_cast<__cbuf__ float*>((OutMode == 0) ? 0x40000 : 0x20000);
  __cbuf__ float* l1B = (l1BPre != nullptr) ? l1BPre : defL1B;
  __ca__ float* l0a[2] = {reinterpret_cast<__ca__ float*>(0x0000), reinterpret_cast<__ca__ float*>(0x8000)};
  __cb__ float* l0b = reinterpret_cast<__cb__ float*>(0x0000);
  __cc__ float* l0c[2] = {
      reinterpret_cast<__cc__ float*>(0x00000),
      reinterpret_cast<__cc__ float*>((OutMode == 0) ? 0x08000 : 0x10000)};
  int32_t kcP8 = Align8(K);
  int32_t ncP16 = Align16(O);
  CubePinBToL0b(l0b, l1B, bGm, bStride, K, O, (l1BPre == nullptr));
  int32_t numTiles = (totalRows + 127) >> 7;
  int32_t mr0 = CubeMin(totalRows, 128);
  LoadGmToL1Nz(l1A[0], aGm + static_cast<int64_t>(rStart) * aStride, mr0, K, aStride, Align16(mr0), kcP8, false);
  set_flag(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
  for (int32_t t = 0; t < numTiles; ++t) {
    CubeRangeTileBody<OutMode>(
        outGm, outStride, ringSlotF, l1A, l0a, l0b, l0c, aGm, aStride,
        rStart, rEnd, K, O, kcP8, ncP16, t, numTiles, signalAiv, flagBase);
  }
  CubeRangeDrain<OutMode>(numTiles, signalAiv, flagBase);
}

__aicore__ inline void CubeGemmRangeSmallKO(
    __gm__ float* dstGm, int32_t dstStride,
    const __gm__ float* aGm, int32_t aStride,
    const __gm__ float* bGm, int32_t bStride, __cbuf__ float* l1BPre,
    int32_t rStart, int32_t rEnd, int32_t K, int32_t O, bool signalAivPerTile) {
  CubeGemmRangeSmallKOImpl<0>(
      dstGm, dstStride, 0, aGm, aStride, bGm, bStride, l1BPre,
      rStart, rEnd, K, O, signalAivPerTile, 0);
}

__aicore__ inline void CubeGemmRangeRingSmallKO(
    __gm__ float* ringGm, int32_t ringSlotF, int32_t ringStride,
    const __gm__ float* aGm, int32_t aStride,
    const __gm__ float* bGm, int32_t bStride, __cbuf__ float* preL1B,
    int32_t rStart, int32_t rEnd, int32_t K, int32_t O, int32_t flagBase) {
  CubeGemmRangeSmallKOImpl<1>(
      ringGm, ringStride, ringSlotF, aGm, aStride, bGm, bStride, preL1B,
      rStart, rEnd, K, O, true, flagBase);
}

__aicore__ inline void CubeGemmRangeRing4SmallKO(
    __gm__ float* ringGm, int32_t ringSlotF, int32_t ringStride,
    const __gm__ float* aGm, int32_t aStride,
    const __gm__ float* bGm, int32_t bStride,
    int32_t rStart, int32_t rEnd, int32_t K, int32_t O) {
  CubeGemmRangeSmallKOImpl<2>(
      ringGm, ringStride, ringSlotF, aGm, aStride, bGm, bStride, nullptr,
      rStart, rEnd, K, O, true, 0);
}

}  // namespace mesh_v7
#endif  // __DAV_C220_CUBE__
