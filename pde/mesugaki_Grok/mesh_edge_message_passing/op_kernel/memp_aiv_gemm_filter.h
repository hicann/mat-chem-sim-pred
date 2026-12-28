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

#include "memp_aiv_base.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

__aicore__ inline void BuildGatherPhaseTableFromIota(__ubuf__ uint32_t* offUb) {
  __ubuf__ int32_t* o = reinterpret_cast<__ubuf__ int32_t*>(offUb);
  vadd(o, o, o, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(o, o, o, 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(o + 64, o, 4, 1, 1, 1, 8, 8);
  vadds(o + 128, o, 8, 1, 1, 1, 8, 8);
  vadds(o + 192, o, 12, 1, 1, 1, 8, 8);
  vadds(o + 256, o, 16, 1, 1, 1, 8, 8);
  vadds(o + 320, o, 20, 1, 1, 1, 8, 8);
  vadds(o + 384, o, 24, 1, 1, 1, 8, 8);
  vadds(o + 448, o, 28, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}

__aicore__ inline void InitGatherPhaseTableUb(__ubuf__ uint32_t* offUb) {
  CopyGmToUb1DI32(reinterpret_cast<__ubuf__ int32_t*>(offUb), g_iota64, 64);
  SyncMte2V();
  BuildGatherPhaseTableFromIota(offUb);
}

MESH_NOINLINE void UnpackWeightsUb(
    __ubuf__ float* wDst, __ubuf__ float* wRaw, __ubuf__ uint32_t* offUb,
    int32_t K, int32_t O, int32_t op) {
  InitVecMask();
  if (K <= 0 || O <= 0) {
    return;
  }
  VecZeroF32(wDst, static_cast<uint32_t>(K * op));
  pipe_barrier(PIPE_V);
  uint32_t rowBytes = static_cast<uint32_t>(O << 2);
  uint32_t rawBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(wRaw));
  uint32_t byteOff = 0u;
  if (O < 64) {
    SetLaneMask(static_cast<uint32_t>(O));
  }
  int32_t k = 0;
  for (; k + 3 < K; k += 4) {
    uint32_t b0 = byteOff;
    uint32_t b1 = b0 + rowBytes;
    uint32_t b2 = b1 + rowBytes;
    uint32_t b3 = b2 + rowBytes;
    byteOff = b3 + rowBytes;
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(wDst + (k + 0) * op), offUb + ((b0 & 31u) << 4), rawBase + (b0 & ~31u), 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(wDst + (k + 1) * op), offUb + ((b1 & 31u) << 4), rawBase + (b1 & ~31u), 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(wDst + (k + 2) * op), offUb + ((b2 & 31u) << 4), rawBase + (b2 & ~31u), 8, 1);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(wDst + (k + 3) * op), offUb + ((b3 & 31u) << 4), rawBase + (b3 & ~31u), 8, 1);
  }
  for (; k < K; ++k) {
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(wDst + k * op), offUb + ((byteOff & 31u) << 4), rawBase + (byteOff & ~31u), 8, 1);
    byteOff += rowBytes;
  }
  if (O < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void KRepReduceScr(
    __ubuf__ float* c0, __ubuf__ float* pScr, int32_t kb, int32_t sliceF, bool writeDirect) {
  int32_t rem = kb;
  while (rem > 2) {
    int32_t half = rem >> 1;
    VecAddF32(pScr, pScr, pScr + half * sliceF, static_cast<uint32_t>(half * sliceF));
    pipe_barrier(PIPE_V);
    if (rem & 1) {
      VecAddF32(pScr, pScr, pScr + (rem - 1) * sliceF, static_cast<uint32_t>(sliceF));
      pipe_barrier(PIPE_V);
    }
    rem = half;
  }
  if (rem == 2) {
    if (writeDirect) {
      VecAddF32(c0, pScr, pScr + sliceF, static_cast<uint32_t>(sliceF));
    } else {
      VecAddF32(pScr, pScr, pScr + sliceF, static_cast<uint32_t>(sliceF));
      pipe_barrier(PIPE_V);
      VecAddF32(c0, c0, pScr, static_cast<uint32_t>(sliceF));
    }
  } else if (writeDirect) {
    VecCopyF32(c0, pScr, static_cast<uint32_t>(sliceF));
  } else {
    VecAddF32(c0, c0, pScr, static_cast<uint32_t>(sliceF));
  }
  pipe_barrier(PIPE_V);
}

__aicore__ inline void KRepBodyUb(
    __ubuf__ float* c0, __ubuf__ float* aBcast, __ubuf__ float* W, __ubuf__ float* pScr,
    int32_t rb, int32_t K, int32_t kpA, int32_t op, bool addToC) {
  int32_t sliceF = rb * op;
  uint8_t opBlks = static_cast<uint8_t>(op >> 3);
  uint8_t dstRep = static_cast<uint8_t>(sliceF >> 3);
  int32_t kbMax = (K * sliceF > 4096) ? AivMax(4096 / sliceF, 1) : K;
  for (int32_t k0 = 0; k0 < K; k0 += kbMax) {
    int32_t kb = AivMin(K - k0, kbMax);
    bool writeDirect = (!addToC && k0 == 0);
    if (op < 64) {
      SetLaneMask(static_cast<uint32_t>(op));
    }
    if (kb == 1 && writeDirect) {
      for (int32_t r = 0; r < rb; ++r) {
        vmul(c0 + r * op, aBcast + ((r * kpA + k0) << 3), W + k0 * op, 1, 1, 0, 1, opBlks, 1, opBlks);
      }
      if (op < 64) {
        SetFullMask();
      }
      pipe_barrier(PIPE_V);
      continue;
    }
    for (int32_t r = 0; r < rb; ++r) {
      vmul(pScr + r * op, aBcast + ((r * kpA + k0) << 3), W + k0 * op, static_cast<uint8_t>(kb), 1, 0, 1, dstRep, 1, opBlks);
    }
    if (op < 64) {
      SetFullMask();
    }
    pipe_barrier(PIPE_V);
    KRepReduceScr(c0, pScr, kb, sliceF, writeDirect);
  }
}

MESH_NOINLINE void GemmKRepUb(
    __ubuf__ float* C, __ubuf__ float* A, __ubuf__ float* W,
    __ubuf__ float* aBcast, __ubuf__ float* pScr,
    int32_t M, int32_t K, int32_t kpA, int32_t op, bool addToC) {
  InitVecMask();
  if (M <= 0 || K <= 0 || op <= 0) {
    return;
  }
  uint8_t kBlks = static_cast<uint8_t>(kpA >> 3);
  int32_t rbA = (kpA <= 16) ? 32 : ((kpA <= 24) ? 21 : ((kpA <= 32) ? 16 : ((kpA <= 40) ? 12 : ((kpA <= 48) ? 10 : 8))));
  int32_t rbC = (op <= 16) ? 16 : ((op <= 24) ? 10 : ((op <= 32) ? 8 : ((op <= 48) ? 5 : 4)));
  int32_t rbMax = AivMin(rbA, rbC);
  for (int32_t r0 = 0; r0 < M; r0 += rbMax) {
    int32_t rb = AivMin(M - r0, rbMax);
    vbrcb(
        reinterpret_cast<__ubuf__ uint32_t*>(aBcast),
        reinterpret_cast<__ubuf__ uint32_t*>(A + r0 * kpA),
        1, 8, static_cast<uint8_t>(rb * kBlks));
    pipe_barrier(PIPE_V);
    KRepBodyUb(C + r0 * op, aBcast, W, pScr, rb, K, kpA, op, addToC);
  }
}

MESH_INLINE int32_t FilterDstRangeReduceMask(
    __ubuf__ int32_t* hitE, __ubuf__ int32_t* dstI, __ubuf__ int32_t* baseIdx,
    __ubuf__ float* dstF, __ubuf__ uint8_t* maskGe, __ubuf__ uint8_t* maskLt,
    int32_t cnt, int32_t n0, int32_t n1) {
  InitVecMask();
  uint32_t repsLeft = static_cast<uint32_t>(Align64(cnt) >> 6);
  uint32_t off = 0u;
  uint32_t mOff = 0u;
  while (repsLeft > 0u) {
    uint8_t r = static_cast<uint8_t>((repsLeft > 128u) ? 128u : repsLeft);
    uint32_t elems = static_cast<uint32_t>(r) << 6;
    uint8_t mReps = static_cast<uint8_t>((elems + 2047u) >> 11);
    vconv_s322f32r(dstF + off, dstI + off, r, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vcmpvs_ge(maskGe + mOff, dstF + off, static_cast<float>(n0), r, 1, 1, 8, 8);
    vcmpvs_lt(maskLt + mOff, dstF + off, static_cast<float>(n1), r, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vand(
        reinterpret_cast<__ubuf__ uint16_t*>(maskGe + mOff),
        reinterpret_cast<__ubuf__ uint16_t*>(maskGe + mOff),
        reinterpret_cast<__ubuf__ uint16_t*>(maskLt + mOff),
        mReps, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    off += elems;
    mOff += elems >> 3;
    repsLeft -= r;
  }
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(cnt));
  vreducev2(
      reinterpret_cast<__ubuf__ uint32_t*>(hitE),
      reinterpret_cast<__ubuf__ uint32_t*>(baseIdx),
      reinterpret_cast<__ubuf__ uint32_t*>(maskGe), 1, 1, 0, 8, 0);
  SyncVS();
  int32_t hits = static_cast<int32_t>(get_rsvd_cnt());
  InitVecMask();
  return hits;
}

template <bool HasSrc, bool DoSyncVS = true>
MESH_INLINE void FilterDstGatherHits(
    __ubuf__ int32_t* hitE, __ubuf__ int32_t* hitD, __ubuf__ int32_t* hitS,
    __ubuf__ int32_t* dstI, __ubuf__ int32_t* srcI, __ubuf__ float* dstF, int32_t hits) {
  __ubuf__ int32_t* byteOff = reinterpret_cast<__ubuf__ int32_t*>(dstF);
  uint32_t fullR = static_cast<uint32_t>(hits) >> 6;
  uint32_t rem = static_cast<uint32_t>(hits) & 63u;
  uint32_t dBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(dstI));
  uint32_t sBase = HasSrc ? static_cast<uint32_t>(reinterpret_cast<uint64_t>(srcI)) : 0u;
  if (fullR > 0u) {
    uint8_t fr = static_cast<uint8_t>(fullR);
    vadd(byteOff, hitE, hitE, fr, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(byteOff, byteOff, byteOff, fr, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(hitD), reinterpret_cast<__ubuf__ uint32_t*>(byteOff), dBase, 8, fr);
    if constexpr (HasSrc) {
      vgather(reinterpret_cast<__ubuf__ uint32_t*>(hitS), reinterpret_cast<__ubuf__ uint32_t*>(byteOff), sBase, 8, fr);
    }
  }
  if (rem > 0u) {
    uint32_t tail = fullR << 6;
    SetLaneMask(rem);
    vadd(byteOff + tail, hitE + tail, hitE + tail, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(byteOff + tail, byteOff + tail, byteOff + tail, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
    vgather(reinterpret_cast<__ubuf__ uint32_t*>(hitD + tail), reinterpret_cast<__ubuf__ uint32_t*>(byteOff + tail), dBase, 8, 1);
    if constexpr (HasSrc) {
      vgather(reinterpret_cast<__ubuf__ uint32_t*>(hitS + tail), reinterpret_cast<__ubuf__ uint32_t*>(byteOff + tail), sBase, 8, 1);
    }
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
  if constexpr (DoSyncVS) {
    SyncVS();
  }
}

MESH_NOINLINE int32_t FilterDstRangeVreduce(
    __ubuf__ int32_t* hitE, __ubuf__ int32_t* hitD,
    __ubuf__ int32_t* dstI, __ubuf__ int32_t* baseIdx,
    __ubuf__ float* dstF, __ubuf__ uint8_t* maskGe, __ubuf__ uint8_t* maskLt,
    int32_t cnt, int32_t n0, int32_t n1) {
  int32_t hits = FilterDstRangeReduceMask(hitE, dstI, baseIdx, dstF, maskGe, maskLt, cnt, n0, n1);
  if (hits > 0) {
    FilterDstGatherHits<false>(hitE, hitD, nullptr, dstI, nullptr, dstF, hits);
  }
  return hits;
}

MESH_NOINLINE int32_t FilterDstRangeVreduce3(
    __ubuf__ int32_t* hitE, __ubuf__ int32_t* hitD, __ubuf__ int32_t* hitS,
    __ubuf__ int32_t* dstI, __ubuf__ int32_t* srcI, __ubuf__ int32_t* baseIdx,
    __ubuf__ float* dstF, __ubuf__ uint8_t* maskGe, __ubuf__ uint8_t* maskLt,
    int32_t cnt, int32_t n0, int32_t n1) {
  int32_t hits = FilterDstRangeReduceMask(hitE, dstI, baseIdx, dstF, maskGe, maskLt, cnt, n0, n1);
  if (hits > 0) {
    FilterDstGatherHits<true>(hitE, hitD, hitS, dstI, srcI, dstF, hits);
  }
  return hits;
}

MESH_INLINE void Vmla4AccTile(
    __ubuf__ float* cRow, __ubuf__ float* aRow, __ubuf__ float* W,
    __ubuf__ float* aBcast, __ubuf__ float* acc1, __ubuf__ float* acc2, __ubuf__ float* acc3,
    int32_t rb, int32_t K, int32_t kpA, int32_t op, bool addToC) {
  uint32_t tot = static_cast<uint32_t>(rb * op);
  uint8_t kBlks = static_cast<uint8_t>(kpA >> 3);
  uint8_t dRep = static_cast<uint8_t>(op >> 3);
  uint8_t s0Rep = static_cast<uint8_t>(kpA);
  if (!addToC) {
    VecZeroF32(cRow, tot);
  }
  VecZeroF32(acc1, tot);
  VecZeroF32(acc2, tot);
  VecZeroF32(acc3, tot);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(aBcast), reinterpret_cast<__ubuf__ uint32_t*>(aRow),
        1, 8, static_cast<uint8_t>(rb * kBlks));
  pipe_barrier(PIPE_V);
  uint8_t r8 = static_cast<uint8_t>(rb);
  if (op < 64) {
    SetLaneMask(static_cast<uint32_t>(op));
  }
  int32_t k = 0;
  for (; k + 3 < K; k += 4) {
    vmla(cRow, aBcast + ((k + 0) << 3), W + (k + 0) * op, r8, 1, 0, 1, dRep, s0Rep, 0);
    vmla(acc1, aBcast + ((k + 1) << 3), W + (k + 1) * op, r8, 1, 0, 1, dRep, s0Rep, 0);
    vmla(acc2, aBcast + ((k + 2) << 3), W + (k + 2) * op, r8, 1, 0, 1, dRep, s0Rep, 0);
    vmla(acc3, aBcast + ((k + 3) << 3), W + (k + 3) * op, r8, 1, 0, 1, dRep, s0Rep, 0);
    pipe_barrier(PIPE_V);
  }
  for (; k < K; ++k) {
    vmla(cRow, aBcast + (k << 3), W + k * op, r8, 1, 0, 1, dRep, s0Rep, 0);
    pipe_barrier(PIPE_V);
  }
  if (op < 64) {
    SetFullMask();
  }
  VecAddF32(cRow, cRow, acc2, tot);
  VecAddF32(acc1, acc1, acc3, tot);
  pipe_barrier(PIPE_V);
  VecAddF32(cRow, cRow, acc1, tot);
  pipe_barrier(PIPE_V);
}

MESH_NOINLINE void Vmla4AccGenUb(
    __ubuf__ float* C, __ubuf__ float* A, __ubuf__ float* W,
    __ubuf__ float* aBcast, __ubuf__ float* acc1, __ubuf__ float* acc2, __ubuf__ float* acc3,
    int32_t M, int32_t K, int32_t kpA, int32_t op, bool addToC) {
  InitVecMask();
  if (M <= 0 || K <= 0 || op <= 0) {
    return;
  }
  int32_t rbMax = (kpA <= 32) ? 16 : 8;
  for (int32_t r0 = 0; r0 < M; r0 += rbMax) {
    Vmla4AccTile(C + r0 * op, A + r0 * kpA, W, aBcast, acc1, acc2, acc3, AivMin(M - r0, rbMax), K, kpA, op, addToC);
  }
}

MESH_INLINE void DekkerTwoSumAccLoop(
    __ubuf__ float* acc, __ubuf__ float* pBuf, __ubuf__ float* eBuf,
    __ubuf__ float* sUb, __ubuf__ float* vUb, __ubuf__ float* t1s, __ubuf__ float* uUb,
    int32_t rb, int32_t kc) {
  uint8_t r8 = static_cast<uint8_t>(rb);
  int32_t step = rb << 6;
  for (int32_t k = 0; k < kc; ++k) {
    __ubuf__ float* pK = pBuf + k * step;
    __ubuf__ float* eK = eBuf + k * step;
    vadd(sUb, acc, pK, r8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(vUb, sUb, acc, r8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(t1s, sUb, vUb, r8, 1, 1, 1, 8, 8, 8);
    vsub(uUb, pK, vUb, r8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vsub(t1s, acc, t1s, r8, 1, 1, 1, 8, 8, 8);
    vadd(uUb, uUb, eK, r8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(vUb, t1s, uUb, r8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
    vadd(acc, sUb, vUb, r8, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  }
}

template <int32_t XRowShift>
MESH_INLINE void DekkerGemmPreProd6BarImpl(
    __ubuf__ float* acc, __ubuf__ float* xB, __ubuf__ float* xhB, __ubuf__ float* xlB,
    __ubuf__ float* wT, __ubuf__ float* whT, __ubuf__ float* wlT,
    __ubuf__ float* pBuf, __ubuf__ float* eBuf, __ubuf__ float* t1Buf,
    __ubuf__ float* t2Buf, __ubuf__ float* t3Buf,
    __ubuf__ float* sUb, __ubuf__ float* vUb, __ubuf__ float* t1s, __ubuf__ float* uUb,
    int32_t rb, int32_t kc) {
  InitVecMask();
  if (kc <= 0 || rb <= 0) { return; }
  uint8_t k8 = static_cast<uint8_t>(kc);
  uint8_t dRep = static_cast<uint8_t>(rb << 3);
  for (int32_t r = 0; r < rb; ++r) {
    int32_t ro = r << 6, xo = r << XRowShift;
    vmul(pBuf + ro, xB + xo, wT, k8, 1, 0, 1, dRep, 1, 8);
    vmul(eBuf + ro, xhB + xo, whT, k8, 1, 0, 1, dRep, 1, 8);
    vmul(t1Buf + ro, xhB + xo, wlT, k8, 1, 0, 1, dRep, 1, 8);
    vmul(t2Buf + ro, xlB + xo, whT, k8, 1, 0, 1, dRep, 1, 8);
    vmul(t3Buf + ro, xlB + xo, wlT, k8, 1, 0, 1, dRep, 1, 8);
  }
  pipe_barrier(PIPE_V);
  uint8_t totR = static_cast<uint8_t>(kc * rb);
  vsub(eBuf, eBuf, pBuf, totR, 1, 1, 1, 8, 8, 8);
  vadd(t2Buf, t2Buf, t3Buf, totR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vadd(eBuf, eBuf, t1Buf, totR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vadd(eBuf, eBuf, t2Buf, totR, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  DekkerTwoSumAccLoop(acc, pBuf, eBuf, sUb, vUb, t1s, uUb, rb, kc);
}

MESH_NOINLINE void DekkerGemmK8PreProd6Bar(
    __ubuf__ float* acc, __ubuf__ float* xB, __ubuf__ float* xhB, __ubuf__ float* xlB,
    __ubuf__ float* wT, __ubuf__ float* whT, __ubuf__ float* wlT,
    __ubuf__ float* pBuf, __ubuf__ float* eBuf, __ubuf__ float* t1Buf,
    __ubuf__ float* t2Buf, __ubuf__ float* t3Buf,
    __ubuf__ float* sUb, __ubuf__ float* vUb, __ubuf__ float* t1s, __ubuf__ float* uUb,
    int32_t rb, int32_t kc) {
  DekkerGemmPreProd6BarImpl<6>(acc, xB, xhB, xlB, wT, whT, wlT, pBuf, eBuf, t1Buf, t2Buf, t3Buf, sUb, vUb, t1s, uUb, rb, kc);
}

MESH_NOINLINE void DekkerGemmK16PreProd6Bar(
    __ubuf__ float* acc, __ubuf__ float* xB, __ubuf__ float* xhB, __ubuf__ float* xlB,
    __ubuf__ float* wT, __ubuf__ float* whT, __ubuf__ float* wlT,
    __ubuf__ float* pBuf, __ubuf__ float* eBuf, __ubuf__ float* t1Buf,
    __ubuf__ float* t2Buf, __ubuf__ float* t3Buf,
    __ubuf__ float* sUb, __ubuf__ float* vUb, __ubuf__ float* t1s, __ubuf__ float* uUb,
    int32_t rb, int32_t kc) {
  DekkerGemmPreProd6BarImpl<7>(acc, xB, xhB, xlB, wT, whT, wlT, pBuf, eBuf, t1Buf, t2Buf, t3Buf, sUb, vUb, t1s, uUb, rb, kc);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
