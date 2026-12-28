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

MESH_INLINE void MaxAbsReduceChunk(__ubuf__ float* buf64k, __ubuf__ float* acc64, int32_t cnt) {
  int32_t full64 = cnt >> 6;
  int32_t rem64 = cnt & 63;
  if (full64 > 0) {
    vabs(buf64k, buf64k, static_cast<uint8_t>(full64), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    int32_t rem = full64;
    while (rem > 1) {
      int32_t h = rem >> 1;
      vmax(buf64k, buf64k, buf64k + (h << 6), static_cast<uint8_t>(h), 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
      if (rem & 1) {
        vmax(buf64k, buf64k, buf64k + ((rem - 1) << 6), 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      }
      rem = h;
    }
    vmax(acc64, acc64, buf64k, 1, 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  if (rem64 > 0) {
    SetLaneMask(static_cast<uint32_t>(rem64));
    vabs(buf64k + (full64 << 6), buf64k + (full64 << 6), 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmax(acc64, acc64, buf64k + (full64 << 6), 1, 1, 1, 1, 8, 8, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
  }
}

MESH_NOINLINE float MaxAbsGmFastVecF32(
    const __gm__ float* ptr, int32_t total, __ubuf__ float* buf64k, __ubuf__ float* tmp1k) {
  InitVecMask();
  if (total <= 0) {
    return 0.0f;
  }
  __ubuf__ float* acc64 = tmp1k;
  __ubuf__ float* redOut = tmp1k + 64;
  VecZeroF32(acc64, 64u);
  pipe_barrier(PIPE_V);
  constexpr int32_t CH = 16320;
  for (int32_t off = 0; off < total; off += CH) {
    int32_t cnt = AivMin(total - off, CH);
    SyncVMte2();
    CopyGmToUb1DF32(buf64k, ptr + off, cnt);
    SyncMte2V();
    MaxAbsReduceChunk(buf64k, acc64, cnt);
  }
  vcmax(redOut, acc64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
  SyncVS();
  return redOut[0];
}

MESH_INLINE void ScanWeWnMaxAbs2Aiv(
    const __gm__ float* We, const __gm__ float* Wn, __gm__ float* wsRefineF,
    int32_t vid, int32_t nAivs, int32_t dn, int32_t de) {
  __ubuf__ float* sb = reinterpret_cast<__ubuf__ float*>(0x00000);
  __ubuf__ float* st = reinterpret_cast<__ubuf__ float*>(0x10000);
  if (vid == 0) {
    float maxWe = MaxAbsGmFastVecF32(We, (2 * dn + de) * de, sb, st);
    float maxWn = (nAivs == 1) ? MaxAbsGmFastVecF32(Wn, (dn + de) * dn, sb, st) : 0.0f;
    sb[0] = maxWe; sb[1] = 0.0f; sb[2] = 0.0f; sb[3] = 0.0f;
    sb[4] = 0.0f; sb[5] = 0.0f; sb[6] = 0.0f; sb[7] = 0.0f;
    if (nAivs == 1) {
      sb[8] = maxWn; sb[9] = 0.0f; sb[10] = 0.0f; sb[11] = 0.0f;
      sb[12] = 0.0f; sb[13] = 0.0f; sb[14] = 0.0f; sb[15] = 0.0f;
    }
    SyncSMte3();
    copy_ubuf_to_gm(wsRefineF, sb, 0, 1, (nAivs == 1) ? 2 : 1, 0, 0);
    SyncMte3V();
  } else if (vid == 1) {
    float maxWn = MaxAbsGmFastVecF32(Wn, (dn + de) * dn, sb, st);
    sb[0] = maxWn; sb[1] = 0.0f; sb[2] = 0.0f; sb[3] = 0.0f;
    sb[4] = 0.0f; sb[5] = 0.0f; sb[6] = 0.0f; sb[7] = 0.0f;
    SyncSMte3();
    copy_ubuf_to_gm(wsRefineF + 8, sb, 0, 1, 1, 0, 0);
    SyncMte3V();
  }
}

__aicore__ inline int32_t CheckRowNearZeroVec64(
    __ubuf__ float* row, int32_t cols, int32_t act, float negAbs, float posAbs, float relPos,
    __ubuf__ float* absRow, __ubuf__ float* redOut, __ubuf__ uint8_t* mLo, __ubuf__ uint8_t* mHi) {
  uint64_t colMask = (cols >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << cols) - 1ULL);
  if (cols < 64) { SetLaneMask(static_cast<uint32_t>(cols)); }
  float lo = -8.5f, hi = 8.5f;
  if (act == 0) {
    vabs(absRow, row, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vcmax(redOut, absRow, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5); wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    float sc = redOut[0];
    lo = -2e-4f * sc - negAbs;
    hi = relPos * sc + posAbs;
  }
  vcmpvs_gt(mLo, row, lo, 1, 1, 1, 8, 8);
  vcmpvs_lt(mHi, row, hi, 1, 1, 1, 8, 8);
  if (cols < 64) { SetFullMask(); }
  pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(mLo), reinterpret_cast<__ubuf__ uint16_t*>(mLo),
       reinterpret_cast<__ubuf__ uint16_t*>(mHi), 1, 1, 1, 1, 8, 8, 8);
  set_flag(PIPE_V, PIPE_S, EVENT_ID5); wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
  return ((reinterpret_cast<__ubuf__ uint64_t*>(mLo)[0] & colMask) != 0ULL) ? 1 : 0;
}

MESH_INLINE __ubuf__ uint64_t* ComputeNearZeroMask64(
    __ubuf__ float* curRows, __ubuf__ float* scrUb, int32_t nRows, int32_t cols, int32_t act,
    float loScale, float hiScale, float loAbs, float hiAbs) {
  __ubuf__ float* absR = scrUb;
  __ubuf__ float* scR = scrUb + 2048;
  __ubuf__ float* loV = scrUb + 2112;
  __ubuf__ float* hiV = scrUb + 2176;
  __ubuf__ float* loB = scrUb + 2240;
  __ubuf__ float* hiB = scrUb + 2496;
  __ubuf__ uint8_t* mLo = reinterpret_cast<__ubuf__ uint8_t*>(scrUb + 2752);
  __ubuf__ uint8_t* mHi = reinterpret_cast<__ubuf__ uint8_t*>(scrUb + 2816);
  uint8_t nr = static_cast<uint8_t>(nRows);
  if (act == 0) {
    if (cols < 64) { SetLaneMask(static_cast<uint32_t>(cols)); }
    vabs(absR, curRows, nr, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vcmax(scR, absR, nr, 1, 1, 8, Order_t::ONLY_VALUE);
    if (cols < 64) { SetFullMask(); }
    pipe_barrier(PIPE_V);
    vmuls(loV, scR, loScale, 1, 1, 1, 8, 8);
    vmuls(hiV, scR, hiScale, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    vadds(loV, loV, -loAbs, 1, 1, 1, 8, 8);
    vadds(hiV, hiV, hiAbs, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
    uint8_t bReps = static_cast<uint8_t>((nRows + 7) >> 3);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(loB), reinterpret_cast<__ubuf__ uint32_t*>(loV), 1, 8, bReps);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(hiB), reinterpret_cast<__ubuf__ uint32_t*>(hiV), 1, 8, bReps);
    pipe_barrier(PIPE_V);
    vcmpv_gt(mLo, curRows, loB, nr, 1, 1, 0, 8, 8, 1);
    vcmpv_lt(mHi, curRows, hiB, nr, 1, 1, 0, 8, 8, 1);
  } else {
    vcmpvs_gt(mLo, curRows, -8.5f, nr, 1, 1, 8, 8);
    vcmpvs_lt(mHi, curRows, 8.5f, nr, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(mLo), reinterpret_cast<__ubuf__ uint16_t*>(mLo),
       reinterpret_cast<__ubuf__ uint16_t*>(mHi), 1, 1, 1, 1, 8, 8, 8);
  return reinterpret_cast<__ubuf__ uint64_t*>(mLo);
}

MESH_NOINLINE void FlagEdgeRowsIndexedVec64(
    __gm__ int32_t* wsEdgeFlag, __ubuf__ float* rowsUb, __ubuf__ int32_t* idxUb,
    int32_t nRows, int32_t cols, int32_t colPad, int32_t act, __ubuf__ float* scrUb) {
  InitVecMask();
  __ubuf__ int32_t* oneS = reinterpret_cast<__ubuf__ int32_t*>(scrUb + 2880);
  oneS[0] = 1; oneS[1] = 0; oneS[2] = 0; oneS[3] = 0;
  oneS[4] = 0; oneS[5] = 0; oneS[6] = 0; oneS[7] = 0;
  set_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
  wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
  if (colPad == 64 && nRows > 0 && nRows <= 32) {
    uint64_t colMask = (cols >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << cols) - 1ULL);
    __ubuf__ uint64_t* m64 = ComputeNearZeroMask64(rowsUb, scrUb, nRows, cols, act, -2e-4f, 3.5e-3f, 0.05f, 0.5f);
    set_flag(PIPE_V, PIPE_S, EVENT_ID5); wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
    for (int32_t i = 0; i < nRows; ++i) {
      if ((m64[i] & colMask) != 0ULL) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(wsEdgeFlag + static_cast<int64_t>(idxUb[i]) * 8),
                        reinterpret_cast<__ubuf__ float*>(oneS), 0, 1, 1, 0, 0);
      }
    }
  } else {
    __ubuf__ uint8_t* mLo = reinterpret_cast<__ubuf__ uint8_t*>(scrUb + 128);
    __ubuf__ uint8_t* mHi = reinterpret_cast<__ubuf__ uint8_t*>(scrUb + 192);
    for (int32_t i = 0; i < nRows; ++i) {
      if (CheckRowNearZeroVec64(rowsUb + i * colPad, cols, act, 0.05f, 0.5f, 3.5e-3f, scrUb, scrUb + 64, mLo, mHi) != 0) {
        copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(wsEdgeFlag + static_cast<int64_t>(idxUb[i]) * 8),
                        reinterpret_cast<__ubuf__ float*>(oneS), 0, 1, 1, 0, 0);
      }
    }
  }
  set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
  wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
}

MESH_NOINLINE void FlagNodeRowsContigVec64(
    __gm__ int32_t* wsNodeFlag, __ubuf__ float* rowsUb,
    int32_t startRow, int32_t nRows, int32_t cols, int32_t colPad, int32_t act, __ubuf__ float* scrUb) {
  InitVecMask();
  uint64_t colMask = (cols >= 64) ? 0xFFFFFFFFFFFFFFFFULL : ((1ULL << cols) - 1ULL);
  for (int32_t b0 = 0; b0 < nRows; b0 += 32) {
    int32_t rb = AivMin(nRows - b0, 32);
    __ubuf__ int32_t* outS = reinterpret_cast<__ubuf__ int32_t*>(colPad == 64 ? scrUb : (scrUb + 2240));
    if (colPad == 64) {
      __ubuf__ uint64_t* m64 = ComputeNearZeroMask64(rowsUb + (b0 << 6), scrUb, rb, cols, act, -2e-4f, 3.6e-3f, 1.0f, 1.0f);
      VecZeroF32(reinterpret_cast<__ubuf__ float*>(outS), static_cast<uint32_t>(rb * 8));
      set_flag(PIPE_V, PIPE_S, EVENT_ID5); wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
      for (int32_t i = 0; i < rb; ++i) {
        uint64_t bits = m64[i] & colMask;
        outS[i * 8] = (bits != 0ULL) ? 1 : 0;
        outS[i * 8 + 1] = static_cast<int32_t>(static_cast<uint32_t>(bits & 0xFFFFFFFFULL));
        outS[i * 8 + 2] = static_cast<int32_t>(static_cast<uint32_t>(bits >> 32));
      }
    } else {
      VecZeroF32(reinterpret_cast<__ubuf__ float*>(outS), static_cast<uint32_t>(rb * 8));
      pipe_barrier(PIPE_V);
      __ubuf__ uint8_t* mLo = reinterpret_cast<__ubuf__ uint8_t*>(scrUb + 128);
      __ubuf__ uint8_t* mHi = reinterpret_cast<__ubuf__ uint8_t*>(scrUb + 192);
      set_flag(PIPE_V, PIPE_S, EVENT_ID5); wait_flag(PIPE_V, PIPE_S, EVENT_ID5);
      for (int32_t i = 0; i < rb; ++i) {
        int32_t fl = CheckRowNearZeroVec64(rowsUb + (b0 + i) * colPad, cols, act, 1.0f, 1.0f, 3.6e-3f, scrUb, scrUb + 64, mLo, mHi);
        outS[i * 8] = fl; outS[i * 8 + 1] = fl ? -1 : 0; outS[i * 8 + 2] = fl ? -1 : 0;
      }
    }
    set_flag(PIPE_S, PIPE_MTE3, EVENT_ID5); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID5);
    copy_ubuf_to_gm(reinterpret_cast<__gm__ float*>(wsNodeFlag + static_cast<int64_t>(startRow + b0) * 8),
                    reinterpret_cast<__ubuf__ float*>(outS), 0, 1, static_cast<uint16_t>(rb), 0, 0);
    set_flag(PIPE_MTE3, PIPE_V, EVENT_ID5); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5);
  }
}

MESH_INLINE void RecordCapturedFlag(
    __ubuf__ int32_t* locId, __ubuf__ uint32_t* locMask,
    int32_t& myCntOut, int32_t& myOv, int32_t cap, int32_t rowId, uint64_t bits) {
  if (myCntOut < cap) {
    locId[myCntOut] = rowId;
    locMask[myCntOut * 2 + 0] = static_cast<uint32_t>(bits & 0xFFFFFFFFULL);
    locMask[myCntOut * 2 + 1] = static_cast<uint32_t>(bits >> 32);
    ++myCntOut;
  } else {
    myOv = 1;
  }
}

MESH_INLINE void CaptureNearZeroChunk64(
    __ubuf__ float* peChunk, __ubuf__ float* flagScr,
    __ubuf__ int32_t* locId, __ubuf__ uint32_t* locMask,
    int32_t& myCntOut, int32_t& myOv, int32_t cap,
    int32_t baseRow, int32_t cb, float loScale, float hiScale, float absPad, uint64_t colMask) {
  __ubuf__ uint64_t* m64 = ComputeNearZeroMask64(peChunk, flagScr, cb, 64, 0, loScale, hiScale, absPad, absPad);
  SyncVS();
  for (int32_t q = 0; q < cb; ++q) {
    uint64_t bits = m64[q] & colMask;
    if (bits != 0ULL) {
      RecordCapturedFlag(locId, locMask, myCntOut, myOv, cap, baseRow + q, bits);
    }
  }
}

MESH_INLINE void CaptureNearZeroChunkGen(
    __ubuf__ float* peChunk, __ubuf__ float* flagScr,
    __ubuf__ int32_t* locId, __ubuf__ uint32_t* locMask,
    int32_t& myCntOut, int32_t& myOv, int32_t cap,
    int32_t baseRow, int32_t cb, int32_t D, float hiScale, float absPad, uint64_t colMask) {
  __ubuf__ uint8_t* mL = reinterpret_cast<__ubuf__ uint8_t*>(flagScr + 128);
  __ubuf__ uint8_t* mH = reinterpret_cast<__ubuf__ uint8_t*>(flagScr + 192);
  for (int32_t q = 0; q < cb; ++q) {
    if (CheckRowNearZeroVec64(peChunk + q * D, D, 0, absPad, absPad, hiScale, flagScr, flagScr + 64, mL, mH) != 0) {
      RecordCapturedFlag(locId, locMask, myCntOut, myOv, cap, baseRow + q, colMask);
    }
  }
}

MESH_NOINLINE void CaptureNearZeroFlags64(
    __ubuf__ float* pe, __ubuf__ float* flagScr,
    __ubuf__ int32_t* locId, __ubuf__ uint32_t* locMask,
    int32_t& myCntOut, int32_t& myOv, int32_t cap,
    int32_t rowBase, int32_t myCnt, int32_t D,
    float loScale, float hiScale, float absPad, uint64_t colMask) {
  InitVecMask();
  for (int32_t c0 = 0; c0 < myCnt; c0 += 32) {
    int32_t cb = AivMin(myCnt - c0, 32);
    if (D == 64) {
      CaptureNearZeroChunk64(pe + (c0 << 6), flagScr, locId, locMask, myCntOut, myOv, cap,
                             rowBase + c0, cb, loScale, hiScale, absPad, colMask);
    } else {
      CaptureNearZeroChunkGen(pe + c0 * D, flagScr, locId, locMask, myCntOut, myOv, cap,
                              rowBase + c0, cb, D, hiScale, absPad, colMask);
    }
  }
}

__aicore__ inline void VeltkampSplit64Sel(__ubuf__ float* hi, __ubuf__ float* lo, __ubuf__ float* x, uint8_t reps) {
  vmuls(lo, x, 4097.0f, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vsub(hi, lo, x, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vsub(hi, lo, hi, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vsub(lo, x, hi, reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
}

MESH_INLINE void DekkerGemmK32Iter(
    __ubuf__ float* acc, __ubuf__ float* xB, __ubuf__ float* xhB, __ubuf__ float* xlB,
    __ubuf__ float* wT, __ubuf__ float* whT, __ubuf__ float* wlT,
    __ubuf__ float* p, __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2,
    __ubuf__ float* t3, __ubuf__ float* s, __ubuf__ float* v, __ubuf__ float* u,
    uint8_t r, int32_t k, int32_t kc) {
  int32_t xN = (k + 1) << 3;
  int32_t wN = (k + 1) << 6;
  bool hasNext = (k + 1 < kc);
  vsub(t0, t0, p, r, 1, 1, 1, 8, 8, 8);
  vadd(s, acc, p, r, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vadd(t0, t0, t1, r, 1, 1, 1, 8, 8, 8);
  vsub(v, s, acc, r, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vadd(t0, t0, t2, r, 1, 1, 1, 8, 8, 8);
  vsub(t1, s, v, r, 1, 1, 1, 8, 8, 8);
  vsub(u, p, v, r, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vadd(t0, t0, t3, r, 1, 1, 1, 8, 8, 8);
  vsub(t1, acc, t1, r, 1, 1, 1, 8, 8, 8);
  if (hasNext) {
    vmul(p, xB + xN, wT + wN, r, 1, 0, 1, 8, 32, 0);
    vmul(t2, xlB + xN, whT + wN, r, 1, 0, 1, 8, 32, 0);
  }
  pipe_barrier(PIPE_V);
  vadd(v, t1, u, r, 1, 1, 1, 8, 8, 8);
  if (hasNext) { vmul(t3, xlB + xN, wlT + wN, r, 1, 0, 1, 8, 32, 0); }
  pipe_barrier(PIPE_V);
  vadd(v, v, t0, r, 1, 1, 1, 8, 8, 8);
  if (hasNext) { vmul(t1, xhB + xN, wlT + wN, r, 1, 0, 1, 8, 32, 0); }
  pipe_barrier(PIPE_V);
  vadd(acc, s, v, r, 1, 1, 1, 8, 8, 8);
  if (hasNext) { vmul(t0, xhB + xN, whT + wN, r, 1, 0, 1, 8, 32, 0); }
  pipe_barrier(PIPE_V);
}

__aicore__ inline void DekkerGemmK32Sel(
    __ubuf__ float* acc, __ubuf__ float* xB, __ubuf__ float* xhB, __ubuf__ float* xlB,
    __ubuf__ float* wT, __ubuf__ float* whT, __ubuf__ float* wlT,
    __ubuf__ float* p, __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* t2,
    __ubuf__ float* t3, __ubuf__ float* s, __ubuf__ float* v, __ubuf__ float* u,
    int32_t rb, int32_t kc) {
  if (kc <= 0) { return; }
  uint8_t r = static_cast<uint8_t>(rb);
  vmul(p, xB, wT, r, 1, 0, 1, 8, 32, 0);
  vmul(t0, xhB, whT, r, 1, 0, 1, 8, 32, 0);
  vmul(t1, xhB, wlT, r, 1, 0, 1, 8, 32, 0);
  vmul(t2, xlB, whT, r, 1, 0, 1, 8, 32, 0);
  vmul(t3, xlB, wlT, r, 1, 0, 1, 8, 32, 0);
  pipe_barrier(PIPE_V);
  for (int32_t k = 0; k < kc; ++k) {
    DekkerGemmK32Iter(acc, xB, xhB, xlB, wT, whT, wlT, p, t0, t1, t2, t3, s, v, u, r, k, kc);
  }
}

__aicore__ inline float ScalarDekkerFma(float a, float b, float c) {
  if (a > 1.0e33f || a < -1.0e33f || b > 1.0e33f || b < -1.0e33f) {
    return c + a * b;
  }
  float p = a * b;
  volatile float sa = a * 4097.0f;
  volatile float ra = sa - a;
  float ah = sa - ra;
  float al = a - ah;
  volatile float sb = b * 4097.0f;
  volatile float rb = sb - b;
  float bh = sb - rb;
  float bl = b - bh;
  float err = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
  volatile float s = c + p;
  volatile float v = s - c;
  float es = (c - (s - v)) + (p - v) + err;
  return s + es;
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
