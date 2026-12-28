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

#include "memp_aiv_smalln_fast1pass.h"
#include "memp_aiv_smalln_bin_run.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE void SmallNScanTileValid(
    const __ubuf__ int32_t* si, const __ubuf__ int32_t* di, int32_t myCnt, int32_t N,
    bool& allValid, bool& sameD, int32_t& firstD) {
  firstD = di[0];
  int32_t diffD = 0, badAny = 0, nm1 = N - 1, k = 0;
  for (; k + 3 < myCnt; k += 4) {
    int32_t s0 = si[k + 0], d0 = di[k + 0], s1 = si[k + 1], d1 = di[k + 1];
    int32_t s2 = si[k + 2], d2 = di[k + 2], s3 = si[k + 3], d3 = di[k + 3];
    diffD |= (d0 ^ firstD) | (d1 ^ firstD) | (d2 ^ firstD) | (d3 ^ firstD);
    badAny |= (s0 | d0 | (nm1 - s0) | (nm1 - d0)) | (s1 | d1 | (nm1 - s1) | (nm1 - d1)) |
              (s2 | d2 | (nm1 - s2) | (nm1 - d2)) | (s3 | d3 | (nm1 - s3) | (nm1 - d3));
  }
  for (; k < myCnt; ++k) {
    int32_t sq = si[k], dq = di[k];
    diffD |= (dq ^ firstD);
    badAny |= sq | dq | (nm1 - sq) | (nm1 - dq);
  }
  allValid = (badAny >= 0);
  sameD = allValid && (diffD == 0);
}

MESH_INLINE void SmallNCalcHalfSlice(int32_t mr, int32_t sub, int32_t& myOff, int32_t& myCnt) {
  int32_t half = (mr == 128) ? 64 : Align8((mr + 1) >> 1);
  if (half > mr) {
    half = mr;
  }
  myOff = (sub == 0) ? 0 : half;
  myCnt = (sub == 0) ? half : (mr - half);
}

MESH_INLINE void SmallNBuildPairUb(__ubuf__ float* pairUb, __ubuf__ float* pSrcUb, __ubuf__ float* pDstUb, int32_t N, int32_t dep) {
  if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  for (int32_t s = 0; s < N; ++s) {
    for (int32_t d = 0; d < N; ++d) {
      vadd(pairUb + (s * N + d) * dep, pSrcUb + s * dep, pDstUb + d * dep, 1, 1, 1, 1, 8, 8, 8);
    }
  }
  if (dep < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void SmallNApplyPairN2SameD(
    __ubuf__ float* pe, __ubuf__ float* pairUb,
    __ubuf__ uint32_t* m0, __ubuf__ uint32_t* m1, __ubuf__ float* t0, __ubuf__ float* t1,
    __ubuf__ int32_t* neg0, __ubuf__ int32_t* neg1, __ubuf__ int32_t* zeroI,
    const __ubuf__ int32_t* si, int32_t myCnt, int32_t dep, int32_t firstD) {
  uint8_t dBlk = static_cast<uint8_t>(dep >> 3);
  Build2MasksFast(m0, m1, neg0, neg1, zeroI, si, myCnt, dep);
  if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  vcopy(reinterpret_cast<__ubuf__ uint32_t*>(t0), reinterpret_cast<__ubuf__ uint32_t*>(pairUb + firstD * dep),
        static_cast<uint8_t>(myCnt), 1, 1, dBlk, 0);
  vcopy(reinterpret_cast<__ubuf__ uint32_t*>(t1), reinterpret_cast<__ubuf__ uint32_t*>(pairUb + (2 + firstD) * dep),
        static_cast<uint8_t>(myCnt), 1, 1, dBlk, 0);
  if (dep < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
  uint8_t reps = static_cast<uint8_t>(Align64(myCnt * dep) >> 6);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(t0), reinterpret_cast<__ubuf__ uint16_t*>(t0),
       reinterpret_cast<__ubuf__ uint16_t*>(m0), reps, 1, 1, 1, 8, 8, 8);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(t1), reinterpret_cast<__ubuf__ uint16_t*>(t1),
       reinterpret_cast<__ubuf__ uint16_t*>(m1), reps, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vor(reinterpret_cast<__ubuf__ uint16_t*>(t0), reinterpret_cast<__ubuf__ uint16_t*>(t0),
      reinterpret_cast<__ubuf__ uint16_t*>(t1), reps, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  VecAddF32(pe, pe, t0, static_cast<uint32_t>(myCnt * dep));
  pipe_barrier(PIPE_V);
}

MESH_INLINE void SmallNApplyPairGatherB(
    __ubuf__ float* pe, uint32_t pairAddr, __ubuf__ float* t0, __ubuf__ float* t1,
    __ubuf__ int32_t* si, __ubuf__ int32_t* di, int32_t myCnt, int32_t N, int32_t dep, bool convIdx) {
  __ubuf__ float* sf = t1;
  __ubuf__ float* df = t1 + 64;
  __ubuf__ int32_t* o0 = reinterpret_cast<__ubuf__ int32_t*>(t1 + 128);
  __ubuf__ int32_t* o1 = reinterpret_cast<__ubuf__ int32_t*>(t1 + 192);
  __ubuf__ int32_t* o2 = reinterpret_cast<__ubuf__ int32_t*>(t1 + 256);
  __ubuf__ int32_t* o3 = reinterpret_cast<__ubuf__ int32_t*>(t1 + 320);
  if (myCnt < 64) { SetLaneMask(static_cast<uint32_t>(myCnt)); }
  if (convIdx) {
    vconv_s322f32r(sf, si, 1, 1, 1, 8, 8);
    vconv_s322f32r(df, di, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  vmuls(sf, sf, static_cast<float>(N), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vadd(sf, sf, df, 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vmuls(sf, sf, static_cast<float>(dep << 2), 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vconv_f322s32z(o0, sf, 1, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vadds(o1, o0, 32, 1, 1, 1, 8, 8);
  if (dep == 32) {
    vadds(o2, o0, 64, 1, 1, 1, 8, 8);
    vadds(o3, o0, 96, 1, 1, 1, 8, 8);
  }
  if (myCnt < 64) { SetFullMask(); }
  pipe_barrier(PIPE_V);
  uint8_t gRep = static_cast<uint8_t>(myCnt >> 3);
  if (dep == 32) {
    vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(t0 + 0), reinterpret_cast<__ubuf__ uint32_t*>(o0), pairAddr, 32, 4, gRep);
    vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(t0 + 8), reinterpret_cast<__ubuf__ uint32_t*>(o1), pairAddr, 32, 4, gRep);
    vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(t0 + 16), reinterpret_cast<__ubuf__ uint32_t*>(o2), pairAddr, 32, 4, gRep);
    vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(t0 + 24), reinterpret_cast<__ubuf__ uint32_t*>(o3), pairAddr, 32, 4, gRep);
  } else {
    vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(t0 + 0), reinterpret_cast<__ubuf__ uint32_t*>(o0), pairAddr, 16, 2, gRep);
    vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(t0 + 8), reinterpret_cast<__ubuf__ uint32_t*>(o1), pairAddr, 16, 2, gRep);
  }
  pipe_barrier(PIPE_V);
  VecAddF32(pe, pe, t0, static_cast<uint32_t>(myCnt * dep));
  pipe_barrier(PIPE_V);
}

MESH_INLINE void SmallNAddSrcDstFallback(
    __ubuf__ float* pe, __ubuf__ float* pairUb, __ubuf__ float* pSrcUb, __ubuf__ float* pDstUb,
    __ubuf__ float* beUb, const __ubuf__ int32_t* si, const __ubuf__ int32_t* di,
    int32_t cnt, int32_t N, int32_t dep, bool usePair, bool allValid, bool& outAllValid) {
  int32_t nm1 = N - 1;
  outAllValid = allValid;
  if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  for (int32_t i = 0; i < cnt; ++i) {
    int32_t sq = si[i], dq = di[i];
    if (allValid || (sq | dq | (nm1 - sq) | (nm1 - dq)) >= 0) {
      if (usePair) {
        vadd(pe + i * dep, pe + i * dep, pairUb + (sq * N + dq) * dep, 1, 1, 1, 1, 8, 8, 8);
      } else {
        vadd(pe + i * dep, pe + i * dep, pSrcUb + sq * dep, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
        vadd(pe + i * dep, pe + i * dep, pDstUb + dq * dep, 1, 1, 1, 1, 8, 8, 8);
      }
    } else {
      outAllValid = false;
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(pe + i * dep), reinterpret_cast<__ubuf__ uint32_t*>(beUb), 1, 1, 1, 8, 8);
    }
  }
  if (dep < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void SmallNCheckTileIdxVec(
    __ubuf__ float* sf, __ubuf__ float* df, __ubuf__ float* statUb,
    __ubuf__ int32_t* si, __ubuf__ int32_t* di, int32_t cnt, float nm1F,
    bool& allValid, bool& sameD, int32_t& firstD) {
  if (cnt < 64) {
    SetLaneMask(static_cast<uint32_t>(cnt));
  }
  vconv_s322f32r(sf, si, 1, 1, 1, 8, 8);
  vconv_s322f32r(df, di, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vcmin(statUb, sf, 1, 1, 1, 8, Order_t::ONLY_VALUE);
  vcmax(statUb + 64, sf, 1, 1, 1, 8, Order_t::ONLY_VALUE);
  vcmin(statUb + 128, df, 1, 1, 1, 8, Order_t::ONLY_VALUE);
  vcmax(statUb + 192, df, 1, 1, 1, 8, Order_t::ONLY_VALUE);
  if (cnt < 64) {
    SetFullMask();
  }
  SyncVS();
  allValid = (statUb[0] >= 0.0f) && (statUb[64] <= nm1F) && (statUb[128] >= 0.0f) && (statUb[192] <= nm1F);
  sameD = allValid && (statUb[128] == statUb[192]);
  firstD = static_cast<int32_t>(statUb[128]);
}

MESH_INLINE void SmallNMaskSplitN2(
    __ubuf__ float* t0, __ubuf__ float* t1, __ubuf__ float* pe,
    __ubuf__ uint32_t* m0, __ubuf__ uint32_t* m1,
    __ubuf__ int32_t* neg0, __ubuf__ int32_t* neg1, __ubuf__ int32_t* zeroI,
    const __ubuf__ int32_t* di, int32_t cnt, int32_t dep) {
  Build2MasksFast(m0, m1, neg0, neg1, zeroI, di, cnt, dep);
  uint8_t reps = static_cast<uint8_t>(Align64(cnt * dep) >> 6);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(t0), reinterpret_cast<__ubuf__ uint16_t*>(pe),
       reinterpret_cast<__ubuf__ uint16_t*>(m0), reps, 1, 1, 1, 8, 8, 8);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(t1), reinterpret_cast<__ubuf__ uint16_t*>(pe),
       reinterpret_cast<__ubuf__ uint16_t*>(m1), reps, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
}

__aicore__ inline void FusedTreeAddN2Ub32(
    __ubuf__ float* partAgg, __ubuf__ float* t0, __ubuf__ float* t1, int32_t cnt) {
  int32_t rem = cnt;
  while (rem > 1) {
    int32_t h = rem >> 1;
    uint32_t nF = static_cast<uint32_t>(h << 5);
    VecAddF32(t0, t0, t0 + nF, nF);
    VecAddF32(t1, t1, t1 + nF, nF);
    pipe_barrier(PIPE_V);
    if (rem & 1) {
      uint32_t tail = static_cast<uint32_t>((rem - 1) << 5);
      VecAddF32(t0, t0, t0 + tail, 32u);
      VecAddF32(t1, t1, t1 + tail, 32u);
      pipe_barrier(PIPE_V);
    }
    rem = h;
  }
  VecAddF32(partAgg, partAgg, t0, 32u);
  VecAddF32(partAgg + 32, partAgg + 32, t1, 32u);
  pipe_barrier(PIPE_V);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
