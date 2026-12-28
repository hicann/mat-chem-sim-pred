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

#include "memp_aiv_gemm_filter.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

__aicore__ inline void PackW16x16Halves(__ubuf__ float* wLo, __ubuf__ float* wHi, __ubuf__ float* W) {
  vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wLo), reinterpret_cast<__ubuf__ uint32_t*>(W), 2, 1, 2, 8, 16);
  vcopy(reinterpret_cast<__ubuf__ uint32_t*>(wHi), reinterpret_cast<__ubuf__ uint32_t*>(W + 8), 2, 1, 2, 8, 16);
  pipe_barrier(PIPE_V);
}

MESH_INLINE void Gemm16x16HalfColStep(
    __ubuf__ float* cDst, __ubuf__ float* bcast0, __ubuf__ float* wHalf,
    __ubuf__ float* p0, __ubuf__ float* p1, uint8_t rm, bool addToC) {
  vmul(p0, bcast0, wHalf, rm, 1, 1, 1, 8, 16, 0);
  vmul(p1, bcast0 + 64, wHalf + 64, rm, 1, 1, 1, 8, 16, 0);
  pipe_barrier(PIPE_V);
  vadd(p0, p0, p1, rm, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  SetLaneMask(32u);
  vadd(p1, p0, p0 + 32, rm, 1, 1, 1, 4, 8, 8);
  pipe_barrier(PIPE_V);
  SetLaneMask(16u);
  vadd(p0, p1, p1 + 16, rm, 1, 1, 1, 2, 4, 4);
  pipe_barrier(PIPE_V);
  SetLaneMask(8u);
  if (addToC) {
    vadd(p1, p0, p0 + 8, rm, 1, 1, 1, 1, 2, 2);
    pipe_barrier(PIPE_V);
    vadd(cDst, cDst, p1, rm, 1, 1, 1, 2, 2, 1);
  } else {
    vadd(cDst, p0, p0 + 8, rm, 1, 1, 1, 2, 2, 2);
  }
  SetFullMask();
  pipe_barrier(PIPE_V);
}

__aicore__ inline void Gemm16x16HalvesUb(
    __ubuf__ float* C, __ubuf__ float* A, __ubuf__ float* wLo, __ubuf__ float* wHi,
    __ubuf__ float* bcast0, __ubuf__ float* p0, __ubuf__ float* p1, int32_t M, bool addToC) {
  if (M <= 0) {
    return;
  }
  for (int32_t r0 = 0; r0 < M; r0 += 32) {
    int32_t mr = AivMin(M - r0, 32);
    uint8_t rm = static_cast<uint8_t>(mr);
    vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(bcast0),
          reinterpret_cast<__ubuf__ uint32_t*>(A + r0 * 16), 1, 8, static_cast<uint8_t>(mr * 2));
    pipe_barrier(PIPE_V);
    Gemm16x16HalfColStep(C + r0 * 16, bcast0, wLo, p0, p1, rm, addToC);
    Gemm16x16HalfColStep(C + r0 * 16 + 8, bcast0, wHi, p0, p1, rm, addToC);
  }
}

MESH_INLINE void TreeReduceScratchRows(__ubuf__ float* redTmp, int32_t rem, int32_t dep) {
  while (rem > 1) {
    int32_t h = rem >> 1;
    VecAddF32(redTmp, redTmp, redTmp + h * dep, static_cast<uint32_t>(h * dep));
    pipe_barrier(PIPE_V);
    if (rem & 1) {
      if (dep < 64) {
        SetLaneMask(static_cast<uint32_t>(dep));
      }
      vadd(redTmp, redTmp, redTmp + (rem - 1) * dep, 1, 1, 1, 1, 8, 8, 8);
      if (dep < 64) {
        SetFullMask();
      }
      pipe_barrier(PIPE_V);
    }
    rem = h;
  }
}

MESH_INLINE void TreeAddSingleRow(__ubuf__ float* dstRow, __ubuf__ float* srcRow, __ubuf__ float* redTmp, int32_t dep, bool doAbs) {
  if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  if (doAbs) {
    vabs(redTmp, srcRow, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadd(dstRow, dstRow, redTmp, 1, 1, 1, 1, 8, 8, 8);
  } else {
    vadd(dstRow, dstRow, srcRow, 1, 1, 1, 1, 8, 8, 8);
  }
  if (dep < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

__aicore__ inline void TreeAddRowsToPartUb(
    __ubuf__ float* dstRow, __ubuf__ float* srcRows, __ubuf__ float* redTmp,
    int32_t cnt, int32_t dep, bool doAbs) {
  if (cnt <= 0) {
    return;
  }
  if (cnt == 1) {
    TreeAddSingleRow(dstRow, srcRows, redTmp, dep, doAbs);
    return;
  }
  int32_t rem = cnt;
  if (doAbs) {
    VecAbsF32(redTmp, srcRows, static_cast<uint32_t>(cnt * dep));
    pipe_barrier(PIPE_V);
  } else {
    int32_t h = cnt >> 1;
    VecAddF32(redTmp, srcRows, srcRows + h * dep, static_cast<uint32_t>(h * dep));
    pipe_barrier(PIPE_V);
    if (cnt & 1) {
      TreeAddSingleRow(redTmp, srcRows + (cnt - 1) * dep, redTmp, dep, false);
    }
    rem = h;
  }
  TreeReduceScratchRows(redTmp, rem, dep);
  TreeAddSingleRow(dstRow, redTmp, redTmp, dep, false);
}

MESH_INLINE void AccumTileScatterValid(
    __ubuf__ float* partAggUb, __ubuf__ float* eo,
    const __ubuf__ int32_t* si, const __ubuf__ int32_t* di, int32_t cnt, int32_t N, int32_t dep) {
  if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  uint64_t seen = 0ULL;
  for (int32_t i = 0; i < cnt; ++i) {
    int32_t s = si[i];
    int32_t d = di[i];
    if ((s | d | (N - 1 - s) | (N - 1 - d)) >= 0) {
      uint64_t bit = 1ULL << static_cast<uint32_t>(d & 63);
      if (seen & bit) {
        pipe_barrier(PIPE_V);
        seen = 0ULL;
      }
      seen |= bit;
      vadd(partAggUb + d * dep, partAggUb + d * dep, eo + i * dep, 1, 1, 1, 1, 8, 8, 8);
    }
  }
  if (dep < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

__aicore__ inline void AccumTileToPartUb(
    __ubuf__ float* partAggUb, __ubuf__ float* redTmp,
    __ubuf__ float* eo, const __ubuf__ int32_t* si, const __ubuf__ int32_t* di,
    int32_t cnt, int32_t N, int32_t dep, bool allValid, bool sameD, int32_t firstD) {
  if (cnt <= 0) {
    return;
  }
  if (allValid && sameD && (firstD | (N - 1 - firstD)) >= 0) {
    TreeAddRowsToPartUb(partAggUb + firstD * dep, eo, redTmp, cnt, dep, false);
  } else {
    AccumTileScatterValid(partAggUb, eo, si, di, cnt, N, dep);
  }
}

struct UlpBinUb {
  __ubuf__ float* curSUb;
  __ubuf__ float* accQUb;
  __ubuf__ float* mAllUb;
  __ubuf__ float* halfP2;
  __ubuf__ float* absS;
  __ubuf__ float* eoBuf[2];
  __ubuf__ float* absEo;
  __ubuf__ float* dqAcc;
  __ubuf__ float* zero256;
  __ubuf__ int32_t* srcI[2];
  __ubuf__ int32_t* dstI[2];
  __ubuf__ uint8_t* cmpBit;
  __ubuf__ uint8_t* cmpBit2;
  __ubuf__ uint8_t* cmpBit3;
  __ubuf__ uint32_t* cmpPtr;
  __ubuf__ uint32_t* expMask;
  __ubuf__ uint32_t* sgnExpM;
  __ubuf__ uint32_t* bit22;
};

MESH_INLINE UlpBinUb MakeUlpBinUb() {
  UlpBinUb u{};
  u.curSUb = reinterpret_cast<__ubuf__ float*>(0x04000);
  u.accQUb = reinterpret_cast<__ubuf__ float*>(0x08000);
  u.mAllUb = reinterpret_cast<__ubuf__ float*>(0x0C000);
  u.halfP2 = reinterpret_cast<__ubuf__ float*>(0x10000);
  u.absS = reinterpret_cast<__ubuf__ float*>(0x14000);
  u.eoBuf[0] = reinterpret_cast<__ubuf__ float*>(0x18000);
  u.eoBuf[1] = reinterpret_cast<__ubuf__ float*>(0x1A000);
  u.absEo = reinterpret_cast<__ubuf__ float*>(0x1C000);
  u.dqAcc = reinterpret_cast<__ubuf__ float*>(0x1E000);
  u.zero256 = reinterpret_cast<__ubuf__ float*>(0x1F000);
  u.srcI[0] = reinterpret_cast<__ubuf__ int32_t*>(0x1F400);
  u.srcI[1] = reinterpret_cast<__ubuf__ int32_t*>(0x1F600);
  u.dstI[0] = reinterpret_cast<__ubuf__ int32_t*>(0x1F500);
  u.dstI[1] = reinterpret_cast<__ubuf__ int32_t*>(0x1F700);
  u.cmpBit = reinterpret_cast<__ubuf__ uint8_t*>(0x1F800);
  u.cmpBit2 = reinterpret_cast<__ubuf__ uint8_t*>(0x1FA00);
  u.cmpBit3 = reinterpret_cast<__ubuf__ uint8_t*>(0x1FC00);
  u.cmpPtr = reinterpret_cast<__ubuf__ uint32_t*>(0x1FE00);
  u.expMask = reinterpret_cast<__ubuf__ uint32_t*>(0x1FF00);
  u.sgnExpM = reinterpret_cast<__ubuf__ uint32_t*>(0x20000);
  u.bit22 = reinterpret_cast<__ubuf__ uint32_t*>(0x20100);
  return u;
}

MESH_INLINE void UlpBinBuildPrefix(
    const UlpBinUb& u, __gm__ float* wsPart, int32_t sliceF,
    int32_t prefixEnd, int32_t halfPartIdx0, int32_t ndep, uint8_t ndReps, uint16_t ndBlks) {
  if (prefixEnd > 0) {
    int32_t maxPre = AivMax(4096 / ndep, 1);
    for (int32_t p0 = 0; p0 < prefixEnd; p0 += maxPre) {
      int32_t pb = AivMin(prefixEnd - p0, maxPre);
      SyncVMte2();
      for (int32_t q = 0; q < pb; ++q) {
        copy_gm_to_ubuf(u.mAllUb + q * ndep, wsPart + static_cast<int64_t>(p0 + q) * sliceF, 0, 1, ndBlks, 0, 0);
      }
      SyncMte2V();
      for (int32_t q = 0; q < pb; ++q) {
        VecAddF32(u.curSUb, u.curSUb, u.mAllUb + q * ndep, static_cast<uint32_t>(ndep));
        pipe_barrier(PIPE_V);
      }
    }
  }
  if (halfPartIdx0 >= 0) {
    SyncVMte2();
    copy_gm_to_ubuf(u.mAllUb, wsPart + static_cast<int64_t>(halfPartIdx0) * sliceF, 0, 1, ndBlks, 0, 0);
    copy_gm_to_ubuf(u.halfP2, wsPart + static_cast<int64_t>(halfPartIdx0 + 1) * sliceF, 0, 1, ndBlks, 0, 0);
    SyncMte2V();
    VecAddF32(u.mAllUb, u.mAllUb, u.halfP2, static_cast<uint32_t>(ndep));
    pipe_barrier(PIPE_V);
    vmuls(u.mAllUb, u.mAllUb, 0.5f, ndReps, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    VecAddF32(u.curSUb, u.curSUb, u.mAllUb, static_cast<uint32_t>(ndep));
    pipe_barrier(PIPE_V);
  }
}

MESH_INLINE void UlpBinMaskAndMaxAbs(
    const UlpBinUb& u, __ubuf__ float* eo, __ubuf__ int32_t* si, __ubuf__ int32_t* di,
    int32_t mb, int32_t N, int32_t dep, uint8_t dBlk, bool allValid) {
  if (!allValid) {
    if (dep < 64) {
      SetLaneMask(static_cast<uint32_t>(dep));
    }
    for (int32_t i = 0; i < mb; ++i) {
      int32_t sq = si[i], dq = di[i];
      if ((sq | dq | (N - 1 - sq) | (N - 1 - dq)) < 0) {
        vector_dup(eo + i * dep, 0.0f, 1, 1, 1, 8, 0);
      }
    }
    if (dep < 64) {
      SetFullMask();
    }
    pipe_barrier(PIPE_V);
  }
  VecAbsF32(u.absEo, eo, static_cast<uint32_t>(mb * dep));
  pipe_barrier(PIPE_V);
  if (mb > 1) {
    if (dep < 64) {
      SetLaneMask(static_cast<uint32_t>(dep));
    }
    int32_t rem = mb;
    while (rem > 1) {
      int32_t h = rem >> 1;
      vmax(u.absEo, u.absEo, u.absEo + h * dep, static_cast<uint8_t>(h), 1, 1, 1, dBlk, dBlk, dBlk);
      pipe_barrier(PIPE_V);
      if (rem & 1) {
        vmax(u.absEo, u.absEo, u.absEo + (rem - 1) * dep, 1, 1, 1, 1, 8, 8, 8);
        pipe_barrier(PIPE_V);
      }
      rem = h;
    }
    if (dep < 64) {
      SetFullMask();
    }
  }
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
