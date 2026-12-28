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

#include "memp_aiv_smalln_bin_core.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE void UlpBinTreeSumEo(
    __ubuf__ float* eo, __ubuf__ float* mRow, __ubuf__ float* sRow, __ubuf__ float* qRow,
    int32_t mb, int32_t dep, uint8_t dBlk) {
  if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  vadd(eo, eo, mRow, static_cast<uint8_t>(mb), 1, 1, 1, dBlk, dBlk, 0);
  pipe_barrier(PIPE_V);
  vsub(eo, eo, mRow, static_cast<uint8_t>(mb), 1, 1, 1, dBlk, dBlk, 0);
  pipe_barrier(PIPE_V);
  int32_t rem = mb;
  while (rem > 1) {
    int32_t h = rem >> 1;
    vadd(eo, eo, eo + h * dep, static_cast<uint8_t>(h), 1, 1, 1, dBlk, dBlk, dBlk);
    pipe_barrier(PIPE_V);
    if (rem & 1) {
      vadd(eo, eo, eo + (rem - 1) * dep, 1, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
    rem = h;
  }
  vadd(sRow, sRow, eo, 1, 1, 1, 1, 8, 8, 8);
  vadd(qRow, qRow, eo, 1, 1, 1, 1, 8, 8, 8);
  if (dep < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void UlpBinQuantSameD(
    const UlpBinUb& u, __ubuf__ float* eo, int32_t firstD, int32_t mb,
    int32_t dep, uint8_t dBlk, int32_t ndep64, uint32_t cmpBitBase) {
  constexpr uint8_t VSEL_TT = static_cast<uint8_t>(AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE);
  __ubuf__ float* sRow = u.curSUb + firstD * dep;
  __ubuf__ float* qRow = u.accQUb + firstD * dep;
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.halfP2), reinterpret_cast<__ubuf__ uint16_t*>(sRow),
       reinterpret_cast<__ubuf__ uint16_t*>(u.expMask), 1, 1, 1, 1, 8, 8, 0);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.mAllUb), reinterpret_cast<__ubuf__ uint16_t*>(sRow),
       reinterpret_cast<__ubuf__ uint16_t*>(u.sgnExpM), 1, 1, 1, 1, 8, 8, 0);
  vabs(u.absS, sRow, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(u.halfP2, u.halfP2, 0.5f, 1, 1, 1, 8, 8);
  vor(reinterpret_cast<__ubuf__ uint16_t*>(u.mAllUb), reinterpret_cast<__ubuf__ uint16_t*>(u.mAllUb),
      reinterpret_cast<__ubuf__ uint16_t*>(u.bit22), 1, 1, 1, 1, 8, 8, 0);
  vcmpvs_gt(u.cmpBit, u.absS, 1.0e-30f, 1, 1, 1, 8, 8);
  vcmpvs_lt(u.cmpBit3, u.absS, 1.0e37f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vcmpv_lt(u.cmpBit2, u.absEo, u.halfP2, 1, 1, 1, 1, 8, 8, 8);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit), reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit),
       reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit3), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit), reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit),
       reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit2), 1, 1, 1, 1, 8, 8, 8);
  if (ndep64 > 256) {
    vector_dup(u.cmpPtr, cmpBitBase, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    set_cmpmask(u.cmpPtr);
  }
  pipe_barrier(PIPE_V);
  vsel(u.mAllUb, u.mAllUb, u.zero256, 1, 1, 1, 1, 8, 8, 8, VSEL_TT);
  pipe_barrier(PIPE_V);
  UlpBinTreeSumEo(eo, u.mAllUb, sRow, qRow, mb, dep, dBlk);
}

MESH_INLINE void UlpBinSelectMAll(
    const UlpBinUb& u, int32_t ndep64, uint8_t ndReps, uint32_t cmpBitBase) {
  constexpr uint8_t VSEL_TT = static_cast<uint8_t>(AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE);
  if (ndep64 <= 256) {
    vsel(u.mAllUb, u.mAllUb, u.zero256, ndReps, 1, 1, 1, 8, 8, 8, VSEL_TT);
    pipe_barrier(PIPE_V);
    return;
  }
  for (int32_t off = 0; off < ndep64; off += 256) {
    uint8_t r = static_cast<uint8_t>(AivMin(ndep64 - off, 256) >> 6);
    vector_dup(u.cmpPtr, cmpBitBase + static_cast<uint32_t>(off >> 3), 1, 1, 1, 8, 0); pipe_barrier(PIPE_V);
    set_cmpmask(u.cmpPtr); pipe_barrier(PIPE_V);
    vsel(u.mAllUb + off, u.mAllUb + off, u.zero256, r, 1, 1, 1, 8, 8, 8, VSEL_TT); pipe_barrier(PIPE_V);
  }
}

MESH_INLINE void UlpBinBuildMAll(
    const UlpBinUb& u, int32_t N, int32_t dep, uint8_t dBlk,
    int32_t ndep64, uint8_t ndReps, uint8_t cmpU16Reps, uint32_t cmpBitBase) {
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.halfP2), reinterpret_cast<__ubuf__ uint16_t*>(u.curSUb),
       reinterpret_cast<__ubuf__ uint16_t*>(u.expMask), ndReps, 1, 1, 1, 8, 8, 0);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.mAllUb), reinterpret_cast<__ubuf__ uint16_t*>(u.curSUb),
       reinterpret_cast<__ubuf__ uint16_t*>(u.sgnExpM), ndReps, 1, 1, 1, 8, 8, 0);
  vabs(u.absS, u.curSUb, ndReps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vmuls(u.halfP2, u.halfP2, 0.5f, ndReps, 1, 1, 8, 8);
  vor(reinterpret_cast<__ubuf__ uint16_t*>(u.mAllUb), reinterpret_cast<__ubuf__ uint16_t*>(u.mAllUb),
      reinterpret_cast<__ubuf__ uint16_t*>(u.bit22), ndReps, 1, 1, 1, 8, 8, 0);
  vcmpvs_gt(u.cmpBit, u.absS, 1.0e-30f, ndReps, 1, 1, 8, 8);
  vcmpvs_lt(u.cmpBit3, u.absS, 1.0e37f, ndReps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  if (dep < 64) { SetLaneMask(static_cast<uint32_t>(dep)); }
  vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.absS), reinterpret_cast<__ubuf__ uint32_t*>(u.absEo),
        static_cast<uint8_t>(N), 1, 1, dBlk, 0);
  if (dep < 64) { SetFullMask(); }
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit), reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit),
       reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit3), cmpU16Reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vcmpv_lt(u.cmpBit2, u.absS, u.halfP2, ndReps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit), reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit),
       reinterpret_cast<__ubuf__ uint16_t*>(u.cmpBit2), cmpU16Reps, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  UlpBinSelectMAll(u, ndep64, ndReps, cmpBitBase);
}

MESH_INLINE void UlpBinQuantAndAccumN4(
    const UlpBinUb& u, __ubuf__ float* eo, __ubuf__ int32_t* si, __ubuf__ int32_t* di,
    int32_t mb, int32_t N, int32_t dep, bool allValid) {
  if (dep < 64) {
    SetFullMask();
  }
  VecZeroF32(u.dqAcc, static_cast<uint32_t>(4 * N * dep));
  pipe_barrier(PIPE_V);
  if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  int32_t slotCnt[4] = {0, 0, 0, 0};
  uint32_t seen4 = 0u;
  for (int32_t i = 0; i < mb; ++i) {
    int32_t sq = si[i], dq = di[i];
    if (allValid || ((sq | dq | (N - 1 - sq) | (N - 1 - dq)) >= 0)) {
      int32_t idx = (dq << 2) + (slotCnt[dq] & 3);
      ++slotCnt[dq];
      uint32_t bit = 1u << static_cast<uint32_t>(idx);
      if (seen4 & bit) {
        pipe_barrier(PIPE_V);
        seen4 = 0u;
      }
      seen4 |= bit;
      vadd(u.dqAcc + idx * dep, u.dqAcc + idx * dep, eo + i * dep, 1, 1, 1, 1, 8, 8, 8);
    }
  }
  pipe_barrier(PIPE_V);
  for (int32_t d = 0; d < N; ++d) {
    int32_t base = (d << 2) * dep;
    vadd(u.dqAcc + base, u.dqAcc + base, u.dqAcc + base + 2 * dep, 1, 1, 1, 1, 8, 8, 8);
    vadd(u.dqAcc + base + dep, u.dqAcc + base + dep, u.dqAcc + base + 3 * dep, 1, 1, 1, 1, 8, 8, 8);
  }
  pipe_barrier(PIPE_V);
  for (int32_t d = 0; d < N; ++d) {
    int32_t base = (d << 2) * dep;
    vadd(u.dqAcc + base, u.dqAcc + base, u.dqAcc + base + dep, 1, 1, 1, 1, 8, 8, 8);
  }
  pipe_barrier(PIPE_V);
  for (int32_t d = 0; d < N; ++d) {
    int32_t base = (d << 2) * dep;
    vadd(u.curSUb + d * dep, u.curSUb + d * dep, u.dqAcc + base, 1, 1, 1, 1, 8, 8, 8);
    vadd(u.accQUb + d * dep, u.accQUb + d * dep, u.dqAcc + base, 1, 1, 1, 1, 8, 8, 8);
  }
}

MESH_INLINE void UlpBinAccumBloom(
    const UlpBinUb& u, __ubuf__ float* eo, __ubuf__ int32_t* si, __ubuf__ int32_t* di,
    int32_t mb, int32_t N, int32_t dep, bool allValid) {
  uint64_t seen = 0ULL;
  for (int32_t i = 0; i < mb; ++i) {
    int32_t sq = si[i], dq = di[i];
    if (allValid || ((sq | dq | (N - 1 - sq) | (N - 1 - dq)) >= 0)) {
      uint64_t bit = 1ULL << static_cast<uint32_t>(dq & 63);
      if (seen & bit) {
        pipe_barrier(PIPE_V);
        seen = 0ULL;
      }
      seen |= bit;
      vadd(u.curSUb + dq * dep, u.curSUb + dq * dep, eo + i * dep, 1, 1, 1, 1, 8, 8, 8);
      vadd(u.accQUb + dq * dep, u.accQUb + dq * dep, eo + i * dep, 1, 1, 1, 1, 8, 8, 8);
    }
  }
}

MESH_INLINE void UlpBinQuantGeneral(
    const UlpBinUb& u, __ubuf__ float* eo, __ubuf__ int32_t* si, __ubuf__ int32_t* di,
    int32_t mb, int32_t N, int32_t dep, uint8_t dBlk,
    int32_t ndep64, uint8_t ndReps, uint8_t cmpU16Reps, uint32_t cmpBitBase, bool allValid) {
  UlpBinBuildMAll(u, N, dep, dBlk, ndep64, ndReps, cmpU16Reps, cmpBitBase);
  if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  for (int32_t i = 0; i < mb; ++i) {
    int32_t sq = si[i], dq = di[i];
    if (allValid || ((sq | dq | (N - 1 - sq) | (N - 1 - dq)) >= 0)) {
      vadd(eo + i * dep, eo + i * dep, u.mAllUb + dq * dep, 1, 1, 1, 1, 8, 8, 8);
    }
  }
  pipe_barrier(PIPE_V);
  for (int32_t i = 0; i < mb; ++i) {
    int32_t sq = si[i], dq = di[i];
    if (allValid || ((sq | dq | (N - 1 - sq) | (N - 1 - dq)) >= 0)) {
      vsub(eo + i * dep, eo + i * dep, u.mAllUb + dq * dep, 1, 1, 1, 1, 8, 8, 8);
    }
  }
  pipe_barrier(PIPE_V);
  if (N <= 4) {
    UlpBinQuantAndAccumN4(u, eo, si, di, mb, N, dep, allValid);
  } else {
    UlpBinAccumBloom(u, eo, si, di, mb, N, dep, allValid);
  }
  if (dep < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void UlpBinMergeWsPart2(
    __ubuf__ float* aggUb, __ubuf__ float* aBcast, __gm__ float* wsPart2,
    int32_t sliceF, int32_t nAivs, int32_t n0, int32_t cnDep, int32_t dep) {
  int32_t maxSlices = AivMax(4096 / cnDep, 1);
  uint16_t rowBlks = static_cast<uint16_t>(cnDep >> 3);
  int64_t offN0 = static_cast<int64_t>(n0) * dep;
  for (int32_t p0 = 0; p0 < nAivs; p0 += maxSlices) {
    int32_t pb = AivMin(nAivs - p0, maxSlices);
    if (p0 > 0) {
      SyncVMte2();
    }
    for (int32_t q = 0; q < pb; ++q) {
      copy_gm_to_ubuf(aBcast + q * cnDep, wsPart2 + static_cast<int64_t>(p0 + q) * sliceF + offN0, 0, 1, rowBlks, 0, 0);
    }
    SyncMte2V();
    for (int32_t q = 0; q < pb; ++q) {
      VecAddF32(aggUb, aggUb, aBcast + q * cnDep, static_cast<uint32_t>(cnDep));
      pipe_barrier(PIPE_V);
    }
  }
}

MESH_INLINE void UlpBinRunPhase2BNodeMlp(
    __gm__ float* nodeOut, const __gm__ float* Wn, __gm__ float* wsPart2, int32_t sliceF,
    __ubuf__ float* nodeUb, __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t N, int32_t dn, int32_t de, int32_t dnp, int32_t dep,
    int32_t act, int32_t residual) {
  int32_t n0 = 0, n1 = 0;
  PartitionRange(vid, N / nAivs, N % nAivs, n0, n1);
  int32_t cn = n1 - n0;
  if (cn <= 0) {
    return;
  }
  __ubuf__ float* aggUb = reinterpret_cast<__ubuf__ float*>(0x04000);
  __ubuf__ float* outUb = reinterpret_cast<__ubuf__ float*>(0x08000);
  __ubuf__ float* wnUb = reinterpret_cast<__ubuf__ float*>(0x0C100);
  __ubuf__ float* aBcast = reinterpret_cast<__ubuf__ float*>(0x14200);
  __ubuf__ float* pScr = reinterpret_cast<__ubuf__ float*>(0x18200);
  VecZeroF32(aggUb, static_cast<uint32_t>(cn * dep));
  if ((dn & 7) != 0) {
    VecZeroF32(wnUb, static_cast<uint32_t>((dn + de) * dnp));
  }
  pipe_barrier(PIPE_V);
  SyncVMte2();
  CopyGmToUb2DF32(wnUb, Wn, dn + de, dn, dn);
  UlpBinMergeWsPart2(aggUb, aBcast, wsPart2, sliceF, nAivs, n0, cn * dep, dep);
  if (dn == 16 && de == 16) {
    PackW16x16Halves(wnUb + 512, wnUb + 640, wnUb);
    Gemm16x16HalvesUb(outUb, nodeUb + n0 * 16, wnUb + 512, wnUb + 640, aBcast, pScr, pScr + 2048, cn, false);
    PackW16x16Halves(wnUb + 512, wnUb + 640, wnUb + 256);
    Gemm16x16HalvesUb(outUb, aggUb, wnUb + 512, wnUb + 640, aBcast, pScr, pScr + 2048, cn, true);
  } else {
    GemmKRepUb(outUb, nodeUb + n0 * dnp, wnUb, aBcast, pScr, cn, dn, dnp, dnp, false);
    GemmKRepUb(outUb, aggUb, wnUb + dn * dnp, aBcast, pScr, cn, de, dep, dnp, true);
  }
  VecAddBiasRowsF32(outUb, bnUb, cn, dnp);
  pipe_barrier(PIPE_V);
  VecActivateF32(outUb, outUb, tanhScr, static_cast<uint32_t>(cn * dnp), act);
  pipe_barrier(PIPE_V);
  if (residual) {
    VecAddF32(outUb, outUb, nodeUb + n0 * dnp, static_cast<uint32_t>(cn * dnp));
    pipe_barrier(PIPE_V);
  }
  SyncVMte3();
  CopyUbToGm2DF32(nodeOut + static_cast<int64_t>(n0) * dn, outUb, cn, dn, dn);
  pipe_barrier(PIPE_ALL);
}

MESH_INLINE void UlpBinPrefetchMb(
    const UlpBinUb& u, const __gm__ int32_t* ei, const __gm__ float* edgeOut,
    int32_t rN, int32_t mbN, int32_t E, int32_t de, int32_t nsl, bool waitPrev) {
  if (waitPrev) {
    wait_flag(PIPE_V, PIPE_MTE2, AivEv01(nsl));
    wait_flag(PIPE_S, PIPE_MTE2, AivEv01(nsl));
  }
  CopyGmToUb2DF32(u.eoBuf[nsl], edgeOut + static_cast<int64_t>(rN) * de, mbN, de, de);
  CopyGmToUb1DI32(u.srcI[nsl], ei + rN, mbN);
  CopyGmToUb1DI32(u.dstI[nsl], ei + E + rN, mbN);
  set_flag(PIPE_MTE2, PIPE_V, AivEv01(nsl));
  set_flag(PIPE_MTE2, PIPE_S, AivEv01(nsl));
}

MESH_INLINE void UlpBinRunPhase2ALoop(
    const UlpBinUb& u, const __gm__ int32_t* ei, const __gm__ float* edgeOut,
    int32_t myE0, int32_t myE1, int32_t N, int32_t E, int32_t de, int32_t dep,
    int32_t ndep64, uint8_t ndReps, uint8_t dBlk, uint8_t cmpU16Reps, uint32_t cmpBitBase) {
  int32_t myLen = (myE1 > myE0) ? (myE1 - myE0) : 0;
  int32_t numMb = (myLen + 31) >> 5;
  if (numMb <= 0) {
    return;
  }
  SyncVMte2();
  UlpBinPrefetchMb(u, ei, edgeOut, myE0, AivMin(myLen, 32), E, de, 0, false);
  for (int32_t b = 0; b < numMb; ++b) {
    int32_t sl = b & 1;
    int32_t r0 = myE0 + (b << 5);
    int32_t mb = AivMin(myE1 - r0, 32);
    if (b + 1 < numMb) {
      int32_t rN = myE0 + ((b + 1) << 5);
      UlpBinPrefetchMb(u, ei, edgeOut, rN, AivMin(myE1 - rN, 32), E, de, sl ^ 1, b >= 1);
    }
    wait_flag(PIPE_MTE2, PIPE_V, AivEv01(sl));
    wait_flag(PIPE_MTE2, PIPE_S, AivEv01(sl));
    int32_t firstD = u.dstI[sl][0];
    int32_t diffD = 0, badAny = 0;
    for (int32_t i = 0; i < mb; ++i) {
      int32_t sq = u.srcI[sl][i], dq = u.dstI[sl][i];
      diffD |= (dq ^ firstD);
      badAny |= sq | dq | (N - 1 - sq) | (N - 1 - dq);
    }
    bool allValid = (badAny >= 0);
    UlpBinMaskAndMaxAbs(u, u.eoBuf[sl], u.srcI[sl], u.dstI[sl], mb, N, dep, dBlk, allValid);
    if (allValid && diffD == 0) {
      UlpBinQuantSameD(u, u.eoBuf[sl], firstD, mb, dep, dBlk, ndep64, cmpBitBase);
    } else {
      UlpBinQuantGeneral(u, u.eoBuf[sl], u.srcI[sl], u.dstI[sl], mb, N, dep, dBlk, ndep64, ndReps, cmpU16Reps, cmpBitBase, allValid);
    }
    set_flag(PIPE_V, PIPE_MTE2, AivEv01(sl));
    set_flag(PIPE_S, PIPE_MTE2, AivEv01(sl));
  }
  int32_t drain = AivMin(numMb, 2);
  for (int32_t d = 0; d < drain; ++d) {
    int32_t sl = (numMb - drain + d) & 1;
    wait_flag(PIPE_V, PIPE_MTE2, AivEv01(sl));
    wait_flag(PIPE_S, PIPE_MTE2, AivEv01(sl));
  }
}

MESH_NOINLINE void SmallNUlpBinnedReduceAndNodeMlp(
    __gm__ float* nodeOut, const __gm__ int32_t* ei, const __gm__ float* edgeOut, const __gm__ float* Wn,
    __gm__ float* wsPart, __gm__ float* wsPart2, int32_t sliceF,
    __ubuf__ float* nodeUb, __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t myE0, int32_t myE1,
    int32_t prefixEnd, int32_t halfPartIdx0,
    int32_t N, int32_t E, int32_t dn, int32_t de, int32_t dnp, int32_t dep,
    int32_t act, int32_t residual) {
  InitVecMask();
  UlpBinUb u = MakeUlpBinUb();
  int32_t ndep = N * dep;
  int32_t ndep64 = Align64(ndep);
  uint8_t ndReps = static_cast<uint8_t>(ndep64 >> 6);
  uint8_t dBlk = static_cast<uint8_t>(dep >> 3);
  uint16_t ndBlks = static_cast<uint16_t>(ndep >> 3);
  uint8_t cmpU16Reps = (ndReps <= 32) ? 1 : 2;
  uint32_t cmpBitBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(u.cmpBit));
  VecZeroF32(u.curSUb, static_cast<uint32_t>(ndep64));
  VecZeroF32(u.accQUb, static_cast<uint32_t>(ndep64));
  vector_dup(u.zero256, 0.0f, 4, 1, 1, 8, 0);
  vector_dup(u.cmpPtr, cmpBitBase, 1, 1, 1, 8, 0);
  vector_dup(u.expMask, 0x7F800000u, 1, 1, 1, 8, 0);
  vector_dup(u.sgnExpM, 0xFF800000u, 1, 1, 1, 8, 0);
  vector_dup(u.bit22, 0x00400000u, 1, 1, 1, 8, 0);
  if (de != dep) {
    VecZeroF32(u.eoBuf[0], static_cast<uint32_t>(32 * dep));
    VecZeroF32(u.eoBuf[1], static_cast<uint32_t>(32 * dep));
  }
  pipe_barrier(PIPE_V);
  set_cmpmask(u.cmpPtr);
  pipe_barrier(PIPE_V);
  UlpBinBuildPrefix(u, wsPart, sliceF, prefixEnd, halfPartIdx0, ndep, ndReps, ndBlks);
  UlpBinRunPhase2ALoop(u, ei, edgeOut, myE0, myE1, N, E, de, dep, ndep64, ndReps, dBlk, cmpU16Reps, cmpBitBase);
  SyncVMte3();
  copy_ubuf_to_gm(wsPart2 + static_cast<int64_t>(vid) * sliceF, u.accQUb, 0, 1, ndBlks, 0, 0);
  pipe_barrier(PIPE_ALL);
  if (nAivs > 1) {
    AscendC::SyncAll<true>();
    InitVecMask();
  }
  UlpBinRunPhase2BNodeMlp(nodeOut, Wn, wsPart2, sliceF, nodeUb, bnUb, tanhScr, vid, nAivs, N, dn, de, dnp, dep, act, residual);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
