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

#include "memp_aiv_tiny.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

struct Fast1PassUb {
  __ubuf__ float* aggUb;
  __ubuf__ float* preUb;
  __ubuf__ float* noUb;
  __ubuf__ float* wnUb;
  __ubuf__ float* aBcast;
  __ubuf__ float* acc1;
  __ubuf__ float* acc2;
  __ubuf__ float* acc3;
  __ubuf__ float* stageUb;
  __ubuf__ float* absNode;
  __ubuf__ float* absPreUb;
  __ubuf__ float* thrNeg;
  __ubuf__ float* thrPos;
  __ubuf__ float* absNoP1;
  __ubuf__ uint8_t* mGt;
  __ubuf__ uint8_t* mLt;
};

MESH_INLINE Fast1PassUb MakeFast1PassUb() {
  return Fast1PassUb{
      reinterpret_cast<__ubuf__ float*>(0x04000), reinterpret_cast<__ubuf__ float*>(0x05000),
      reinterpret_cast<__ubuf__ float*>(0x06000), reinterpret_cast<__ubuf__ float*>(0x07100),
      reinterpret_cast<__ubuf__ float*>(0x0F200), reinterpret_cast<__ubuf__ float*>(0x13200),
      reinterpret_cast<__ubuf__ float*>(0x14200), reinterpret_cast<__ubuf__ float*>(0x15200),
      reinterpret_cast<__ubuf__ float*>(0x16200), reinterpret_cast<__ubuf__ float*>(0x22200),
      reinterpret_cast<__ubuf__ float*>(0x22A00), reinterpret_cast<__ubuf__ float*>(0x23200),
      reinterpret_cast<__ubuf__ float*>(0x23A00), reinterpret_cast<__ubuf__ float*>(0x24200),
      reinterpret_cast<__ubuf__ uint8_t*>(0x24A00), reinterpret_cast<__ubuf__ uint8_t*>(0x24B00)};
}

MESH_INLINE void Fast1PassTreeSum(__ubuf__ float* stageUb, int32_t count, int32_t strideF) {
  int32_t rem = count;
  while (rem > 1) {
    int32_t h = rem >> 1;
    VecAddF32(stageUb, stageUb, stageUb + h * strideF, static_cast<uint32_t>(h * strideF));
    pipe_barrier(PIPE_V);
    if (rem & 1) {
      VecAddF32(stageUb, stageUb, stageUb + (rem - 1) * strideF, static_cast<uint32_t>(strideF));
      pipe_barrier(PIPE_V);
    }
    rem = h;
  }
}

MESH_INLINE void Fast1PassNodeGemm(
    const Fast1PassUb& u, __ubuf__ float* outUb, __ubuf__ float* xNode, __ubuf__ float* xAgg,
    int32_t rows, int32_t dn, int32_t de, int32_t dnp, int32_t dep, bool fast32) {
  if (fast32) {
    Gemm32x32KPacked(outUb, xNode, u.wnUb, u.stageUb, u.stageUb + 4096, rows, false);
    Gemm32x32KPacked(outUb, xAgg, u.wnUb + 1024, u.stageUb, u.stageUb + 4096, rows, true);
  } else {
    Vmla4AccGenUb(outUb, xNode, u.wnUb, u.aBcast, u.acc1, u.acc2, u.acc3, rows, dn, dnp, dnp, false);
    Vmla4AccGenUb(outUb, xAgg, u.wnUb + dn * dnp, u.aBcast, u.acc1, u.acc2, u.acc3, rows, de, dep, dnp, true);
  }
}

MESH_INLINE void Fast1PassCopyPartSlice(
    __ubuf__ float* stageUb, __gm__ float* wsPart, int32_t sliceF, int32_t p0, int32_t pb,
    int64_t offN0, int32_t rowF) {
  uint16_t rowBlks = static_cast<uint16_t>(rowF >> 3);
  if (sliceF == rowF) {
    copy_gm_to_ubuf(stageUb, wsPart + static_cast<int64_t>(p0) * sliceF + offN0,
                    0, 1, static_cast<uint16_t>(pb * rowBlks), 0, 0);
  } else {
    copy_gm_to_ubuf(stageUb, wsPart + static_cast<int64_t>(p0) * sliceF + offN0,
                    0, static_cast<uint16_t>(pb), rowBlks,
                    static_cast<uint16_t>((sliceF - rowF) >> 3), 0);
  }
}

MESH_INLINE void Fast1PassRunNoCert(
    const Fast1PassUb& u, __gm__ float* nodeOut, __gm__ float* wsPart, int32_t sliceF,
    __ubuf__ float* nodeUb, __ubuf__ float* bnUb,
    int32_t nAivs, int32_t n0, int32_t cn, int32_t dn, int32_t de, int32_t dnp, int32_t dep,
    int32_t residual, bool wnAligned) {
  int32_t cnDep = cn * dep;
  int64_t offN0 = static_cast<int64_t>(n0) * dep;
  int32_t maxP = AivMin(AivMax(12288 / cnDep, 1), nAivs);
  VecZeroF32(u.aggUb, static_cast<uint32_t>(cnDep));
  pipe_barrier(PIPE_V);
  for (int32_t p0 = 0; p0 < nAivs; p0 += maxP) {
    int32_t pb = AivMin(nAivs - p0, maxP);
    if (p0 > 0) {
      SyncVMte2();
    }
    Fast1PassCopyPartSlice(u.stageUb, wsPart, sliceF, p0, pb, offN0, cnDep);
    SyncMte2V();
    if (p0 == 0 && !wnAligned) {
      InitGatherPhaseTableUb(reinterpret_cast<__ubuf__ uint32_t*>(u.absNode));
      UnpackWeightsUb(u.wnUb, u.aBcast, reinterpret_cast<__ubuf__ uint32_t*>(u.absNode), dn + de, dn, dnp);
    }
    Fast1PassTreeSum(u.stageUb, pb, cnDep);
    VecAddF32(u.aggUb, u.aggUb, u.stageUb, static_cast<uint32_t>(cnDep));
    pipe_barrier(PIPE_V);
  }
  bool fast32 = (dn == 32 && de == 32 && cn <= 4);
  Fast1PassNodeGemm(u, u.preUb, nodeUb + n0 * dnp, u.aggUb, cn, dn, de, dnp, dep, fast32);
  VecAddBiasRowsF32(u.preUb, bnUb, cn, dnp);
  pipe_barrier(PIPE_V);
  VecReluF32(u.preUb, u.preUb, static_cast<uint32_t>(cn * dnp));
  pipe_barrier(PIPE_V);
  if (residual) {
    VecAddF32(u.preUb, u.preUb, nodeUb + n0 * dnp, static_cast<uint32_t>(cn * dnp));
    pipe_barrier(PIPE_V);
  }
  SyncVMte3();
  CopyUbToGm2DF32(nodeOut + static_cast<int64_t>(n0) * dn, u.preUb, cn, dn, dn);
  pipe_barrier(PIPE_ALL);
}

MESH_INLINE bool Fast1PassVerifyCert(
    const Fast1PassUb& u, __ubuf__ float* nodeUb,
    int32_t N, int32_t E, int32_t dn, int32_t de, int32_t dnp, int32_t dep, bool fast32) {
  int32_t ndnp64 = Align64(N * dnp);
  uint8_t outReps = static_cast<uint8_t>(ndnp64 >> 6);
  vabs(u.absNode, nodeUb, outReps, 1, 1, 8, 8);
  vabs(u.aggUb, u.aggUb, static_cast<uint8_t>(Align64(N * dep) >> 6), 1, 1, 8, 8);
  uint32_t wOff = 0u;
  uint32_t wReps = static_cast<uint32_t>(Align64((dn + de) * dnp)) >> 6;
  while (wReps > 0u) {
    uint32_t r = (wReps > 255u) ? 255u : wReps;
    vabs(u.wnUb + wOff, u.wnUb + wOff, static_cast<uint8_t>(r), 1, 1, 8, 8);
    wOff += r << 6;
    wReps -= r;
  }
  pipe_barrier(PIPE_V);
  Fast1PassNodeGemm(u, u.absPreUb, u.absNode, u.aggUb, N, dn, de, dnp, dep, fast32);
  float kMult = 1.6f * (FastSqrtF32(static_cast<float>(E)) * 0.01f);
  if (kMult < 1.6f) {
    kMult = 1.6f;
  }
  vmuls(u.thrNeg, u.absPreUb, -kMult * 2.0e-6f, outReps, 1, 1, 8, 8);
  vmuls(u.thrPos, u.absPreUb, kMult * 1.0e-2f, outReps, 1, 1, 8, 8);
  vabs(u.absNoP1, u.noUb, outReps, 1, 1, 8, 8);
  vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(u.mGt), 0u, 1, 1, 1, 8, 0);
  vector_dup(reinterpret_cast<__ubuf__ uint32_t*>(u.mLt), 0u, 1, 1, 1, 8, 0);
  pipe_barrier(PIPE_V);
  vadds(u.absNoP1, u.absNoP1, 1.0f, outReps, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vcmpv_gt(u.mGt, u.preUb, u.thrNeg, outReps, 1, 1, 1, 8, 8, 8);
  vcmpv_lt(u.mLt, u.absNoP1, u.thrPos, outReps, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.mGt), reinterpret_cast<__ubuf__ uint16_t*>(u.mGt),
       reinterpret_cast<__ubuf__ uint16_t*>(u.mLt), 1, 1, 1, 1, 8, 8, 8);
  SyncVS();
  int32_t outWords64 = (ndnp64 + 63) >> 6;
  __ubuf__ uint64_t* u64 = reinterpret_cast<__ubuf__ uint64_t*>(u.mGt);
  uint64_t anyUnsafe = 0ULL;
  for (int32_t w = 0; w < outWords64; ++w) {
    anyUnsafe |= u64[w];
  }
  return anyUnsafe == 0ULL;
}

MESH_INLINE bool Fast1PassRunWithCert(
    const Fast1PassUb& u, __gm__ float* nodeOut, __gm__ float* wsPart, int32_t sliceF,
    __ubuf__ float* nodeUb, __ubuf__ float* bnUb,
    int32_t nAivs, int32_t n0, int32_t cn, int32_t N, int32_t E,
    int32_t dn, int32_t de, int32_t dnp, int32_t dep, int32_t residual, bool wnAligned, bool writeAllN) {
  int32_t ndep = N * dep;
  int32_t ndnp = N * dnp;
  Fast1PassCopyPartSlice(u.stageUb, wsPart, sliceF, 0, nAivs, 0, ndep);
  SyncMte2V();
  if (!wnAligned) {
    InitGatherPhaseTableUb(reinterpret_cast<__ubuf__ uint32_t*>(u.absNode));
    UnpackWeightsUb(u.wnUb, u.aBcast, reinterpret_cast<__ubuf__ uint32_t*>(u.absNode), dn + de, dn, dnp);
  }
  Fast1PassTreeSum(u.stageUb, nAivs, ndep);
  VecCopyF32(u.aggUb, u.stageUb, static_cast<uint32_t>(ndep));
  pipe_barrier(PIPE_V);
  int32_t ndnp64 = Align64(ndnp);
  VecZeroF32(u.preUb, static_cast<uint32_t>(ndnp64));
  VecZeroF32(u.noUb, static_cast<uint32_t>(ndnp64));
  VecZeroF32(u.absPreUb, static_cast<uint32_t>(ndnp64));
  pipe_barrier(PIPE_V);
  bool fast32 = (dn == 32 && de == 32 && N <= 4);
  Fast1PassNodeGemm(u, u.preUb, nodeUb, u.aggUb, N, dn, de, dnp, dep, fast32);
  VecAddBiasRowsF32(u.preUb, bnUb, N, dnp);
  pipe_barrier(PIPE_V);
  VecReluF32(u.noUb, u.preUb, static_cast<uint32_t>(ndnp));
  pipe_barrier(PIPE_V);
  if (residual) {
    VecAddF32(u.noUb, u.noUb, nodeUb, static_cast<uint32_t>(ndnp));
    pipe_barrier(PIPE_V);
  }
  if (!Fast1PassVerifyCert(u, nodeUb, N, E, dn, de, dnp, dep, fast32)) {
    return false;
  }
  if (writeAllN) {
    SyncVMte3();
    CopyUbToGm2DF32(nodeOut, u.noUb, N, dn, dn);
    pipe_barrier(PIPE_ALL);
  } else if (cn > 0) {
    SyncVMte3();
    CopyUbToGm2DF32(nodeOut + static_cast<int64_t>(n0) * dn, u.noUb + n0 * dnp, cn, dn, dn);
    pipe_barrier(PIPE_ALL);
  }
  return true;
}

MESH_INLINE bool Fast1PassSizeOk(
    bool needPostCert, int32_t nAivs, int32_t N, int32_t E, int32_t ndep, int32_t ndnp) {
  if (needPostCert) {
    return (E <= 16384 && N <= 8 && ndep <= 512 && ndnp <= 512 && nAivs * ndep <= 12288);
  }
  return (ndep <= 1024 && ndnp <= 1024);
}

MESH_NOINLINE bool TryFast1PassSmallNNodeMlp(
    __gm__ float* nodeOut, const __gm__ float* Wn, __gm__ float* wsPart, int32_t sliceF,
    __ubuf__ float* nodeUb, __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t N, int32_t E,
    int32_t dn, int32_t de, int32_t dnp, int32_t dep, int32_t act, int32_t residual,
    bool writeAllN = false) {
  (void)tanhScr;
  InitVecMask();
  bool needPostCert = (E > 4096) || (E > 512 * N);
  if (act != 0 || dn > 64 || de > 64 || !Fast1PassSizeOk(needPostCert, nAivs, N, E, N * dep, N * dnp)) {
    return false;
  }
  int32_t n0 = 0, n1 = 0;
  PartitionRange(vid, N / nAivs, N % nAivs, n0, n1);
  int32_t cn = n1 - n0;
  if (!needPostCert && !writeAllN && cn <= 0) { return true; }
  Fast1PassUb u = MakeFast1PassUb();
  int32_t wnRows = dn + de;
  bool wnAligned = ((dn & 7) == 0);
  if (!wnAligned) {
    VecZeroF32(u.wnUb, static_cast<uint32_t>(Align64(wnRows * dnp)));
    pipe_barrier(PIPE_V);
  }
  SyncVMte2();
  CopyGmToUb1DF32(wnAligned ? u.wnUb : u.aBcast, Wn, wnRows * dn);
  if (!needPostCert) {
    Fast1PassRunNoCert(u, nodeOut, wsPart, sliceF, nodeUb, bnUb, nAivs, n0, cn, dn, de, dnp, dep, residual, wnAligned);
    return true;
  }
  return Fast1PassRunWithCert(u, nodeOut, wsPart, sliceF, nodeUb, bnUb, nAivs, n0, cn, N, E, dn, de, dnp, dep, residual, wnAligned, writeAllN);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
