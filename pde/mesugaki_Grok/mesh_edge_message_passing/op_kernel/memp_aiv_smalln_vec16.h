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

#include "memp_aiv_smalln_shared.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

struct SmallNVec16Ub {
  __ubuf__ float* nodeUb;
  __ubuf__ float* pSrcUb;
  __ubuf__ float* pDstUb;
  __ubuf__ float* partAggUb;
  __ubuf__ float* weUb;
  __ubuf__ float* wnUb;
  __ubuf__ float* wLo;
  __ubuf__ float* wHi;
  __ubuf__ float* wAttLo;
  __ubuf__ float* wAttHi;
  __ubuf__ float* eaUb;
  __ubuf__ float* eoUb;
  __ubuf__ float* tmpSrcUb;
  __ubuf__ float* aBcast;
  __ubuf__ float* pScr;
  __ubuf__ float* tanhScr;
  __ubuf__ int32_t* sIdx;
  __ubuf__ int32_t* dIdx;
  __ubuf__ float* beUb;
  __ubuf__ float* bnUb;
  __ubuf__ uint32_t* sOff0;
  __ubuf__ uint32_t* sOff1;
  __ubuf__ uint32_t* dOff0;
  __ubuf__ uint32_t* dOff1;
  __ubuf__ float* sfUb;
  __ubuf__ float* dfUb;
  __ubuf__ float* statUb;
  __ubuf__ float* stageUb;
};

MESH_INLINE SmallNVec16Ub MakeSmallNVec16Ub() {
  SmallNVec16Ub u{};
  u.nodeUb = reinterpret_cast<__ubuf__ float*>(0x00000);
  u.pSrcUb = reinterpret_cast<__ubuf__ float*>(0x01000);
  u.pDstUb = reinterpret_cast<__ubuf__ float*>(0x02000);
  u.partAggUb = reinterpret_cast<__ubuf__ float*>(0x03000);
  u.weUb = reinterpret_cast<__ubuf__ float*>(0x04100);
  u.wnUb = reinterpret_cast<__ubuf__ float*>(0x05100);
  u.wLo = reinterpret_cast<__ubuf__ float*>(0x06100);
  u.wHi = reinterpret_cast<__ubuf__ float*>(0x06300);
  u.wAttLo = reinterpret_cast<__ubuf__ float*>(0x06500);
  u.wAttHi = reinterpret_cast<__ubuf__ float*>(0x06700);
  u.eaUb = reinterpret_cast<__ubuf__ float*>(0x07000);
  u.eoUb = reinterpret_cast<__ubuf__ float*>(0x08000);
  u.tmpSrcUb = reinterpret_cast<__ubuf__ float*>(0x09000);
  u.aBcast = reinterpret_cast<__ubuf__ float*>(0x0A000);
  u.pScr = reinterpret_cast<__ubuf__ float*>(0x0E000);
  u.tanhScr = reinterpret_cast<__ubuf__ float*>(0x12000);
  u.sIdx = reinterpret_cast<__ubuf__ int32_t*>(0x15000);
  u.dIdx = reinterpret_cast<__ubuf__ int32_t*>(0x15100);
  u.beUb = reinterpret_cast<__ubuf__ float*>(0x15200);
  u.bnUb = reinterpret_cast<__ubuf__ float*>(0x15300);
  u.sOff0 = reinterpret_cast<__ubuf__ uint32_t*>(0x15400);
  u.sOff1 = reinterpret_cast<__ubuf__ uint32_t*>(0x15500);
  u.dOff0 = reinterpret_cast<__ubuf__ uint32_t*>(0x15600);
  u.dOff1 = reinterpret_cast<__ubuf__ uint32_t*>(0x15700);
  u.sfUb = reinterpret_cast<__ubuf__ float*>(0x15800);
  u.dfUb = reinterpret_cast<__ubuf__ float*>(0x15900);
  u.statUb = reinterpret_cast<__ubuf__ float*>(0x15A00);
  u.stageUb = reinterpret_cast<__ubuf__ float*>(0x18000);
  return u;
}

MESH_INLINE void SmallNVec16AddSameD(
    const SmallNVec16Ub& u, uint32_t pSrcAddr, int32_t cnt, int32_t firstD) {
  if ((cnt & 7) == 0) {
    uint8_t gRep = static_cast<uint8_t>(cnt >> 3);
    if (cnt < 64) {
      SetLaneMask(static_cast<uint32_t>(cnt));
    }
    vconv_s322f32r(u.sfUb, u.sIdx, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vmuls(u.sfUb, u.sfUb, 64.0f, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vconv_f322s32z(reinterpret_cast<__ubuf__ int32_t*>(u.sOff0), u.sfUb, 1, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    vadds(reinterpret_cast<__ubuf__ int32_t*>(u.sOff1), reinterpret_cast<__ubuf__ int32_t*>(u.sOff0), 32, 1, 1, 1, 8, 8);
    if (cnt < 64) {
      SetFullMask();
    }
    pipe_barrier(PIPE_V);
    vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(u.tmpSrcUb), u.sOff0, pSrcAddr, 16, 2, gRep);
    vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(u.tmpSrcUb + 8), u.sOff1, pSrcAddr, 16, 2, gRep);
    pipe_barrier(PIPE_V);
  } else {
    SetLaneMask(16u);
    for (int32_t i = 0; i < cnt; ++i) {
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.tmpSrcUb + (i << 4)),
            reinterpret_cast<__ubuf__ uint32_t*>(u.pSrcUb + (u.sIdx[i] << 4)), 1, 1, 1, 8, 8);
    }
    SetFullMask();
    pipe_barrier(PIPE_V);
  }
  VecAddF32(u.eoUb, u.eoUb, u.tmpSrcUb, static_cast<uint32_t>(cnt << 4));
  pipe_barrier(PIPE_V);
  SetLaneMask(16u);
  vadd(u.eoUb, u.eoUb, u.pDstUb + (firstD << 4), static_cast<uint8_t>(cnt), 1, 1, 1, 2, 2, 0);
  SetFullMask();
  pipe_barrier(PIPE_V);
}

MESH_INLINE void SmallNVec16AddGatherB(
    const SmallNVec16Ub& u, uint32_t pSrcAddr, uint32_t pDstAddr, int32_t cnt) {
  uint8_t gRep = static_cast<uint8_t>(cnt >> 3);
  if (cnt < 64) {
    SetLaneMask(static_cast<uint32_t>(cnt));
  }
  vconv_s322f32r(u.sfUb, u.sIdx, 1, 1, 1, 8, 8);
  vconv_s322f32r(u.dfUb, u.dIdx, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmuls(u.sfUb, u.sfUb, 64.0f, 1, 1, 1, 8, 8);
  vmuls(u.dfUb, u.dfUb, 64.0f, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vconv_f322s32z(reinterpret_cast<__ubuf__ int32_t*>(u.sOff0), u.sfUb, 1, 1, 1, 8, 8);
  vconv_f322s32z(reinterpret_cast<__ubuf__ int32_t*>(u.dOff0), u.dfUb, 1, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(reinterpret_cast<__ubuf__ int32_t*>(u.sOff1), reinterpret_cast<__ubuf__ int32_t*>(u.sOff0), 32, 1, 1, 1, 8, 8);
  vadds(reinterpret_cast<__ubuf__ int32_t*>(u.dOff1), reinterpret_cast<__ubuf__ int32_t*>(u.dOff0), 32, 1, 1, 1, 8, 8);
  if (cnt < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
  vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(u.tmpSrcUb), u.sOff0, pSrcAddr, 16, 2, gRep);
  vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(u.tmpSrcUb + 8), u.sOff1, pSrcAddr, 16, 2, gRep);
  vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(u.pScr), u.dOff0, pDstAddr, 16, 2, gRep);
  vgatherb(reinterpret_cast<__ubuf__ uint16_t*>(u.pScr + 8), u.dOff1, pDstAddr, 16, 2, gRep);
  pipe_barrier(PIPE_V);
  VecAddF32(u.eoUb, u.eoUb, u.tmpSrcUb, static_cast<uint32_t>(cnt << 4));
  pipe_barrier(PIPE_V);
  VecAddF32(u.eoUb, u.eoUb, u.pScr, static_cast<uint32_t>(cnt << 4));
  pipe_barrier(PIPE_V);
}

MESH_INLINE void SmallNVec16AddGeneral(const SmallNVec16Ub& u, int32_t cnt, int32_t N, bool allValid) {
  int32_t nm1 = N - 1;
  SetLaneMask(16u);
  for (int32_t i = 0; i < cnt; ++i) {
    int32_t sq = u.sIdx[i], dq = u.dIdx[i];
    if (allValid || (sq | dq | (nm1 - sq) | (nm1 - dq)) >= 0) {
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.tmpSrcUb + (i << 4)), reinterpret_cast<__ubuf__ uint32_t*>(u.pSrcUb + (sq << 4)), 1, 1, 1, 8, 8);
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.pScr + (i << 4)), reinterpret_cast<__ubuf__ uint32_t*>(u.pDstUb + (dq << 4)), 1, 1, 1, 8, 8);
    } else {
      vector_dup(u.tmpSrcUb + (i << 4), 0.0f, 1, 1, 1, 8, 0);
      vector_dup(u.pScr + (i << 4), 0.0f, 1, 1, 1, 8, 0);
    }
  }
  SetFullMask();
  pipe_barrier(PIPE_V);
  VecAddF32(u.eoUb, u.eoUb, u.tmpSrcUb, static_cast<uint32_t>(cnt << 4));
  pipe_barrier(PIPE_V);
  VecAddF32(u.eoUb, u.eoUb, u.pScr, static_cast<uint32_t>(cnt << 4));
  pipe_barrier(PIPE_V);
  if (!allValid) {
    SetLaneMask(16u);
    for (int32_t i = 0; i < cnt; ++i) {
      int32_t sq = u.sIdx[i], dq = u.dIdx[i];
      if ((sq | dq | (nm1 - sq) | (nm1 - dq)) < 0) {
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.eoUb + (i << 4)), reinterpret_cast<__ubuf__ uint32_t*>(u.beUb), 1, 1, 1, 8, 8);
      }
    }
    SetFullMask();
    pipe_barrier(PIPE_V);
  }
}

MESH_INLINE void SmallNVec16NodeMlpWrite(
    const SmallNVec16Ub& u, __gm__ float* nodeOut, __ubuf__ float* aggSrc,
    int32_t n0, int32_t cn, int32_t act, int32_t residual) {
  int32_t cn16 = cn << 4;
  PackW16x16Halves(u.wLo, u.wHi, u.wnUb);
  Gemm16x16HalvesUb(u.eoUb, u.nodeUb + (n0 << 4), u.wLo, u.wHi, u.aBcast, u.pScr, u.pScr + 2048, cn, false);
  PackW16x16Halves(u.wLo, u.wHi, u.wnUb + 256);
  Gemm16x16HalvesUb(u.eoUb, aggSrc, u.wLo, u.wHi, u.aBcast, u.pScr, u.pScr + 2048, cn, true);
  VecAddBiasRowsF32(u.eoUb, u.bnUb, cn, 16);
  pipe_barrier(PIPE_V);
  VecActivateF32(u.eoUb, u.eoUb, u.tanhScr, static_cast<uint32_t>(cn16), act);
  pipe_barrier(PIPE_V);
  if (residual) {
    VecAddF32(u.eoUb, u.eoUb, u.nodeUb + (n0 << 4), static_cast<uint32_t>(cn16));
    pipe_barrier(PIPE_V);
  }
  SyncVMte3();
  copy_ubuf_to_gm(nodeOut + (static_cast<int64_t>(n0) << 4), u.eoUb, 0, 1, static_cast<uint16_t>(cn << 1), 0, 0);
  pipe_barrier(PIPE_ALL);
}

MESH_INLINE void SmallNVec16EdgeLoop(
    const SmallNVec16Ub& u, const __gm__ int32_t* ei, const __gm__ float* ea, __gm__ float* edgeOut,
    int32_t e0, int32_t e1, int32_t N, int32_t E, int32_t act,
    bool t0Valid, bool t0SameD, int32_t t0FirstD) {
  int32_t totalE = e1 - e0;
  uint32_t pSrcAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(u.pSrcUb));
  uint32_t pDstAddr = static_cast<uint32_t>(reinterpret_cast<uint64_t>(u.pDstUb));
  float nm1F = static_cast<float>(N - 1);
  for (int32_t r0 = e0; r0 < e1; r0 += 64) {
    int32_t cnt = AivMin(e1 - r0, 64);
    if (r0 > e0) {
      SyncMte3V();
      SyncVMte2();
      copy_gm_to_ubuf(u.eaUb, const_cast<__gm__ float*>(ea + (static_cast<int64_t>(r0) << 4)), 0, 1, static_cast<uint16_t>(cnt << 1), 0, 0);
      CopyGmToUb1DI32(u.sIdx, ei + r0, cnt);
      CopyGmToUb1DI32(u.dIdx, ei + E + r0, cnt);
      SyncMte2V();
    }
    Gemm16x16HalvesUb(u.eoUb, u.eaUb, u.wAttLo, u.wAttHi, u.aBcast, u.pScr, u.pScr + 2048, cnt, false);
    bool allValid = t0Valid, sameD = t0SameD;
    int32_t firstD = t0FirstD;
    if (!(r0 == e0 && totalE <= 64)) {
      SmallNCheckTileIdxVec(u.sfUb, u.dfUb, u.statUb, u.sIdx, u.dIdx, cnt, nm1F, allValid, sameD, firstD);
    }
    if (allValid && sameD) {
      SmallNVec16AddSameD(u, pSrcAddr, cnt, firstD);
    } else if (allValid && ((cnt & 7) == 0)) {
      SmallNVec16AddGatherB(u, pSrcAddr, pDstAddr, cnt);
    } else {
      SmallNVec16AddGeneral(u, cnt, N, allValid);
    }
    VecActivateF32(u.eoUb, u.eoUb, u.tanhScr, static_cast<uint32_t>(cnt << 4), act);
    pipe_barrier(PIPE_V);
    SyncVMte3();
    copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(r0) << 4), u.eoUb, 0, 1, static_cast<uint16_t>(cnt << 1), 0, 0);
    if (allValid && sameD) {
      TreeAddRowsToPartUb(u.partAggUb + (firstD << 4), u.eoUb, u.tmpSrcUb, cnt, 16, false);
    } else {
      AccumTileToPartUb(u.partAggUb, u.tmpSrcUb, u.eoUb, u.sIdx, u.dIdx, cnt, N, 16, allValid, sameD, firstD);
    }
  }
}

MESH_INLINE void SmallNVec16Stage2(
    const SmallNVec16Ub& u, __gm__ float* nodeOut, __gm__ float* wsPart, int32_t sliceF,
    int32_t vid, int32_t nAivs, int32_t N, int32_t act, int32_t residual) {
  if (nAivs * sliceF <= 16384 && sliceF == (N << 4)) {
    if (vid != 0) {
      return;
    }
    int32_t n16 = N << 4;
    SyncVMte2();
    copy_gm_to_ubuf(u.stageUb, wsPart, 0, 1, static_cast<uint16_t>((nAivs * n16) >> 3), 0, 0);
    SyncMte2V();
    Fast1PassTreeSum(u.stageUb, nAivs, n16);
    SmallNVec16NodeMlpWrite(u, nodeOut, u.stageUb, 0, N, act, residual);
    return;
  }
  const int32_t safeAivs = (nAivs > 0) ? nAivs : 1;
  int32_t n0 = 0, n1 = 0;
  PartitionRange(vid, N / safeAivs, N % safeAivs, n0, n1);
  int32_t cn = n1 - n0;
  if (cn <= 0) {
    return;
  }
  int32_t cn16 = cn << 4;
  int32_t maxP = AivMin(AivMax(16384 / cn16, 1), nAivs);
  VecZeroF32(u.pSrcUb, static_cast<uint32_t>(cn16));
  pipe_barrier(PIPE_V);
  for (int32_t p0 = 0; p0 < nAivs; p0 += maxP) {
    int32_t pb = AivMin(nAivs - p0, maxP);
    SyncVMte2();
    Fast1PassCopyPartSlice(u.stageUb, wsPart, sliceF, p0, pb, static_cast<int64_t>(n0) << 4, cn16);
    SyncMte2V();
    Fast1PassTreeSum(u.stageUb, pb, cn16);
    VecAddF32(u.pSrcUb, u.pSrcUb, u.stageUb, static_cast<uint32_t>(cn16));
    pipe_barrier(PIPE_V);
  }
  SmallNVec16NodeMlpWrite(u, nodeOut, u.pSrcUb, n0, cn, act, residual);
}

MESH_INLINE void SmallNVec16LoadAndProj(
    const SmallNVec16Ub& u, GM_ADDR nodeGm, const __gm__ int32_t* ei, const __gm__ float* ea,
    GM_ADDR weGm, GM_ADDR beGm, GM_ADDR wnGm, GM_ADDR bnGm,
    int32_t e0, int32_t totalE, const MeshArgs& a, bool& t0Valid, bool& t0SameD, int32_t& t0FirstD) {
  VecZeroF32(u.partAggUb, static_cast<uint32_t>(a.N << 4));
  pipe_barrier(PIPE_V);
  SyncVMte2();
  copy_gm_to_ubuf(u.nodeUb, reinterpret_cast<__gm__ float*>(nodeGm), 0, 1, static_cast<uint16_t>(a.N << 1), 0, 0);
  copy_gm_to_ubuf(u.weUb, reinterpret_cast<__gm__ float*>(weGm), 0, 1, 96, 0, 0);
  copy_gm_to_ubuf(u.wnUb, reinterpret_cast<__gm__ float*>(wnGm), 0, 1, 64, 0, 0);
  copy_gm_to_ubuf(u.beUb, reinterpret_cast<__gm__ float*>(beGm), 0, 1, 2, 0, 0);
  copy_gm_to_ubuf(u.bnUb, reinterpret_cast<__gm__ float*>(bnGm), 0, 1, 2, 0, 0);
  if (totalE > 0) {
    int32_t cnt0 = AivMin(totalE, 64);
    copy_gm_to_ubuf(u.eaUb, const_cast<__gm__ float*>(ea + (static_cast<int64_t>(e0) << 4)), 0, 1, static_cast<uint16_t>(cnt0 << 1), 0, 0);
    CopyGmToUb1DI32(u.sIdx, ei + e0, cnt0);
    CopyGmToUb1DI32(u.dIdx, ei + a.E + e0, cnt0);
  }
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  PackW16x16Halves(u.wLo, u.wHi, u.weUb);
  Gemm16x16HalvesUb(u.pSrcUb, u.nodeUb, u.wLo, u.wHi, u.aBcast, u.pScr, u.pScr + 2048, a.N, false);
  PackW16x16Halves(u.wLo, u.wHi, u.weUb + 256);
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  if (totalE > 0 && totalE <= 64) {
    SmallNScanTileValid(u.sIdx, u.dIdx, totalE, a.N, t0Valid, t0SameD, t0FirstD);
  }
  if (t0SameD) {
    Gemm16x16HalvesUb(u.pDstUb + (t0FirstD << 4), u.nodeUb + (t0FirstD << 4), u.wLo, u.wHi, u.aBcast, u.pScr, u.pScr + 2048, 1, false);
    VecAddBiasRowsF32(u.pDstUb + (t0FirstD << 4), u.beUb, 1, 16);
    pipe_barrier(PIPE_V);
  } else if (totalE > 0) {
    Gemm16x16HalvesUb(u.pDstUb, u.nodeUb, u.wLo, u.wHi, u.aBcast, u.pScr, u.pScr + 2048, a.N, false);
    VecAddBiasRowsF32(u.pDstUb, u.beUb, a.N, 16);
    pipe_barrier(PIPE_V);
  }
  PackW16x16Halves(u.wAttLo, u.wAttHi, u.weUb + 512);
}

__aicore__ inline void RunSmallNVec16(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR nodeOutGm, GM_ADDR edgeOutGm,
    GM_ADDR wsPartGm, const MeshArgs& a) {
#if !defined(ASCENDC_CPU_DEBUG)
  AscendC::ICachePreLoad(4);
#endif
  InitVecMask();
  int32_t vid = static_cast<int32_t>(get_block_idx());
  int32_t nAivs = static_cast<int32_t>(get_block_num());
  int32_t sliceF = static_cast<int32_t>(a.pDstOff512) << 7;
  int32_t e0 = 0, e1 = 0;
  PartitionRange(vid, a.eBase, a.eRem, e0, e1);
  SmallNVec16Ub u = MakeSmallNVec16Ub();
  const __gm__ int32_t* ei = reinterpret_cast<const __gm__ int32_t*>(eiGm);
  const __gm__ float* ea = reinterpret_cast<const __gm__ float*>(eaGm);
  bool t0Valid = false, t0SameD = false;
  int32_t t0FirstD = 0;
  SmallNVec16LoadAndProj(u, nodeGm, ei, ea, weGm, beGm, wnGm, bnGm, e0, e1 - e0, a, t0Valid, t0SameD, t0FirstD);
  SmallNVec16EdgeLoop(u, ei, ea, reinterpret_cast<__gm__ float*>(edgeOutGm), e0, e1, a.N, a.E, a.act, t0Valid, t0SameD, t0FirstD);
  __gm__ float* wsPart = reinterpret_cast<__gm__ float*>(wsPartGm);
  SyncVMte3();
  copy_ubuf_to_gm(wsPart + static_cast<int64_t>(vid) * sliceF, u.partAggUb, 0, 1, static_cast<uint16_t>(a.N << 1), 0, 0);
  SyncAllAivFfts<4>(nAivs);
  SmallNVec16Stage2(u, reinterpret_cast<__gm__ float*>(nodeOutGm), wsPart, sliceF, vid, nAivs, a.N, a.act, a.residual);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
