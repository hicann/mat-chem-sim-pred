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

#include "memp_aiv_dekker_batch.h"
#include "memp_aiv_gemm_filter.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

MESH_INLINE void BalFmaPackLocalFlags(
    __gm__ int32_t* wsRefBase, __ubuf__ int32_t* locEcE, __ubuf__ uint32_t* locEcM, int32_t myEcCnt,
    __ubuf__ int32_t* locN, __ubuf__ uint32_t* locNM, int32_t myNcnt, int32_t myOv, int32_t vid, int32_t nAivs) {
  __ubuf__ int32_t* packOut = reinterpret_cast<__ubuf__ int32_t*>(0x00000);
  packOut[0] = myEcCnt; packOut[1] = myNcnt; packOut[2] = myOv;
  packOut[3] = 0; packOut[4] = 0; packOut[5] = 0; packOut[6] = 0; packOut[7] = 0;
  for (int32_t i = 0; i < myEcCnt; ++i) {
    packOut[8 + i] = locEcE[i];
    packOut[32 + i * 2 + 0] = static_cast<int32_t>(locEcM[i * 2 + 0]);
    packOut[32 + i * 2 + 1] = static_cast<int32_t>(locEcM[i * 2 + 1]);
  }
  for (int32_t i = 0; i < myNcnt; ++i) {
    packOut[80 + i] = locN[i];
    packOut[88 + i * 2 + 0] = static_cast<int32_t>(locNM[i * 2 + 0]);
    packOut[88 + i * 2 + 1] = static_cast<int32_t>(locNM[i * 2 + 1]);
  }
  SyncSMte3();
  copy_ubuf_to_gm(wsRefBase + vid * 104, packOut, 0, 1, 13, 0, 0);
  SyncAllAivFfts<8>(nAivs);
}

MESH_INLINE void BalFmaLoadMetaWave(
    const __gm__ int32_t* ei, __gm__ int32_t* wsRefBase, __ubuf__ float* isFlaggedN,
    __ubuf__ int32_t* eiS, __ubuf__ int32_t* eiD, __ubuf__ int32_t* packAll, __ubuf__ int32_t* iota1k,
    int32_t nAivs, int32_t N, int32_t E, int32_t& totEc, int32_t& totN, int32_t& anyOv) {
  VecZeroF32(isFlaggedN, static_cast<uint32_t>(Align64(N)));
  pipe_barrier(PIPE_V);
  SyncVMte2();
  copy_gm_to_ubuf(packAll, wsRefBase, 0, 1, static_cast<uint16_t>(nAivs * 13), 0, 0);
  bool eiAligned = ((E & 7) == 0) && ((reinterpret_cast<uint64_t>(ei) & 31ULL) == 0ULL);
  if (eiAligned) {
    copy_gm_to_ubuf(eiS, const_cast<__gm__ int32_t*>(ei), 0, 1, static_cast<uint16_t>(E >> 3), 0, 0);
    copy_gm_to_ubuf(eiD, const_cast<__gm__ int32_t*>(ei + E), 0, 1, static_cast<uint16_t>(E >> 3), 0, 0);
  } else {
    CopyGmToUb1DI32(eiS, ei, E);
    CopyGmToUb1DI32(eiD, ei + E, E);
  }
  copy_gm_to_ubuf(iota1k, const_cast<__gm__ int32_t*>(g_iota256), 0, 1, 32, 0, 0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  totEc = 0; totN = 0; anyOv = 0;
  for (int32_t p = 0; p < nAivs; ++p) {
    __ubuf__ int32_t* slot = packAll + p * 104;
    totEc += slot[0];
    totN += slot[1];
    anyOv |= slot[2];
  }
}

MESH_INLINE void BalFmaUnpackEcSlice(
    __ubuf__ int32_t* slot, __ubuf__ int32_t* eiS, __ubuf__ int32_t* eiD,
    __ubuf__ int32_t* ecCacheE, __ubuf__ int32_t* ecCacheS, __ubuf__ int32_t* ecCacheD, __ubuf__ uint32_t* ecCacheM,
    int32_t ecCur, int32_t pcE, int32_t ecStart, int32_t ecEnd) {
  int32_t lo = (ecStart > ecCur) ? (ecStart - ecCur) : 0;
  int32_t hi = AivMin(ecEnd - ecCur, pcE);
  for (int32_t i = lo; i < hi; ++i) {
    int32_t dstI = ecCur + i - ecStart;
    int32_t e = slot[8 + i];
    ecCacheE[dstI] = e;
    ecCacheS[dstI] = eiS[e];
    ecCacheD[dstI] = eiD[e];
    ecCacheM[dstI * 2 + 0] = static_cast<uint32_t>(slot[32 + i * 2 + 0]);
    ecCacheM[dstI * 2 + 1] = static_cast<uint32_t>(slot[32 + i * 2 + 1]);
  }
}

MESH_INLINE void BalFmaUnpackAllSlots(
    __ubuf__ int32_t* packAll, __ubuf__ int32_t* eiS, __ubuf__ int32_t* eiD,
    __ubuf__ int32_t* allNId, __ubuf__ uint32_t* allNMask, __ubuf__ float* isFlaggedN,
    __ubuf__ int32_t* ecCacheE, __ubuf__ int32_t* ecCacheS, __ubuf__ int32_t* ecCacheD, __ubuf__ uint32_t* ecCacheM,
    int32_t nAivs, int32_t ecStart, int32_t ecEnd) {
  int32_t nCur = 0, ecCur = 0, myTotEc = ecEnd - ecStart;
  for (int32_t p = 0; p < nAivs; ++p) {
    __ubuf__ int32_t* slot = packAll + p * 104;
    int32_t pcE = slot[0], pcN = slot[1];
    if (myTotEc > 0 && ecCur < ecEnd && ecCur + pcE > ecStart) {
      BalFmaUnpackEcSlice(slot, eiS, eiD, ecCacheE, ecCacheS, ecCacheD, ecCacheM, ecCur, pcE, ecStart, ecEnd);
    }
    ecCur += pcE;
    for (int32_t i = 0; i < pcN; ++i) {
      int32_t nid = slot[80 + i];
      allNId[nCur] = nid;
      allNMask[nCur * 2 + 0] = static_cast<uint32_t>(slot[88 + i * 2 + 0]);
      allNMask[nCur * 2 + 1] = static_cast<uint32_t>(slot[88 + i * 2 + 1]);
      isFlaggedN[nid] = 1.0f;
      ++nCur;
    }
  }
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  SyncSV();
}

MESH_INLINE int32_t BalFmaFilterEfullChunk(
    __ubuf__ int32_t* eiS, __ubuf__ int32_t* eiD, __ubuf__ int32_t* iota1k,
    __ubuf__ int32_t* hitIdx, uint32_t flagBase, int32_t e0, int32_t ec, int32_t N) {
  __ubuf__ float* tmpF = reinterpret_cast<__ubuf__ float*>(0x0FC00);
  __ubuf__ float* srcF = reinterpret_cast<__ubuf__ float*>(0x10C00);
  __ubuf__ int32_t* clamped = reinterpret_cast<__ubuf__ int32_t*>(0x11C00);
  __ubuf__ float* flags = reinterpret_cast<__ubuf__ float*>(0x12C00);
  __ubuf__ uint8_t* mD0 = reinterpret_cast<__ubuf__ uint8_t*>(0x14C00);
  __ubuf__ uint8_t* mD1 = reinterpret_cast<__ubuf__ uint8_t*>(0x14D00);
  __ubuf__ uint8_t* mS0 = reinterpret_cast<__ubuf__ uint8_t*>(0x14E00);
  __ubuf__ uint8_t* mS1 = reinterpret_cast<__ubuf__ uint8_t*>(0x14F00);
  __ubuf__ uint8_t* mFlag = reinterpret_cast<__ubuf__ uint8_t*>(0x15000);
  uint8_t reps = static_cast<uint8_t>((ec + 63) >> 6);
  float nF = static_cast<float>(N), nm1F = static_cast<float>(N - 1);
  vconv_s322f32r(tmpF, eiD + e0, reps, 1, 1, 8, 8);
  vconv_s322f32r(srcF, eiS + e0, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vcmpvs_ge(mD0, tmpF, 0.0f, reps, 1, 1, 8, 8);
  vcmpvs_lt(mD1, tmpF, nF, reps, 1, 1, 8, 8);
  vcmpvs_ge(mS0, srcF, 0.0f, reps, 1, 1, 8, 8);
  vcmpvs_lt(mS1, srcF, nF, reps, 1, 1, 8, 8);
  vmaxs(tmpF, tmpF, 0.0f, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vmins(tmpF, tmpF, nm1F, reps, 1, 1, 8, 8);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(mD0), reinterpret_cast<__ubuf__ uint16_t*>(mD0),
       reinterpret_cast<__ubuf__ uint16_t*>(mD1), 1, 1, 1, 1, 8, 8, 8);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(mS0), reinterpret_cast<__ubuf__ uint16_t*>(mS0),
       reinterpret_cast<__ubuf__ uint16_t*>(mS1), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vmuls(tmpF, tmpF, 4.0f, reps, 1, 1, 8, 8);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(mD0), reinterpret_cast<__ubuf__ uint16_t*>(mD0),
       reinterpret_cast<__ubuf__ uint16_t*>(mS0), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  vconv_f322s32z(clamped, tmpF, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vgather(reinterpret_cast<__ubuf__ uint32_t*>(flags), reinterpret_cast<__ubuf__ uint32_t*>(clamped), flagBase, 8, reps);
  pipe_barrier(PIPE_V);
  vcmpvs_gt(mFlag, flags, 0.5f, reps, 1, 1, 8, 8); pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(mFlag), reinterpret_cast<__ubuf__ uint16_t*>(mFlag),
       reinterpret_cast<__ubuf__ uint16_t*>(mD0), 1, 1, 1, 1, 8, 8, 8); pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(ec));
  vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(hitIdx), reinterpret_cast<__ubuf__ uint32_t*>(iota1k),
            reinterpret_cast<__ubuf__ uint32_t*>(mFlag), 1, 1, 0, 8, 0);
  SyncVS();
  int32_t hits = static_cast<int32_t>(get_rsvd_cnt());
  InitVecMask();
  return hits;
}

MESH_INLINE int32_t BalFmaFilterAllEfull(
    __ubuf__ int32_t* eiS, __ubuf__ int32_t* eiD, __ubuf__ int32_t* iota1k, __ubuf__ float* isFlaggedN,
    __ubuf__ int32_t* allEfE, __ubuf__ int32_t* allEfS, __ubuf__ int32_t* allEfD, int32_t N, int32_t E) {
  __ubuf__ int32_t* hitIdx = reinterpret_cast<__ubuf__ int32_t*>(0x13C00);
  if (E > 256) {
    vadds(iota1k + 256, iota1k, 256, 4, 1, 1, 8, 8);
    vadds(iota1k + 512, iota1k, 512, 4, 1, 1, 8, 8);
    vadds(iota1k + 768, iota1k, 768, 4, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  uint32_t flagBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(isFlaggedN));
  int32_t totEfull = 0;
  for (int32_t e0 = 0; e0 < E; e0 += 1024) {
    int32_t hits = BalFmaFilterEfullChunk(eiS, eiD, iota1k, hitIdx, flagBase, e0, AivMin(E - e0, 1024), N);
    if (hits <= 0) { continue; }
    if (totEfull + hits > 512) { return totEfull + hits; }
    int32_t q = 0;
    for (; q + 3 < hits; q += 4) {
      int32_t r0 = hitIdx[q + 0], r1 = hitIdx[q + 1], r2 = hitIdx[q + 2], r3 = hitIdx[q + 3];
      allEfE[totEfull + q + 0] = e0 + r0; allEfS[totEfull + q + 0] = eiS[e0 + r0]; allEfD[totEfull + q + 0] = eiD[e0 + r0];
      allEfE[totEfull + q + 1] = e0 + r1; allEfS[totEfull + q + 1] = eiS[e0 + r1]; allEfD[totEfull + q + 1] = eiD[e0 + r1];
      allEfE[totEfull + q + 2] = e0 + r2; allEfS[totEfull + q + 2] = eiS[e0 + r2]; allEfD[totEfull + q + 2] = eiD[e0 + r2];
      allEfE[totEfull + q + 3] = e0 + r3; allEfS[totEfull + q + 3] = eiS[e0 + r3]; allEfD[totEfull + q + 3] = eiD[e0 + r3];
    }
    for (; q < hits; ++q) {
      int32_t rel = hitIdx[q];
      allEfE[totEfull + q] = e0 + rel; allEfS[totEfull + q] = eiS[e0 + rel]; allEfD[totEfull + q] = eiD[e0 + rel];
    }
    totEfull += hits;
  }
  return totEfull;
}

MESH_INLINE void BalFmaLoadEdgeInputs(
    __ubuf__ float* xDst, const __gm__ float* node, const __gm__ float* ea,
    const int32_t* bE, const int32_t* bS, const int32_t* bD,
    int32_t rb, int32_t dn, int32_t de, bool fast64) {
  SyncVMte2();
  for (int32_t r = 0; r < rb; ++r) {
    __ubuf__ float* xr = xDst + r * 192;
    if (fast64) {
      copy_gm_to_ubuf(xr, const_cast<__gm__ float*>(node + (static_cast<int64_t>(bS[r]) << 6)), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(xr + 64, const_cast<__gm__ float*>(node + (static_cast<int64_t>(bD[r]) << 6)), 0, 1, 8, 0, 0);
      copy_gm_to_ubuf(xr + 128, const_cast<__gm__ float*>(ea + (static_cast<int64_t>(bE[r]) << 6)), 0, 1, 8, 0, 0);
    } else {
      CopyGmToUb1DF32(xr, node + static_cast<int64_t>(bS[r]) * dn, dn);
      CopyGmToUb1DF32(xr + dn, node + static_cast<int64_t>(bD[r]) * dn, dn);
      CopyGmToUb1DF32(xr + 2 * dn, ea + static_cast<int64_t>(bE[r]) * de, de);
    }
  }
  SyncMte2V();
}

MESH_INLINE void BalFmaFinishAndStoreEdges(
    __gm__ float* edgeOut, __ubuf__ float* acc, __ubuf__ float* beUb,
    const int32_t* bE, int32_t rb, int32_t de, bool eoAligned, uint16_t deBlks) {
  if (de < 64) { SetLaneMask(static_cast<uint32_t>(de)); }
  vadd(acc, acc, beUb, static_cast<uint8_t>(rb), 1, 1, 1, 8, 8, 0);
  if (de < 64) { SetFullMask(); }
  pipe_barrier(PIPE_V);
  VecReluF32(acc, acc, static_cast<uint32_t>(rb << 6)); pipe_barrier(PIPE_V);
  SyncVMte3();
  for (int32_t r = 0; r < rb; ++r) {
    if (eoAligned) { copy_ubuf_to_gm(edgeOut + static_cast<int64_t>(bE[r]) * de, acc + (r << 6), 0, 1, deBlks, 0, 0); }
    else { CopyUbToGm1DF32(edgeOut + static_cast<int64_t>(bE[r]) * de, acc + (r << 6), de); }
  }
  SyncMte3V();
}

MESH_INLINE void BalFmaEdgeBatchFast64K16(
    const __gm__ float* node, const __gm__ float* ea, __gm__ float* edgeOut,
    __ubuf__ float* weUb, __ubuf__ float* beUb, const int32_t* bE, const int32_t* bS, const int32_t* bD,
    int32_t rb, bool eoAligned) {
  __ubuf__ float* wh16 = reinterpret_cast<__ubuf__ float*>(0x0C100);
  __ubuf__ float* wl16 = reinterpret_cast<__ubuf__ float*>(0x0D100);
  __ubuf__ float* xa16 = reinterpret_cast<__ubuf__ float*>(0x0E200);
  __ubuf__ float* xah16 = reinterpret_cast<__ubuf__ float*>(0x0EF00);
  __ubuf__ float* xal16 = reinterpret_cast<__ubuf__ float*>(0x0FC00);
  __ubuf__ float* xb16 = reinterpret_cast<__ubuf__ float*>(0x10800);
  __ubuf__ float* xhb16 = reinterpret_cast<__ubuf__ float*>(0x11100);
  __ubuf__ float* xlb16 = reinterpret_cast<__ubuf__ float*>(0x11A00);
  __ubuf__ float* acc16 = reinterpret_cast<__ubuf__ float*>(0x12300);
  __ubuf__ float* p16 = reinterpret_cast<__ubuf__ float*>(0x12800);
  __ubuf__ float* e16 = reinterpret_cast<__ubuf__ float*>(0x16900);
  __ubuf__ float* t1 = reinterpret_cast<__ubuf__ float*>(0x1AA00);
  __ubuf__ float* t2 = reinterpret_cast<__ubuf__ float*>(0x1EB00);
  __ubuf__ float* t3 = reinterpret_cast<__ubuf__ float*>(0x22C00);
  vector_dup(acc16, 0.0f, static_cast<uint8_t>(rb), 1, 1, 8, 0); pipe_barrier(PIPE_V);
  BalFmaLoadEdgeInputs(xa16, node, ea, bE, bS, bD, rb, 64, 64, true);
  VeltkampSplit64Sel(xah16, xal16, xa16, static_cast<uint8_t>(rb * 3));
  for (int32_t k0 = 0; k0 < 192; k0 += 16) {
    __ubuf__ float* wCur = weUb + (k0 << 6);
    VeltkampSplit64Sel(wh16, wl16, wCur, 16);
    for (int32_t r = 0; r < rb; ++r) {
      vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(xb16 + (r << 7)), reinterpret_cast<__ubuf__ uint32_t*>(xa16 + r * 192 + k0), 1, 8, 2);
      vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(xhb16 + (r << 7)), reinterpret_cast<__ubuf__ uint32_t*>(xah16 + r * 192 + k0), 1, 8, 2);
      vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(xlb16 + (r << 7)), reinterpret_cast<__ubuf__ uint32_t*>(xal16 + r * 192 + k0), 1, 8, 2);
    }
    pipe_barrier(PIPE_V);
    DekkerGemmK16PreProd6Bar(acc16, xb16, xhb16, xlb16, wCur, wh16, wl16, p16, e16, t1, t2, t3,
                             t1, reinterpret_cast<__ubuf__ float*>(0x1AF00), reinterpret_cast<__ubuf__ float*>(0x1B400),
                             reinterpret_cast<__ubuf__ float*>(0x1B900), rb, 16);
  }
  BalFmaFinishAndStoreEdges(edgeOut, acc16, beUb, bE, rb, 64, eoAligned, 8);
}

MESH_INLINE void BalFmaEdgeBatchK8Loop(
    const __gm__ float* We, __ubuf__ float* weUb, __ubuf__ float* whT, __ubuf__ float* wlT,
    __ubuf__ float* xAll, __ubuf__ float* xAllH, __ubuf__ float* xAllL,
    __ubuf__ float* xB, __ubuf__ float* xhB, __ubuf__ float* xlB, __ubuf__ float* acc,
    __ubuf__ float* p8, __ubuf__ float* e8, __ubuf__ float* t18, __ubuf__ float* t28, __ubuf__ float* t38,
    int32_t rb, int32_t Ke, int32_t de, bool fast64) {
  for (int32_t k0 = 0; k0 < Ke; k0 += 8) {
    int32_t kc = AivMin(Ke - k0, 8);
    __ubuf__ float* wCur = fast64 ? (weUb + (k0 << 6)) : weUb;
    if (!fast64) {
      VecZeroF32(weUb, static_cast<uint32_t>(kc << 6)); pipe_barrier(PIPE_V); SyncVMte2();
      for (int32_t kk = 0; kk < kc; ++kk) { CopyGmToUb1DF32(weUb + (kk << 6), We + static_cast<int64_t>(k0 + kk) * de, de); }
      SyncMte2V();
    }
    VeltkampSplit64Sel(whT, wlT, wCur, static_cast<uint8_t>(kc));
    for (int32_t r = 0; r < rb; ++r) {
      vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(xB + (r << 6)), reinterpret_cast<__ubuf__ uint32_t*>(xAll + r * 192 + k0), 1, 8, 1);
      vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(xhB + (r << 6)), reinterpret_cast<__ubuf__ uint32_t*>(xAllH + r * 192 + k0), 1, 8, 1);
      vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(xlB + (r << 6)), reinterpret_cast<__ubuf__ uint32_t*>(xAllL + r * 192 + k0), 1, 8, 1);
    }
    pipe_barrier(PIPE_V);
    DekkerGemmK8PreProd6Bar(acc, xB, xhB, xlB, wCur, whT, wlT, p8, e8, t18, t28, t38,
                            t18, t18 + 576, t18 + 1152, t18 + 1728, rb, kc);
  }
}

MESH_INLINE void BalFmaEdgeBatchK8(
    const __gm__ float* node, const __gm__ float* ea, const __gm__ float* We, __gm__ float* edgeOut,
    __ubuf__ float* weUb, __ubuf__ float* beUb, const int32_t* bE, const int32_t* bS, const int32_t* bD,
    int32_t rb, int32_t dn, int32_t de, bool fast64, bool eoAligned, uint16_t deBlks) {
  __ubuf__ float* xAll = reinterpret_cast<__ubuf__ float*>(0x0D200);
  __ubuf__ float* xAllH = reinterpret_cast<__ubuf__ float*>(0x0EA00);
  __ubuf__ float* xAllL = reinterpret_cast<__ubuf__ float*>(0x10200);
  __ubuf__ float* acc = reinterpret_cast<__ubuf__ float*>(0x13300);
  uint64_t pStr = (fast64 && rb < 8) ? static_cast<uint64_t>(rb * 2048 + 256) : 16384ULL;
  __ubuf__ float* p8 = reinterpret_cast<__ubuf__ float*>(0x13C00ULL);
  __ubuf__ float* e8 = reinterpret_cast<__ubuf__ float*>(0x13C00ULL + pStr);
  __ubuf__ float* t18 = reinterpret_cast<__ubuf__ float*>(0x13C00ULL + pStr * 2ULL);
  __ubuf__ float* t28 = reinterpret_cast<__ubuf__ float*>(0x13C00ULL + pStr * 3ULL);
  __ubuf__ float* t38 = reinterpret_cast<__ubuf__ float*>(0x13C00ULL + pStr * 4ULL);
  vector_dup(acc, 0.0f, static_cast<uint8_t>(rb), 1, 1, 8, 0); pipe_barrier(PIPE_V);
  BalFmaLoadEdgeInputs(xAll, node, ea, bE, bS, bD, rb, dn, de, fast64);
  VeltkampSplit64Sel(xAllH, xAllL, xAll, static_cast<uint8_t>(fast64 ? (rb * 3) : ((rb * 192 + 63) >> 6)));
  BalFmaEdgeBatchK8Loop(We, weUb, reinterpret_cast<__ubuf__ float*>(0x0C100), reinterpret_cast<__ubuf__ float*>(0x0C900),
                        xAll, xAllH, xAllL, reinterpret_cast<__ubuf__ float*>(0x11A00),
                        reinterpret_cast<__ubuf__ float*>(0x12200), reinterpret_cast<__ubuf__ float*>(0x12A00),
                        acc, p8, e8, t18, t28, t38, rb, 2 * dn + de, de, fast64);
  BalFmaFinishAndStoreEdges(edgeOut, acc, beUb, bE, rb, de, eoAligned, deBlks);
}

MESH_INLINE void BalFmaLoadEdgeCellSlot(
    __ubuf__ float* xr, __ubuf__ float* yr, const __gm__ float* node, const __gm__ float* ea, __gm__ float* edgeOut,
    int32_t eId, int32_t sId, int32_t dId, int32_t dn, int32_t de, bool fast64E) {
  if (fast64E) {
    copy_gm_to_ubuf(xr, const_cast<__gm__ float*>(node + (static_cast<int64_t>(sId) << 6)), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(xr + 64, const_cast<__gm__ float*>(node + (static_cast<int64_t>(dId) << 6)), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(xr + 128, const_cast<__gm__ float*>(ea + (static_cast<int64_t>(eId) << 6)), 0, 1, 8, 0, 0);
    copy_gm_to_ubuf(yr, edgeOut + (static_cast<int64_t>(eId) << 6), 0, 1, 8, 0, 0);
  } else {
    CopyGmToUb1DF32(xr, node + static_cast<int64_t>(sId) * dn, dn);
    CopyGmToUb1DF32(xr + dn, node + static_cast<int64_t>(dId) * dn, dn);
    CopyGmToUb1DF32(xr + 2 * dn, ea + static_cast<int64_t>(eId) * de, de);
    CopyGmToUb1DF32(yr, edgeOut + static_cast<int64_t>(eId) * de, de);
  }
}

MESH_INLINE int32_t BalFmaCollectActCells(
    int32_t* actIdx, __ubuf__ float* isFlaggedN,
    __ubuf__ int32_t* ecCacheS, __ubuf__ int32_t* ecCacheD, __ubuf__ uint32_t* ecCacheM,
    int32_t myTotEc, int32_t N) {
  int32_t nAct = 0, nm1 = N - 1;
  for (int32_t idx = 0; idx < myTotEc; ++idx) {
    int32_t s = ecCacheS[idx], d = ecCacheD[idx];
    if ((s | d | (nm1 - s) | (nm1 - d)) < 0 || isFlaggedN[d] > 0.5f) { continue; }
    uint64_t bits = static_cast<uint64_t>(ecCacheM[idx * 2 + 0]) | (static_cast<uint64_t>(ecCacheM[idx * 2 + 1]) << 32);
    if (bits != 0ULL) { actIdx[nAct++] = idx; }
  }
  return nAct;
}

MESH_INLINE void BalFmaComputeCellCols(
    __ubuf__ float* xr, __ubuf__ float* yr, __ubuf__ float* weUb, __ubuf__ float* beUb,
    uint64_t bits, int32_t Ke, int32_t de) {
  for (int32_t c = 0; c < de && bits != 0ULL; ++c) {
    if (bits & 1ULL) {
      float v = ScalarFmaDotF32(xr, weUb + c, Ke, de) + beUb[c];
      yr[c] = (v > 0.0f) ? v : 0.0f;
    }
    bits >>= 1;
  }
}

MESH_INLINE void BalFmaRunStepECells(
    const __gm__ float* node, const __gm__ float* ea, const __gm__ float* We, __gm__ float* edgeOut,
    __ubuf__ float* weUb, __ubuf__ float* beUb, __ubuf__ float* isFlaggedN,
    __ubuf__ int32_t* ecCacheE, __ubuf__ int32_t* ecCacheS, __ubuf__ int32_t* ecCacheD, __ubuf__ uint32_t* ecCacheM,
    int32_t myTotEc, int32_t N, int32_t dn, int32_t de, bool fast64, bool eoAligned, bool weLoaded, uint16_t deBlks) {
  int32_t Ke = 2 * dn + de;
  if (!weLoaded) { SyncVMte2(); CopyGmToUb1DF32(weUb, We, Ke * de); SyncMte2S(); }
  else { SyncVS(); }
  __ubuf__ float* xSlot[2] = {reinterpret_cast<__ubuf__ float*>(0x0E200), reinterpret_cast<__ubuf__ float*>(0x0EC00)};
  __ubuf__ float* ySlot[2] = {reinterpret_cast<__ubuf__ float*>(0x0E600), reinterpret_cast<__ubuf__ float*>(0x0F000)};
  bool fast64E = fast64 && eoAligned && ((reinterpret_cast<uint64_t>(node) & 31ULL) == 0ULL) && ((reinterpret_cast<uint64_t>(ea) & 31ULL) == 0ULL);
  int32_t actIdx[64];
  int32_t nAct = BalFmaCollectActCells(actIdx, isFlaggedN, ecCacheS, ecCacheD, ecCacheM, myTotEc, N);
  if (nAct <= 0) { return; }
  int32_t a0 = actIdx[0];
  BalFmaLoadEdgeCellSlot(xSlot[0], ySlot[0], node, ea, edgeOut, ecCacheE[a0], ecCacheS[a0], ecCacheD[a0], dn, de, fast64E);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  for (int32_t k = 0; k < nAct; ++k) {
    int32_t sl = k & 1, nsl = sl ^ 1, idx = actIdx[k], e = ecCacheE[idx];
    uint64_t bits = static_cast<uint64_t>(ecCacheM[idx * 2 + 0]) | (static_cast<uint64_t>(ecCacheM[idx * 2 + 1]) << 32);
    if (k + 1 < nAct) {
      if (k >= 1) { wait_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(nsl)); }
      int32_t aN = actIdx[k + 1];
      BalFmaLoadEdgeCellSlot(xSlot[nsl], ySlot[nsl], node, ea, edgeOut, ecCacheE[aN], ecCacheS[aN], ecCacheD[aN], dn, de, fast64E);
      set_flag(PIPE_MTE2, PIPE_S, AivEv01(nsl));
    }
    wait_flag(PIPE_MTE2, PIPE_S, AivEv01(sl));
    BalFmaComputeCellCols(xSlot[sl], ySlot[sl], weUb, beUb, bits, Ke, de);
    set_flag(PIPE_S, PIPE_MTE3, AivEv01(sl));
    wait_flag(PIPE_S, PIPE_MTE3, AivEv01(sl));
    if (eoAligned) { copy_ubuf_to_gm(edgeOut + static_cast<int64_t>(e) * de, ySlot[sl], 0, 1, deBlks, 0, 0); }
    else { CopyUbToGm1DF32(edgeOut + static_cast<int64_t>(e) * de, ySlot[sl], de); }
    if (k + 2 < nAct) { set_flag(PIPE_MTE3, PIPE_MTE2, AivEv01(sl)); }
  }
  pipe_barrier(PIPE_MTE3);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
