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

struct SmallMcUb {
  __ubuf__ float* nodeUb;
  __ubuf__ float* eaUb;
  __ubuf__ float* weUb;
  __ubuf__ float* wnUb;
  __ubuf__ float* aBcast;
  __ubuf__ float* pScr;
  __ubuf__ float* pDstUb;
  __ubuf__ float* aggUb;
  __ubuf__ float* eoUb;
  __ubuf__ float* gatherA;
  __ubuf__ float* gatherE;
  __ubuf__ int32_t* srcI;
  __ubuf__ int32_t* dstI;
  __ubuf__ int32_t* iota;
  __ubuf__ float* dstF;
  __ubuf__ int32_t* hitE;
  __ubuf__ int32_t* hitD;
  __ubuf__ int32_t* hitS;
  __ubuf__ uint8_t* mGe;
  __ubuf__ uint8_t* mLt;
  __ubuf__ float* beUb;
  __ubuf__ float* bnUb;
  __ubuf__ float* tanhS;
};

template <int32_t Dim>
MESH_INLINE SmallMcUb MakeSmallMcUb() {
  if constexpr (Dim == 16) {
    return SmallMcUb{
        reinterpret_cast<__ubuf__ float*>(0x00000), reinterpret_cast<__ubuf__ float*>(0x01000),
        reinterpret_cast<__ubuf__ float*>(0x05100), reinterpret_cast<__ubuf__ float*>(0x05D00),
        reinterpret_cast<__ubuf__ float*>(0x06600), reinterpret_cast<__ubuf__ float*>(0x0E600),
        reinterpret_cast<__ubuf__ float*>(0x16600), reinterpret_cast<__ubuf__ float*>(0x17600),
        reinterpret_cast<__ubuf__ float*>(0x18600), reinterpret_cast<__ubuf__ float*>(0x18E00),
        reinterpret_cast<__ubuf__ float*>(0x19600), reinterpret_cast<__ubuf__ int32_t*>(0x19E00),
        reinterpret_cast<__ubuf__ int32_t*>(0x1A200), reinterpret_cast<__ubuf__ int32_t*>(0x1A600),
        reinterpret_cast<__ubuf__ float*>(0x1AA00), reinterpret_cast<__ubuf__ int32_t*>(0x1AE00),
        reinterpret_cast<__ubuf__ int32_t*>(0x1B200), reinterpret_cast<__ubuf__ int32_t*>(0x1B600),
        reinterpret_cast<__ubuf__ uint8_t*>(0x1BA00), reinterpret_cast<__ubuf__ uint8_t*>(0x1BB00),
        reinterpret_cast<__ubuf__ float*>(0x1BC00), reinterpret_cast<__ubuf__ float*>(0x1BD00),
        reinterpret_cast<__ubuf__ float*>(0x1BE00)};
  } else {
    return SmallMcUb{
        reinterpret_cast<__ubuf__ float*>(0x00000), reinterpret_cast<__ubuf__ float*>(0x02000),
        reinterpret_cast<__ubuf__ float*>(0x0A100), reinterpret_cast<__ubuf__ float*>(0x0D100),
        reinterpret_cast<__ubuf__ float*>(0x0F200), reinterpret_cast<__ubuf__ float*>(0x17200),
        reinterpret_cast<__ubuf__ float*>(0x20200), reinterpret_cast<__ubuf__ float*>(0x22200),
        reinterpret_cast<__ubuf__ float*>(0x24200), reinterpret_cast<__ubuf__ float*>(0x25200),
        reinterpret_cast<__ubuf__ float*>(0x26200), reinterpret_cast<__ubuf__ int32_t*>(0x27200),
        reinterpret_cast<__ubuf__ int32_t*>(0x27600), reinterpret_cast<__ubuf__ int32_t*>(0x27A00),
        reinterpret_cast<__ubuf__ float*>(0x27E00), reinterpret_cast<__ubuf__ int32_t*>(0x28200),
        reinterpret_cast<__ubuf__ int32_t*>(0x28600), reinterpret_cast<__ubuf__ int32_t*>(0x28A00),
        reinterpret_cast<__ubuf__ uint8_t*>(0x28E00), reinterpret_cast<__ubuf__ uint8_t*>(0x28F00),
        reinterpret_cast<__ubuf__ float*>(0x29000), reinterpret_cast<__ubuf__ float*>(0x29100),
        reinterpret_cast<__ubuf__ float*>(0x29200)};
  }
}

template <int32_t Dim>
MESH_INLINE void SmallMcGemm(
    __ubuf__ float* C, __ubuf__ float* A, __ubuf__ float* W,
    __ubuf__ float* aBcast, __ubuf__ float* pScr, int32_t M, bool addToC) {
  if constexpr (Dim == 16) {
    Gemm16x16KPacked(C, A, W, aBcast, pScr, M, addToC);
  } else {
    Gemm32x32KPacked(C, A, W, aBcast, pScr, M, addToC);
  }
}

template <int32_t Dim>
MESH_INLINE void SmallMcWriteOobEdges(
    const SmallMcUb& u, __gm__ float* edgeOut, int32_t N, int32_t E, uint8_t repE, int32_t act) {
  constexpr int32_t D_SH = (Dim == 16) ? 4 : 5;
  constexpr uint16_t ROW_BLKS = (Dim == 16) ? 2 : 4;
  vcmpvs_lt(u.mGe, u.dstF, 0.0f, repE, 1, 1, 8, 8);
  vcmpvs_ge(u.mLt, u.dstF, static_cast<float>(N), repE, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vor(reinterpret_cast<__ubuf__ uint16_t*>(u.mGe), reinterpret_cast<__ubuf__ uint16_t*>(u.mGe),
      reinterpret_cast<__ubuf__ uint16_t*>(u.mLt), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(E));
  vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(u.aBcast), reinterpret_cast<__ubuf__ uint32_t*>(u.iota),
            reinterpret_cast<__ubuf__ uint32_t*>(u.mGe), 1, 1, 0, 8, 0);
  SyncVS();
  int32_t oobCnt = static_cast<int32_t>(get_rsvd_cnt());
  InitVecMask();
  if (oobCnt <= 0) {
    return;
  }
  SetLaneMask(static_cast<uint32_t>(Dim));
  vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.eoUb), reinterpret_cast<__ubuf__ uint32_t*>(u.beUb), 1, 1, 1, 8, 8);
  SetFullMask();
  pipe_barrier(PIPE_V);
  ActivateFastSmall(u.eoUb, u.tanhS, static_cast<uint32_t>(Dim), act);
  SyncVMte3();
  __ubuf__ int32_t* oobE = reinterpret_cast<__ubuf__ int32_t*>(u.aBcast);
  for (int32_t q = 0; q < oobCnt; ++q) {
    copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(oobE[q]) << D_SH), u.eoUb, 0, 1, ROW_BLKS, 0, 0);
  }
  SyncMte3V();
}

template <int32_t Dim>
MESH_INLINE void SmallMcGatherBatch(
    const SmallMcUb& u, int32_t h0, int32_t hb, int32_t N, bool& anyBadS) {
  constexpr int32_t D_SH = (Dim == 16) ? 4 : 5;
  anyBadS = false;
  SetLaneMask(static_cast<uint32_t>(Dim));
  for (int32_t i = 0; i < hb; ++i) {
    int32_t dL = u.hitD[h0 + i];
    int32_t sL = u.hitS[h0 + i];
    int32_t eL = u.hitE[h0 + i];
    if ((sL | (N - 1 - sL)) >= 0) {
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.eoUb + (i << D_SH)), reinterpret_cast<__ubuf__ uint32_t*>(u.pDstUb + (dL << D_SH)), 1, 1, 1, 8, 8);
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.gatherA + (i << D_SH)), reinterpret_cast<__ubuf__ uint32_t*>(u.nodeUb + (sL << D_SH)), 1, 1, 1, 8, 8);
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.gatherE + (i << D_SH)), reinterpret_cast<__ubuf__ uint32_t*>(u.eaUb + (eL << D_SH)), 1, 1, 1, 8, 8);
    } else {
      anyBadS = true;
      vector_dup(u.gatherA + (i << D_SH), 0.0f, 1, 1, 1, 8, 0);
      vector_dup(u.gatherE + (i << D_SH), 0.0f, 1, 1, 1, 8, 0);
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.eoUb + (i << D_SH)), reinterpret_cast<__ubuf__ uint32_t*>(u.beUb), 1, 1, 1, 8, 8);
    }
  }
  SetFullMask();
  pipe_barrier(PIPE_V);
}

template <int32_t Dim>
MESH_INLINE void SmallMcStoreAndAggBatch(
    const SmallMcUb& u, __gm__ float* edgeOut, int32_t h0, int32_t hb, int32_t N) {
  constexpr int32_t D_SH = (Dim == 16) ? 4 : 5;
  constexpr uint16_t ROW_BLKS = (Dim == 16) ? 2 : 4;
  SyncVMte3();
  for (int32_t i = 0; i < hb; ++i) {
    copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(u.hitE[h0 + i]) << D_SH), u.eoUb + (i << D_SH), 0, 1, ROW_BLKS, 0, 0);
  }
  SetLaneMask(static_cast<uint32_t>(Dim));
  uint64_t seen = 0ULL;
  for (int32_t i = 0; i < hb; ++i) {
    int32_t sL = u.hitS[h0 + i];
    if ((sL | (N - 1 - sL)) >= 0) {
      int32_t dL = u.hitD[h0 + i];
      uint64_t bit = 1ULL << static_cast<uint32_t>(dL & 63);
      if (seen & bit) {
        pipe_barrier(PIPE_V);
        seen = 0ULL;
      }
      seen |= bit;
      vadd(u.aggUb + (dL << D_SH), u.aggUb + (dL << D_SH), u.eoUb + (i << D_SH), 1, 1, 1, 1, 8, 8, 8);
    }
  }
  SetFullMask();
  pipe_barrier(PIPE_V);
}

template <int32_t Dim>
MESH_INLINE void SmallMcFixBadSrc(const SmallMcUb& u, int32_t h0, int32_t hb, int32_t N) {
  constexpr int32_t D_SH = (Dim == 16) ? 4 : 5;
  SetLaneMask(static_cast<uint32_t>(Dim));
  for (int32_t i = 0; i < hb; ++i) {
    int32_t sL = u.hitS[h0 + i];
    if ((sL | (N - 1 - sL)) < 0) {
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.eoUb + (i << D_SH)), reinterpret_cast<__ubuf__ uint32_t*>(u.beUb), 1, 1, 1, 8, 8);
    }
  }
  SetFullMask();
  pipe_barrier(PIPE_V);
}

template <int32_t Dim>
MESH_INLINE void SmallMcRunHitBatches(
    const SmallMcUb& u, __gm__ float* edgeOut, int32_t hits, int32_t n0, int32_t cn, int32_t N, int32_t act) {
  constexpr int32_t D_SH = (Dim == 16) ? 4 : 5;
  constexpr int32_t W_BLK = Dim * Dim;
  constexpr uint8_t BIAS_STR = (Dim == 16) ? 2 : 4;
  FilterDstGatherHits<true, false>(u.hitE, u.hitD, u.hitS, u.dstI, u.srcI, u.dstF, hits);
  vadds(u.hitD, u.hitD, -n0, static_cast<uint8_t>((hits + 63) >> 6), 1, 1, 8, 8);
  set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  SmallMcGemm<Dim>(u.pDstUb, u.nodeUb + (n0 << D_SH), u.weUb + W_BLK, u.aBcast, u.pScr, cn, false);
  SetLaneMask(static_cast<uint32_t>(Dim));
  vadd(u.pDstUb, u.pDstUb, u.beUb, static_cast<uint8_t>(cn), 1, 1, 1, BIAS_STR, BIAS_STR, 0);
  SetFullMask();
  pipe_barrier(PIPE_V);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  for (int32_t h0 = 0; h0 < hits; h0 += 32) {
    int32_t hb = AivMin(hits - h0, 32);
    if (h0 > 0) {
      SyncMte3V();
    }
    bool anyBadS = false;
    SmallMcGatherBatch<Dim>(u, h0, hb, N, anyBadS);
    SmallMcGemm<Dim>(u.eoUb, u.gatherA, u.weUb, u.aBcast, u.pScr, hb, true);
    SmallMcGemm<Dim>(u.eoUb, u.gatherE, u.weUb + 2 * W_BLK, u.aBcast, u.pScr, hb, true);
    if (anyBadS) {
      SmallMcFixBadSrc<Dim>(u, h0, hb, N);
    }
    ActivateFastSmall(u.eoUb, u.tanhS, static_cast<uint32_t>(hb << D_SH), act);
    SmallMcStoreAndAggBatch<Dim>(u, edgeOut, h0, hb, N);
  }
}

template <int32_t Dim>
MESH_INLINE void SmallMcRunEdges(
    const SmallMcUb& u, __gm__ float* edgeOut, int32_t vid, int32_t n0, int32_t n1, int32_t cn, const SmallArgs& a) {
  uint8_t repE = static_cast<uint8_t>((a.E + 63) >> 6);
  vconv_s322f32r(u.dstF, u.dstI, repE, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  if (vid == 0) {
    SmallMcWriteOobEdges<Dim>(u, edgeOut, a.N, a.E, repE, a.act);
  }
  vcmpvs_ge(u.mGe, u.dstF, static_cast<float>(n0), repE, 1, 1, 8, 8);
  vcmpvs_lt(u.mLt, u.dstF, static_cast<float>(n1), repE, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.mGe), reinterpret_cast<__ubuf__ uint16_t*>(u.mGe),
       reinterpret_cast<__ubuf__ uint16_t*>(u.mLt), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(a.E));
  vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(u.hitE), reinterpret_cast<__ubuf__ uint32_t*>(u.iota),
            reinterpret_cast<__ubuf__ uint32_t*>(u.mGe), 1, 1, 0, 8, 0);
  SyncVS();
  int32_t hits = static_cast<int32_t>(get_rsvd_cnt());
  InitVecMask();
  if (hits > 0) {
    SmallMcRunHitBatches<Dim>(u, edgeOut, hits, n0, cn, a.N, a.act);
  }
}

template <int32_t Dim>
MESH_INLINE void SmallMcFinishNode(
    const SmallMcUb& u, __gm__ float* nodeOut, int32_t n0, int32_t cn, const SmallArgs& a) {
  constexpr int32_t D_SH = (Dim == 16) ? 4 : 5;
  constexpr int32_t ROW_SH = (Dim == 16) ? 1 : 2;
  constexpr int32_t W_BLK = Dim * Dim;
  constexpr uint8_t BIAS_STR = (Dim == 16) ? 2 : 4;
  SmallMcGemm<Dim>(u.pDstUb, u.aggUb, u.wnUb + W_BLK, u.aBcast, u.pScr, cn, false);
  SmallMcGemm<Dim>(u.pDstUb, u.nodeUb + (n0 << D_SH), u.wnUb, u.aBcast, u.pScr, cn, true);
  SetLaneMask(static_cast<uint32_t>(Dim));
  vadd(u.pDstUb, u.pDstUb, u.bnUb, static_cast<uint8_t>(cn), 1, 1, 1, BIAS_STR, BIAS_STR, 0);
  SetFullMask();
  pipe_barrier(PIPE_V);
  ActivateFastSmall(u.pDstUb, u.tanhS, static_cast<uint32_t>(cn << D_SH), a.act);
  if (a.residual) {
    vadd(u.pDstUb, u.pDstUb, u.nodeUb + (n0 << D_SH), static_cast<uint8_t>((cn * Dim + 63) >> 6), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  copy_ubuf_to_gm(nodeOut + (static_cast<int64_t>(n0) << D_SH), u.pDstUb, 0, 1, static_cast<uint16_t>(cn << ROW_SH), 0, 0);
  pipe_barrier(PIPE_ALL);
}

template <int32_t Dim>
MESH_INLINE void RunSmallFixedMultiCoreImpl(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR noGm, GM_ADDR eoGm, const SmallArgs& a) {
  constexpr int32_t ROW_SH = (Dim == 16) ? 1 : 2;
  constexpr uint16_t WE_BLKS = (Dim == 16) ? 96 : 384;
  constexpr uint16_t WN_BLKS = (Dim == 16) ? 64 : 256;
  constexpr uint16_t B_BLKS = (Dim == 16) ? 2 : 4;
  InitVecMask();
  int32_t vid = static_cast<int32_t>(get_block_idx());
  int32_t n0 = 0, n1 = 0;
  PartitionRange(vid, a.nBase, a.nRem, n0, n1);
  int32_t cn = n1 - n0;
  if (cn <= 0) {
    return;
  }
  SmallMcUb u = MakeSmallMcUb<Dim>();
  const __gm__ int32_t* ei = reinterpret_cast<const __gm__ int32_t*>(eiGm);
  copy_gm_to_ubuf(u.nodeUb, reinterpret_cast<__gm__ float*>(nodeGm), 0, 1, static_cast<uint16_t>(a.N << ROW_SH), 0, 0);
  copy_gm_to_ubuf(u.weUb, reinterpret_cast<__gm__ float*>(weGm), 0, 1, WE_BLKS, 0, 0);
  copy_gm_to_ubuf(u.wnUb, reinterpret_cast<__gm__ float*>(wnGm), 0, 1, WN_BLKS, 0, 0);
  copy_gm_to_ubuf(u.beUb, reinterpret_cast<__gm__ float*>(beGm), 0, 1, B_BLKS, 0, 0);
  copy_gm_to_ubuf(u.bnUb, reinterpret_cast<__gm__ float*>(bnGm), 0, 1, B_BLKS, 0, 0);
  if (a.E > 0) {
    copy_gm_to_ubuf(u.eaUb, reinterpret_cast<__gm__ float*>(eaGm), 0, 1, static_cast<uint16_t>(a.E << ROW_SH), 0, 0);
    copy_gm_to_ubuf_align_b32(u.srcI, const_cast<__gm__ int32_t*>(ei), 0, 1, static_cast<uint32_t>(a.E << 2), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(u.dstI, const_cast<__gm__ int32_t*>(ei + a.E), 0, 1, static_cast<uint32_t>(a.E << 2), 0, 0, 0, 0);
    copy_gm_to_ubuf(u.iota, const_cast<__gm__ int32_t*>(g_iota256), 0, 1, static_cast<uint16_t>(((a.E + 63) & ~63) >> 3), 0, 0);
  }
  vector_dup(u.aggUb, 0.0f, static_cast<uint8_t>((cn * Dim + 63) >> 6), 1, 1, 8, 0);
  SyncMte2V();
  if (a.E > 0) {
    SmallMcRunEdges<Dim>(u, reinterpret_cast<__gm__ float*>(eoGm), vid, n0, n1, cn, a);
  }
  SmallMcFinishNode<Dim>(u, reinterpret_cast<__gm__ float*>(noGm), n0, cn, a);
}

__aicore__ inline void RunSmall16MultiCore(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR noGm, GM_ADDR eoGm, const SmallArgs& a) {
  RunSmallFixedMultiCoreImpl<16>(nodeGm, eiGm, eaGm, weGm, beGm, wnGm, bnGm, noGm, eoGm, a);
}

__aicore__ inline void RunSmall32MultiCore(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR noGm, GM_ADDR eoGm, const SmallArgs& a) {
#if !defined(ASCENDC_CPU_DEBUG)
  AscendC::ICachePreLoad(2);
#endif
  RunSmallFixedMultiCoreImpl<32>(nodeGm, eiGm, eaGm, weGm, beGm, wnGm, bnGm, noGm, eoGm, a);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
