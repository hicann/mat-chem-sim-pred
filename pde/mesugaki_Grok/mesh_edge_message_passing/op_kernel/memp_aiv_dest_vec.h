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

struct DestVecUb {
  __ubuf__ float* nodeRaw;
  __ubuf__ float* eaRaw;
  __ubuf__ float* weUb;
  __ubuf__ float* aBcast;
  __ubuf__ float* pScr;
  __ubuf__ float* dstNodeUb;
  __ubuf__ float* pDstUb;
  __ubuf__ float* aggUb;
  __ubuf__ float* eoUb;
  __ubuf__ float* srcHitUb;
  __ubuf__ float* eaHitUb;
  __ubuf__ uint32_t* offUb;
  __ubuf__ int32_t* hitE;
  __ubuf__ int32_t* hitD;
  __ubuf__ int32_t* hitS;
  __ubuf__ float* beUb;
  __ubuf__ float* bnUb;
  __ubuf__ float* actBe;
  __ubuf__ int32_t* srcI;
  __ubuf__ int32_t* dstI;
  __ubuf__ int32_t* iotaUb;
  __ubuf__ float* dstF;
  __ubuf__ uint8_t* mGe;
  __ubuf__ uint8_t* mLt;
  __ubuf__ float* statUb;
};

struct DestVecCfg {
  int32_t vid;
  int32_t n0;
  int32_t n1;
  int32_t cn;
  int32_t dnp;
  int32_t dep;
  int32_t weRows;
  int32_t wnRows;
  int32_t weAlignedF;
  bool weIsAligned;
  bool wnIsAligned;
  bool preloadWn;
  bool wnInBcast;
  bool eaIsAll;
  bool eoAligned;
};

MESH_INLINE DestVecUb MakeDestVecUb() {
  return DestVecUb{
      reinterpret_cast<__ubuf__ float*>(0x00000), reinterpret_cast<__ubuf__ float*>(0x08000),
      reinterpret_cast<__ubuf__ float*>(0x10100), reinterpret_cast<__ubuf__ float*>(0x1C200),
      reinterpret_cast<__ubuf__ float*>(0x20200), reinterpret_cast<__ubuf__ float*>(0x24200),
      reinterpret_cast<__ubuf__ float*>(0x26200), reinterpret_cast<__ubuf__ float*>(0x28200),
      reinterpret_cast<__ubuf__ float*>(0x2A200), reinterpret_cast<__ubuf__ float*>(0x2B200),
      reinterpret_cast<__ubuf__ float*>(0x2C200), reinterpret_cast<__ubuf__ uint32_t*>(0x2D200),
      reinterpret_cast<__ubuf__ int32_t*>(0x2DA00), reinterpret_cast<__ubuf__ int32_t*>(0x2E200),
      reinterpret_cast<__ubuf__ int32_t*>(0x2EA00), reinterpret_cast<__ubuf__ float*>(0x2F200),
      reinterpret_cast<__ubuf__ float*>(0x2F300), reinterpret_cast<__ubuf__ float*>(0x2F400),
      reinterpret_cast<__ubuf__ int32_t*>(0x20200), reinterpret_cast<__ubuf__ int32_t*>(0x20A00),
      reinterpret_cast<__ubuf__ int32_t*>(0x21200), reinterpret_cast<__ubuf__ float*>(0x21A00),
      reinterpret_cast<__ubuf__ uint8_t*>(0x22200), reinterpret_cast<__ubuf__ uint8_t*>(0x22300),
      reinterpret_cast<__ubuf__ float*>(0x22400)};
}

MESH_INLINE void DestVecLoadInputs(
    const DestVecUb& u, const DestVecCfg& c, const DestArgs& a,
    const __gm__ float* node, const __gm__ int32_t* ei, const __gm__ float* ea,
    const __gm__ float* We, const __gm__ float* be, const __gm__ float* Wn, const __gm__ float* bn) {
  VecZeroF32(u.beUb, 64u);
  VecZeroF32(u.bnUb, 64u);
  VecZeroF32(u.aggUb, static_cast<uint32_t>(c.cn * c.dep));
  if ((a.E & 63) != 0) {
    vector_dup(u.dstI + ((a.E >> 6) << 6), 0, 1, 1, 1, 8, 0);
  }
  pipe_barrier(PIPE_V);
  SyncVMte2();
  CopyGmToUb1DF32(u.nodeRaw, node, a.N * a.dn);
  if (c.eaIsAll) {
    CopyGmToUb1DF32(u.eaRaw, ea, a.E * a.de);
  }
  CopyGmToUb1DF32(c.weIsAligned ? u.weUb : u.aBcast, We, c.weRows * a.de);
  if (c.preloadWn && c.wnIsAligned) {
    CopyGmToUb1DF32(u.weUb + c.weAlignedF, Wn, c.wnRows * a.dn);
  } else if (c.wnInBcast) {
    CopyGmToUb1DF32(u.aBcast + Align8(c.weRows * a.de), Wn, c.wnRows * a.dn);
  }
  if (!c.weIsAligned || !c.wnIsAligned) {
    CopyGmToUb1DI32(reinterpret_cast<__ubuf__ int32_t*>(u.offUb), g_iota64, 64);
  }
  CopyGmToUb1DF32(u.beUb, be, a.de);
  CopyGmToUb1DF32(u.bnUb, bn, a.dn);
  CopyGmToUb1DI32(u.srcI, ei, a.E);
  CopyGmToUb1DI32(u.dstI, ei + a.E, a.E);
  copy_gm_to_ubuf(u.iotaUb, const_cast<__gm__ int32_t*>(g_iota256), 0, 1,
                  static_cast<uint16_t>(((a.E < 256 ? Align64(a.E) : 256)) >> 3), 0, 0);
  SyncMte2V();
}

MESH_INLINE void DestVecWriteOob(
    const DestVecUb& u, const DestVecCfg& c, const DestArgs& a, __gm__ float* edgeOut, uint8_t repE) {
  vcmin(u.statUb, u.dstF, repE, 1, 1, 8, Order_t::ONLY_VALUE);
  vcmax(u.statUb + 64, u.dstF, repE, 1, 1, 8, Order_t::ONLY_VALUE);
  pipe_barrier(PIPE_V);
  if (repE > 1) {
    SetLaneMask(static_cast<uint32_t>(repE));
    vcmin(u.statUb, u.statUb, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    vcmax(u.statUb + 64, u.statUb + 64, 1, 1, 1, 8, Order_t::ONLY_VALUE);
    SetFullMask();
  }
  SyncVS();
  if (u.statUb[0] < 0.0f || u.statUb[64] >= static_cast<float>(a.N)) {
    VecActivateF32(u.actBe, u.beUb, u.dstNodeUb, static_cast<uint32_t>(c.dep), a.act);
    pipe_barrier(PIPE_V);
    SyncVMte3();
    for (int32_t q = 0; q < a.E; ++q) {
      int32_t dq = u.dstI[q];
      if ((dq | (a.N - 1 - dq)) < 0) {
        CopyUbToGm1DF32(edgeOut + static_cast<int64_t>(q) * a.de, u.actBe, a.de);
      }
    }
    SyncMte3V();
  }
}

MESH_INLINE int32_t DestVecFilterHits(
    const DestVecUb& u, const DestVecCfg& c, const DestArgs& a, __gm__ float* edgeOut) {
  uint8_t repE = static_cast<uint8_t>((a.E + 63) >> 6);
  if (a.E > 256) {
    vadds(u.iotaUb + 256, u.iotaUb, 256, static_cast<uint8_t>((a.E - 256 + 63) >> 6), 1, 1, 8, 8);
  }
  vconv_s322f32r(u.dstF, u.dstI, repE, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  if (c.vid == 0) {
    DestVecWriteOob(u, c, a, edgeOut, repE);
  }
  vcmpvs_ge(u.mGe, u.dstF, static_cast<float>(c.n0), repE, 1, 1, 8, 8);
  vcmpvs_lt(u.mLt, u.dstF, static_cast<float>(c.n1), repE, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(u.mGe), reinterpret_cast<__ubuf__ uint16_t*>(u.mGe),
       reinterpret_cast<__ubuf__ uint16_t*>(u.mLt), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(a.E));
  vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(u.hitE), reinterpret_cast<__ubuf__ uint32_t*>(u.iotaUb),
            reinterpret_cast<__ubuf__ uint32_t*>(u.mGe), 1, 1, 0, 8, 0);
  SyncVS();
  int32_t hits = static_cast<int32_t>(get_rsvd_cnt());
  InitVecMask();
  if (hits > 0) {
    FilterDstGatherHits<true, false>(u.hitE, u.hitD, u.hitS, u.dstI, u.srcI, u.dstF, hits);
    vadds(u.hitD, u.hitD, -c.n0, static_cast<uint8_t>((hits + 63) >> 6), 1, 1, 8, 8);
    set_flag(PIPE_V, PIPE_S, EVENT_ID1);
  }
  return hits;
}

MESH_INLINE void DestVecPrepDstNode(
    const DestVecUb& u, const DestVecCfg& c, const DestArgs& a, int32_t hits, bool& wnPreUnpacked) {
  wnPreUnpacked = c.preloadWn && c.wnIsAligned;
  if (!c.weIsAligned || !c.wnIsAligned) {
    BuildGatherPhaseTableFromIota(u.offUb);
  }
  if (!c.weIsAligned && hits > 0) {
    UnpackWeightsUb(u.weUb, u.aBcast, u.offUb, c.weRows, a.de, c.dep);
  }
  if (c.wnInBcast) {
    UnpackWeightsUb(u.weUb + c.weAlignedF, u.aBcast + Align8(c.weRows * a.de), u.offUb, c.wnRows, a.dn, c.dnp);
    wnPreUnpacked = true;
  }
  if (c.wnIsAligned) {
    VecCopyF32(u.dstNodeUb, u.nodeRaw + c.n0 * a.dn, static_cast<uint32_t>(c.cn * a.dn));
  } else {
    VecZeroF32(u.dstNodeUb, static_cast<uint32_t>(c.cn * c.dnp));
    pipe_barrier(PIPE_V);
    uint32_t rowBytes = static_cast<uint32_t>(a.dn << 2);
    uint32_t rawBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(u.nodeRaw));
    if (a.dn < 64) {
      SetLaneMask(static_cast<uint32_t>(a.dn));
    }
    for (int32_t q = 0; q < c.cn; ++q) {
      uint32_t bo = static_cast<uint32_t>(c.n0 + q) * rowBytes;
      vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.dstNodeUb + q * c.dnp), u.offUb + ((bo & 31u) << 4), rawBase + (bo & ~31u), 8, 1);
    }
    if (a.dn < 64) {
      SetFullMask();
    }
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void DestVecLoadEaFallback(
    const DestVecUb& u, const DestVecCfg& c, const DestArgs& a, const __gm__ float* ea,
    int32_t h0, int32_t hb, bool& anyBad) {
  if ((a.de & 7) != 0) {
    VecZeroF32(u.eaHitUb, static_cast<uint32_t>(hb * c.dep));
    pipe_barrier(PIPE_V);
  }
  SyncVMte2();
  for (int32_t q = 0; q < hb; ++q) {
    int32_t sq = u.hitS[h0 + q];
    if ((sq | (a.N - 1 - sq)) >= 0) {
      CopyGmToUb1DF32(u.eaHitUb + q * c.dep, ea + static_cast<int64_t>(u.hitE[h0 + q]) * a.de, a.de);
    } else {
      anyBad = true;
    }
  }
  SyncMte2V();
}

MESH_INLINE void DestVecGatherEoAndEa(
    const DestVecUb& u, const DestVecCfg& c, const DestArgs& a, const __gm__ float* ea,
    int32_t h0, int32_t hb, bool& anyBad) {
  if (!c.eaIsAll) {
    DestVecLoadEaFallback(u, c, a, ea, h0, hb, anyBad);
  }
  uint32_t eaRawBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(u.eaRaw));
  uint32_t deBytes = static_cast<uint32_t>(a.de << 2);
  if (c.dep < 64) { SetLaneMask(static_cast<uint32_t>(c.dep)); }
  for (int32_t q = 0; q < hb; ++q) {
    int32_t sq = u.hitS[h0 + q];
    if ((sq | (a.N - 1 - sq)) >= 0) {
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.eoUb + q * c.dep),
            reinterpret_cast<__ubuf__ uint32_t*>(u.pDstUb + u.hitD[h0 + q] * c.dep), 1, 1, 1, 8, 8);
      if (c.eaIsAll && c.weIsAligned) {
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.eaHitUb + q * c.dep),
              reinterpret_cast<__ubuf__ uint32_t*>(u.eaRaw + u.hitE[h0 + q] * a.de), 1, 1, 1, 8, 8);
      } else if (c.eaIsAll) {
        uint32_t bo = static_cast<uint32_t>(u.hitE[h0 + q]) * deBytes;
        vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.eaHitUb + q * c.dep), u.offUb + ((bo & 31u) << 4), eaRawBase + (bo & ~31u), 8, 1);
      }
    } else {
      anyBad = true;
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.eoUb + q * c.dep), reinterpret_cast<__ubuf__ uint32_t*>(u.beUb), 1, 1, 1, 8, 8);
      vector_dup(u.eaHitUb + q * c.dep, 0.0f, 1, 1, 1, 8, 0);
    }
  }
  if (c.dep < 64) { SetFullMask(); }
}

MESH_INLINE void DestVecGatherSrc(const DestVecUb& u, const DestVecCfg& c, const DestArgs& a, int32_t h0, int32_t hb) {
  uint32_t nodeRawBase = static_cast<uint32_t>(reinterpret_cast<uint64_t>(u.nodeRaw));
  uint32_t dnBytes = static_cast<uint32_t>(a.dn << 2);
  if (a.dn < 64) {
    SetLaneMask(static_cast<uint32_t>(a.dn));
  }
  for (int32_t q = 0; q < hb; ++q) {
    int32_t sq = u.hitS[h0 + q];
    if ((sq | (a.N - 1 - sq)) < 0) {
      vector_dup(u.srcHitUb + q * c.dnp, 0.0f, 1, 1, 1, 8, 0);
    } else if (c.wnIsAligned) {
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.srcHitUb + q * c.dnp),
            reinterpret_cast<__ubuf__ uint32_t*>(u.nodeRaw + sq * a.dn), 1, 1, 1, 8, 8);
    } else {
      uint32_t bo = static_cast<uint32_t>(sq) * dnBytes;
      vgather(reinterpret_cast<__ubuf__ uint32_t*>(u.srcHitUb + q * c.dnp), u.offUb + ((bo & 31u) << 4), nodeRawBase + (bo & ~31u), 8, 1);
    }
  }
  if (a.dn < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void DestVecStoreAndAggBatch(
    const DestVecUb& u, const DestVecCfg& c, const DestArgs& a, __gm__ float* edgeOut,
    int32_t h0, int32_t hb, bool anyBad) {
  uint16_t deBlks = static_cast<uint16_t>(a.de >> 3);
  SyncVMte3();
  if (c.eoAligned) {
    for (int32_t q = 0; q < hb; ++q) {
      copy_ubuf_to_gm(edgeOut + static_cast<int64_t>(u.hitE[h0 + q]) * a.de, u.eoUb + q * c.dep, 0, 1, deBlks, 0, 0);
    }
  } else {
    for (int32_t q = 0; q < hb; ++q) {
      CopyUbToGm1DF32(edgeOut + static_cast<int64_t>(u.hitE[h0 + q]) * a.de, u.eoUb + q * c.dep, a.de);
    }
  }
  uint64_t seen = 0ULL;
  if (c.dep < 64) {
    SetLaneMask(static_cast<uint32_t>(c.dep));
  }
  for (int32_t q = 0; q < hb; ++q) {
    int32_t sq = u.hitS[h0 + q];
    if (!anyBad || (sq | (a.N - 1 - sq)) >= 0) {
      int32_t dL = u.hitD[h0 + q];
      uint64_t bit = 1ULL << static_cast<uint32_t>(dL & 63);
      if (seen & bit) {
        pipe_barrier(PIPE_V);
        seen = 0ULL;
      }
      seen |= bit;
      vadd(u.aggUb + dL * c.dep, u.aggUb + dL * c.dep, u.eoUb + q * c.dep, 1, 1, 1, 1, 8, 8, 8);
    }
  }
  if (c.dep < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void DestVecFixBadSrc(const DestVecUb& u, int32_t dep, int32_t N, int32_t h0, int32_t hb) {
  if (dep < 64) {
    SetLaneMask(static_cast<uint32_t>(dep));
  }
  for (int32_t q = 0; q < hb; ++q) {
    if ((u.hitS[h0 + q] | (N - 1 - u.hitS[h0 + q])) < 0) {
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.eoUb + q * dep), reinterpret_cast<__ubuf__ uint32_t*>(u.beUb), 1, 1, 1, 8, 8);
    }
  }
  if (dep < 64) {
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

MESH_INLINE void DestVecProcessHits(
    const DestVecUb& u, const DestVecCfg& c, const DestArgs& a,
    const __gm__ float* ea, __gm__ float* edgeOut, int32_t hits) {
  __ubuf__ float* weSrc = u.weUb;
  __ubuf__ float* weDst = u.weUb + a.dn * c.dep;
  __ubuf__ float* weAtt = u.weUb + (2 * a.dn) * c.dep;
  __ubuf__ float* acc1 = u.pScr;
  __ubuf__ float* acc2 = u.pScr + 1024;
  __ubuf__ float* acc3 = u.pScr + 2048;
  Vmla4AccGenUb(u.pDstUb, u.dstNodeUb, weDst, u.aBcast, acc1, acc2, acc3, c.cn, a.dn, c.dnp, c.dep, false);
  VecAddBiasRowsF32(u.pDstUb, u.beUb, c.cn, c.dep);
  pipe_barrier(PIPE_V);
  wait_flag(PIPE_V, PIPE_S, EVENT_ID1);
  for (int32_t h0 = 0; h0 < hits; h0 += 16) {
    int32_t hb = AivMin(hits - h0, 16);
    if (h0 > 0) {
      SyncMte3V();
    }
    bool anyBad = false;
    DestVecGatherEoAndEa(u, c, a, ea, h0, hb, anyBad);
    DestVecGatherSrc(u, c, a, h0, hb);
    Vmla4AccGenUb(u.eoUb, u.srcHitUb, weSrc, u.aBcast, acc1, acc2, acc3, hb, a.dn, c.dnp, c.dep, true);
    Vmla4AccGenUb(u.eoUb, u.eaHitUb, weAtt, u.aBcast, acc1, acc2, acc3, hb, a.de, c.dep, c.dep, true);
    if (anyBad) {
      DestVecFixBadSrc(u, c.dep, a.N, h0, hb);
    }
    VecActivateF32(u.eoUb, u.eoUb, u.aBcast, static_cast<uint32_t>(hb * c.dep), a.act);
    pipe_barrier(PIPE_V);
    DestVecStoreAndAggBatch(u, c, a, edgeOut, h0, hb, anyBad);
  }
}

MESH_INLINE void DestVecFinishNodeMlp(
    const DestVecUb& u, const DestVecCfg& c, const DestArgs& a,
    const __gm__ float* Wn, __gm__ float* nodeOut, bool wnPreUnpacked) {
  __ubuf__ float* wnUb = wnPreUnpacked ? (u.weUb + c.weAlignedF) : u.weUb;
  if (!wnPreUnpacked) {
    SyncVMte2();
    CopyGmToUb1DF32(c.wnIsAligned ? wnUb : u.aBcast, Wn, c.wnRows * a.dn);
    SyncMte2V();
    if (!c.wnIsAligned) {
      UnpackWeightsUb(wnUb, u.aBcast, u.offUb, c.wnRows, a.dn, c.dnp);
    }
  }
  Vmla4AccGenUb(u.pDstUb, u.dstNodeUb, wnUb, u.aBcast, u.pScr, u.pScr + 1024, u.pScr + 2048, c.cn, a.dn, c.dnp, c.dnp, false);
  Vmla4AccGenUb(u.pDstUb, u.aggUb, wnUb + a.dn * c.dnp, u.aBcast, u.pScr, u.pScr + 1024, u.pScr + 2048, c.cn, a.de, c.dep, c.dnp, true);
  VecAddBiasRowsF32(u.pDstUb, u.bnUb, c.cn, c.dnp);
  pipe_barrier(PIPE_V);
  VecActivateF32(u.pDstUb, u.pDstUb, u.aBcast, static_cast<uint32_t>(c.cn * c.dnp), a.act);
  pipe_barrier(PIPE_V);
  if (a.residual) {
    VecAddF32(u.pDstUb, u.pDstUb, u.dstNodeUb, static_cast<uint32_t>(c.cn * c.dnp));
    pipe_barrier(PIPE_V);
  }
  SyncVMte3();
  CopyUbToGm2DF32(nodeOut + static_cast<int64_t>(c.n0) * a.dn, u.pDstUb, c.cn, a.dn, a.dn);
  pipe_barrier(PIPE_ALL);
}

__aicore__ inline void RunDestVec(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR noGm, GM_ADDR eoGm, const DestArgs& a) {
#if !defined(ASCENDC_CPU_DEBUG)
  AscendC::ICachePreLoad(4);
#endif
  InitVecMask();
  int32_t vid = static_cast<int32_t>(get_block_idx());
  int32_t n0 = 0, n1 = 0;
  PartitionRange(vid, a.nBase, a.nRem, n0, n1);
  int32_t cn = n1 - n0;
  if (cn <= 0) {
    return;
  }
  int32_t dnp = Align8(a.dn), dep = Align8(a.de);
  int32_t weRows = 2 * a.dn + a.de, wnRows = a.dn + a.de;
  int32_t weAlignedF = Align64(weRows * dep), wnAlignedF = Align64(wnRows * dnp);
  bool preloadWn = (weAlignedF + wnAlignedF <= 12288);
  bool wnIsAligned = ((a.dn & 7) == 0);
  __gm__ float* edgeOut = reinterpret_cast<__gm__ float*>(eoGm);
  DestVecCfg c{
      vid, n0, n1, cn, dnp, dep, weRows, wnRows, weAlignedF,
      ((a.de & 7) == 0), wnIsAligned, preloadWn,
      preloadWn && !wnIsAligned && (weRows * a.de + wnRows * a.dn <= 4096),
      (a.E * a.de <= 8192),
      ((a.de & 7) == 0) && ((reinterpret_cast<uint64_t>(edgeOut) & 31ULL) == 0ULL)};
  DestVecUb u = MakeDestVecUb();
  const __gm__ float* Wn = reinterpret_cast<const __gm__ float*>(wnGm);
  DestVecLoadInputs(u, c, a, reinterpret_cast<const __gm__ float*>(nodeGm),
                    reinterpret_cast<const __gm__ int32_t*>(eiGm), reinterpret_cast<const __gm__ float*>(eaGm),
                    reinterpret_cast<const __gm__ float*>(weGm), reinterpret_cast<const __gm__ float*>(beGm),
                    Wn, reinterpret_cast<const __gm__ float*>(bnGm));
  int32_t hits = DestVecFilterHits(u, c, a, edgeOut);
  bool wnPreUnpacked = false;
  DestVecPrepDstNode(u, c, a, hits, wnPreUnpacked);
  if (hits > 0) {
    DestVecProcessHits(u, c, a, reinterpret_cast<const __gm__ float*>(eaGm), edgeOut, hits);
  }
  DestVecFinishNodeMlp(u, c, a, Wn, reinterpret_cast<__gm__ float*>(noGm), wnPreUnpacked);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
