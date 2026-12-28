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

#include "memp_aiv_dekker_flag.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

struct DekkerSel64Ub {
  __ubuf__ float* wT[2];
  __ubuf__ float* whT;
  __ubuf__ float* wlT;
  __ubuf__ float* xB;
  __ubuf__ float* xhB;
  __ubuf__ float* xlB;
  __ubuf__ float* einUb[2];
  __ubuf__ float* einH;
  __ubuf__ float* einL;
  __ubuf__ float* acc;
  __ubuf__ float* p;
  __ubuf__ float* t0;
  __ubuf__ float* t1;
  __ubuf__ float* t2;
  __ubuf__ float* t3;
  __ubuf__ float* sUb;
  __ubuf__ float* vUb;
  __ubuf__ float* uUb;
};

MESH_INLINE DekkerSel64Ub MakeDekkerSel64Ub() {
  DekkerSel64Ub u{};
  u.wT[0] = reinterpret_cast<__ubuf__ float*>(0x00100);
  u.wT[1] = reinterpret_cast<__ubuf__ float*>(0x02100);
  u.whT = reinterpret_cast<__ubuf__ float*>(0x04100);
  u.wlT = reinterpret_cast<__ubuf__ float*>(0x06100);
  u.xB = reinterpret_cast<__ubuf__ float*>(0x08200);
  u.xhB = reinterpret_cast<__ubuf__ float*>(0x0D200);
  u.xlB = reinterpret_cast<__ubuf__ float*>(0x12200);
  u.einUb[0] = reinterpret_cast<__ubuf__ float*>(0x17200);
  u.einUb[1] = reinterpret_cast<__ubuf__ float*>(0x17C00);
  u.einH = reinterpret_cast<__ubuf__ float*>(0x18600);
  u.einL = reinterpret_cast<__ubuf__ float*>(0x19000);
  u.acc = reinterpret_cast<__ubuf__ float*>(0x19A00);
  u.p = reinterpret_cast<__ubuf__ float*>(0x1AF00);
  u.t0 = reinterpret_cast<__ubuf__ float*>(0x1C400);
  u.t1 = reinterpret_cast<__ubuf__ float*>(0x1D900);
  u.t2 = reinterpret_cast<__ubuf__ float*>(0x1ED00);
  u.t3 = reinterpret_cast<__ubuf__ float*>(0x20100);
  u.sUb = reinterpret_cast<__ubuf__ float*>(0x21500);
  u.vUb = reinterpret_cast<__ubuf__ float*>(0x22A00);
  u.uUb = reinterpret_cast<__ubuf__ float*>(0x23E00);
  return u;
}

MESH_INLINE void DekkerSplitBrcbGemm(const DekkerSel64Ub& u, int32_t sl, int32_t rb, int32_t kc) {
  VeltkampSplit64Sel(u.whT, u.wlT, u.wT[sl], static_cast<uint8_t>(kc));
  uint8_t einReps = static_cast<uint8_t>((rb * 32 + 63) >> 6);
  VeltkampSplit64Sel(u.einH, u.einL, u.einUb[sl], einReps);
  uint8_t bReps = static_cast<uint8_t>(rb * 4);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.xB), reinterpret_cast<__ubuf__ uint32_t*>(u.einUb[sl]), 1, 8, bReps);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.xhB), reinterpret_cast<__ubuf__ uint32_t*>(u.einH), 1, 8, bReps);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(u.xlB), reinterpret_cast<__ubuf__ uint32_t*>(u.einL), 1, 8, bReps);
  pipe_barrier(PIPE_V);
  DekkerGemmK32Sel(u.acc, u.xB, u.xhB, u.xlB, u.wT[sl], u.whT, u.wlT, u.p, u.t0, u.t1, u.t2, u.t3, u.sUb, u.vUb, u.uUb, rb, kc);
}

MESH_INLINE void DekkerEdgeLoadKTile64(
    const DekkerSel64Ub& u, const __gm__ float* node, const __gm__ float* ea, const __gm__ float* We,
    const __ubuf__ int32_t* refE, const __ubuf__ int32_t* refS, const __ubuf__ int32_t* refD,
    int32_t b0, int32_t rb, int32_t N, int32_t kN, int32_t sl) {
  copy_gm_to_ubuf(u.wT[sl], const_cast<__gm__ float*>(We + static_cast<int64_t>(kN) * 64), 0, 1, 256, 0, 0);
  if (kN < 64) {
    for (int32_t r = 0; r < rb; ++r) {
      int32_t s = refS[b0 + r];
      if ((s | (N - 1 - s)) >= 0) {
        copy_gm_to_ubuf(u.einUb[sl] + (r << 5), const_cast<__gm__ float*>(node + static_cast<int64_t>(s) * 64 + kN), 0, 1, 4, 0, 0);
      }
    }
  } else if (kN < 128) {
    int32_t off = kN - 64;
    for (int32_t r = 0; r < rb; ++r) {
      int32_t d = refD[b0 + r];
      if ((d | (N - 1 - d)) >= 0) {
        copy_gm_to_ubuf(u.einUb[sl] + (r << 5), const_cast<__gm__ float*>(node + static_cast<int64_t>(d) * 64 + off), 0, 1, 4, 0, 0);
      }
    }
  } else {
    int32_t off = kN - 128;
    for (int32_t r = 0; r < rb; ++r) {
      copy_gm_to_ubuf(u.einUb[sl] + (r << 5), const_cast<__gm__ float*>(ea + static_cast<int64_t>(refE[b0 + r]) * 64 + off), 0, 1, 4, 0, 0);
    }
  }
}

MESH_INLINE float DekkerReadEdgeScalar(
    const __gm__ float* node, const __gm__ float* ea,
    int32_t s, int32_t d, int32_t e, int32_t dn, int32_t de, int32_t kk) {
  if (kk < dn) { return node[static_cast<int64_t>(s) * dn + kk]; }
  if (kk < 2 * dn) { return node[static_cast<int64_t>(d) * dn + (kk - dn)]; }
  return ea[static_cast<int64_t>(e) * de + (kk - 2 * dn)];
}

MESH_INLINE void DekkerEdgeFillGeneralK(
    const DekkerSel64Ub& u, const __gm__ float* node, const __gm__ float* ea, const __gm__ float* We,
    const __ubuf__ int32_t* refE, const __ubuf__ int32_t* refS, const __ubuf__ int32_t* refD,
    int32_t b0, int32_t rb, int32_t N, int32_t dn, int32_t de, int32_t k0, int32_t kc) {
  VecZeroF32(u.wT[0], static_cast<uint32_t>(kc * 64));
  pipe_barrier(PIPE_V);
  SyncVMte2();
  for (int32_t kr = 0; kr < kc; ++kr) {
    CopyGmToUb1DF32(u.wT[0] + (kr << 6), We + static_cast<int64_t>(k0 + kr) * de, de);
  }
  for (int32_t r = 0; r < rb; ++r) {
    int32_t s = refS[b0 + r], d = refD[b0 + r], e = refE[b0 + r];
    bool ok = ((s | d | (N - 1 - s) | (N - 1 - d)) >= 0);
    for (int32_t kr = 0; kr < kc; ++kr) {
      u.einUb[0][(r << 5) + kr] = ok ? DekkerReadEdgeScalar(node, ea, s, d, e, dn, de, k0 + kr) : 0.0f;
    }
  }
  SyncSV();
  SyncMte2V();
}

MESH_INLINE void DekkerEdgeRunFast64(
    const DekkerSel64Ub& u, const __gm__ float* node, const __gm__ float* ea, const __gm__ float* We,
    const __ubuf__ int32_t* refE, const __ubuf__ int32_t* refS, const __ubuf__ int32_t* refD,
    int32_t b0, int32_t rb, int32_t N, int32_t numK) {
  SyncVMte2();
  DekkerEdgeLoadKTile64(u, node, ea, We, refE, refS, refD, b0, rb, N, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  for (int32_t kt = 0; kt < numK; ++kt) {
    int32_t sl = kt & 1, nsl = sl ^ 1;
    if (kt + 1 < numK) {
      if (kt >= 1) { wait_flag(PIPE_V, PIPE_MTE2, AivEv01(nsl)); }
      DekkerEdgeLoadKTile64(u, node, ea, We, refE, refS, refD, b0, rb, N, (kt + 1) << 5, nsl);
      set_flag(PIPE_MTE2, PIPE_V, AivEv01(nsl));
    }
    wait_flag(PIPE_MTE2, PIPE_V, AivEv01(sl));
    DekkerSplitBrcbGemm(u, sl, rb, 32);
    set_flag(PIPE_V, PIPE_MTE2, AivEv01(sl));
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
}

MESH_INLINE void DekkerEdgeStoreBatch(
    __gm__ float* edgeOut, __ubuf__ float* acc,
    const __ubuf__ int32_t* refE, const __ubuf__ int32_t* refS, const __ubuf__ int32_t* refD,
    int32_t b0, int32_t rb, int32_t N, int32_t de, bool eoAligned64) {
  SyncVMte3();
  for (int32_t r = 0; r < rb; ++r) {
    int32_t e = refE[b0 + r], s = refS[b0 + r], d = refD[b0 + r];
    if ((s | d | (N - 1 - s) | (N - 1 - d)) >= 0) {
      if (eoAligned64) { copy_ubuf_to_gm(edgeOut + (static_cast<int64_t>(e) << 6), acc + (r << 6), 0, 1, 8, 0, 0); }
      else { CopyUbToGm1DF32(edgeOut + static_cast<int64_t>(e) * de, acc + (r << 6), de); }
    }
  }
  SyncMte3V();
}

MESH_NOINLINE void DekkerRefineEdgeBatch64Ub(
    const __gm__ float* node, const __gm__ float* ea, const __gm__ float* We, __gm__ float* edgeOut,
    __ubuf__ float* beUb, __ubuf__ float* tanhScr,
    const __ubuf__ int32_t* refE, const __ubuf__ int32_t* refS, const __ubuf__ int32_t* refD, int32_t cnt,
    int32_t N, int32_t dn, int32_t de, int32_t act) {
  InitVecMask();
  DekkerSel64Ub u = MakeDekkerSel64Ub();
  int32_t Ke = 2 * dn + de;
  bool fast64 = (dn == 64 && de == 64);
  bool eoAligned64 = fast64 && ((reinterpret_cast<uint64_t>(edgeOut) & 31ULL) == 0ULL);
  for (int32_t b0 = 0; b0 < cnt; b0 += 20) {
    int32_t rb = AivMin(cnt - b0, 20);
    vector_dup(u.acc, 0.0f, static_cast<uint8_t>(rb), 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    if (fast64) {
      DekkerEdgeRunFast64(u, node, ea, We, refE, refS, refD, b0, rb, N, Ke >> 5);
    } else {
      for (int32_t k0 = 0; k0 < Ke; k0 += 32) {
        int32_t kc = AivMin(Ke - k0, 32);
        DekkerEdgeFillGeneralK(u, node, ea, We, refE, refS, refD, b0, rb, N, dn, de, k0, kc);
        DekkerSplitBrcbGemm(u, 0, rb, kc);
      }
    }
    vadd(u.acc, u.acc, beUb, static_cast<uint8_t>(rb), 1, 1, 1, 8, 8, 0);
    pipe_barrier(PIPE_V);
    VecActivateF32(u.acc, u.acc, tanhScr, static_cast<uint32_t>(rb * 64), act);
    pipe_barrier(PIPE_V);
    DekkerEdgeStoreBatch(edgeOut, u.acc, refE, refS, refD, b0, rb, N, de, eoAligned64);
  }
}

MESH_INLINE void DekkerNodeLoadKTile64(
    const DekkerSel64Ub& u, const __gm__ float* node, const __gm__ float* Wn,
    const __ubuf__ int32_t* refN, int32_t rb, int32_t kN, int32_t sl) {
  copy_gm_to_ubuf(u.wT[sl], const_cast<__gm__ float*>(Wn + static_cast<int64_t>(kN) * 64), 0, 1, 256, 0, 0);
  if (kN < 64) {
    for (int32_t r = 0; r < rb; ++r) {
      copy_gm_to_ubuf(u.einUb[sl] + (r << 5), const_cast<__gm__ float*>(node + static_cast<int64_t>(refN[r]) * 64 + kN), 0, 1, 4, 0, 0);
    }
  }
}

MESH_INLINE void DekkerNodeRunFast64(
    const DekkerSel64Ub& u, const __gm__ float* node, const __gm__ float* Wn,
    const __ubuf__ int32_t* refN, const __ubuf__ float* aggRefUb, int32_t rb) {
  SyncVMte2();
  DekkerNodeLoadKTile64(u, node, Wn, refN, rb, 0, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  for (int32_t kt = 0; kt < 4; ++kt) {
    int32_t sl = kt & 1, nsl = sl ^ 1;
    if (kt + 1 < 4) {
      if (kt >= 1) { wait_flag(PIPE_V, PIPE_MTE2, AivEv01(nsl)); }
      DekkerNodeLoadKTile64(u, node, Wn, refN, rb, (kt + 1) << 5, nsl);
      set_flag(PIPE_MTE2, PIPE_V, AivEv01(nsl));
    }
    wait_flag(PIPE_MTE2, PIPE_V, AivEv01(sl));
    if (kt >= 2) {
      int32_t off = (kt - 2) << 5;
      SetLaneMask(32u);
      for (int32_t r = 0; r < rb; ++r) {
        vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.einUb[sl] + (r << 5)),
              reinterpret_cast<__ubuf__ uint32_t*>(const_cast<__ubuf__ float*>(aggRefUb) + (r << 6) + off), 1, 1, 1, 8, 8);
      }
      SetFullMask();
      pipe_barrier(PIPE_V);
    }
    DekkerSplitBrcbGemm(u, sl, rb, 32);
    set_flag(PIPE_V, PIPE_MTE2, AivEv01(sl));
  }
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID1);
}

MESH_INLINE void DekkerNodeRunGeneral(
    const DekkerSel64Ub& u, const __gm__ float* node, const __gm__ float* Wn,
    const __ubuf__ int32_t* refN, const __ubuf__ float* aggRefUb, int32_t rb, int32_t dn, int32_t de) {
  int32_t Kn = dn + de;
  for (int32_t k0 = 0; k0 < Kn; k0 += 32) {
    int32_t kc = AivMin(Kn - k0, 32);
    VecZeroF32(u.wT[0], static_cast<uint32_t>(kc * 64));
    pipe_barrier(PIPE_V);
    SyncVMte2();
    for (int32_t kr = 0; kr < kc; ++kr) {
      CopyGmToUb1DF32(u.wT[0] + (kr << 6), Wn + static_cast<int64_t>(k0 + kr) * dn, dn);
    }
    for (int32_t r = 0; r < rb; ++r) {
      int32_t n = refN[r];
      for (int32_t kr = 0; kr < kc; ++kr) {
        int32_t kk = k0 + kr;
        u.einUb[0][(r << 5) + kr] = (kk < dn) ? node[static_cast<int64_t>(n) * dn + kk] : aggRefUb[(r << 6) + (kk - dn)];
      }
    }
    SyncSV();
    SyncMte2V();
    DekkerSplitBrcbGemm(u, 0, rb, kc);
  }
}

MESH_NOINLINE void DekkerRefineNodeBatch64Ub(
    const __gm__ float* node, const __gm__ float* Wn, __gm__ float* nodeOut,
    __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    const __ubuf__ int32_t* refN, const __ubuf__ float* aggRefUb, int32_t rb,
    int32_t dn, int32_t de, int32_t act, int32_t residual) {
  InitVecMask();
  DekkerSel64Ub u = MakeDekkerSel64Ub();
  bool fast64 = (dn == 64 && de == 64);
  bool noAligned64 = fast64 && ((reinterpret_cast<uint64_t>(nodeOut) & 31ULL) == 0ULL);
  vector_dup(u.acc, 0.0f, static_cast<uint8_t>(rb), 1, 1, 8, 0);
  pipe_barrier(PIPE_V);
  if (fast64) {
    DekkerNodeRunFast64(u, node, Wn, refN, aggRefUb, rb);
  } else {
    DekkerNodeRunGeneral(u, node, Wn, refN, aggRefUb, rb, dn, de);
  }
  vadd(u.acc, u.acc, bnUb, static_cast<uint8_t>(rb), 1, 1, 1, 8, 8, 0);
  pipe_barrier(PIPE_V);
  VecActivateF32(u.acc, u.acc, tanhScr, static_cast<uint32_t>(rb * 64), act);
  pipe_barrier(PIPE_V);
  if (residual) {
    SyncVMte2();
    for (int32_t r = 0; r < rb; ++r) {
      if (fast64) { copy_gm_to_ubuf(u.p + (r << 6), const_cast<__gm__ float*>(node + static_cast<int64_t>(refN[r]) * 64), 0, 1, 8, 0, 0); }
      else { CopyGmToUb1DF32(u.p + (r << 6), node + static_cast<int64_t>(refN[r]) * dn, dn); }
    }
    SyncMte2V();
    vadd(u.acc, u.acc, u.p, static_cast<uint8_t>(rb), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  SyncVMte3();
  for (int32_t r = 0; r < rb; ++r) {
    if (noAligned64) { copy_ubuf_to_gm(nodeOut + (static_cast<int64_t>(refN[r]) << 6), u.acc + (r << 6), 0, 1, 8, 0, 0); }
    else { CopyUbToGm1DF32(nodeOut + static_cast<int64_t>(refN[r]) * dn, u.acc + (r << 6), dn); }
  }
  SyncMte3V();
}

MESH_INLINE void DekkerAccumIncomingRow(
    const __gm__ float* edgeOut, __ubuf__ float* tmpF1, __ubuf__ int32_t* iotaUb,
    __ubuf__ int32_t* srcUb, __ubuf__ int32_t* inE, __ubuf__ uint8_t* m0,
    __ubuf__ float* eoRow, __ubuf__ float* dstAgg,
    int32_t targetNode, int32_t eBase, int32_t ec, uint8_t er, int32_t N, int32_t de) {
  vcmpvs_eq(m0, tmpF1, static_cast<float>(targetNode), er, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(ec));
  vreducev2(reinterpret_cast<__ubuf__ uint32_t*>(inE), reinterpret_cast<__ubuf__ uint32_t*>(iotaUb),
            reinterpret_cast<__ubuf__ uint32_t*>(m0), 1, 1, 0, 8, 0);
  SyncVS();
  int32_t deg = static_cast<int32_t>(get_rsvd_cnt());
  InitVecMask();
  for (int32_t k = 0; k < deg; ++k) {
    int32_t loc = inE[k], s = srcUb[loc];
    if ((s | (N - 1 - s)) >= 0) {
      SyncVMte2();
      CopyGmToUb1DF32(eoRow, edgeOut + static_cast<int64_t>(eBase + loc) * de, de);
      SyncMte2V();
      vadd(dstAgg, dstAgg, eoRow, 1, 1, 1, 1, 8, 8, 8);
      pipe_barrier(PIPE_V);
    }
  }
}

MESH_INLINE void DekkerAccumIncomingBatch(
    const __gm__ int32_t* ei, const __gm__ float* edgeOut,
    const __ubuf__ int32_t* batchN, __ubuf__ float* aggRefUb,
    int32_t rb, int32_t N, int32_t E, int32_t de) {
  __ubuf__ int32_t* iotaUb = reinterpret_cast<__ubuf__ int32_t*>(0x04000);
  __ubuf__ int32_t* srcUb = reinterpret_cast<__ubuf__ int32_t*>(0x08000);
  __ubuf__ int32_t* dstUb = reinterpret_cast<__ubuf__ int32_t*>(0x0C000);
  __ubuf__ float* tmpF1 = reinterpret_cast<__ubuf__ float*>(0x14000);
  __ubuf__ float* eoRow = reinterpret_cast<__ubuf__ float*>(0x18000);
  __ubuf__ int32_t* inE = reinterpret_cast<__ubuf__ int32_t*>(0x18400);
  __ubuf__ uint8_t* m0 = reinterpret_cast<__ubuf__ uint8_t*>(0x20000);
  SyncVMte2();
  CopyGmToUb1DI32(iotaUb, g_iota256, 256);
  VecZeroF32(aggRefUb, static_cast<uint32_t>(rb * 64));
  SyncMte2V();
  int32_t limE = Align64(AivMin(E, 4096));
  for (int32_t st = 256; st < limE; st <<= 1) {
    vadds(iotaUb + st, iotaUb, st, static_cast<uint8_t>(st >> 6), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  }
  for (int32_t eBase = 0; eBase < E; eBase += 4096) {
    int32_t ec = AivMin(E - eBase, 4096);
    uint8_t er = static_cast<uint8_t>((ec + 63) >> 6);
    SyncVMte2();
    CopyGmToUb1DI32(srcUb, ei + eBase, ec);
    CopyGmToUb1DI32(dstUb, ei + E + eBase, ec);
    SyncMte2V();
    vconv_s322f32r(tmpF1, dstUb, er, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    for (int32_t r = 0; r < rb; ++r) {
      DekkerAccumIncomingRow(edgeOut, tmpF1, iotaUb, srcUb, inE, m0, eoRow, aggRefUb + (r << 6),
                             batchN[r], eBase, ec, er, N, de);
    }
  }
}

MESH_NOINLINE void DekkerRefineAll64Ub(
    const __gm__ float* node, const __gm__ int32_t* ei, const __gm__ float* ea,
    const __gm__ float* We, const __gm__ float* Wn,
    __gm__ float* nodeOut, __gm__ float* edgeOut,
    __ubuf__ float* beUb, __ubuf__ float* bnUb, __ubuf__ float* tanhScr,
    int32_t vid, int32_t nAivs, int32_t N, int32_t E, int32_t dn, int32_t de,
    int32_t act, int32_t residual) {
  InitVecMask();
  __ubuf__ int32_t* myE = reinterpret_cast<__ubuf__ int32_t*>(0x27800);
  __ubuf__ int32_t* myS = reinterpret_cast<__ubuf__ int32_t*>(0x28000);
  __ubuf__ int32_t* myD = reinterpret_cast<__ubuf__ int32_t*>(0x28800);
  int32_t e0 = (E * vid) / nAivs;
  int32_t e1 = (E * (vid + 1)) / nAivs;
  for (int32_t eb = e0; eb < e1; eb += 20) {
    int32_t ec = AivMin(e1 - eb, 20);
    SyncVMte2();
    CopyGmToUb1DI32(myS, ei + eb, ec);
    CopyGmToUb1DI32(myD, ei + E + eb, ec);
    SyncMte2S();
    for (int32_t i = 0; i < ec; ++i) { myE[i] = eb + i; }
    SyncSV();
    DekkerRefineEdgeBatch64Ub(node, ea, We, edgeOut, beUb, tanhScr, myE, myS, myD, ec, N, dn, de, act);
  }
  pipe_barrier(PIPE_ALL);
  if (nAivs > 1) { AscendC::SyncAll<true>(); InitVecMask(); }
  int32_t n0 = (N * vid) / nAivs;
  int32_t n1 = (N * (vid + 1)) / nAivs;
  __ubuf__ float* aggRefUb = reinterpret_cast<__ubuf__ float*>(0x28000);
  for (int32_t nb = n0; nb < n1; nb += 20) {
    int32_t rb = AivMin(n1 - nb, 20);
    for (int32_t r = 0; r < rb; ++r) { myE[r] = nb + r; }
    DekkerAccumIncomingBatch(ei, edgeOut, myE, aggRefUb, rb, N, E, de);
    DekkerRefineNodeBatch64Ub(node, Wn, nodeOut, bnUb, tanhScr, myE, aggRefUb, rb, dn, de, act, residual);
  }
  pipe_barrier(PIPE_ALL);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
