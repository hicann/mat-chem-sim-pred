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

__aicore__ inline float ScalarTanhF32(float x) {
  float ax = (x >= 0.0f) ? x : -x;
  if (ax < 0.5f) {
    float u = x * x;
    return x * (945.0f + u * (105.0f + u)) / (945.0f + u * (420.0f + 15.0f * u));
  }
  if (ax >= 10.0f) {
    return (x >= 0.0f) ? 1.0f : -1.0f;
  }
  float t = -2.0f * ax;
  constexpr float INV_LN2 = 1.4426950408889634f;
  constexpr float LN2_HI = 0.693145751953125f;
  constexpr float LN2_LO = 1.428606765330187e-6f;
  int32_t k = static_cast<int32_t>(t * INV_LN2 - 0.5f);
  float kf = static_cast<float>(k);
  float r = (t - kf * LN2_HI) - kf * LN2_LO;
  float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.041666668f + r * (0.0083333338f + r * 0.0013888889f)))));
  union { uint32_t u; float f; } sc;
  sc.u = static_cast<uint32_t>(k + 127) << 23;
  float z = p * sc.f;
  float res = (1.0f - z) / (1.0f + z);
  return (x >= 0.0f) ? res : -res;
}

MESH_INLINE float TinyScalarAct(float v, int32_t act) {
  if (act == 0) {
    return (v > 0.0f) ? v : 0.0f;
  }
  return ScalarTanhF32(v);
}

MESH_INLINE void TinyScalarEdgeEval(
    __ubuf__ float* nodeUb, __ubuf__ float* eaUb, __ubuf__ float* weUb, __ubuf__ float* beUb,
    __ubuf__ int32_t* eiUb, __ubuf__ float* eoUb, __ubuf__ float* aggUb, const TinyArgs& a) {
  for (int32_t i = 0; i < a.N * a.de; ++i) {
    aggUb[i] = 0.0f;
  }
  for (int32_t e = 0; e < a.E; ++e) {
    int32_t s = eiUb[e];
    int32_t d = eiUb[a.E + e];
    bool ok = (s >= 0 && s < a.N && d >= 0 && d < a.N);
    for (int32_t o = 0; o < a.de; ++o) {
      float v = beUb[o];
      if (ok) {
        v += ScalarFmaDotF32(nodeUb + s * a.dn, weUb + o, a.dn, a.de);
        v += ScalarFmaDotF32(nodeUb + d * a.dn, weUb + a.dn * a.de + o, a.dn, a.de);
        v += ScalarFmaDotF32(eaUb + e * a.de, weUb + 2 * a.dn * a.de + o, a.de, a.de);
      }
      v = TinyScalarAct(v, a.act);
      eoUb[e * a.de + o] = v;
      if (ok) {
        aggUb[d * a.de + o] = aggUb[d * a.de + o] + v;
      }
    }
  }
}

MESH_INLINE void TinyScalarNodeEval(
    __ubuf__ float* nodeUb, __ubuf__ float* aggUb, __ubuf__ float* wnUb, __ubuf__ float* bnUb,
    __ubuf__ float* noUb, const TinyArgs& a) {
  for (int32_t n = 0; n < a.N; ++n) {
    for (int32_t o = 0; o < a.dn; ++o) {
      float v = bnUb[o];
      for (int32_t k = 0; k < a.dn; ++k) {
        v += nodeUb[n * a.dn + k] * wnUb[k * a.dn + o];
      }
      for (int32_t k = 0; k < a.de; ++k) {
        v += aggUb[n * a.de + k] * wnUb[(a.dn + k) * a.dn + o];
      }
      v = TinyScalarAct(v, a.act);
      if (a.residual) {
        v += nodeUb[n * a.dn + o];
      }
      noUb[n * a.dn + o] = v;
    }
  }
}

__aicore__ inline void RunTinyScalar(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR noGm, GM_ADDR eoGm, const TinyArgs& a) {
  __ubuf__ float* nodeUb = reinterpret_cast<__ubuf__ float*>(0x0000);
  __ubuf__ float* eaUb = reinterpret_cast<__ubuf__ float*>(0x0200);
  __ubuf__ float* weUb = reinterpret_cast<__ubuf__ float*>(0x0400);
  __ubuf__ float* wnUb = reinterpret_cast<__ubuf__ float*>(0x0800);
  __ubuf__ float* beUb = reinterpret_cast<__ubuf__ float*>(0x0C00);
  __ubuf__ float* bnUb = reinterpret_cast<__ubuf__ float*>(0x0D00);
  __ubuf__ int32_t* eiUb = reinterpret_cast<__ubuf__ int32_t*>(0x0E00);
  __ubuf__ float* eoUb = reinterpret_cast<__ubuf__ float*>(0x1000);
  __ubuf__ float* noUb = reinterpret_cast<__ubuf__ float*>(0x1200);
  __ubuf__ float* aggUb = reinterpret_cast<__ubuf__ float*>(0x1400);
  copy_gm_to_ubuf_align_b32(nodeUb, reinterpret_cast<__gm__ float*>(nodeGm), 0, 1, static_cast<uint32_t>(a.N * a.dn * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(eaUb, reinterpret_cast<__gm__ float*>(eaGm), 0, 1, static_cast<uint32_t>(a.E * a.de * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(weUb, reinterpret_cast<__gm__ float*>(weGm), 0, 1, static_cast<uint32_t>((2 * a.dn + a.de) * a.de * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(wnUb, reinterpret_cast<__gm__ float*>(wnGm), 0, 1, static_cast<uint32_t>((a.dn + a.de) * a.dn * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(beUb, reinterpret_cast<__gm__ float*>(beGm), 0, 1, static_cast<uint32_t>(a.de * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(bnUb, reinterpret_cast<__gm__ float*>(bnGm), 0, 1, static_cast<uint32_t>(a.dn * 4), 0, 0, 0, 0);
  copy_gm_to_ubuf_align_b32(eiUb, reinterpret_cast<__gm__ int32_t*>(eiGm), 0, 1, static_cast<uint32_t>(2 * a.E * 4), 0, 0, 0, 0);
  SyncMte2S();
  TinyScalarEdgeEval(nodeUb, eaUb, weUb, beUb, eiUb, eoUb, aggUb, a);
  TinyScalarNodeEval(nodeUb, aggUb, wnUb, bnUb, noUb, a);
  SyncSMte3();
  copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(eoGm), eoUb, 0, 1, static_cast<uint32_t>(a.E * a.de * 4), 0, 0, 0, 0);
  copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ float*>(noGm), noUb, 0, 1, static_cast<uint32_t>(a.N * a.dn * 4), 0, 0, 0, 0);
  pipe_barrier(PIPE_ALL);
}

__aicore__ inline void ActivateFastSmall(__ubuf__ float* x, __ubuf__ float* scr, uint32_t cnt, int32_t act) {
  if (act == 0) {
    vmaxs(x, x, 0.0f, static_cast<uint8_t>((cnt + 63u) >> 6), 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
  } else {
    VecTanhF32(x, x, scr, cnt);
  }
}

MESH_INLINE void AddAccumTail(__ubuf__ float* dst, __ubuf__ float* src, uint32_t tot) {
  uint32_t full = tot >> 6;
  uint32_t rem = tot & 63u;
  if (full > 0u) {
    vadd(dst, dst, src, static_cast<uint8_t>(full), 1, 1, 1, 8, 8, 8);
  }
  if (rem > 0u) {
    SetLaneMask(rem);
    vadd(dst + (full << 6), dst + (full << 6), src + (full << 6), 1, 1, 1, 1, 8, 8, 8);
    SetFullMask();
  }
  pipe_barrier(PIPE_V);
}

MESH_NOINLINE void Gemm16x16KPacked(
    __ubuf__ float* C, __ubuf__ float* A, __ubuf__ float* W,
    __ubuf__ float* a16, __ubuf__ float* p, int32_t M, bool addToC) {
  InitVecMask();
  if (M <= 0) {
    return;
  }
  uint8_t br = static_cast<uint8_t>(M << 1);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(a16), reinterpret_cast<__ubuf__ uint32_t*>(A), 2, 16, br);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(a16 + 8), reinterpret_cast<__ubuf__ uint32_t*>(A), 2, 16, br);
  pipe_barrier(PIPE_V);
  uint8_t mr = static_cast<uint8_t>(M);
  int32_t m64 = M << 6;
  vmul(p, a16, W, mr, 1, 1, 1, 8, 32, 0);
  vmul(p + m64, a16 + 64, W + 64, mr, 1, 1, 1, 8, 32, 0);
  vmul(p + (m64 << 1), a16 + 128, W + 128, mr, 1, 1, 1, 8, 32, 0);
  vmul(p + m64 * 3, a16 + 192, W + 192, mr, 1, 1, 1, 8, 32, 0);
  pipe_barrier(PIPE_V);
  vadd(p, p, p + (m64 << 1), static_cast<uint8_t>(M << 1), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(p, p, p + m64, mr, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  SetLaneMask(32u);
  vadd(p, p, p + 32, mr, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  SetLaneMask(16u);
  if (!addToC) {
    vadd(C, p, p + 16, mr, 1, 1, 1, 2, 8, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
  } else {
    vadd(a16, p, p + 16, mr, 1, 1, 1, 2, 8, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
    AddAccumTail(C, a16, static_cast<uint32_t>(M << 4));
  }
}

MESH_INLINE void Gemm32Tile8Step(
    __ubuf__ float* cr, __ubuf__ float* ar, __ubuf__ float* W,
    __ubuf__ float* a32, __ubuf__ float* p, int32_t rb, bool addToC) {
  uint8_t br = static_cast<uint8_t>(rb << 2);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(a32), reinterpret_cast<__ubuf__ uint32_t*>(ar), 4, 32, br);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(a32 + 8), reinterpret_cast<__ubuf__ uint32_t*>(ar), 4, 32, br);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(a32 + 16), reinterpret_cast<__ubuf__ uint32_t*>(ar), 4, 32, br);
  vbrcb(reinterpret_cast<__ubuf__ uint32_t*>(a32 + 24), reinterpret_cast<__ubuf__ uint32_t*>(ar), 4, 32, br);
  pipe_barrier(PIPE_V);
  uint8_t r8 = static_cast<uint8_t>(rb);
  int32_t m64 = rb << 6;
  for (int32_t g = 0; g < 16; ++g) {
    vmul(p + g * m64, a32 + (g << 6), W + (g << 6), r8, 1, 1, 1, 8, 128, 0);
  }
  pipe_barrier(PIPE_V);
  vadd(p, p, p + (m64 << 3), static_cast<uint8_t>(rb << 3), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(p, p, p + (m64 << 2), static_cast<uint8_t>(rb << 2), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(p, p, p + (m64 << 1), static_cast<uint8_t>(rb << 1), 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadd(p, p, p + m64, r8, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  SetLaneMask(32u);
  if (!addToC) {
    vadd(cr, p, p + 32, r8, 1, 1, 1, 4, 8, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
  } else {
    vadd(p + m64, p, p + 32, r8, 1, 1, 1, 4, 8, 8);
    SetFullMask();
    pipe_barrier(PIPE_V);
    AddAccumTail(cr, p + m64, static_cast<uint32_t>(rb << 5));
  }
}

MESH_NOINLINE void Gemm32x32KPacked(
    __ubuf__ float* C, __ubuf__ float* A, __ubuf__ float* W,
    __ubuf__ float* a32, __ubuf__ float* p, int32_t M, bool addToC) {
  InitVecMask();
  for (int32_t r0 = 0; r0 < M; r0 += 8) {
    Gemm32Tile8Step(C + (r0 << 5), A + (r0 << 5), W, a32, p, AivMin(M - r0, 8), addToC);
  }
}

struct Tiny16UbBufs {
  __ubuf__ float* nodeUb;
  __ubuf__ float* eaUb;
  __ubuf__ float* weUb;
  __ubuf__ float* wnUb;
  __ubuf__ float* aBcast;
  __ubuf__ float* pScr;
  __ubuf__ float* pSrcUb;
  __ubuf__ float* pDstUb;
  __ubuf__ float* aggUb;
  __ubuf__ float* eoUb;
  __ubuf__ int32_t* srcI;
  __ubuf__ int32_t* dstI;
  __ubuf__ float* beUb;
  __ubuf__ float* bnUb;
  __ubuf__ float* tanhS;
};

MESH_INLINE void Tiny16RunEdges(const Tiny16UbBufs& u, __gm__ float* edgeOut, int32_t N, int32_t E, int32_t act) {
  Gemm16x16KPacked(u.pSrcUb, u.nodeUb, u.weUb, u.aBcast, u.pScr, N, false);
  Gemm16x16KPacked(u.pDstUb, u.nodeUb, u.weUb + 256, u.aBcast, u.pScr, N, false);
  Gemm16x16KPacked(u.eoUb, u.eaUb, u.weUb + 512, u.aBcast, u.pScr, E, false);
  SetLaneMask(16u);
  vadd(u.pDstUb, u.pDstUb, u.beUb, static_cast<uint8_t>(N), 1, 1, 1, 2, 2, 0);
  pipe_barrier(PIPE_V);
  wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  for (int32_t i = 0; i < E; ++i) {
    int32_t s = u.srcI[i];
    int32_t d = u.dstI[i];
    if ((s | d | (N - 1 - s) | (N - 1 - d)) >= 0) {
      vadd(u.eoUb + (i << 4), u.eoUb + (i << 4), u.pSrcUb + (s << 4), 1, 1, 1, 1, 8, 8, 8);
    } else {
      vcopy(reinterpret_cast<__ubuf__ uint32_t*>(u.eoUb + (i << 4)),
            reinterpret_cast<__ubuf__ uint32_t*>(u.beUb), 1, 1, 1, 8, 8);
    }
  }
  pipe_barrier(PIPE_V);
  for (int32_t i = 0; i < E; ++i) {
    int32_t s = u.srcI[i];
    int32_t d = u.dstI[i];
    if ((s | d | (N - 1 - s) | (N - 1 - d)) >= 0) {
      vadd(u.eoUb + (i << 4), u.eoUb + (i << 4), u.pDstUb + (d << 4), 1, 1, 1, 1, 8, 8, 8);
    }
  }
  SetFullMask();
  pipe_barrier(PIPE_V);
  ActivateFastSmall(u.eoUb, u.tanhS, static_cast<uint32_t>(E << 4), act);
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
  copy_ubuf_to_gm(edgeOut, u.eoUb, 0, 1, static_cast<uint16_t>(E << 1), 0, 0);
}

MESH_INLINE void Tiny16RunAgg(const Tiny16UbBufs& u, int32_t N, int32_t E) {
  SetLaneMask(16u);
  uint32_t seen = 0u;
  for (int32_t i = 0; i < E; ++i) {
    int32_t s = u.srcI[i];
    int32_t d = u.dstI[i];
    if ((s | d | (N - 1 - s) | (N - 1 - d)) >= 0) {
      uint32_t bit = 1u << static_cast<uint32_t>(d & 31);
      if (seen & bit) {
        pipe_barrier(PIPE_V);
        seen = 0u;
      }
      seen |= bit;
      vadd(u.aggUb + (d << 4), u.aggUb + (d << 4), u.eoUb + (i << 4), 1, 1, 1, 1, 8, 8, 8);
    }
  }
  SetFullMask();
  pipe_barrier(PIPE_V);
}

MESH_INLINE void Tiny16RunNode(const Tiny16UbBufs& u, __gm__ float* nodeOut, const SmallArgs& a) {
  Gemm16x16KPacked(u.pDstUb, u.aggUb, u.wnUb + 256, u.aBcast, u.pScr, a.N, false);
  Gemm16x16KPacked(u.pDstUb, u.nodeUb, u.wnUb, u.aBcast, u.pScr, a.N, true);
  SetLaneMask(16u);
  vadd(u.pDstUb, u.pDstUb, u.bnUb, static_cast<uint8_t>(a.N), 1, 1, 1, 2, 2, 0);
  SetFullMask();
  pipe_barrier(PIPE_V);
  ActivateFastSmall(u.pDstUb, u.tanhS, static_cast<uint32_t>(a.N << 4), a.act);
  if (a.residual) {
    vadd(u.pDstUb, u.pDstUb, u.nodeUb, static_cast<uint8_t>((a.N * 16 + 63) >> 6), 1, 1, 1, 8, 8, 8);
    pipe_barrier(PIPE_V);
  }
  set_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID1);
  copy_ubuf_to_gm(nodeOut, u.pDstUb, 0, 1, static_cast<uint16_t>(a.N << 1), 0, 0);
  pipe_barrier(PIPE_ALL);
}

__aicore__ inline void RunTiny16SingleCore(
    GM_ADDR nodeGm, GM_ADDR eiGm, GM_ADDR eaGm, GM_ADDR weGm, GM_ADDR beGm,
    GM_ADDR wnGm, GM_ADDR bnGm, GM_ADDR noGm, GM_ADDR eoGm, const SmallArgs& a) {
  InitVecMask();
  Tiny16UbBufs u{
      reinterpret_cast<__ubuf__ float*>(0x00000), reinterpret_cast<__ubuf__ float*>(0x00400),
      reinterpret_cast<__ubuf__ float*>(0x00D00), reinterpret_cast<__ubuf__ float*>(0x01900),
      reinterpret_cast<__ubuf__ float*>(0x02200), reinterpret_cast<__ubuf__ float*>(0x0A200),
      reinterpret_cast<__ubuf__ float*>(0x12200), reinterpret_cast<__ubuf__ float*>(0x12600),
      reinterpret_cast<__ubuf__ float*>(0x12A00), reinterpret_cast<__ubuf__ float*>(0x12E00),
      reinterpret_cast<__ubuf__ int32_t*>(0x13600), reinterpret_cast<__ubuf__ int32_t*>(0x13700),
      reinterpret_cast<__ubuf__ float*>(0x13800), reinterpret_cast<__ubuf__ float*>(0x13900),
      reinterpret_cast<__ubuf__ float*>(0x13A00)};
  const __gm__ int32_t* ei = reinterpret_cast<const __gm__ int32_t*>(eiGm);
  copy_gm_to_ubuf(u.nodeUb, reinterpret_cast<__gm__ float*>(nodeGm), 0, 1, static_cast<uint16_t>(a.N << 1), 0, 0);
  copy_gm_to_ubuf(u.weUb, reinterpret_cast<__gm__ float*>(weGm), 0, 1, 96, 0, 0);
  copy_gm_to_ubuf(u.wnUb, reinterpret_cast<__gm__ float*>(wnGm), 0, 1, 64, 0, 0);
  copy_gm_to_ubuf(u.beUb, reinterpret_cast<__gm__ float*>(beGm), 0, 1, 2, 0, 0);
  copy_gm_to_ubuf(u.bnUb, reinterpret_cast<__gm__ float*>(bnGm), 0, 1, 2, 0, 0);
  if (a.E > 0) {
    copy_gm_to_ubuf(u.eaUb, reinterpret_cast<__gm__ float*>(eaGm), 0, 1, static_cast<uint16_t>(a.E << 1), 0, 0);
    copy_gm_to_ubuf_align_b32(u.srcI, const_cast<__gm__ int32_t*>(ei), 0, 1, static_cast<uint32_t>(a.E << 2), 0, 0, 0, 0);
    copy_gm_to_ubuf_align_b32(u.dstI, const_cast<__gm__ int32_t*>(ei + a.E), 0, 1, static_cast<uint32_t>(a.E << 2), 0, 0, 0, 0);
  }
  vector_dup(u.aggUb, 0.0f, static_cast<uint8_t>((a.N * 16 + 63) >> 6), 1, 1, 8, 0);
  set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);
  wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0);
  if (a.E > 0) {
    Tiny16RunEdges(u, reinterpret_cast<__gm__ float*>(eoGm), a.N, a.E, a.act);
    Tiny16RunAgg(u, a.N, a.E);
  }
  Tiny16RunNode(u, reinterpret_cast<__gm__ float*>(noGm), a);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
