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

#include "memp_common.h"

#if !defined(__DAV_C220_CUBE__)
namespace mesh_v7 {

alignas(64) static constexpr __gm__ int32_t g_iota64[64] = {
   0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
  16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
  32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
  48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63
};

alignas(64) static constexpr __gm__ int32_t g_iota256[256] = {
   0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15,
  16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31,
  32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47,
  48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63,
  64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
  80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95,
  96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111,
  112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127,
  128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143,
  144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159,
  160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 170, 171, 172, 173, 174, 175,
  176, 177, 178, 179, 180, 181, 182, 183, 184, 185, 186, 187, 188, 189, 190, 191,
  192, 193, 194, 195, 196, 197, 198, 199, 200, 201, 202, 203, 204, 205, 206, 207,
  208, 209, 210, 211, 212, 213, 214, 215, 216, 217, 218, 219, 220, 221, 222, 223,
  224, 225, 226, 227, 228, 229, 230, 231, 232, 233, 234, 235, 236, 237, 238, 239,
  240, 241, 242, 243, 244, 245, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255
};

MESH_INLINE int32_t AivMin(int32_t a, int32_t b) { return (a < b) ? a : b; }
MESH_INLINE int32_t AivMax(int32_t a, int32_t b) { return (a > b) ? a : b; }
MESH_INLINE event_t AivEv01(int32_t sl) { return (sl == 0) ? EVENT_ID0 : EVENT_ID1; }

__aicore__ inline void InitVecMask() {
  set_atomic_none();
  set_mask_norm();
  set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

__aicore__ inline void SetFullMask() {
  set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
}

__aicore__ inline void SetLaneMask(uint32_t lanes) {
  if (lanes >= 64u) {
    set_vector_mask(0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL);
  } else if (lanes == 0u) {
    set_vector_mask(0ULL, 0ULL);
  } else {
    set_vector_mask(0ULL, (1ULL << lanes) - 1ULL);
  }
}

__aicore__ inline void SyncMte2V() { set_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID0); }
__aicore__ inline void SyncVMte2() { set_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE2, EVENT_ID0); }
__aicore__ inline void SyncVMte3() { set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0); }
__aicore__ inline void SyncMte3V() { set_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID0); }
__aicore__ inline void SyncMte3Mte2() { set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0); }
__aicore__ inline void SyncMte2S() { set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0); }
__aicore__ inline void SyncSMte2() { set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0); }
__aicore__ inline void SyncSMte3() { set_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); wait_flag(PIPE_S, PIPE_MTE3, EVENT_ID0); }
__aicore__ inline void SyncMte3S() { set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0); }
__aicore__ inline void SyncVS() { set_flag(PIPE_V, PIPE_S, EVENT_ID0); wait_flag(PIPE_V, PIPE_S, EVENT_ID0); }
__aicore__ inline void SyncSV() { set_flag(PIPE_S, PIPE_V, EVENT_ID0); wait_flag(PIPE_S, PIPE_V, EVENT_ID0); }

template <typename T>
MESH_INLINE void CopyGmToUb1DImpl(__ubuf__ T* dst, const __gm__ T* src, int32_t count) {
  if (count <= 0) {
    return;
  }
  uint32_t bytes = static_cast<uint32_t>(count) * 4u;
  if ((reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL && (bytes & 31u) == 0u) {
    copy_gm_to_ubuf(dst, const_cast<__gm__ T*>(src), 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
  } else {
    copy_gm_to_ubuf_align_b32(dst, const_cast<__gm__ T*>(src), 0, 1, bytes, 0, 0, 0, 0);
  }
}

template <typename T>
MESH_INLINE void CopyUbToGm1DImpl(__gm__ T* dst, __ubuf__ T* src, int32_t count) {
  if (count <= 0) {
    return;
  }
  uint32_t bytes = static_cast<uint32_t>(count) * 4u;
  if ((reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL && (bytes & 31u) == 0u) {
    copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
  } else {
    copy_ubuf_to_gm_align_b32(dst, src, 0, 1, bytes, 0, 0, 0, 0);
  }
}

__aicore__ inline void CopyGmToUb1DF32(__ubuf__ float* dst, const __gm__ float* src, int32_t count) {
  CopyGmToUb1DImpl(dst, src, count);
}
__aicore__ inline void CopyUbToGm1DF32(__gm__ float* dst, __ubuf__ float* src, int32_t count) {
  CopyUbToGm1DImpl(dst, src, count);
}
__aicore__ inline void CopyGmToUb1DI32(__ubuf__ int32_t* dst, const __gm__ int32_t* src, int32_t count) {
  CopyGmToUb1DImpl(dst, src, count);
}
__aicore__ inline void CopyUbToGm1DI32(__gm__ int32_t* dst, __ubuf__ int32_t* src, int32_t count) {
  CopyUbToGm1DImpl(dst, src, count);
}

__aicore__ inline void CopyGmToUb2DF32(
    __ubuf__ float* dst, const __gm__ float* src, int32_t rows, int32_t cols, int32_t gmStride) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  if (gmStride == cols && (cols & 7) == 0 && (reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL) {
    copy_gm_to_ubuf(dst, const_cast<__gm__ float*>(src), 0, 1, static_cast<uint16_t>((rows * cols) >> 3), 0, 0);
  } else if ((cols & 7) == 0 && (gmStride & 7) == 0 && (reinterpret_cast<uint64_t>(src) & 31ULL) == 0ULL) {
    copy_gm_to_ubuf(
        dst, const_cast<__gm__ float*>(src), 0, static_cast<uint16_t>(rows),
        static_cast<uint16_t>(cols >> 3), static_cast<uint16_t>((gmStride - cols) >> 3), 0);
  } else {
    copy_gm_to_ubuf_align_b32(
        dst, const_cast<__gm__ float*>(src), 0, static_cast<uint16_t>(rows),
        static_cast<uint32_t>(cols) * 4u, 0, 0, static_cast<uint32_t>(gmStride - cols) * 4u, 0);
  }
}

__aicore__ inline void CopyUbToGm2DF32(
    __gm__ float* dst, __ubuf__ float* src, int32_t rows, int32_t cols, int32_t gmStride) {
  if (rows <= 0 || cols <= 0) {
    return;
  }
  if (gmStride == cols && (cols & 7) == 0 && (reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL) {
    copy_ubuf_to_gm(dst, src, 0, 1, static_cast<uint16_t>((rows * cols) >> 3), 0, 0);
  } else if ((cols & 7) == 0 && (gmStride & 7) == 0 && (reinterpret_cast<uint64_t>(dst) & 31ULL) == 0ULL) {
    copy_ubuf_to_gm(
        dst, src, 0, static_cast<uint16_t>(rows),
        static_cast<uint16_t>(cols >> 3), 0, static_cast<uint16_t>((gmStride - cols) >> 3));
  } else {
    copy_ubuf_to_gm_align_b32(
        dst, src, 0, static_cast<uint16_t>(rows),
        static_cast<uint32_t>(cols) * 4u, 0, 0, 0, static_cast<uint32_t>(gmStride - cols) * 4u);
  }
}

__aicore__ inline void VecZeroF32(__ubuf__ float* dst, uint32_t count) {
  uint32_t off = 0u;
  uint32_t reps = count >> 6;
  while (reps > 0u) {
    uint32_t r = (reps > 255u) ? 255u : reps;
    vector_dup(dst + off, 0.0f, static_cast<uint8_t>(r), 1, 1, 8, 0);
    off += r << 6;
    reps -= r;
  }
  if ((count & 63u) > 0u) {
    SetLaneMask(count & 63u);
    vector_dup(dst + off, 0.0f, 1, 1, 1, 8, 0);
    SetFullMask();
  }
}

__aicore__ inline void VecCopyF32(__ubuf__ float* dst, __ubuf__ float* src, uint32_t count) {
  uint32_t off = 0u;
  uint32_t reps = count >> 6;
  while (reps > 0u) {
    uint32_t r = (reps > 255u) ? 255u : reps;
    vcopy(
        reinterpret_cast<__ubuf__ uint32_t*>(dst + off),
        reinterpret_cast<__ubuf__ uint32_t*>(src + off), static_cast<uint8_t>(r), 1, 1, 8, 8);
    off += r << 6;
    reps -= r;
  }
  if ((count & 63u) > 0u) {
    SetLaneMask(count & 63u);
    vcopy(
        reinterpret_cast<__ubuf__ uint32_t*>(dst + off),
        reinterpret_cast<__ubuf__ uint32_t*>(src + off), 1, 1, 1, 8, 8);
    SetFullMask();
  }
}

__aicore__ inline void VecAddsI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, int32_t imm, uint32_t count) {
  uint32_t off = 0u;
  uint32_t reps = count >> 6;
  while (reps > 0u) {
    uint32_t r = (reps > 255u) ? 255u : reps;
    vadds(dst + off, src + off, imm, static_cast<uint8_t>(r), 1, 1, 8, 8);
    off += r << 6;
    reps -= r;
  }
  if ((count & 63u) > 0u) {
    SetLaneMask(count & 63u);
    vadds(dst + off, src + off, imm, 1, 1, 1, 8, 8);
    SetFullMask();
  }
}

__aicore__ inline void VecAddF32(__ubuf__ float* dst, __ubuf__ float* s0, __ubuf__ float* s1, uint32_t count) {
  uint32_t off = 0u;
  uint32_t reps = count >> 6;
  while (reps > 0u) {
    uint32_t r = (reps > 255u) ? 255u : reps;
    vadd(dst + off, s0 + off, s1 + off, static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
    off += r << 6;
    reps -= r;
  }
  if ((count & 63u) > 0u) {
    SetLaneMask(count & 63u);
    vadd(dst + off, s0 + off, s1 + off, 1, 1, 1, 1, 8, 8, 8);
    SetFullMask();
  }
}

__aicore__ inline void VecReluF32(__ubuf__ float* dst, __ubuf__ float* src, uint32_t count) {
  uint32_t off = 0u;
  uint32_t reps = count >> 6;
  while (reps > 0u) {
    uint32_t r = (reps > 255u) ? 255u : reps;
    vmaxs(dst + off, src + off, 0.0f, static_cast<uint8_t>(r), 1, 1, 8, 8);
    off += r << 6;
    reps -= r;
  }
  if ((count & 63u) > 0u) {
    SetLaneMask(count & 63u);
    vmaxs(dst + off, src + off, 0.0f, 1, 1, 1, 8, 8);
    SetFullMask();
  }
}

__aicore__ inline void VecAbsF32(__ubuf__ float* dst, __ubuf__ float* src, uint32_t count) {
  uint32_t full = count >> 6;
  uint32_t rem = count & 63u;
  if (full > 0u) {
    vabs(dst, src, static_cast<uint8_t>(full), 1, 1, 8, 8);
  }
  if (rem > 0u) {
    SetLaneMask(rem);
    vabs(dst + (full << 6), src + (full << 6), 1, 1, 1, 8, 8);
    SetFullMask();
  }
}

MESH_INLINE void VecTanhEvalPoly(
    __ubuf__ float* x, __ubuf__ float* ax, __ubuf__ float* u,
    __ubuf__ float* numS, __ubuf__ float* denS, __ubuf__ float* tmp, uint8_t rep) {
  vabs(ax, x, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmins(tmp, ax, 1.0f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmul(u, tmp, tmp, rep, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(tmp, u, 105.0f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmul(numS, u, tmp, rep, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(numS, numS, 945.0f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmul(numS, numS, x, rep, 1, 1, 1, 8, 8, 8);
  vmuls(tmp, u, 15.0f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(tmp, tmp, 420.0f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmul(denS, u, tmp, rep, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(denS, denS, 945.0f, rep, 1, 1, 8, 8);
}

MESH_INLINE void VecTanhEvalExpSelect(
    __ubuf__ float* x, __ubuf__ float* y, __ubuf__ float* ax, __ubuf__ float* z,
    __ubuf__ float* numS, __ubuf__ float* denS, __ubuf__ float* numB, __ubuf__ float* denB,
    __ubuf__ float* tmp, __ubuf__ uint8_t* mSmall, __ubuf__ uint32_t* sgnMask,
    uint32_t n, uint32_t nPad, uint8_t rep) {
  constexpr uint8_t VSEL_TT = static_cast<uint8_t>(AscendC::SELMODE::VSEL_TENSOR_TENSOR_MODE);
  vmuls(tmp, ax, -2.0f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vmaxs(tmp, tmp, -20.0f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vexp(z, tmp, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(denB, z, 1.0f, rep, 1, 1, 8, 8);
  vmuls(numB, z, -1.0f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(numB, numB, 1.0f, rep, 1, 1, 8, 8);
  vand(reinterpret_cast<__ubuf__ uint16_t*>(tmp), reinterpret_cast<__ubuf__ uint16_t*>(x),
       reinterpret_cast<__ubuf__ uint16_t*>(sgnMask), rep, 1, 1, 1, 8, 8, 0);
  pipe_barrier(PIPE_V);
  vor(reinterpret_cast<__ubuf__ uint16_t*>(numB), reinterpret_cast<__ubuf__ uint16_t*>(numB),
      reinterpret_cast<__ubuf__ uint16_t*>(tmp), rep, 1, 1, 1, 8, 8, 8);
  vcmpvs_lt(mSmall, ax, 0.5f, rep, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vsel(tmp, numS, numB, rep, 1, 1, 1, 8, 8, 8, VSEL_TT);
  vsel(denB, denS, denB, rep, 1, 1, 1, 8, 8, 8, VSEL_TT);
  pipe_barrier(PIPE_V);
  if (n < nPad) {
    uint32_t fullR = n >> 6;
    if (fullR > 0u) {
      vdiv(y, tmp, denB, static_cast<uint8_t>(fullR), 1, 1, 1, 8, 8, 8);
    }
    uint32_t rem = n & 63u;
    if (rem > 0u) {
      SetLaneMask(rem);
      vdiv(y + (fullR << 6), tmp + (fullR << 6), denB + (fullR << 6), 1, 1, 1, 1, 8, 8, 8);
      SetFullMask();
    }
  } else {
    vdiv(y, tmp, denB, rep, 1, 1, 1, 8, 8, 8);
  }
  pipe_barrier(PIPE_V);
}

MESH_NOINLINE void VecTanhF32(__ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* scratch, uint32_t count) {
  InitVecMask();
  __ubuf__ uint8_t* mSmall = reinterpret_cast<__ubuf__ uint8_t*>(scratch + 2048u);
  __ubuf__ uint32_t* cmpPtr = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 2112u);
  __ubuf__ uint32_t* sgnMask = reinterpret_cast<__ubuf__ uint32_t*>(scratch + 2176u);
  vector_dup(cmpPtr, static_cast<uint32_t>(reinterpret_cast<uint64_t>(mSmall)), 1, 1, 1, 8, 0);
  vector_dup(sgnMask, 0x80000000u, 1, 1, 1, 8, 0);
  pipe_barrier(PIPE_V);
  set_cmpmask(cmpPtr);
  pipe_barrier(PIPE_V);
  uint32_t off = 0u;
  while (off < count) {
    uint32_t n = (count - off > 256u) ? 256u : (count - off);
    uint32_t nPad = (n + 63u) & ~63u;
    uint8_t rep = static_cast<uint8_t>(nPad >> 6);
    VecTanhEvalPoly(src + off, scratch + 0u, scratch + 256u, scratch + 512u, scratch + 768u, scratch + 1792u, rep);
    VecTanhEvalExpSelect(
        src + off, dst + off, scratch + 0u, scratch + 1024u, scratch + 512u, scratch + 768u,
        scratch + 1280u, scratch + 1536u, scratch + 1792u, mSmall, sgnMask, n, nPad, rep);
    off += n;
  }
}

__aicore__ inline void VecActivateF32(
    __ubuf__ float* dst, __ubuf__ float* src, __ubuf__ float* scratch, uint32_t count, int32_t act) {
  if (act == 0) {
    VecReluF32(dst, src, count);
  } else {
    VecTanhF32(dst, src, scratch, count);
  }
}

__aicore__ inline void VecAddBiasRowsF32(__ubuf__ float* mat, __ubuf__ float* bias, int32_t rows, int32_t op) {
  if (rows <= 0 || op <= 0) {
    return;
  }
  if (op <= 64) {
    if (op < 64) {
      SetLaneMask(static_cast<uint32_t>(op));
    }
    uint8_t blkStride = static_cast<uint8_t>(op >> 3);
    int32_t r = 0;
    while (r < rows) {
      int32_t chunk = (rows - r > 255) ? 255 : (rows - r);
      vadd(mat + r * op, mat + r * op, bias, static_cast<uint8_t>(chunk), 1, 1, 1, blkStride, blkStride, 0);
      r += chunk;
    }
    if (op < 64) {
      SetFullMask();
    }
  } else {
    for (int32_t r = 0; r < rows; ++r) {
      VecAddF32(mat + r * op, mat + r * op, bias, static_cast<uint32_t>(op));
    }
  }
}

template <int32_t FLAG_ID>
__aicore__ inline void SyncAllAivFfts(int32_t nAivs) {
  pipe_barrier(PIPE_ALL);
  if (nAivs > 1) {
#if !defined(ASCENDC_CPU_DEBUG)
    ffts_cross_core_sync(PIPE_MTE3, AscendC::GetffstMsg(0x0, FLAG_ID));
    wait_flag_dev(FLAG_ID);
#else
    AscendC::SyncAll<true>();
#endif
    InitVecMask();
  }
}

__aicore__ inline float ScalarFmaDotF32(
    const __ubuf__ float* x, const __ubuf__ float* w, int32_t K, int32_t wStride) {
#pragma clang fp contract(fast)
  float acc = 0.0f;
  int32_t k = 0;
  for (; k + 3 < K; k += 4) {
    float x0 = x[k + 0], w0 = w[(k + 0) * wStride];
    float x1 = x[k + 1], w1 = w[(k + 1) * wStride];
    float x2 = x[k + 2], w2 = w[(k + 2) * wStride];
    float x3 = x[k + 3], w3 = w[(k + 3) * wStride];
    acc += x0 * w0;
    acc += x1 * w1;
    acc += x2 * w2;
    acc += x3 * w3;
  }
  for (; k < K; ++k) {
    acc += x[k] * w[k * wStride];
  }
  return acc;
}

__aicore__ inline float FastSqrtF32(float x) {
  if (x <= 0.0f) {
    return 0.0f;
  }
  union { float f; uint32_t u; } v;
  v.f = x;
  v.u = (v.u >> 1) + 0x1FC00000u;
  float y = v.f;
  y = 0.5f * (y + x / y);
  y = 0.5f * (y + x / y);
  y = 0.5f * (y + x / y);
  return y;
}

__aicore__ inline void Build2MasksFast(
    __ubuf__ uint32_t* mask0, __ubuf__ uint32_t* mask1,
    __ubuf__ int32_t* neg0, __ubuf__ int32_t* neg1, __ubuf__ int32_t* zeroI,
    const __ubuf__ int32_t* idx, int32_t cnt, int32_t dep) {
  int32_t cnt8 = Align8(cnt);
  vector_dup(zeroI, 0, 1, 1, 1, 8, 0);
  if (cnt < 64) {
    vector_dup(neg0, 0, 1, 1, 1, 8, 0);
    vector_dup(neg1, 0, 1, 1, 1, 8, 0);
    pipe_barrier(PIPE_V);
    SetLaneMask(static_cast<uint32_t>(cnt));
    vadds(neg0, const_cast<__ubuf__ int32_t*>(idx), -1, 1, 1, 1, 8, 8);
    vsub(neg1, zeroI, const_cast<__ubuf__ int32_t*>(idx), 1, 1, 1, 1, 8, 8, 8);
    SetFullMask();
  } else {
    pipe_barrier(PIPE_V);
    vadds(neg0, const_cast<__ubuf__ int32_t*>(idx), -1, 1, 1, 1, 8, 8);
    vsub(neg1, zeroI, const_cast<__ubuf__ int32_t*>(idx), 1, 1, 1, 1, 8, 8, 8);
  }
  pipe_barrier(PIPE_V);
  uint8_t b = static_cast<uint8_t>(dep >> 3);
  uint8_t t8 = static_cast<uint8_t>(cnt8 >> 3);
  for (uint8_t j = 0; j < b; ++j) {
    vbrcb(mask0 + (static_cast<int32_t>(j) << 3), reinterpret_cast<__ubuf__ uint32_t*>(neg0), b, static_cast<uint8_t>(b << 3), t8);
    vbrcb(mask1 + (static_cast<int32_t>(j) << 3), reinterpret_cast<__ubuf__ uint32_t*>(neg1), b, static_cast<uint8_t>(b << 3), t8);
  }
  pipe_barrier(PIPE_V);
}

}  // namespace mesh_v7
#endif  // !__DAV_C220_CUBE__
