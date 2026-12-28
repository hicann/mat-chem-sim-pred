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

#include <cstdint>
#if defined(__NPU_DEVICE__) && !defined(__DAV_C220_CUBE__)
#define L2_CACHE_HINT 1
#endif
#include "kernel_operator.h"
#include "edge_index_coalesce_tiling.h"

namespace edge_v5 {
using namespace AscendC;

constexpr uint32_t TINY_LIMIT = 8u;
constexpr uint32_t SMALL512_LIMIT = 512u;
constexpr uint32_t SMALL2K_LIMIT = 2048u;
constexpr uint32_t SMALL4K_LIMIT = 4096u;
constexpr uint32_t SUB_BUCKET_CAP = 32768u;
constexpr uint32_t KEY_MAX_NODE_1PASS = 46159u;
constexpr uint32_t KEY30_MAX_NODES = 1048576u;
constexpr int32_t FLOAT_KEY_TOP = 0x7F7FFFFF;
constexpr int32_t FLOAT_POS_BASE = 0x00800000;
constexpr uint8_t VSEL_TENSOR = static_cast<uint8_t>(SELMODE::VSEL_TENSOR_TENSOR_MODE);

using ::SmallPlan;
using ::LargePlan;

static __aicore__ __attribute__((always_inline)) inline uint32_t AlignUp(uint32_t x, uint32_t a) {
  return (x + a - 1u) & ~(a - 1u);
}

static __aicore__ __attribute__((always_inline)) inline uint32_t Ctz64Fast(uint64_t w) {
  uint64_t lsb = w & (0ULL - w);
  return static_cast<uint32_t>(63 - clz(lsb));
}

static __aicore__ __attribute__((always_inline)) inline uint32_t Popcnt64Fast(uint64_t w) {
#ifdef ASCENDC_CPU_DEBUG
  return static_cast<uint32_t>(__builtin_popcountll(w));
#else
  return static_cast<uint32_t>(bcnt1(w));
#endif
}

static __aicore__ __attribute__((always_inline)) inline void ResetMaskNorm() {
  set_mask_norm();
  set_vector_mask(~0ULL, ~0ULL);
}

static __aicore__ __attribute__((always_inline)) inline void SyncAllCores() {
  pipe_barrier(PIPE_ALL);
  SyncAll();
  ResetMaskNorm();
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline __ubuf__ T* UbAt(uint32_t byteOff) {
  return reinterpret_cast<__ubuf__ T*>(0) + (byteOff / static_cast<uint32_t>(sizeof(T)));
}

static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint8_t* UbU8(uint32_t off) { return UbAt<uint8_t>(off); }
static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint16_t* UbU16(uint32_t off) { return UbAt<uint16_t>(off); }
static __aicore__ __attribute__((always_inline)) inline __ubuf__ int32_t* UbI32(uint32_t off) { return UbAt<int32_t>(off); }
static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint32_t* UbU32(uint32_t off) { return UbAt<uint32_t>(off); }
static __aicore__ __attribute__((always_inline)) inline __ubuf__ float* UbF32(uint32_t off) { return UbAt<float>(off); }
static __aicore__ __attribute__((always_inline)) inline __ubuf__ uint64_t* UbU64(uint32_t off) { return UbAt<uint64_t>(off); }

static __aicore__ __attribute__((always_inline)) inline uint32_t PopcntMaskBits(uint32_t maskOff, uint32_t k) {
  __ubuf__ const uint64_t* m64 = UbU64(maskOff);
  uint32_t full = k >> 6, tail = k & 63u, c = 0u;
  for (uint32_t w = 0u; w < full; ++w) {
    c += Popcnt64Fast(m64[w]);
  }
  if (tail != 0u) {
    c += Popcnt64Fast(m64[full] & ((1ULL << tail) - 1ULL));
  }
  return c;
}

static __aicore__ __attribute__((always_inline)) inline void MrgSort4Quad(
    uint32_t dstOff, uint32_t srcBase, uint32_t stepBytes, uint8_t rep, uint16_t len) {
  __ubuf__ float* s[4] = {
    UbF32(srcBase), UbF32(srcBase + stepBytes),
    UbF32(srcBase + (stepBytes << 1)), UbF32(srcBase + stepBytes * 3u)
  };
  vmrgsort4(UbF32(dstOff), s, rep, len, len, len, len, false, 0xFu);
}

static __aicore__ __attribute__((always_inline)) inline void Sort384IntoPing(
    uint32_t keyOff, uint32_t valOff, uint32_t pingOff, uint32_t pongOff) {
  vbitsort(UbF32(pingOff), UbF32(keyOff), UbU32(valOff), 12);
  pipe_barrier(PIPE_V);
  MrgSort4Quad(pongOff, pingOff, 256u, 3u, 32u);
  pipe_barrier(PIPE_V);
  __ubuf__ float* s[4] = {UbF32(pongOff), UbF32(pongOff + 1024u), UbF32(pongOff + 2048u), UbF32(pongOff)};
  vmrgsort4(UbF32(pingOff), s, 1, 128, 128, 128, 0, false, 0x7u);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void Sort1280IntoPong(
    uint32_t keyOff, uint32_t valOff, uint32_t pingOff, uint32_t pongOff) {
  vbitsort(UbF32(pingOff), UbF32(keyOff), UbU32(valOff), 40);
  pipe_barrier(PIPE_V);
  MrgSort4Quad(pongOff, pingOff, 256u, 10u, 32u);
  pipe_barrier(PIPE_V);
  MrgSort4Quad(pingOff, pongOff, 1024u, 2u, 128u);
  __ubuf__ float* s2[4] = {UbF32(pongOff + 8192u), UbF32(pongOff + 9216u), UbF32(pongOff), UbF32(pongOff)};
  vmrgsort4(UbF32(pingOff + 8192u), s2, 1, 128, 128, 0, 0, false, 0x3u);
  pipe_barrier(PIPE_V);
  __ubuf__ float* s3[4] = {UbF32(pingOff), UbF32(pingOff + 4096u), UbF32(pingOff + 8192u), UbF32(pingOff)};
  vmrgsort4(UbF32(pongOff), s3, 1, 512, 512, 256, 0, false, 0x7u);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void LoadB32Small(
    __ubuf__ uint8_t* dstUb, __gm__ const void* srcGm, uint32_t countWords) {
  uint32_t bytes = countWords << 2;
  __gm__ uint8_t* s = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(srcGm));
  if (((reinterpret_cast<uint64_t>(s) | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
    copy_gm_to_ubuf(dstUb, s, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
  } else {
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t*>(dstUb),
                 reinterpret_cast<__gm__ int32_t*>(s), 0, 1, bytes, 0, 0, 0, 0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void LoadB32Fast512(
    __ubuf__ uint8_t* dstUb, __gm__ const void* srcGm, uint32_t countWords) {
  if (countWords == 0u) return;
#if !defined(ASCENDC_CPU_DEBUG)
  __gm__ uint8_t* s = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(srcGm));
  if (countWords >= 64u && (reinterpret_cast<uint64_t>(s) & 511ULL) == 0ULL) {
    uint32_t blks16 = ((countWords + 127u) >> 7) << 4;
    if (blks16 <= 65520u) {
      copy_gm_to_ubuf(dstUb, s, 0, 1, static_cast<uint16_t>(blks16), 0, 0);
      return;
    }
  }
#endif
  LoadB32Small(dstUb, srcGm, countWords);
}

static __aicore__ __attribute__((always_inline)) inline void StoreB32Small(
    __gm__ void* dstGm, __ubuf__ uint8_t* srcUb, uint32_t countWords) {
  uint32_t bytes = countWords << 2;
  __gm__ uint8_t* d = reinterpret_cast<__gm__ uint8_t*>(dstGm);
  if (((reinterpret_cast<uint64_t>(d) | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL) {
    copy_ubuf_to_gm(d, srcUb, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
  } else {
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(d),
                 reinterpret_cast<__ubuf__ int32_t*>(srcUb),
                 0, 1, bytes, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void LoadB32(
    __ubuf__ uint8_t* dstUb, __gm__ const void* srcGm, uint32_t countWords) {
  if (countWords == 0u) return;
  uint32_t bytes = countWords << 2;
  __gm__ uint8_t* s = const_cast<__gm__ uint8_t*>(reinterpret_cast<__gm__ const uint8_t*>(srcGm));
  if (((reinterpret_cast<uint64_t>(s) | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL && (bytes >> 5) <= 65535u) {
    copy_gm_to_ubuf(dstUb, s, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
  } else {
    copy_gm_to_ubuf_align_b32(reinterpret_cast<__ubuf__ int32_t*>(dstUb),
                 reinterpret_cast<__gm__ int32_t*>(s), 0, 1, bytes, 0, 0, 0, 0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void StoreB32(
    __gm__ void* dstGm, __ubuf__ uint8_t* srcUb, uint32_t countWords) {
  if (countWords == 0u) return;
  uint32_t bytes = countWords << 2;
  __gm__ uint8_t* d = reinterpret_cast<__gm__ uint8_t*>(dstGm);
  if (((reinterpret_cast<uint64_t>(d) | static_cast<uint64_t>(bytes)) & 31ULL) == 0ULL && (bytes >> 5) <= 65535u) {
    copy_ubuf_to_gm(d, srcUb, 0, 1, static_cast<uint16_t>(bytes >> 5), 0, 0);
  } else {
    copy_ubuf_to_gm_align_b32(reinterpret_cast<__gm__ int32_t*>(d),
                 reinterpret_cast<__ubuf__ int32_t*>(srcUb),
                 0, 1, bytes, static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
  }
}

static __aicore__ __attribute__((always_inline)) inline void StoreRowsF32(
    __gm__ float* dstGm, __ubuf__ float* srcUb, uint32_t numRows, uint32_t d, uint32_t pitch) {
  if (numRows == 0u || d == 0u) return;
  if (d == pitch) {
    StoreB32(dstGm, reinterpret_cast<__ubuf__ uint8_t*>(srcUb), numRows * d);
  } else {
    copy_ubuf_to_gm_align_b32(dstGm, srcUb, 0, static_cast<uint16_t>(numRows), d << 2,
                 static_cast<uint8_t>(0), static_cast<uint8_t>(0), 0, 0);
  }
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void DupVal(__ubuf__ T* dst, T val, uint32_t n) {
  uint32_t reps = (n + 63u) >> 6;
  uint32_t off = 0u;
  ResetMaskNorm();
  while (reps > 0u) {
    uint32_t r = reps > 255u ? 255u : reps;
    vector_dup(dst + off, val, static_cast<uint8_t>(r), 1, 1, 8, 8);
    off += r << 6;
    reps -= r;
  }
}

static __aicore__ __attribute__((always_inline)) inline void DupI32(__ubuf__ int32_t* dst, int32_t val, uint32_t n) {
  DupVal<int32_t>(dst, val, n);
}

static __aicore__ __attribute__((always_inline)) inline void DupU32(__ubuf__ uint32_t* dst, uint32_t val, uint32_t n) {
  DupVal<int32_t>(reinterpret_cast<__ubuf__ int32_t*>(dst), static_cast<int32_t>(val), n);
}

static __aicore__ __attribute__((always_inline)) inline void DupF32(__ubuf__ float* dst, float val, uint32_t n) {
  DupVal<float>(dst, val, n);
}

template <typename T>
static __aicore__ __attribute__((always_inline)) inline void CopyUbVal(
    __ubuf__ T* dst, __ubuf__ T* src, uint32_t n, T zeroVal) {
  if (n == 0u) return;
  uint32_t full = n >> 6, tail = n & 63u, off = 0u;
  ResetMaskNorm();
  while (full > 0u) {
    uint32_t r = full > 255u ? 255u : full;
    vadds(dst + off, src + off, zeroVal, static_cast<uint8_t>(r), 1, 1, 8, 8);
    off += r << 6;
    full -= r;
  }
  if (tail > 0u) {
    set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
    vadds(dst + off, src + off, zeroVal, 1, 1, 1, 8, 8);
    ResetMaskNorm();
  }
}

static __aicore__ __attribute__((always_inline)) inline void CopyUbF32(__ubuf__ float* dst, __ubuf__ float* src, uint32_t n) {
  CopyUbVal<float>(dst, src, n, 0.0f);
}

static __aicore__ __attribute__((always_inline)) inline void CopyUbI32(__ubuf__ int32_t* dst, __ubuf__ int32_t* src, uint32_t n) {
  CopyUbVal<int32_t>(dst, src, n, 0);
}

static __aicore__ __attribute__((always_inline)) inline void VAddF32(
    __ubuf__ float* dst, __ubuf__ float* s0, __ubuf__ float* s1, uint32_t n) {
  if (n == 0u) return;
  uint32_t full = n >> 6, tail = n & 63u, off = 0u;
  ResetMaskNorm();
  while (full > 0u) {
    uint32_t r = full > 255u ? 255u : full;
    vadd(dst + off, s0 + off, s1 + off, static_cast<uint8_t>(r), 1, 1, 1, 8, 8, 8);
    off += r << 6;
    full -= r;
  }
  if (tail > 0u) {
    set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
    vadd(dst + off, s0 + off, s1 + off, 1, 1, 1, 1, 8, 8, 8);
    ResetMaskNorm();
  }
}

static __aicore__ __attribute__((always_inline)) inline void VGatherU32(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* byteOffs, uint32_t srcBaseByteOff, uint32_t n) {
  if (n == 0u) return;
  uint32_t full = n >> 6, tail = n & 63u, elemOff = 0u;
  ResetMaskNorm();
  while (full > 0u) {
    uint32_t r = full > 255u ? 255u : full;
    vgather(dst + elemOff, byteOffs + elemOff, srcBaseByteOff, 8, static_cast<uint8_t>(r));
    elemOff += r << 6;
    full -= r;
  }
  if (tail > 0u) {
    set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
    vgather(dst + elemOff, byteOffs + elemOff, srcBaseByteOff, 8, 1);
    ResetMaskNorm();
  }
}

static __aicore__ __attribute__((always_inline)) inline void VGatherSmall(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* byteOffs, uint32_t srcBaseByteOff, uint32_t n) {
  uint32_t full = n >> 6, tail = n & 63u;
  ResetMaskNorm();
  if (full > 0u) {
    vgather(dst, byteOffs, srcBaseByteOff, 8, static_cast<uint8_t>(full));
  }
  if (tail > 0u) {
    uint32_t elemOff = full << 6;
    set_vector_mask(0ULL, (1ULL << tail) - 1ULL);
    vgather(dst + elemOff, byteOffs + elemOff, srcBaseByteOff, 8, 1);
    ResetMaskNorm();
  }
}

static __aicore__ __attribute__((always_inline)) inline void VGatherBlocksSmall(
    __ubuf__ uint32_t* dst, __ubuf__ uint32_t* rowByteOffs, uint32_t srcBaseByteOff, uint32_t uTake, uint32_t d) {
  uint8_t reps = static_cast<uint8_t>((uTake + 7u) >> 3);
  if (reps == 0u) return;
  ResetMaskNorm();
  if (d == 8u) {
    vgatherb(dst, rowByteOffs, srcBaseByteOff, 8, 1, reps);
  } else if (d == 16u) {
    vgatherb(dst, rowByteOffs, srcBaseByteOff, 16, 2, reps);
    vgatherb(dst + 8u, rowByteOffs, srcBaseByteOff + 32u, 16, 2, reps);
  } else {
    vgatherb(dst, rowByteOffs, srcBaseByteOff, 32, 4, reps);
    vgatherb(dst + 8u, rowByteOffs, srcBaseByteOff + 32u, 32, 4, reps);
    vgatherb(dst + 16u, rowByteOffs, srcBaseByteOff + 64u, 32, 4, reps);
    vgatherb(dst + 24u, rowByteOffs, srcBaseByteOff + 96u, 32, 4, reps);
  }
}

}  // namespace edge_v5
