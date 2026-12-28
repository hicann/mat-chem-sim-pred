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

#include "eic_s4k_sort.h"

namespace edge_v5 {

constexpr uint32_t S4_RK_ZA      = 0x00000u;
constexpr uint32_t S4_RK_PA      = 0x00020u;
constexpr uint32_t S4_RK_PB      = 0x04220u;
constexpr uint32_t S4_RK_BLK_Z0  = 0x08400u;
constexpr uint32_t S4_RK_BLK_SUM = 0x08420u;
constexpr uint32_t S4_RK_BLK_Z1  = 0x08600u;
constexpr uint32_t S4_RK_BLK_OFF = 0x08620u;
constexpr uint32_t S4_RK_BLK_BRC = 0x08800u;
constexpr uint32_t S4_RK_BLK_TMP = 0x09000u;
constexpr uint32_t S4_RK_BLK_IOF = 0x09200u;

static __aicore__ __attribute__((always_inline)) inline void S4kRankInitAndLow(
    uint32_t kPad64, uint8_t reps64) {
  ResetMaskNorm();
  vector_dup(UbF32(S4_RK_ZA), 0.0f, 1, 1, 1, 8, 8);
  vector_dup(UbF32(S4_RK_BLK_Z0), 0.0f, 1, 1, 1, 8, 8);
  vector_dup(UbF32(S4_RK_BLK_Z1), 0.0f, 1, 1, 1, 8, 8);
  vector_dup(UbF32(S4_RK_PB), 1.0f, reps64, 1, 1, 8, 8);
  vector_dup(UbF32(U_INV), 0.0f, reps64, 1, 1, 8, 8);
  vector_dup(UbU32(U_SCR), U_NEWM, 1, 1, 1, 8, 0);
  pipe_barrier(PIPE_V);
  set_cmpmask(UbU32(U_SCR));
  pipe_barrier(PIPE_V);
  vsel(UbF32(S4_RK_PA), UbF32(S4_RK_PB), UbF32(U_INV), reps64, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
  pipe_barrier(PIPE_V);
  if (reps64 > 1u) vcadd(UbF32(S4_RK_BLK_SUM), UbF32(S4_RK_PA), reps64, 1, 1, 8, 0);
  BuildPrevOffFromSeed(UbU32(U_INV), UbI32(U_PREV64), kPad64);

  VGatherU32(UbU32(S4_RK_PB), UbU32(U_INV), S4_RK_ZA, kPad64);
  if (reps64 > 1u) vgather(UbU32(S4_RK_BLK_OFF), UbU32(U_PREV64), S4_RK_BLK_Z0, 8, 1);
  pipe_barrier(PIPE_V);
  set_mask_norm();
  set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFEULL);
  vadd(UbF32(S4_RK_PA), UbF32(S4_RK_PA), UbF32(S4_RK_PB), reps64, 1, 1, 1, 8, 8, 8);
  ResetMaskNorm();
  vadds(UbI32(U_INV), UbI32(U_INV), -4, reps64, 1, 1, 8, 8);
  if (reps64 > 1u) {
    vgather(UbU32(S4_RK_BLK_TMP), UbU32(U_PREV64), S4_RK_BLK_Z1, 8, 1);
    vadds(UbI32(S4_RK_BLK_IOF), UbI32(U_PREV64), -4, 1, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void S4kRankMidSteps(
    uint32_t kPad64, uint8_t reps64) {
  VGatherU32(UbU32(S4_RK_PB), UbU32(U_INV), S4_RK_ZA, kPad64);
  if (reps64 > 1u) vadd(UbF32(S4_RK_BLK_OFF), UbF32(S4_RK_BLK_OFF), UbF32(S4_RK_BLK_TMP), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFCULL);
  vadd(UbF32(S4_RK_PA), UbF32(S4_RK_PA), UbF32(S4_RK_PB), reps64, 1, 1, 1, 8, 8, 8);
  ResetMaskNorm();
  vadds(UbI32(U_INV), UbI32(U_INV), -8, reps64, 1, 1, 8, 8);
  if (reps64 > 2u) {
    vgather(UbU32(S4_RK_BLK_TMP), UbU32(S4_RK_BLK_IOF), S4_RK_BLK_Z1, 8, 1);
    vadds(UbI32(S4_RK_BLK_IOF), UbI32(S4_RK_BLK_IOF), -8, 1, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);

  VGatherU32(UbU32(S4_RK_PB), UbU32(U_INV), S4_RK_ZA, kPad64);
  if (reps64 > 2u) vadd(UbF32(S4_RK_BLK_OFF), UbF32(S4_RK_BLK_OFF), UbF32(S4_RK_BLK_TMP), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);
  set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFF0ULL);
  vadd(UbF32(S4_RK_PA), UbF32(S4_RK_PA), UbF32(S4_RK_PB), reps64, 1, 1, 1, 8, 8, 8);
  ResetMaskNorm();
  if (reps64 > 4u) vgather(UbU32(S4_RK_BLK_TMP), UbU32(S4_RK_BLK_IOF), S4_RK_BLK_Z1, 8, 1);
  pipe_barrier(PIPE_V);

  set_vector_mask(0ULL, 0x00000000000000FFULL);
  vadds(UbF32(S4_RK_PB), UbF32(S4_RK_PA), 0.0f, reps64, 1, 1, 8, 8);
  set_vector_mask(0ULL, 0x00FFFFFFFFFFFFFFULL);
  vadd(UbF32(S4_RK_PB + 32u), UbF32(S4_RK_PA + 32u), UbF32(S4_RK_PA), reps64, 1, 1, 1, 8, 8, 8);
  if (reps64 > 4u) {
    ResetMaskNorm();
    vadd(UbF32(S4_RK_BLK_OFF), UbF32(S4_RK_BLK_OFF), UbF32(S4_RK_BLK_TMP), 1, 1, 1, 1, 8, 8, 8);
  }
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void S4kRankHighSteps(uint8_t reps64) {
  set_vector_mask(0ULL, 0x000000000000FFFFULL);
  vadds(UbF32(S4_RK_PA), UbF32(S4_RK_PB), 0.0f, reps64, 1, 1, 8, 8);
  set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
  vadd(UbF32(S4_RK_PA + 64u), UbF32(S4_RK_PB + 64u), UbF32(S4_RK_PB), reps64, 1, 1, 1, 8, 8, 8);
  if (reps64 > 8u) {
    set_vector_mask(0ULL, 0x00000000000000FFULL);
    vadds(UbF32(S4_RK_BLK_SUM), UbF32(S4_RK_BLK_OFF), 0.0f, 1, 1, 1, 8, 8);
    set_vector_mask(0ULL, 0x00FFFFFFFFFFFFFFULL);
    vadd(UbF32(S4_RK_BLK_SUM + 32u), UbF32(S4_RK_BLK_OFF + 32u), UbF32(S4_RK_BLK_OFF), 1, 1, 1, 1, 8, 8, 8);
  } else if (reps64 > 1u) {
    ResetMaskNorm();
    vadds(UbF32(S4_RK_BLK_OFF), UbF32(S4_RK_BLK_OFF), -1.0f, 1, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);

  set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
  vadds(UbF32(S4_RK_PB), UbF32(S4_RK_PA), 0.0f, reps64, 1, 1, 8, 8);
  vadd(UbF32(S4_RK_PB + 128u), UbF32(S4_RK_PA + 128u), UbF32(S4_RK_PA), reps64, 1, 1, 1, 8, 8, 8);
  if (reps64 > 16u) {
    set_vector_mask(0ULL, 0x000000000000FFFFULL);
    vadds(UbF32(S4_RK_BLK_OFF), UbF32(S4_RK_BLK_SUM), 0.0f, 1, 1, 1, 8, 8);
    set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
    vadd(UbF32(S4_RK_BLK_OFF + 64u), UbF32(S4_RK_BLK_SUM + 64u), UbF32(S4_RK_BLK_SUM), 1, 1, 1, 1, 8, 8, 8);
    ResetMaskNorm();
  } else if (reps64 > 8u) {
    ResetMaskNorm();
    vadds(UbF32(S4_RK_BLK_SUM), UbF32(S4_RK_BLK_SUM), -1.0f, 1, 1, 1, 8, 8);
  } else if (reps64 > 1u) {
    ResetMaskNorm();
    vbrcb(UbU32(S4_RK_BLK_BRC), UbU32(S4_RK_BLK_OFF), 1, 8, 1);
  } else {
    ResetMaskNorm();
  }
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void ComputeRankPipeV(uint32_t k, bool allUnique) {
  uint32_t kPad64 = AlignUp(k, 64u);
  uint8_t reps64 = static_cast<uint8_t>(kPad64 >> 6);
  if (allUnique) {
    BuildIotaFromSeed(UbU32(U_INV), UbI32(U_IOTA64), kPad64);
    return;
  }
  S4kRankInitAndLow(kPad64, reps64);
  S4kRankMidSteps(kPad64, reps64);
  S4kRankHighSteps(reps64);
  if (reps64 == 1u) {
    vadds(UbF32(S4_RK_PB), UbF32(S4_RK_PB), -1.0f, 1, 1, 1, 8, 8);
  } else if (reps64 <= 8u) {
    vadd(UbF32(S4_RK_PB), UbF32(S4_RK_PB), UbF32(S4_RK_BLK_BRC), reps64, 1, 1, 0, 8, 8, 1);
  } else {
    uint32_t curBlk = (reps64 > 16u) ? S4_RK_BLK_OFF : S4_RK_BLK_SUM;
    if (reps64 > 32u) {
      set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
      vadds(UbF32(S4_RK_BLK_SUM), UbF32(S4_RK_BLK_OFF), 0.0f, 1, 1, 1, 8, 8);
      vadd(UbF32(S4_RK_BLK_SUM + 128u), UbF32(S4_RK_BLK_OFF + 128u), UbF32(S4_RK_BLK_OFF), 1, 1, 1, 1, 8, 8, 8);
      ResetMaskNorm();
      pipe_barrier(PIPE_V);
      curBlk = S4_RK_BLK_SUM;
    }
    if (reps64 > 16u) {
      vadds(UbF32(curBlk), UbF32(curBlk), -1.0f, 1, 1, 1, 8, 8);
      pipe_barrier(PIPE_V);
    }
    vbrcb(UbU32(S4_RK_BLK_BRC), UbU32(curBlk), 1, 8, static_cast<uint8_t>((reps64 + 7u) >> 3));
    pipe_barrier(PIPE_V);
    vadd(UbF32(S4_RK_PB), UbF32(S4_RK_PB), UbF32(S4_RK_BLK_BRC), reps64, 1, 1, 0, 8, 8, 1);
  }
  pipe_barrier(PIPE_V);
  vconv_f322s32z(UbI32(U_INV), UbF32(S4_RK_PB), reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline bool BuildInverseSortRaw(
    uint32_t k, bool allUnique, bool hasPendingMte3) {
  uint8_t reps64 = static_cast<uint8_t>(AlignUp(k, 64u) >> 6);
  ComputeRankPipeV(k, allUnique);
  bool waitedMte3 = false;
  if (hasPendingMte3 && (k > 2048u)) {
    WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    waitedMte3 = true;
  }
  ResetMaskNorm();
  vmuls(UbI32(U_KEY), UbI32(U_ORDER), -1, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(UbI32(U_KEY), UbI32(U_KEY), FLOAT_KEY_TOP, reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  uint32_t nPad = 0u;
  uint32_t sortedOff = HardwareSortUbRaw(U_KEY, U_INV, 0x00000u, (k <= 2048u) ? 0x04200u : 0x10800u, k, nPad);
  ResetMaskNorm();
  vreducev2(UbU32(U_KEY), UbU32(sortedOff), UbU32(U_DUMMY), static_cast<uint8_t>(nPad >> 5), 1, 2, 8, 0);
  pipe_barrier(PIPE_V);
  return waitedMte3;
}

static __aicore__ __attribute__((always_inline)) inline void S4kBuildSliceMask(
    uint32_t kPad64, uint8_t reps64, uint32_t lo, uint32_t hi, uint32_t k) {
  ResetMaskNorm();
  vconv_s322f32(UbF32(0x00000u), UbI32(U_ORDER), reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  if (lo == 0u) {
    vcmpvs_lt(UbU8(U_AUXM), UbF32(0x00000u), static_cast<float>(static_cast<int32_t>(hi)), reps64, 1, 1, 8, 8);
  } else if (hi == k) {
    vcmpvs_ge(UbU8(U_AUXM), UbF32(0x00000u), static_cast<float>(static_cast<int32_t>(lo)), reps64, 1, 1, 8, 8);
  } else {
    vcmpvs_ge(UbU8(U_AUXM), UbF32(0x00000u), static_cast<float>(static_cast<int32_t>(lo)), reps64, 1, 1, 8, 8);
    vcmpvs_lt(UbU8(U_AUXM2), UbF32(0x00000u), static_cast<float>(static_cast<int32_t>(hi)), reps64, 1, 1, 8, 8);
    pipe_barrier(PIPE_V);
    uint8_t mReps = static_cast<uint8_t>(AlignUp(kPad64 >> 3, 256u) >> 8);
    if (mReps == 0u) mReps = 1u;
    vand(UbU16(U_AUXM), UbU16(U_AUXM), UbU16(U_AUXM2), mReps, 1, 1, 1, 8, 8, 8);
  }
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void BuildInverseSliceMc(
    uint32_t k, bool allUnique, uint32_t sliceId, uint32_t numSlices, GM_ADDR invGm, bool hasPendingMte3) {
  if (numSlices == 0u) {
    if (hasPendingMte3) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    return;
  }
  uint32_t sliceSpan = AlignUp((k + numSlices - 1u) / numSlices, 128u);
  uint32_t lo = sliceId * sliceSpan;
  if (lo >= k) {
    if (hasPendingMte3) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    return;
  }
  uint32_t hi = (lo + sliceSpan < k) ? (lo + sliceSpan) : k, cnt = hi - lo;
  uint32_t kPad64 = AlignUp(k, 64u);
  ComputeRankPipeV(k, allUnique);
  S4kBuildSliceMask(kPad64, static_cast<uint8_t>(kPad64 >> 6), lo, hi, k);

  set_mask_count();
  set_vector_mask(0ULL, static_cast<uint64_t>(k));
  vreducev2(UbU32(0x04200u), UbU32(U_ORDER), UbU32(U_AUXM), 1, 1, 0, 8, 0);
  vreducev2(UbU32(0x08400u), UbU32(U_INV), UbU32(U_AUXM), 1, 1, 0, 8, 0);
  ResetMaskNorm();
  pipe_barrier(PIPE_V);

  uint8_t cReps64 = static_cast<uint8_t>(AlignUp(cnt, 64u) >> 6);
  vmuls(UbI32(0x04200u), UbI32(0x04200u), -1, cReps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  vadds(UbI32(0x04200u), UbI32(0x04200u), FLOAT_KEY_TOP, cReps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
  uint32_t nPad = 0u;
  uint32_t sortedOff = (cnt <= 512u)
      ? HardwareSortPow2Small(0x04200u, 0x08400u, 0x00000u, 0x0C600u, cnt, nPad)
      : HardwareSortUbRaw(0x04200u, 0x08400u, 0x00000u, 0x0C600u, cnt, nPad);
  ResetMaskNorm();
  vreducev2(UbU32(0x04200u), UbU32(sortedOff), UbU32(U_DUMMY), static_cast<uint8_t>(nPad >> 5), 1, 2, 8, 0);
  SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
  WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
  StoreB32(reinterpret_cast<__gm__ int32_t*>(invGm) + lo, UbU8(0x04200u), cnt);
  if (hasPendingMte3) WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
  SetFlag<HardEvent::MTE3_S>(EVENT_ID1);
  WaitFlag<HardEvent::MTE3_S>(EVENT_ID1);
}

}  // namespace edge_v5
