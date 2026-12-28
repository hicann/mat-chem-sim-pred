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

#include "eic_small_shared.h"

namespace edge_v5 {

struct RankPipeLayout {
  uint32_t zA;
  uint32_t pA;
  uint32_t pB;
  uint32_t blkZ0;
  uint32_t blkSum;
  uint32_t blkZ1;
  uint32_t blkOff;
  uint32_t blkBrc;
  uint32_t blkTmp;
  uint32_t blkIof;
  uint32_t scr;
  uint32_t inv;
  uint32_t prev;
  uint32_t sltmp;
  uint32_t order;
  uint32_t auxm;
};

static __aicore__ __attribute__((always_inline)) inline void RankPipeInitAndStep1(
    const RankPipeLayout& L, uint8_t reps64, bool doSliceFilter, uint32_t sliceShift, uint32_t sliceId) {
  ResetMaskNorm();
  set_cmpmask(UbU32(L.scr));
  vector_dup(UbF32(L.zA), 0.0f, 1, 1, 1, 8, 8);
  vector_dup(UbF32(L.blkZ0), -1.0f, 1, 1, 1, 8, 8);
  vector_dup(UbF32(L.blkZ1), 0.0f, 1, 1, 1, 8, 8);
  vector_dup(UbF32(L.pB), 1.0f, reps64, 1, 1, 8, 8);
  vector_dup(UbF32(L.inv), 0.0f, reps64, 1, 1, 8, 8);
  if (doSliceFilter) {
    vshr(UbI32(L.sltmp), UbI32(L.order), static_cast<int32_t>(sliceShift), reps64, 1, 1, 8, 8, false);
  }
  pipe_barrier(PIPE_V);
  if (doSliceFilter) {
    vcmpvs_eq(UbU8(L.auxm), UbI32(L.sltmp), static_cast<int32_t>(sliceId), reps64, 1, 1, 8, 8);
  }
  vsel(UbF32(L.pA), UbF32(L.pB), UbF32(L.inv), reps64, 1, 1, 1, 8, 8, 8, VSEL_TENSOR);
  pipe_barrier(PIPE_V);
  if (reps64 > 1u) vcadd(UbF32(L.blkSum), UbF32(L.pA), reps64, 1, 1, 8, 0);
  vgather(UbU32(L.pB), UbU32(L.prev), L.zA, 8, reps64);
  pipe_barrier(PIPE_V);

  set_mask_norm();
  set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFEULL);
  vadd(UbF32(L.pA), UbF32(L.pA), UbF32(L.pB), reps64, 1, 1, 1, 8, 8, 8);
  ResetMaskNorm();
  vadds(UbI32(L.inv), UbI32(L.prev), -4, reps64, 1, 1, 8, 8);
  if (reps64 > 1u) vgather(UbU32(L.blkOff), UbU32(L.prev), L.blkZ0, 8, 1);
  pipe_barrier(PIPE_V);

  vgather(UbU32(L.pB), UbU32(L.inv), L.zA, 8, reps64);
  if (reps64 > 1u) {
    vgather(UbU32(L.blkTmp), UbU32(L.prev), L.blkZ1, 8, 1);
    vadds(UbI32(L.blkIof), UbI32(L.prev), -4, 1, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RankPipeSteps24816(
    const RankPipeLayout& L, uint8_t reps64) {
  set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFFCULL);
  vadd(UbF32(L.pA), UbF32(L.pA), UbF32(L.pB), reps64, 1, 1, 1, 8, 8, 8);
  ResetMaskNorm();
  vadds(UbI32(L.inv), UbI32(L.inv), -8, reps64, 1, 1, 8, 8);
  if (reps64 > 1u) vadd(UbF32(L.blkOff), UbF32(L.blkOff), UbF32(L.blkTmp), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  vgather(UbU32(L.pB), UbU32(L.inv), L.zA, 8, reps64);
  if (reps64 > 2u) {
    vgather(UbU32(L.blkTmp), UbU32(L.blkIof), L.blkZ1, 8, 1);
    vadds(UbI32(L.blkIof), UbI32(L.blkIof), -8, 1, 1, 1, 8, 8);
  }
  pipe_barrier(PIPE_V);

  set_vector_mask(0ULL, 0xFFFFFFFFFFFFFFF0ULL);
  vadd(UbF32(L.pA), UbF32(L.pA), UbF32(L.pB), reps64, 1, 1, 1, 8, 8, 8);
  ResetMaskNorm();
  if (reps64 > 2u) vadd(UbF32(L.blkOff), UbF32(L.blkOff), UbF32(L.blkTmp), 1, 1, 1, 1, 8, 8, 8);
  pipe_barrier(PIPE_V);

  set_vector_mask(0ULL, 0x00000000000000FFULL);
  vadds(UbF32(L.pB), UbF32(L.pA), 0.0f, reps64, 1, 1, 8, 8);
  set_vector_mask(0ULL, 0x00FFFFFFFFFFFFFFULL);
  vadd(UbF32(L.pB + 32u), UbF32(L.pA + 32u), UbF32(L.pA), reps64, 1, 1, 1, 8, 8, 8);
  if (reps64 > 4u) {
    ResetMaskNorm();
    vgather(UbU32(L.blkTmp), UbU32(L.blkIof), L.blkZ1, 8, 1);
  }
  pipe_barrier(PIPE_V);

  set_vector_mask(0ULL, 0x000000000000FFFFULL);
  vadds(UbF32(L.pA), UbF32(L.pB), 0.0f, reps64, 1, 1, 8, 8);
  set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
  vadd(UbF32(L.pA + 64u), UbF32(L.pB + 64u), UbF32(L.pB), reps64, 1, 1, 1, 8, 8, 8);
  if (reps64 > 4u) {
    ResetMaskNorm();
    vadd(UbF32(L.blkOff), UbF32(L.blkOff), UbF32(L.blkTmp), 1, 1, 1, 1, 8, 8, 8);
  }
  pipe_barrier(PIPE_V);
}

static __aicore__ __attribute__((always_inline)) inline void RankPipeStep32AndFinish(
    const RankPipeLayout& L, uint8_t reps64, bool allowGt8) {
  set_vector_mask(0ULL, 0x00000000FFFFFFFFULL);
  vadds(UbF32(L.pB), UbF32(L.pA), 0.0f, reps64, 1, 1, 8, 8);
  vadd(UbF32(L.pB + 128u), UbF32(L.pA + 128u), UbF32(L.pA), reps64, 1, 1, 1, 8, 8, 8);
  if (allowGt8 && reps64 > 8u) {
    set_vector_mask(0ULL, 0x00000000000000FFULL);
    vadds(UbF32(L.blkSum), UbF32(L.blkOff), 0.0f, 1, 1, 1, 8, 8);
    set_vector_mask(0ULL, 0x00FFFFFFFFFFFFFFULL);
    vadd(UbF32(L.blkSum + 32u), UbF32(L.blkOff + 32u), UbF32(L.blkOff), 1, 1, 1, 1, 8, 8, 8);
    ResetMaskNorm();
  } else if (reps64 > 1u) {
    ResetMaskNorm();
    vbrcb(UbU32(L.blkBrc), UbU32(L.blkOff), 1, 8, 1);
  } else {
    ResetMaskNorm();
  }
  pipe_barrier(PIPE_V);

  if (reps64 == 1u) {
    vadds(UbF32(L.pB), UbF32(L.pB), -1.0f, 1, 1, 1, 8, 8);
  } else if (!allowGt8 || reps64 <= 8u) {
    vadd(UbF32(L.pB), UbF32(L.pB), UbF32(L.blkBrc), reps64, 1, 1, 0, 8, 8, 1);
  } else {
    uint32_t curBlk = L.blkSum;
    if (reps64 > 16u) {
      set_vector_mask(0ULL, 0x000000000000FFFFULL);
      vadds(UbF32(L.blkOff), UbF32(L.blkSum), 0.0f, 1, 1, 1, 8, 8);
      set_vector_mask(0ULL, 0x0000FFFFFFFFFFFFULL);
      vadd(UbF32(L.blkOff + 64u), UbF32(L.blkSum + 64u), UbF32(L.blkSum), 1, 1, 1, 1, 8, 8, 8);
      ResetMaskNorm();
      pipe_barrier(PIPE_V);
      curBlk = L.blkOff;
    }
    vbrcb(UbU32(L.blkBrc), UbU32(curBlk), 1, 8, static_cast<uint8_t>((reps64 + 7u) >> 3));
    pipe_barrier(PIPE_V);
    vadd(UbF32(L.pB), UbF32(L.pB), UbF32(L.blkBrc), reps64, 1, 1, 0, 8, 8, 1);
  }
  pipe_barrier(PIPE_V);
  vconv_f322s32z(UbI32(L.inv), UbF32(L.pB), reps64, 1, 1, 8, 8);
  pipe_barrier(PIPE_V);
}

}  // namespace edge_v5
