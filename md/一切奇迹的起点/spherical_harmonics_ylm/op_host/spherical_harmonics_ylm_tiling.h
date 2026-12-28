/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SH_HOST_TILING_H
#define QIJI_SH_HOST_TILING_H

#include <cstdint>

namespace qiji_sh_host {

enum ShYlmPathKind : int32_t {
    SH_PATH_L0_ONE = 0,
    SH_PATH_L0_VEC = 1,
    SH_PATH_L1_ONE = 2,
    SH_PATH_L1_TINY21 = 3,
    SH_PATH_L1_VG64 = 4,
    SH_PATH_L1_MC_UB = 5,
    SH_PATH_L2_SMALL1B = 6,
    SH_PATH_L2_TINY21 = 7,
    SH_PATH_L2_MC_UB = 8,
    SH_PATH_L3_SMALL1B = 9,
    SH_PATH_L3_TINY21 = 10,
    SH_PATH_L3_VG64 = 11,
    SH_PATH_L3_VN_LIN_PP = 12,
    SH_PATH_L4_SMALL1B = 13,
    SH_PATH_L4_VG64 = 14,
    SH_PATH_L4_OVL768 = 15
};

struct ShYlmTilingSpec {
    int64_t totalPoints;
    int64_t chunkPoints;
    int32_t lmax;
    int32_t pathKind;
    uint32_t blockDim;
    int64_t outChannels;
};

inline int64_t ShHostChunk(int64_t total, int64_t blocks) {
    if (blocks <= 0) {
        return total;
    }
    if (blocks == 1) {
        return total;
    }
    int64_t q = (total + blocks - 1) / blocks;
    return (q + 7) & ~7LL;
}

inline int64_t ShClampBlocks(int64_t blocks, int64_t waveCap) {
    if (blocks < 1) {
        return 1;
    }
    return (blocks > waveCap) ? waveCap : blocks;
}

inline void ShAssignSingleBlock(int64_t total, int32_t pathKind, ShYlmTilingSpec& spec) {
    spec.blockDim = 1U;
    spec.chunkPoints = total;
    spec.pathKind = pathKind;
}

inline void ShSelectL0(int64_t total, int64_t waveCap, ShYlmTilingSpec& spec) {
    if (total == 1) {
        ShAssignSingleBlock(total, SH_PATH_L0_ONE, spec);
        return;
    }
    int64_t blocks = ShClampBlocks((total + 255) / 256, waveCap);
    spec.blockDim = static_cast<uint32_t>(blocks);
    spec.chunkPoints = ShHostChunk(total, blocks);
    spec.pathKind = SH_PATH_L0_VEC;
}

inline void ShSelectL1(int64_t total, int64_t waveCap, ShYlmTilingSpec& spec) {
    if (total == 1) {
        ShAssignSingleBlock(total, SH_PATH_L1_ONE, spec);
        return;
    }
    if (total <= 21) {
        ShAssignSingleBlock(total, SH_PATH_L1_TINY21, spec);
        return;
    }
    int64_t blocks = ShClampBlocks((total + 63) / 64, waveCap);
    if (total <= 512 && total <= waveCap * 64) {
        while (blocks < waveCap && ShHostChunk(total, blocks) > 64) {
            ++blocks;
        }
        int64_t chunk = ShHostChunk(total, blocks);
        spec.blockDim = static_cast<uint32_t>(blocks);
        spec.chunkPoints = chunk;
        spec.pathKind = (chunk <= 64) ? SH_PATH_L1_VG64 : SH_PATH_L1_MC_UB;
        return;
    }
    spec.blockDim = static_cast<uint32_t>(blocks);
    spec.chunkPoints = ShHostChunk(total, blocks);
    spec.pathKind = SH_PATH_L1_MC_UB;
}

inline void ShSelectL2(int64_t total, int64_t waveCap, ShYlmTilingSpec& spec) {
    if (total <= 2) {
        ShAssignSingleBlock(total, SH_PATH_L2_SMALL1B, spec);
        return;
    }
    if (total <= 21) {
        ShAssignSingleBlock(total, SH_PATH_L2_TINY21, spec);
        return;
    }
    int64_t blocks = ShClampBlocks((total + 63) / 64, waveCap);
    spec.blockDim = static_cast<uint32_t>(blocks);
    spec.chunkPoints = ShHostChunk(total, blocks);
    spec.pathKind = SH_PATH_L2_MC_UB;
}

inline void ShSelectL3(int64_t total, int64_t waveCap, ShYlmTilingSpec& spec) {
    if (total <= 4) {
        ShAssignSingleBlock(total, SH_PATH_L3_SMALL1B, spec);
        return;
    }
    if (total <= 21) {
        ShAssignSingleBlock(total, SH_PATH_L3_TINY21, spec);
        return;
    }
    if (total <= 512 && total <= waveCap * 64) {
        int64_t blocks = ShClampBlocks((total + 55) / 56, waveCap);
        while (blocks < waveCap && ShHostChunk(total, blocks) > 64) {
            ++blocks;
        }
        int64_t chunk = ShHostChunk(total, blocks);
        spec.blockDim = static_cast<uint32_t>(blocks);
        spec.chunkPoints = chunk;
        spec.pathKind = (chunk <= 64) ? SH_PATH_L3_VG64 : SH_PATH_L3_VN_LIN_PP;
        return;
    }
    int64_t blocks = ShClampBlocks((total + 127) / 128, waveCap);
    spec.blockDim = static_cast<uint32_t>(blocks);
    spec.chunkPoints = ShHostChunk(total, blocks);
    spec.pathKind = SH_PATH_L3_VN_LIN_PP;
}

inline void ShSelectL4(int64_t total, int64_t waveCap, ShYlmTilingSpec& spec) {
    if (total <= 8) {
        ShAssignSingleBlock(total, SH_PATH_L4_SMALL1B, spec);
        return;
    }
    if (total <= 64) {
        ShAssignSingleBlock(total, SH_PATH_L4_VG64, spec);
        return;
    }
    if (total <= 128 && total <= waveCap * 64) {
        int64_t blocks = ShClampBlocks((total + 63) / 64, waveCap);
        while (blocks < waveCap && ShHostChunk(total, blocks) > 64) {
            ++blocks;
        }
        int64_t chunk = ShHostChunk(total, blocks);
        spec.blockDim = static_cast<uint32_t>(blocks);
        spec.chunkPoints = chunk;
        spec.pathKind = (chunk <= 64) ? SH_PATH_L4_VG64 : SH_PATH_L4_OVL768;
        return;
    }
    int64_t blocks = ShClampBlocks((total + 511) / 512, waveCap);
    spec.blockDim = static_cast<uint32_t>(blocks);
    spec.chunkPoints = ShHostChunk(total, blocks);
    spec.pathKind = SH_PATH_L4_OVL768;
}

inline bool BuildShYlmTiling(
    int64_t b, int64_t n, int64_t k, int32_t lmax,
    int64_t coreNum, ShYlmTilingSpec& spec) {
    if (b <= 0 || n <= 0 || k <= 0) {
        return false;
    }
    if (lmax < 0 || lmax > 4 || coreNum <= 0) {
        return false;
    }
    int64_t bn = 0;
    if (__builtin_mul_overflow(b, n, &bn)) {
        return false;
    }
    int64_t total = 0;
    if (__builtin_mul_overflow(bn, k, &total)) {
        return false;
    }
    int64_t waveCap = (coreNum > 24) ? 24 : coreNum;
    spec.totalPoints = total;
    spec.lmax = lmax;
    spec.outChannels = static_cast<int64_t>(lmax + 1) * static_cast<int64_t>(lmax + 1);
    if (lmax == 0) {
        ShSelectL0(total, waveCap, spec);
    } else if (lmax == 1) {
        ShSelectL1(total, waveCap, spec);
    } else if (lmax == 2) {
        ShSelectL2(total, waveCap, spec);
    } else if (lmax == 3) {
        ShSelectL3(total, waveCap, spec);
    } else {
        ShSelectL4(total, waveCap, spec);
    }
    return true;
}

}

#endif
