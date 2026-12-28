/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_TILING_H
#define QIJI_RN_TILING_H

#include <cstdint>

namespace qiji_rn_host {

constexpr uint32_t RN_HOST_ROUTE_LEN1 = 1u;
constexpr uint32_t RN_HOST_ROUTE_TINY_S23 = 2u;
constexpr uint32_t RN_HOST_ROUTE_SMALL_C2 = 3u;
constexpr uint32_t RN_HOST_ROUTE_SMALL_PACK = 4u;
constexpr uint32_t RN_HOST_ROUTE_SHORT_L3C2 = 5u;
constexpr uint32_t RN_HOST_ROUTE_BATCH_C4_FUSED = 6u;
constexpr uint32_t RN_HOST_ROUTE_C1_ROWS512 = 7u;
constexpr uint32_t RN_HOST_ROUTE_LONGL_C64 = 8u;
constexpr uint32_t RN_HOST_ROUTE_GENERAL = 9u;

struct RnDispatchTiling {
    uint32_t routeId;
    uint32_t batchSize;
    uint32_t seqLen;
    uint32_t channels;
    uint32_t affineFlag;
    float eps;
    uint64_t packLo;
    uint64_t packHi;
    uint32_t blockDim;
    uint32_t reserved;
};

static_assert(sizeof(RnDispatchTiling) == 48u, "RnDispatchTiling size check");

}

#endif
