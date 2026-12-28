/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_TILING_H
#define QIJI_BP_TILING_H

#include <cstdint>

namespace qiji_bp_host {

static constexpr int32_t kBpMaxBoundTable = 64;

enum class BpHostRoute : int32_t {
    kBpHostNone = 0,
    kBpHostZeroTiny = 1,
    kBpHostZeroWide = 2,
    kBpHostIdentCompact = 3,
    kBpHostStream52K = 4,
    kBpHostDropOneMix = 5,
    kBpHostDualU32 = 6,
    kBpHostDualF16 = 7,
    kBpHostQuadU32 = 8,
    kBpHostUniversal = 9
};

struct BpDispatchTiling {
    int32_t routeId;
    int32_t esz;
    uint32_t pad32;
    uint32_t lim;
    int64_t rows;
    int64_t cols;
    int64_t batch;
    int64_t ng;
    int64_t cap;
    uint64_t sw;
    uint64_t lp;
    uint64_t gw;
    uint64_t ew;
    int64_t boundCount;
    int64_t bounds[kBpMaxBoundTable];
    uint32_t blockDim;
    int64_t workers;
};

}

#endif
