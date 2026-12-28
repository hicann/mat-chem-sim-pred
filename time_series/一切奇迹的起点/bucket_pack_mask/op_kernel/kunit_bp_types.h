/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_KUNIT_TYPES_H
#define QIJI_BP_KUNIT_TYPES_H

#include <cstdint>
#include "kernel_operator.h"

namespace qiji_bp_dev {

static constexpr int32_t kBpMaxBuckets = 64;

enum class BpRouteKind : int32_t {
    kNone = 0,
    kZeroTiny = 1,
    kZeroWide = 2,
    kIdentCompact = 3,
    kStream52K = 4,
    kDropOneMix = 5,
    kDualU32 = 6,
    kDualF16 = 7,
    kQuadU32 = 8,
    kUniversal = 9
};

struct BpEdgeTable {
    int64_t count;
    int64_t upper[kBpMaxBuckets];
};

struct BpLaunchCfg {
    int32_t routeId;
    int32_t esz;
    uint32_t pad32;
    uint32_t lim;
    int64_t rows;
    int64_t cols;
    int64_t batch;
    int64_t ng;
    int64_t cap;
    int64_t workers;
    uint64_t sw;
    uint64_t lp;
    uint64_t gw;
    uint64_t ew;
    BpEdgeTable tbl;
};

__aicore__ __attribute__((always_inline)) inline int64_t BpGetWorkerId()
{
#ifdef __DAV_C220_VEC__
    return static_cast<int64_t>(get_block_idx());
#else
    return 0;
#endif
}

__aicore__ __attribute__((always_inline)) inline int64_t BpGetWorkerCount(int64_t configured)
{
    if (configured > 0) {
        return configured;
    }
#ifdef __DAV_C220_VEC__
    const int64_t n = static_cast<int64_t>(get_block_num());
    return (n > 0) ? n : 1;
#else
    return 1;
#endif
}

__aicore__ __attribute__((always_inline)) inline void BpSyncAllPipes()
{
#ifdef __DAV_C220_VEC__
    pipe_barrier(PIPE_ALL);
#endif
}

}

#endif
