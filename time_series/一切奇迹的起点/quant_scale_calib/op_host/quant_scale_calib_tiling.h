/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_TILING_H
#define QIJI_QS_TILING_H

#include <cstdint>

namespace qiji_qs_host {

enum QsRouteId : int32_t {
    QS_ROUTE_TINY_1CH = 0,
    QS_ROUTE_TINY_SYM = 1,
    QS_ROUTE_TINY_ASYM = 2,
    QS_ROUTE_PCT_TOP2 = 3,
    QS_ROUTE_PCT_TOPK4 = 4,
    QS_ROUTE_WIDE_128 = 5,
    QS_ROUTE_LARGE_M_SPLIT = 6,
    QS_ROUTE_FALLBACK = 7
};

struct QsTensorDesc {
    const int64_t* shape;
    int64_t numDims;
    int32_t dtype;
};

struct QsDispatchTiling {
    int64_t M;
    int64_t C;
    uint64_t p0;
    uint64_t p1;
    uint64_t p2;
    uint64_t p3;
    int32_t routeId;
    int32_t blockDim;
    uint64_t pad0;
};

static_assert(sizeof(QsDispatchTiling) == 64, "QsDispatchTiling must be 64 bytes");

}

#endif
