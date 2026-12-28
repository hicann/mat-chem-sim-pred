/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_TILING_H
#define QIJI_PE_TILING_H

#include <cstdint>

namespace qiji_pe_host {

enum PeRouteCode : uint32_t {
    PE_ROUTE_COPY_TINY = 1u,
    PE_ROUTE_PAD_TINY = 2u,
    PE_ROUTE_GATHER_MICRO = 3u,
    PE_ROUTE_GATHER_SMALL = 4u,
    PE_ROUTE_COPY_QUAD4 = 5u,
    PE_ROUTE_RING_CYC = 6u,
    PE_ROUTE_BAL2W = 7u,
    PE_ROUTE_PHASE_VRED = 8u,
    PE_ROUTE_FALLBACK = 9u
};

struct PeDispatchTiling {
    uint32_t routeId;
    uint32_t blockDim;
    int64_t rows;
    int64_t seqLen;
    int64_t patchLen;
    int64_t stride;
    int64_t numP;
    int32_t padMode;
    int32_t reserved;
    uint64_t geom;
    uint64_t cfg;
    uint64_t bmLo;
    uint64_t bmHi;
    uint64_t pLd;
    uint64_t pCtrl;
    uint64_t sched;
};

}

#endif
