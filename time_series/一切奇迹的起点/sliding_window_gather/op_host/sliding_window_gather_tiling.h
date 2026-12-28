/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SW_TILING_H
#define QIJI_SW_TILING_H

#include <cstdint>

namespace qiji_sw_host {

enum SwRouteId : int32_t {
    SW_ROUTE_NOOP = 0,
    SW_ROUTE_MIX_CPY = 1,
    SW_ROUTE_MIX_G2D_W4 = 2,
    SW_ROUTE_MIX_G1D = 3,
    SW_ROUTE_MIX_SP8 = 4,
    SW_ROUTE_CONTIG_2STG = 5,
    SW_ROUTE_HOV32K_3S = 6,
    SW_ROUTE_MED64_4C = 7,
    SW_ROUTE_OV4X_DBUF8 = 8,
    SW_ROUTE_FB_F32 = 9,
    SW_ROUTE_FB_F16 = 10
};

enum SwDataType : int32_t {
    SW_DTYPE_FP32 = 0,
    SW_DTYPE_FP16 = 1
};

struct SwDispatchTiling {
    int32_t routeId;
    int32_t blockDim;
    int64_t numWin;
    int64_t dimC;
    int64_t winSize;
    int64_t stride;
    int64_t dilation;
    int64_t segE;
    int64_t activeAiv;
    uint64_t qr;
    uint64_t sc;
    uint64_t ic;
    uint64_t rcp;
};

}

#endif
