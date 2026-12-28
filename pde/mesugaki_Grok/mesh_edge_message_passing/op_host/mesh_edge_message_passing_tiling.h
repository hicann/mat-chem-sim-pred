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

struct TinyArgs {
    int32_t N;
    int32_t E;
    int32_t dn;
    int32_t de;
    int32_t act;
    int32_t residual;
};

struct SmallArgs {
    int32_t N;
    int32_t E;
    int32_t act;
    int32_t residual;
    int32_t nBase;
    int32_t nRem;
};

struct DestArgs {
    int32_t N;
    int32_t E;
    int32_t dn;
    int32_t de;
    int32_t act;
    int32_t residual;
    int32_t nBase;
    int32_t nRem;
};

struct MeshArgs {
    int32_t N;
    int32_t E;
    int32_t dn;
    int32_t de;
    int32_t act;
    int32_t residual;
    int32_t pSrcStride;
    int32_t modeFlags;
    int32_t nBase;
    int32_t nRem;
    int32_t eBase;
    int32_t eRem;
    int32_t maxChunkN;
    int32_t csrBlkNodes;
    int32_t csrNumBlks;
    uint32_t pDstOff512;
    uint32_t aggOff512;
    uint32_t csrOff512;
};
