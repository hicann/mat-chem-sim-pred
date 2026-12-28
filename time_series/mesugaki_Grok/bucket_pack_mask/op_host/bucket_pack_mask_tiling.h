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

struct LargeK4Plan {
    uint64_t invCores;
    uint32_t batch;
    uint32_t rowBytes;
    uint32_t padWord;
    uint32_t elemShift;
    int32_t b0;
    int32_t b1;
    int32_t b2;
    int32_t b3;
    uint32_t cores;
    uint32_t sumLen;
};

struct PlanK16 {
    uint64_t invCores;
    uint32_t batch;
    uint32_t rowBytes;
    uint32_t padWord;
    uint32_t flags;
    uint32_t cores;
    int32_t bMax;
    int32_t b0;
    int32_t b1;
    int32_t b2;
    int32_t b3;
    int32_t b4;
    int32_t b5;
    int32_t b6;
    int32_t b7;
    int32_t b8;
    int32_t b9;
    int32_t b10;
    int32_t b11;
    int32_t b12;
    int32_t b13;
    int32_t b14;
    int32_t b15;
};
