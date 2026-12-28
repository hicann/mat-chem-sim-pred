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

struct QuantArgs {
    uint32_t rows;
    uint16_t channels;
    uint16_t mode;
    int16_t qmin;
    int16_t qmax;
    uint16_t tileC;
    uint16_t numGroups;
    uint16_t packRows;
    uint16_t pad;
    float invDenomHi;
    float denomF;
    float qminF;
    float qmaxF;
    float qHiF;
    float qLoDivF;
};

struct QuantPctArgs {
    uint32_t rows;
    uint32_t channels;
    int32_t qmin;
    int32_t qmax;
    uint32_t tileC;
    uint32_t numGroups;
    float invDenomHi;
    float denomF;
    float qminF;
    float qmaxF;
    uint32_t k0Full;
    uint32_t k1Full;
    uint64_t qLoF64Bits;
    uint64_t qHiF64Bits;
    uint64_t pos0FullBits;
    uint64_t pos1FullBits;
};
