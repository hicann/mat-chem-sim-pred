/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "spherical_harmonics_ylm_host.h"

namespace qiji_sh_host {

ShYlmOpMeta GetShYlmOpMeta() {
    ShYlmOpMeta meta{};
    meta.opType = "SphericalHarmonicsYlm";
    meta.inputName = "direction";
    meta.outputName = "ylm";
    meta.attrName = "lmax";
    meta.minLmax = 0;
    meta.maxLmax = 4;
    return meta;
}

bool ValidateShYlmAttrs(int32_t lmax) {
    return (lmax >= 0 && lmax <= 4);
}

bool InferShYlmOutputShape(const int64_t inShape[4], int32_t lmax, int64_t outShape[4]) {
    if (inShape == nullptr || outShape == nullptr) {
        return false;
    }
    if (!ValidateShYlmAttrs(lmax)) {
        return false;
    }
    if (inShape[0] <= 0 || inShape[1] <= 0 || inShape[2] <= 0) {
        return false;
    }
    if (inShape[3] != 3) {
        return false;
    }
    outShape[0] = inShape[0];
    outShape[1] = inShape[1];
    outShape[2] = inShape[2];
    outShape[3] = static_cast<int64_t>(lmax + 1) * static_cast<int64_t>(lmax + 1);
    return true;
}

bool ComputeShYlmElementBytes(
    int64_t b, int64_t n, int64_t k, int64_t ch, uint64_t& bytesOut) {
    if (b <= 0 || n <= 0 || k <= 0 || ch <= 0) {
        return false;
    }
    uint64_t p0 = 0ULL;
    if (__builtin_mul_overflow(static_cast<uint64_t>(b), static_cast<uint64_t>(n), &p0)) {
        return false;
    }
    uint64_t p1 = 0ULL;
    if (__builtin_mul_overflow(p0, static_cast<uint64_t>(k), &p1)) {
        return false;
    }
    uint64_t elems = 0ULL;
    if (__builtin_mul_overflow(p1, static_cast<uint64_t>(ch), &elems)) {
        return false;
    }
    uint64_t bytes = 0ULL;
    if (__builtin_mul_overflow(elems, static_cast<uint64_t>(sizeof(float)), &bytes)) {
        return false;
    }
    bytesOut = bytes;
    return true;
}

}
