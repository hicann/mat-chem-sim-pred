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
#include <limits>

namespace selective_scan {
// At maximum state: eight FP32 rows (including double-buffered B/C and scratch) plus 64 bytes.
constexpr int64_t kMaxState = 4096;

constexpr int64_t kMaxElements = std::numeric_limits<uint32_t>::max();
constexpr bool HasValidShape(int64_t batch, int64_t length, int64_t dim, int64_t state)
{
    // CWE-190 fix: bound every flattened GM extent before multiplying dimensions.
    return batch > 0 && length > 0 && dim > 0 && state > 0 && state <= kMaxState &&
           batch <= kMaxElements / length / dim && batch <= kMaxElements / length / state &&
           dim <= kMaxElements / state;
}
} // namespace selective_scan
