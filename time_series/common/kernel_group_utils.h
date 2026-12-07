/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_KERNEL_GROUP_UTILS_H
#define TIME_SERIES_KERNEL_GROUP_UTILS_H

#include "kernel_operator.h"

namespace timeseries_kernel {

struct BlockRange {
    uint32_t start;
    uint32_t count;
};

__aicore__ inline BlockRange SplitGroups(uint32_t groups, uint32_t blocks, uint32_t index)
{
    if (blocks == 0U) {
        return {0U, 0U};
    }
    const uint32_t base = groups / blocks;
    const uint32_t tail = groups % blocks;
    return {index * base + (index < tail ? index : tail), base + (index < tail ? 1U : 0U)};
}

} // namespace timeseries_kernel

#endif // TIME_SERIES_KERNEL_GROUP_UTILS_H
