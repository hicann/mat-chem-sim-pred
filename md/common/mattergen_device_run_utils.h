/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_DEVICE_RUN_UTILS_H_
#define MATTERGEN_DEVICE_RUN_UTILS_H_

#include <cstdint>

#include "kernel_operator.h"

namespace mattergen_device
{

template <typename Op>
__aicore__ inline void ProcessRowRuns(Op& op)
{
    uint32_t first = 0U;
    uint32_t last = 0U;
    if (!op.GetRowRange(first, last))
    {
        return;
    }
    const uint32_t row = op.SkipRunPrefix(first, last);
    op.ProcessRuns(row, last);
}

}  // namespace mattergen_device

#endif  // MATTERGEN_DEVICE_RUN_UTILS_H_
