/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CSR_KERNEL_COMMON_H
#define CSR_KERNEL_COMMON_H

#include "kernel_operator.h"

namespace CsrKernel
{
__aicore__ inline bool ValidRow(AscendC::GlobalTensor<int32_t>& sourceIndex, int32_t begin, int32_t end,
                               uint32_t edgeCount, uint32_t sourceCount, uint32_t maxRowSize = UINT32_MAX)
{
    bool valid = begin >= 0 && end >= begin && static_cast<uint32_t>(end) <= edgeCount &&
                 static_cast<uint32_t>(end - begin) <= maxRowSize;
    for (int32_t edge = begin; valid && edge < end; ++edge)
    {
        const int32_t source = sourceIndex.GetValue(edge);
        valid = source >= 0 && static_cast<uint32_t>(source) < sourceCount;
    }
    return valid;
}

__aicore__ inline uint32_t SegmentSize(AscendC::GlobalTensor<int32_t>& rowPtr,
                                     AscendC::GlobalTensor<int32_t>& sourceIndex, uint32_t target,
                                     uint32_t edgeCount, uint32_t sourceCount, uint32_t maxSegmentSize, int32_t& begin)
{
    begin = rowPtr.GetValue(target);
    const int32_t end = rowPtr.GetValue(target + 1U);
    return ValidRow(sourceIndex, begin, end, edgeCount, sourceCount, maxSegmentSize)
               ? static_cast<uint32_t>(end - begin)
               : 0U;
}
}  // namespace CsrKernel

#endif  // CSR_KERNEL_COMMON_H
