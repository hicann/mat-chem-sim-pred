/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_VECTOR_GATE_UTILS_H
#define TIME_SERIES_VECTOR_GATE_UTILS_H

#include "kernel_operator.h"

namespace timeseries_kernel {

// dst may alias src. The scratch tensor must be distinct.
__aicore__ inline void Sigmoid(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                               const AscendC::LocalTensor<float>& scratch, uint32_t length)
{
    AscendC::Muls(scratch, src, -1.0f, length);
    AscendC::Mins(scratch, scratch, 80.0f, length);
    AscendC::Maxs(scratch, scratch, -80.0f, length);
    AscendC::Exp(scratch, scratch, length);
    AscendC::Adds(scratch, scratch, 1.0f, length);
    AscendC::Duplicate(dst, 1.0f, length);
    AscendC::Div(dst, dst, scratch, length);
}

__aicore__ inline void Tanh(const AscendC::LocalTensor<float>& dst, const AscendC::LocalTensor<float>& src,
                            const AscendC::LocalTensor<float>& scratch, uint32_t length)
{
    AscendC::Muls(dst, src, 2.0f, length);
    Sigmoid(dst, dst, scratch, length);
    AscendC::Muls(dst, dst, 2.0f, length);
    AscendC::Adds(dst, dst, -1.0f, length);
}

} // namespace timeseries_kernel

#endif // TIME_SERIES_VECTOR_GATE_UTILS_H
