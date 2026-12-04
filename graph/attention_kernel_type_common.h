/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ATTENTION_KERNEL_TYPE_COMMON_H
#define ATTENTION_KERNEL_TYPE_COMMON_H

#include "kernel_operator.h"

namespace AttentionKernel
{
template <typename T>
__aicore__ inline float ToCompute(T value)
{
    return static_cast<float>(value);
}

template <>
__aicore__ inline float ToCompute<bfloat16_t>(bfloat16_t value)
{
    return AscendC::ToFloat(value);
}
}  // namespace AttentionKernel

#endif  // ATTENTION_KERNEL_TYPE_COMMON_H
