/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ATTENTION_EXAMPLE_COMMON_H
#define ATTENTION_EXAMPLE_COMMON_H

#include "../common/inc/acl_example_utils.h"

#include <algorithm>

namespace AttentionExample
{
using AclExample::Buffers;
using AclExample::Check;
using AclExample::ParseDevice;
using AclExample::Runtime;

inline bool Matches(const std::vector<float>& actual, const std::vector<float>& expected, float tolerance)
{
    return AclExample::Matches(actual, expected, tolerance);
}

inline void CopyOutput(std::vector<float>* output, const void* deviceOutput)
{
    AclExample::CopyOutput(output, deviceOutput);
}

inline bool WithinTolerance(const std::vector<float>& actual, const std::vector<float>& expected, float tolerance)
{
    return std::equal(actual.begin(), actual.end(), expected.begin(), expected.end(),
                      [tolerance](float value, float reference) { return std::fabs(value - reference) <= tolerance; });
}
}  // namespace AttentionExample

#endif  // ATTENTION_EXAMPLE_COMMON_H
