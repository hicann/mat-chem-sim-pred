/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACE_OFF_ALIGNMENT_H_
#define MACE_OFF_ALIGNMENT_H_

#include <cstdint>

namespace mace_off_host
{

inline uint64_t AlignUp32(uint64_t value)
{
    // CWE-190 fix: callers bound value to UINT64_MAX - 31 before alignment.
    return (value + 31U) / 32U * 32U;
}

}  // namespace mace_off_host

#endif  // MACE_OFF_ALIGNMENT_H_
