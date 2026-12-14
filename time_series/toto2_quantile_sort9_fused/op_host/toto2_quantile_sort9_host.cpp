/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include "acl/acl.h"
#include "toto2_quantile_sort9_tiling.h"
namespace { constexpr uint32_t kMaxBlocks = 40U; constexpr uint32_t kTile = 128U; }
extern "C" uint32_t aclrtlaunch_toto2_quantile_sort9_kernel(
    uint32_t, aclrtStream, void*, void*, Toto2QuantileSort9Tiling*);
extern "C" int32_t aclnnToto2QuantileSort9(
    void* input, void* output, int64_t groups, void* stream)
{
    if (!input || !output || !stream || groups <= 0 || groups > (1LL << 31))
        return ACL_ERROR_INVALID_PARAM;
    Toto2QuantileSort9Tiling tiling{static_cast<uint32_t>(groups)};
    const uint32_t tiles = (tiling.groups + kTile - 1U) / kTile;
    const uint32_t result = aclrtlaunch_toto2_quantile_sort9_kernel(
        std::min(kMaxBlocks, tiles), reinterpret_cast<aclrtStream>(stream),
        input, output, &tiling);
    return result == 0U ? ACL_SUCCESS : static_cast<int32_t>(result);
}
