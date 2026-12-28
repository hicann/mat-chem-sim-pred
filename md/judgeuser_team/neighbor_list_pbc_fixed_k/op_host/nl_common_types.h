/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NL_COMMON_TYPES_H
#define NL_COMMON_TYPES_H

#include <cstdint>
#include "acl/acl.h"

#ifndef GM_ADDR
#ifdef NL_KERNEL_SIDE
#define GM_ADDR __gm__ uint8_t*
#else
#define GM_ADDR uint8_t*
#endif
#endif

#ifndef TENSOR_GROUP_INFO_DEFINED
#define TENSOR_GROUP_INFO_DEFINED
struct TensorInfo {
    const int64_t* shape;
    int64_t numDims;
    int32_t dtype;
};
struct TensorGroupInfo {
    const TensorInfo* tensors;
    int64_t numTensors;
};
#endif

#ifndef NL_OPP_BUILD
extern "C" void run_kernel(
    GM_ADDR pos, const TensorGroupInfo& info_pos,
    GM_ADDR box, const TensorGroupInfo& info_box,
    GM_ADDR idx, const TensorGroupInfo& info_idx,
    GM_ADDR dist, const TensorGroupInfo& info_dist,
    GM_ADDR num, const TensorGroupInfo& info_num,
    int64_t availableCoreNum, aclrtStream stream, float r_cut, int64_t K);
#endif

#endif  // NL_COMMON_TYPES_H
