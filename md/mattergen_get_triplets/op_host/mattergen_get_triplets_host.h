/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_GET_TRIPLETS_HOST_H_
#define MATTERGEN_GET_TRIPLETS_HOST_H_
#include <cstdint>

#include "acl/acl.h"
struct aclTensor;
struct aclOpExecutor;
#ifdef __cplusplus
extern "C"
{
#endif
    aclError aclnnMattergenGetTripletsGetWorkspaceSize(const aclTensor* edgeIndex, int64_t numAtoms,
                                                       int64_t tripletCapacity, const aclTensor* id3Ba,
                                                       const aclTensor* id3Ca, const aclTensor* id3RaggedIdx,
                                                       const aclTensor* numTriplets, uint64_t* workspaceSize,
                                                       aclOpExecutor** executor);
    aclError aclnnMattergenGetTriplets(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                       aclrtStream stream);
#ifdef __cplusplus
}
#endif
#endif  // MATTERGEN_GET_TRIPLETS_HOST_H_
