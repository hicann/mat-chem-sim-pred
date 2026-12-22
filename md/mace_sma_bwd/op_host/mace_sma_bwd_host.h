/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MACE_SMA_BWD_HOST_H_
#define MACE_SMA_BWD_HOST_H_
#include <cstdint>

#include "acl/acl.h"
struct aclTensor;
struct aclOpExecutor;
#ifdef __cplusplus
extern "C"
{
#endif
    aclError aclnnMaceSmaBwdGetWorkspaceSize(const aclTensor* gradOut, const aclTensor* nodeFeats,
                                             const aclTensor* edgeAttrs, const aclTensor* tpWeights,
                                             const aclTensor* offsets, const aclTensor* csrE, const aclTensor* csrSnd,
                                             const aclTensor* sndOffsets, const aclTensor* sndE,
                                             const aclTensor* invPerm, const aclTensor* gradNodeFeats,
                                             const aclTensor* gradW, const aclTensor* gradY, uint64_t* workspaceSize,
                                             aclOpExecutor** executor);
    aclError aclnnMaceSmaBwd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
#endif  // MACE_SMA_BWD_HOST_H_
