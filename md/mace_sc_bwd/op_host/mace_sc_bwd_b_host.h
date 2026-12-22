/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MACE_SC_BWD_B_HOST_H_
#define MACE_SC_BWD_B_HOST_H_
#include <cstdint>

#include "acl/acl.h"
struct aclTensor;
struct aclOpExecutor;
#ifdef __cplusplus
extern "C"
{
#endif
    aclError aclnnMaceScBwdBGetWorkspaceSize(const aclTensor* xtm, const aclTensor* z1t, const aclTensor* z2t,
                                             const aclTensor* go, const aclTensor* z3, const aclTensor* u1,
                                             const aclTensor* t2, const aclTensor* t3, const aclTensor* tabJ,
                                             const aclTensor* tabP, const aclTensor* tabV, const aclTensor* tab2K,
                                             const aclTensor* tab2P, const aclTensor* tab2V, const aclTensor* gxt,
                                             uint64_t* workspaceSize, aclOpExecutor** executor);
    aclError aclnnMaceScBwdB(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);
#ifdef __cplusplus
}
#endif
#endif
