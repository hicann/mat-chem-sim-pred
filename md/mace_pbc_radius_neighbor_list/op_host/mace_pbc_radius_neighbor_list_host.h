/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MACE_PBC_RADIUS_NEIGHBOR_LIST_HOST_H_
#define MACE_PBC_RADIUS_NEIGHBOR_LIST_HOST_H_
#include <cstdint>

#include "acl/acl.h"
struct aclTensor;
struct aclOpExecutor;
#ifdef __cplusplus
extern "C"
{
#endif
    aclError aclnnMacePbcRadiusNeighborListGetWorkspaceSize(const aclTensor* positions, const aclTensor* ptr,
                                                            const aclTensor* cell, const aclTensor* shifts,
                                                            double cutoff, int64_t eMax, int64_t maxGraphN,
                                                            const aclTensor* edgeIndex, const aclTensor* unitShifts,
                                                            const aclTensor* numEdgesPerGraph,
                                                            const aclTensor* numEdgesTotal, uint64_t* workspaceSize,
                                                            aclOpExecutor** executor);
    aclError aclnnMacePbcRadiusNeighborList(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream);
#ifdef __cplusplus
}
#endif
#endif  // MACE_PBC_RADIUS_NEIGHBOR_LIST_HOST_H_
