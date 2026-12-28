/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_HOST_H
#define QIJI_BP_HOST_H

#include <cstdint>
#include "acl/acl.h"
#include "bucket_pack_mask_tiling.h"

namespace qiji_bp_host {

struct BpTensorSpec {
    const int64_t* dims;
    int64_t rank;
    int32_t dtype;
};

struct BpLaunchArgs {
    const void* seqs;
    const void* offsets;
    void* packed;
    void* mask;
    void* inverse;
    void* caps;
    BpTensorSpec seqsSpec;
    BpTensorSpec offsetsSpec;
    BpTensorSpec packedSpec;
    BpTensorSpec maskSpec;
    BpTensorSpec inverseSpec;
    BpTensorSpec capsSpec;
    const int64_t* boundaries;
    int64_t boundariesLen;
    float padValue;
    int64_t availableCoreNum;
};

uint32_t BpPackPadBits(float val, bool isF16);

aclError aclnnBucketPackMaskGetWorkspaceSize(
    const BpLaunchArgs* args, uint64_t* workspaceSize, BpDispatchTiling* tilingOut);

aclError aclnnBucketPackMask(
    void* workspace, uint64_t workspaceSize, const BpDispatchTiling* tiling,
    const BpLaunchArgs* args, aclrtStream stream);

}

#endif
