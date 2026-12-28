/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_HOST_H
#define QIJI_PE_HOST_H

#include <cstdint>
#include "acl/acl.h"
#include "patch_embed_overlap_tiling.h"

namespace qiji_pe_host {

struct PeTensorDesc {
    void *data;
    int64_t dims[4];
    int32_t numDims;
    int32_t dtype;
};

struct PeExecutor {
    PeTensorDesc x;
    PeTensorDesc z;
    PeTensorDesc padMask;
    PeDispatchTiling tiling;
};

aclError ComputePeDispatchTiling(
    int64_t batch, int64_t channels, int64_t seqLen,
    int64_t patchLen, int64_t stride, const char *pad,
    int64_t coreNum, PeDispatchTiling &out);

}

aclError aclnnPatchEmbedOverlapGetWorkspaceSize(
    const qiji_pe_host::PeTensorDesc *x,
    int64_t patchLen,
    int64_t stride,
    const char *pad,
    qiji_pe_host::PeTensorDesc *z,
    qiji_pe_host::PeTensorDesc *padMask,
    uint64_t *workspaceSize,
    qiji_pe_host::PeExecutor **executor);

aclError aclnnPatchEmbedOverlap(
    void *workspace,
    uint64_t workspaceSize,
    qiji_pe_host::PeExecutor *executor,
    aclrtStream stream);

void aclnnPatchEmbedOverlapDestroyExecutor(qiji_pe_host::PeExecutor *executor);

#endif
