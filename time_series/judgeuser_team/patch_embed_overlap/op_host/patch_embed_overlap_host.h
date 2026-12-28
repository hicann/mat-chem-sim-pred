/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PATCH_EMBED_OVERLAP_HOST_H
#define PATCH_EMBED_OVERLAP_HOST_H

#include "acl/acl.h"
#include "peo_common_types.h"

extern "C" void run_kernel(
    GM_ADDR x, const TensorGroupInfo& info_x, GM_ADDR z, const TensorGroupInfo& info_z,
    GM_ADDR pad_mask, const TensorGroupInfo& info_pad_mask,
    int64_t availableCoreNum, aclrtStream stream,
    int64_t patch_len, int64_t stride, const char* pad);

int LaunchPatchEmbedOverlap(
    void* x, int64_t b, int64_t c, int64_t l, void* z, void* padMask,
    int64_t patchLen, int64_t stride, const char* pad,
    int64_t availableCoreNum, aclrtStream stream);

#endif  // PATCH_EMBED_OVERLAP_HOST_H
