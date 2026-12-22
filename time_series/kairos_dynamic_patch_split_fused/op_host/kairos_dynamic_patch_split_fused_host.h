/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KAIROS_DYNAMIC_PATCH_SPLIT_FUSED_HOST_H
#define KAIROS_DYNAMIC_PATCH_SPLIT_FUSED_HOST_H

#include <cstdint>

extern "C" int32_t aclnnKairosDynamicPatchSplitFused(
    void* x, void* mask, void* size, void* weights, void* indices, void* to_divide,
    void* x_output, void* mask_output, void* size_output, void* weights_output, void* indices_output,
    int64_t batch, int64_t input_patches, int64_t output_patches, int64_t patch_size, int64_t experts,
    void* stream);

#endif  // KAIROS_DYNAMIC_PATCH_SPLIT_FUSED_HOST_H
