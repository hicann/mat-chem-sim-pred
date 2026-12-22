/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KAIROS_PATCH_METADATA_EXPAND_FUSED_HOST_H
#define KAIROS_PATCH_METADATA_EXPAND_FUSED_HOST_H

#include <cstdint>

extern "C" int32_t aclnnKairosPatchMetadataExpandFused(
    void* parent_mapping, void* position_mapping, void* routing_levels, void* to_divide,
    void* output_parent, void* output_position, void* output_routing,
    int64_t batch, int64_t input_patches, int64_t output_patches, void* stream);

#endif  // KAIROS_PATCH_METADATA_EXPAND_FUSED_HOST_H
