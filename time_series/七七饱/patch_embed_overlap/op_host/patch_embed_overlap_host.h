/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TIME_SERIES_PATCH_EMBED_OVERLAP_HOST_H
#define TIME_SERIES_PATCH_EMBED_OVERLAP_HOST_H

#include <cstdint>

#include "acl/acl.h"

aclError aclnnPatchEmbedOverlap(const void* x, int64_t batch, int64_t channels, int64_t length, void* z, void* padMask,
                                int64_t patchLen, int64_t stride, int64_t padMode, aclrtStream stream);

#endif  // TIME_SERIES_PATCH_EMBED_OVERLAP_HOST_H
