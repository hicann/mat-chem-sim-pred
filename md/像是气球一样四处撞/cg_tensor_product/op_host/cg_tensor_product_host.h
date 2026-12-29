/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MD_CG_TENSOR_PRODUCT_HOST_H
#define MD_CG_TENSOR_PRODUCT_HOST_H

#include <cstdint>

#include "acl/acl.h"

aclError aclnnCgTensorProduct(const void* a, const void* b, const void* w, const void* path, int64_t rows,
                              int64_t numPaths, int64_t wLoDim, int64_t l1, int64_t l2, int64_t aCols, int64_t bCols,
                              int64_t outWidth, void* out, aclrtStream stream);

#endif  // MD_CG_TENSOR_PRODUCT_HOST_H
