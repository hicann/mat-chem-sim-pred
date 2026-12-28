/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CG_TENSOR_PRODUCT_HOST_H_
#define CG_TENSOR_PRODUCT_HOST_H_

#include <cstdint>

extern "C" int32_t aclnnCgTensorProductDirect(
    void* a, void* b, void* w, void* path, void* out,
    int64_t bn, int64_t w1, int64_t w2, int64_t p, int64_t lo, int64_t outWidth,
    int64_t l1, int64_t l2, void* stream);

#endif  // CG_TENSOR_PRODUCT_HOST_H_
