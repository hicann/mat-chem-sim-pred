/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_CG_TENSOR_PRODUCT_HOST_H
#define QIJI_CG_TENSOR_PRODUCT_HOST_H

#include <cstdint>
#include "acl/acl.h"
#include "cg_tensor_product_tiling.h"

namespace qiji_cg_host {

struct CgTensorDesc {
    void* devicePtr;
    const int64_t* dims;
    int64_t rank;
};

aclError ValidateCgTensorDescs(
    const CgTensorDesc& a, const CgTensorDesc& b, const CgTensorDesc& w,
    const CgTensorDesc& path, const CgTensorDesc& out, int64_t l1, int64_t l2);

aclError aclnnCgTensorProduct(
    const CgTensorDesc& a, const CgTensorDesc& b, const CgTensorDesc& w,
    const CgTensorDesc& path, int64_t l1, int64_t l2,
    const CgTensorDesc& out, int64_t coreNum, aclrtStream stream);

}

#endif
