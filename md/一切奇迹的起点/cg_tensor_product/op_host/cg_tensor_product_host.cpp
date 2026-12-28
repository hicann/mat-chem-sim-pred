/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "cg_tensor_product_host.h"
#include "aclrtlaunch_cg_tensor_product_kernel.h"

namespace qiji_cg_host {

namespace {

bool IsRankAndDimsValid(const CgTensorDesc& desc, int64_t expectedRank) {
    if (desc.dims == nullptr || desc.rank != expectedRank) {
        return false;
    }
    for (int64_t i = 0; i < expectedRank; ++i) {
        if (desc.dims[i] < 0) {
            return false;
        }
    }
    return true;
}

}

aclError ValidateCgTensorDescs(
    const CgTensorDesc& a, const CgTensorDesc& b, const CgTensorDesc& w,
    const CgTensorDesc& path, const CgTensorDesc& out, int64_t l1, int64_t l2) {
    if (l1 < 0 || l2 < 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!IsRankAndDimsValid(a, 2) || !IsRankAndDimsValid(b, 2)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!IsRankAndDimsValid(w, 4) || !IsRankAndDimsValid(path, 2) || !IsRankAndDimsValid(out, 2)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const int64_t w1 = 2 * l1 + 1;
    const int64_t w2 = 2 * l2 + 1;
    if (a.dims[1] != w1 || b.dims[1] != w2) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (a.dims[0] != b.dims[0] || a.dims[0] != out.dims[0]) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (w.dims[0] != path.dims[0] || path.dims[1] != 4) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (w.dims[2] != w1 || w.dims[3] != w2) {
        return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

aclError aclnnCgTensorProduct(
    const CgTensorDesc& a, const CgTensorDesc& b, const CgTensorDesc& w,
    const CgTensorDesc& path, int64_t l1, int64_t l2,
    const CgTensorDesc& out, int64_t coreNum, aclrtStream stream) {
    const aclError validErr = ValidateCgTensorDescs(a, b, w, path, out, l1, l2);
    if (validErr != ACL_SUCCESS) {
        return validErr;
    }
    const int64_t bn = a.dims[0];
    const int32_t w1 = static_cast<int32_t>(a.dims[1]);
    const int32_t w2 = static_cast<int32_t>(b.dims[1]);
    const int32_t pCnt = static_cast<int32_t>(w.dims[0]);
    const int32_t loRows = static_cast<int32_t>(w.dims[1]);
    const int32_t width = static_cast<int32_t>(out.dims[1]);
    if (bn == 0 || pCnt == 0 || width == 0) {
        return ACL_SUCCESS;
    }
    if (a.devicePtr == nullptr || b.devicePtr == nullptr || w.devicePtr == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (path.devicePtr == nullptr || out.devicePtr == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    CgProdTilingCfg cfg;
    if (!ComputeCgProdTiling(bn, w1, w2, pCnt, loRows, width, coreNum, cfg)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (cfg.blockDim == 0u) {
        return ACL_SUCCESS;
    }
    const uint32_t launchCode = aclrtlaunch_cg_tensor_product_kernel(
        cfg.blockDim, stream,
        a.devicePtr, b.devicePtr, w.devicePtr, path.devicePtr, out.devicePtr,
        cfg.bn, cfg.w1, cfg.w2, cfg.pCnt, cfg.loRows, cfg.width, cfg.routeMode);
    if (launchCode != 0u) {
        return static_cast<aclError>(launchCode);
    }
    return ACL_SUCCESS;
}

}
