/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_QS_HOST_H
#define QIJI_QS_HOST_H

#include <cstdint>
#include "acl/acl.h"
#include "quant_scale_calib_tiling.h"

aclError aclnnQuantScaleCalibGetWorkspaceSize(
    const qiji_qs_host::QsTensorDesc* xDesc, int64_t mode, int64_t qmin, int64_t qmax, float percentile,
    const qiji_qs_host::QsTensorDesc* scaleDesc, const qiji_qs_host::QsTensorDesc* zpDesc,
    const qiji_qs_host::QsTensorDesc* qDesc, uint64_t* workspaceSize, qiji_qs_host::QsDispatchTiling* tiling);

aclError aclnnQuantScaleCalib(
    void* workspace, uint64_t workspaceSize, const qiji_qs_host::QsDispatchTiling* tiling,
    const void* xDev, void* scaleDev, void* zpDev, void* qDev, aclrtStream stream);

#endif
