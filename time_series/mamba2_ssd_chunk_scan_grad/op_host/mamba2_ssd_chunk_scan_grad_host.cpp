/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mamba2_ssd_chunk_scan_grad_host.h"
#include "mamba2_ssd_chunk_scan_grad_tiling.h"
#include "../../common/op_host_utils.h"

namespace optiling {
ge::graphStatus TilingForMamba2SsdChunkScanGrad(gert::TilingContext* context) {
    uint32_t totalLength = 0;
    if (!timeseries_host::GetMatchingInputLength(context, 4U, totalLength)) {
        return ge::GRAPH_FAILED;
    }
    return timeseries_host::BuildElementwiseTiling<Mamba2SsdChunkScanGradTilingData>(context, totalLength, 64U);
}
} // namespace optiling

namespace ops {
ge::graphStatus InferShapeForMamba2SsdChunkScanGrad(gert::InferShapeContext* context) {
    return timeseries_host::InferElementwiseShape(context);
}

ge::graphStatus InferDataTypeForMamba2SsdChunkScanGrad(gert::InferDataTypeContext* context) {
    return timeseries_host::InferElementwiseDataType(context);
}
} // namespace ops
