// ----------------------------------------------------------------------------
// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// ----------------------------------------------------------------------------

#include "timesnet2d_period_fold_aggregate_host.h"
#include "timesnet2d_period_fold_aggregate_tiling.h"
#include "../../common/op_host_utils.h"

namespace optiling {
ge::graphStatus TilingForTimesnet2dPeriodFoldAggregate(gert::TilingContext* context) {
    return timeseries_host::BuildFirstInputElementwiseTiling<Timesnet2dPeriodFoldAggregateTilingData>(context, 16U);
}
} // namespace optiling

namespace ops {
ge::graphStatus InferShapeForTimesnet2dPeriodFoldAggregate(gert::InferShapeContext* context) {
    return timeseries_host::InferElementwiseShape(context);
}

ge::graphStatus InferDataTypeForTimesnet2dPeriodFoldAggregate(gert::InferDataTypeContext* context) {
    return timeseries_host::InferElementwiseDataType(context);
}
} // namespace ops
