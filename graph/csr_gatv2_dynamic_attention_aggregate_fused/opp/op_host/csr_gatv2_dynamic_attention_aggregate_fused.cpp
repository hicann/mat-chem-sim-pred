/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../gat_plan.h"

namespace optiling
{
BEGIN_TILING_DATA_DEF(CsrGatv2DynamicAttentionAggregateFusedTilingData)
TILING_DATA_FIELD_DEF(uint32_t, nodes);
TILING_DATA_FIELD_DEF(uint32_t, edges);
TILING_DATA_FIELD_DEF(uint32_t, heads);
TILING_DATA_FIELD_DEF(uint32_t, channels);
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
TILING_DATA_FIELD_DEF(uint32_t, maxSegmentSize);
TILING_DATA_FIELD_DEF(float, parameter);
TILING_DATA_FIELD_DEF(uint32_t, reserved);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(CsrGatv2DynamicAttentionAggregateFused, CsrGatv2DynamicAttentionAggregateFusedTilingData)
}  // namespace optiling

namespace
{
using Plan = GraphOpp::GatPlan<optiling::CsrGatv2DynamicAttentionAggregateFusedTilingData, GraphOpp::GatMode::Dynamic>;
using GraphAdapter = GraphOpp::Adapter<Plan, 5, 2>;
}  // namespace

#define GRAPH_OPP
#include "csr_gatv2_dynamic_attention_aggregate_fused_def.h"
