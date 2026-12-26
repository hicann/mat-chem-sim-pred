/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MATTERGEN_CONTRIBUTION_OP_HOST_UTILS_H_
#define MATTERGEN_CONTRIBUTION_OP_HOST_UTILS_H_

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace mattergen_host
{

inline uint32_t SelectBlockDim(uint32_t workItems, uint32_t coreLimit)
{
    if (workItems == 0U || coreLimit == 0U)
    {
        return 1U;
    }
    return workItems < coreLimit ? workItems : coreLimit;
}

inline uint32_t GetVectorCoreCount(gert::TilingContext* context)
{
    if (context == nullptr || context->GetPlatformInfo() == nullptr)
    {
        return 1U;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    return platform.GetCoreNumAiv();
}

inline bool SetWorkspaceBytes(gert::TilingContext* context, uint64_t bytes)
{
    if (context == nullptr)
    {
        return false;
    }
    size_t* sizes = context->GetWorkspaceSizes(1);
    if (sizes == nullptr)
    {
        return false;
    }
    sizes[0] = static_cast<size_t>(bytes);
    return true;
}

template <typename TilingData>
inline ge::graphStatus StoreTilingData(gert::TilingContext* context, TilingData& tiling)
{
    if (context == nullptr)
    {
        return ge::GRAPH_FAILED;
    }
    auto* rawTiling = context->GetRawTilingData();
    if (rawTiling == nullptr || rawTiling->GetData() == nullptr ||
        static_cast<size_t>(tiling.GetDataSize()) > rawTiling->GetCapacity())
    {
        return ge::GRAPH_FAILED;
    }
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

}  // namespace mattergen_host

#endif  // MATTERGEN_CONTRIBUTION_OP_HOST_UTILS_H_
