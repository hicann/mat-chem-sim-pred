/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_RAGGED_DENSE_SCATTER_HOST_COMMON_H_
#define MATTERGEN_RAGGED_DENSE_SCATTER_HOST_COMMON_H_

#include <cstdint>

#include "mattergen_ragged_dense_scatter_plan.h"
#include "register/op_def_registry.h"

namespace mattergen_rds_detail
{

inline bool GetAttrs(const gert::RuntimeAttrs* attrs, int64_t& numEdges, int64_t& kmax)
{
    if (attrs == nullptr)
    {
        return false;
    }
    const int64_t* edges = attrs->GetAttrPointer<int64_t>(0);
    const int64_t* slots = attrs->GetAttrPointer<int64_t>(1);
    if (edges == nullptr || slots == nullptr)
    {
        return false;
    }
    numEdges = *edges;
    kmax = *slots;
    return true;
}

inline bool MakeDenseShape(const gert::Shape& src, const gert::RuntimeAttrs* attrs, gert::Shape& denseShape)
{
    int64_t numEdges = 0;
    int64_t kmax = 0;
    if (!GetAttrs(attrs, numEdges, kmax))
    {
        return false;
    }
    Plan plan;
    if (!MakePlan(src.GetDim(0), src.GetDim(1), numEdges, kmax, sizeof(float), 1U, plan))
    {
        return false;
    }
    denseShape = gert::Shape({numEdges, kmax, src.GetDim(1)});
    return true;
}

inline bool DtypeCode(ge::DataType dtype, uint32_t& code)
{
    if (dtype == ge::DT_FLOAT)
    {
        code = kDtypeFloat32;
        return true;
    }
    if (dtype == ge::DT_FLOAT16)
    {
        code = kDtypeFloat16;
        return true;
    }
    if (dtype == ge::DT_BF16)
    {
        code = kDtypeBFloat16;
        return true;
    }
    return false;
}

inline bool ElementSize(ge::DataType dtype, uint64_t& size)
{
    uint32_t code = 0U;
    if (!DtypeCode(dtype, code))
    {
        return false;
    }
    size = dtype == ge::DT_FLOAT ? sizeof(float) : sizeof(uint16_t);
    return true;
}

inline bool IsVector(const gert::Shape& shape, int64_t length)
{
    return shape.GetDimNum() == 1U && shape.GetDim(0) == length;
}

inline bool ValidateCommonShapes(const gert::Shape& src, const gert::Shape& idEdge, const gert::Shape& idSlot,
                                 const gert::Shape& out, int64_t numEdges, int64_t kmax, uint64_t elementSize,
                                 uint32_t coreLimit, Plan& plan)
{
    if (src.GetDimNum() != 2U || out.GetDimNum() != 3U || !IsVector(idEdge, src.GetDim(0)) ||
        !IsVector(idSlot, src.GetDim(0)))
    {
        return false;
    }
    return MakePlan(src.GetDim(0), src.GetDim(1), numEdges, kmax, elementSize, coreLimit, plan) &&
           out.GetDim(0) == numEdges && out.GetDim(1) == kmax && out.GetDim(2) == src.GetDim(1);
}

inline bool ValidateCopyShapes(const gert::Shape& src, const gert::Shape& flat, const gert::Shape& out,
                               int64_t numEdges, int64_t kmax, uint64_t elementSize, uint32_t coreLimit, Plan& plan)
{
    if (src.GetDimNum() != 2U || out.GetDimNum() != 3U || !IsVector(flat, src.GetDim(0)))
    {
        return false;
    }
    return MakePlan(src.GetDim(0), src.GetDim(1), numEdges, kmax, elementSize, coreLimit, plan) &&
           out.GetDim(0) == numEdges && out.GetDim(1) == kmax && out.GetDim(2) == src.GetDim(1);
}

}  // namespace mattergen_rds_detail

#endif  // MATTERGEN_RAGGED_DENSE_SCATTER_HOST_COMMON_H_
