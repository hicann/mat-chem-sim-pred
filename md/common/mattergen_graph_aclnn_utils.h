/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MATTERGEN_GRAPH_ACLNN_UTILS_H_
#define MATTERGEN_GRAPH_ACLNN_UTILS_H_

#include <cstdint>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"

namespace mattergen_graph
{

inline std::vector<int64_t> Dims(const aclTensor* tensor)
{
    if (tensor == nullptr)
    {
        return {};
    }
    int64_t* rawDims = nullptr;
    uint64_t count = 0;
    const aclnnStatus status = aclGetStorageShape(tensor, &rawDims, &count);
    const std::unique_ptr<int64_t[]> dims(rawDims);
    if (status != ACL_SUCCESS || dims == nullptr)
    {
        return {};
    }
    try
    {
        return std::vector<int64_t>(dims.get(), dims.get() + count);
    }
    catch (...)
    {
        return {};
    }
}

inline bool IsType(const aclTensor* tensor, aclDataType expected)
{
    aclDataType actual = ACL_DT_UNDEFINED;
    return tensor != nullptr && aclGetDataType(tensor, &actual) == ACL_SUCCESS && actual == expected;
}

inline bool CheckShape(const aclTensor* tensor, const std::vector<int64_t>& expected, aclDataType dtype)
{
    return Dims(tensor) == expected && IsType(tensor, dtype);
}

inline void* RawAddress(const aclTensor* tensor)
{
    void* address = nullptr;
    if (tensor == nullptr || aclGetRawTensorAddr(tensor, &address) != ACL_SUCCESS)
    {
        return nullptr;
    }
    return address;
}

inline bool CheckAddress(const aclTensor* tensor, bool nonEmpty)
{
    // Zero-element external tensors may legitimately have a null address.
    return !nonEmpty || RawAddress(tensor) != nullptr;
}

inline aclTensor* CreateVector(int64_t length, aclDataType dtype, void* data)
{
    if (length < 0 || (length > 0 && data == nullptr))
    {
        return nullptr;
    }
    const int64_t dims[] = {length};
    const int64_t strides[] = {1};
    return aclCreateTensor(dims, 1, dtype, strides, 0, ACL_FORMAT_ND, dims, 1, data);
}

inline void* IntermediateAddress(void* base, uint64_t offset, bool execution)
{
    if (base == nullptr)
    {
        return nullptr;
    }
    return static_cast<uint8_t*>(base) + (execution ? offset : 0U);
}

inline void* PhaseAddress(void* workspace, uint64_t offset, uint64_t size)
{
    if (size == 0U)
    {
        return nullptr;
    }
    return workspace == nullptr ? nullptr : static_cast<uint8_t*>(workspace) + offset;
}

template <typename T>
inline bool ReadStoredValue(const aclTensor* tensor, T& value)
{
    void* address = RawAddress(tensor);
    if (address == nullptr)
    {
        return false;
    }
    value = *static_cast<const T*>(address);
    return true;
}

}  // namespace mattergen_graph

#endif  // MATTERGEN_GRAPH_ACLNN_UTILS_H_
