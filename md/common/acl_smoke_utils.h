/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MACE_OFF_ACL_SMOKE_UTILS_H_
#define MACE_OFF_ACL_SMOKE_UTILS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"

namespace mace_off_smoke
{

struct AclContext
{
    int32_t device = 0;
    aclrtStream stream = nullptr;
    bool initialized = false;
    ~AclContext()
    {
        if (stream != nullptr) (void)aclrtDestroyStream(stream);
        if (initialized)
        {
            (void)aclrtResetDevice(device);
            (void)aclFinalize();
        }
    }
};

struct DeviceBuffer
{
    void* ptr = nullptr;
    ~DeviceBuffer()
    {
        if (ptr != nullptr) (void)aclrtFree(ptr);
    }
};

struct TensorHandle
{
    aclTensor* ptr = nullptr;
    ~TensorHandle()
    {
        if (ptr != nullptr) (void)aclDestroyTensor(ptr);
    }
};

struct ExecutorHandle
{
    aclOpExecutor* ptr = nullptr;
    ExecutorHandle() = default;
    ~ExecutorHandle()
    {
        if (ptr != nullptr) (void)aclDestroyAclOpExecutor(ptr);
    }
    ExecutorHandle(const ExecutorHandle&) = delete;
    ExecutorHandle& operator=(const ExecutorHandle&) = delete;
};

inline bool InitAcl(AclContext& context, int32_t device)
{
    context.device = device;
    if (aclInit(nullptr) != ACL_SUCCESS) return false;
    context.initialized = true;
    return aclrtSetDevice(device) == ACL_SUCCESS && aclrtCreateStream(&context.stream) == ACL_SUCCESS;
}

inline bool Allocate(DeviceBuffer& buffer, size_t bytes)
{
    return bytes == 0 || aclrtMalloc(&buffer.ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS;
}

template <typename T>
bool Upload(DeviceBuffer& buffer, const std::vector<T>& values, size_t paddedElements)
{
    if (values.size() > paddedElements) return false;
    std::vector<T> padded(paddedElements, T{});
    std::copy(values.begin(), values.end(), padded.begin());
    const size_t bytes = paddedElements * sizeof(T);
    return Allocate(buffer, bytes) &&
           aclrtMemcpy(buffer.ptr, bytes, padded.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

inline aclTensor* CreateTensor(const std::vector<int64_t>& shape, aclDataType dtype, void* data)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i)
    {
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    return aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                           shape.size(), data);
}

inline bool Verify(const std::string& name, const std::vector<float>& actual, const std::vector<double>& expected,
                   float tolerance = 1e-4F)
{
    float maxAbs = 0.0F, maxRel = 0.0F;
    int64_t mismatches = 0, nans = 0;
    for (size_t i = 0; i < actual.size(); ++i)
    {
        nans += std::isnan(actual[i]) ? 1 : 0;
        const float error = std::fabs(actual[i] - static_cast<float>(expected[i]));
        maxAbs = std::max(maxAbs, error);
        maxRel = std::max(maxRel, error / std::max(std::fabs(static_cast<float>(expected[i])), 1e-12F));
        mismatches += error > tolerance ? 1 : 0;
    }
    std::cout << name << " max_abs_err=" << maxAbs << " max_rel_err=" << maxRel << " mismatch_count=" << mismatches
              << " nan_count=" << nans << '\n';
    return mismatches == 0 && nans == 0;
}

}  // namespace mace_off_smoke

#endif  // MACE_OFF_ACL_SMOKE_UTILS_H_
