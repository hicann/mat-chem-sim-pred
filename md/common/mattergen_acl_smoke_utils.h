/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MATTERGEN_CONTRIBUTION_ACL_SMOKE_UTILS_H_
#define MATTERGEN_CONTRIBUTION_ACL_SMOKE_UTILS_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn/acl_meta.h"

namespace mattergen_smoke
{

struct AclContext
{
    int32_t device = 0;
    aclrtStream stream = nullptr;
    bool initialized = false;
    AclContext() = default;
    AclContext(const AclContext&) = delete;
    AclContext& operator=(const AclContext&) = delete;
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
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer()
    {
        if (ptr != nullptr) (void)aclrtFree(ptr);
    }
};

struct TensorHandle
{
    aclTensor* ptr = nullptr;
    TensorHandle() = default;
    TensorHandle(const TensorHandle&) = delete;
    TensorHandle& operator=(const TensorHandle&) = delete;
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
    if (bytes == 0) return true;
    const aclError status = aclrtMalloc(&buffer.ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
    return status == ACL_SUCCESS && buffer.ptr != nullptr;
}

template <typename T>
bool Upload(DeviceBuffer& buffer, const std::vector<T>& values, size_t paddedElements)
{
    if (values.size() > paddedElements) return false;
    if (paddedElements == 0) return true;
    std::vector<T> padded(paddedElements, T{});
    std::copy(values.begin(), values.end(), padded.begin());
    const size_t bytes = paddedElements * sizeof(T);
    return Allocate(buffer, bytes) &&
           aclrtMemcpy(buffer.ptr, bytes, padded.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

template <typename T>
bool Download(std::vector<T>& values, const DeviceBuffer& source)
{
    if (values.empty()) return true;
    if (source.ptr == nullptr) return false;
    const size_t bytes = values.size() * sizeof(T);
    return aclrtMemcpy(values.data(), bytes, source.ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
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
    const size_t commonSize = std::min(actual.size(), expected.size());
    for (size_t i = 0; i < commonSize; ++i)
    {
        nans += std::isnan(actual[i]) ? 1 : 0;
        const float error = std::fabs(actual[i] - static_cast<float>(expected[i]));
        maxAbs = std::max(maxAbs, error);
        maxRel = std::max(maxRel, error / std::max(std::fabs(static_cast<float>(expected[i])), 1e-12F));
        mismatches += error > tolerance ? 1 : 0;
    }
    for (size_t i = commonSize; i < actual.size(); ++i)
    {
        nans += std::isnan(actual[i]) ? 1 : 0;
    }
    mismatches += static_cast<int64_t>(actual.size() - commonSize);
    mismatches += static_cast<int64_t>(expected.size() - commonSize);
    std::cout << name << " max_abs_err=" << maxAbs << " max_rel_err=" << maxRel << " mismatch_count=" << mismatches
              << " nan_count=" << nans << '\n';
    return mismatches == 0 && nans == 0;
}

}  // namespace mattergen_smoke

#endif  // MATTERGEN_CONTRIBUTION_ACL_SMOKE_UTILS_H_
