/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#pragma once

#include "../common/inc/acl_example_utils.h"

namespace SparseSmoke
{
using AclExample::Check;

class Session : public AclExample::Runtime
{
   public:
    Session(int argc, char** argv) : Runtime(AclExample::DeviceFromArgs(argc, argv)) {}
};

class Buffer
{
   public:
    explicit Buffer(size_t bytes) : data_(AclExample::Allocate(bytes, "malloc")), bytes_(bytes) {}
    ~Buffer() { aclrtFree(data_); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    template <typename T>
    void CopyFrom(const std::vector<T>& values)
    {
        AclExample::CopyToDevice(data_, bytes_, values.data(), values.size() * sizeof(T));
    }

    template <typename T>
    void CopyTo(std::vector<T>& values) const
    {
        AclExample::CopyToHost(values.data(), values.size() * sizeof(T), data_, bytes_);
    }

    void* Data() const { return data_; }
    size_t Size() const { return bytes_; }

   private:
    void* data_;
    size_t bytes_;
};

inline int Validate(const std::vector<float>& actual, const std::vector<float>& expected)
{
    for (size_t index = 0; index < actual.size(); ++index)
    {
        if (std::fabs(actual[index] - expected[index]) > 1.0e-5F)
        {
            std::fprintf(stderr, "mismatch at %zu\n", index);
            return 1;
        }
    }
    std::puts("PASSED");
    return 0;
}
}  // namespace SparseSmoke
