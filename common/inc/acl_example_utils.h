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

#include <acl/acl.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace AclExample
{
inline void Check(aclError error, const char* operation)
{
    if (error != ACL_SUCCESS)
    {
        std::fprintf(stderr, "%s failed: %d\n", operation, static_cast<int>(error));
        std::exit(1);
    }
}

inline bool ParseDevice(int argc, char** argv, int* device)
{
    *device = 0;
    if (argc <= 1)
    {
        return true;
    }
    char* end = nullptr;
    const long parsed = std::strtol(argv[1], &end, 10);
    if (end == argv[1] || *end != '\0' || parsed < 0 || parsed > 1024)
    {
        std::fprintf(stderr, "invalid device id: %s\n", argv[1]);
        return false;
    }
    *device = static_cast<int>(parsed);
    return true;
}

inline int DeviceFromArgs(int argc, char** argv)
{
    return argc > 1 ? std::atoi(argv[1]) : 0;
}

class Runtime
{
   public:
    explicit Runtime(int device) : device_(device)
    {
        Check(aclInit(nullptr), "aclInit");
        Check(aclrtSetDevice(device_), "aclrtSetDevice");
        Check(aclrtCreateStream(&stream_), "aclrtCreateStream");
    }

    ~Runtime()
    {
        aclrtDestroyStream(stream_);
        aclrtResetDevice(device_);
        aclFinalize();
    }

    aclrtStream Stream() const { return stream_; }

   private:
    int device_;
    aclrtStream stream_ = nullptr;
};

inline void* Allocate(size_t bytes, const char* operation = "aclrtMalloc")
{
    void* device = nullptr;
    Check(aclrtMalloc(&device, bytes, ACL_MEM_MALLOC_HUGE_FIRST), operation);
    return device;
}

inline void CopyToDevice(void* device, size_t capacity, const void* host, size_t bytes)
{
    Check(aclrtMemcpy(device, capacity, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy to device");
}

inline void CopyToHost(void* host, size_t capacity, const void* device, size_t bytes)
{
    Check(aclrtMemcpy(host, capacity, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy from device");
}

template <typename T>
void CopyOutput(std::vector<T>* host, const void* device)
{
    const size_t bytes = host->size() * sizeof(T);
    CopyToHost(host->data(), bytes, device, bytes);
}

template <typename T>
void CopyOut(std::vector<T>* host, void* device, aclrtStream stream)
{
    Check(aclrtSynchronizeStream(stream), "synchronize");
    CopyOutput(host, device);
}

class Buffers
{
   public:
    ~Buffers()
    {
        for (void* value : values_)
        {
            aclrtFree(value);
        }
    }

    void* Allocate(size_t bytes, const char* operation = "aclrtMalloc")
    {
        void* device = AclExample::Allocate(bytes, operation);
        values_.push_back(device);
        return device;
    }

    template <typename T>
    void* Copy(const std::vector<T>& host)
    {
        const size_t bytes = host.size() * sizeof(T);
        void* device = Allocate(bytes);
        CopyToDevice(device, bytes, host.data(), bytes);
        return device;
    }

   private:
    std::vector<void*> values_;
};

inline bool Matches(const std::vector<float>& actual, const std::vector<float>& expected, float tolerance = 1.0e-5F)
{
    if (actual.size() != expected.size())
    {
        return false;
    }
    for (size_t index = 0; index < actual.size(); ++index)
    {
        if (std::fabs(actual[index] - expected[index]) > tolerance)
        {
            std::fprintf(stderr, "mismatch at %zu: %.6f != %.6f\n", index, actual[index], expected[index]);
            return false;
        }
    }
    return true;
}
}  // namespace AclExample
