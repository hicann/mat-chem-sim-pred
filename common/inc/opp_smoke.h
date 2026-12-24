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
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace opp_smoke
{
inline void Check(int status, const char* call)
{
    if (status != ACL_SUCCESS) throw std::runtime_error(std::string(call) + ": " + std::to_string(status));
}

class Session
{
   public:
    Session() = default;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    void Start()
    {
        if (const char* text = std::getenv("MATCHEM_SMOKE_DEVICE")) {
            const auto* end = text + std::strlen(text);
            const auto result = std::from_chars(text, end, device_);
            if (result.ec != std::errc{} || result.ptr != end || device_ < 0) {
                throw std::runtime_error("invalid logical device");
            }
        }
        Check(aclInit(nullptr), "aclInit");
        initialized_ = true;
        Check(aclrtSetDevice(device_), "aclrtSetDevice");
        deviceSet_ = true;
        Check(aclrtCreateStream(&stream_), "aclrtCreateStream");
    }

    bool Close()
    {
        bool ok = true;
        for (auto* tensor : tensors_) ok = (aclDestroyTensor(tensor) == ACL_SUCCESS) && ok;
        if (!inFlight_) {
            for (void* ptr : buffers_) ok = (aclrtFree(ptr) == ACL_SUCCESS) && ok;
        }
        if (stream_) ok = (aclrtDestroyStream(stream_) == ACL_SUCCESS) && ok;
        if (deviceSet_) ok = (aclrtResetDevice(device_) == ACL_SUCCESS) && ok;
        if (initialized_) ok = (aclFinalize() == ACL_SUCCESS) && ok;
        return ok;
    }

    template <typename T>
    aclTensor* Tensor(const std::vector<int64_t>& shape, const std::vector<T>& values = {})
    {
        static_assert(std::is_same<T, float>::value || std::is_same<T, int32_t>::value ||
                      std::is_same<T, int64_t>::value || std::is_same<T, uint8_t>::value, "unsupported dtype");
        std::vector<int64_t> strides(shape.size());
        int64_t size = 1;
        for (size_t i = shape.size(); i > 0; --i)
        {
            const auto dim = shape[i - 1];
            if (dim <= 0 || size > INT64_MAX / dim) throw std::runtime_error("bad tensor shape");
            strides[i - 1] = size;
            size *= dim;
        }
        if (static_cast<uint64_t>(size) > SIZE_MAX / sizeof(T)) throw std::runtime_error("tensor too large");
        const size_t bytes = static_cast<size_t>(size) * sizeof(T);
        void* ptr = Allocate(bytes);
        if (values.empty())
        {
            // Leave a poison pattern to detect missing stores, including all-zero expected outputs.
            Check(aclrtMemset(ptr, bytes, 0x7F, bytes), "aclrtMemset");
        }
        else
        {
            if (values.size() != static_cast<size_t>(size)) throw std::runtime_error("input length mismatch");
            Check(aclrtMemcpy(ptr, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
        }
        const auto type = std::is_same<T, float>::value ? ACL_FLOAT :
                          std::is_same<T, int64_t>::value ? ACL_INT64 :
                          std::is_same<T, uint8_t>::value ? ACL_UINT8 : ACL_INT32;
        tensors_.push_back(nullptr);
        tensors_.back() = aclCreateTensor(shape.data(), shape.size(), type, strides.data(), 0, ACL_FORMAT_ND,
                                          shape.data(), shape.size(), ptr);
        if (!tensors_.back())
        {
            tensors_.pop_back();
            throw std::runtime_error("aclCreateTensor");
        }
        lengths_.push_back(static_cast<size_t>(size));
        tensorBuffers_.push_back(ptr);
        return tensors_.back();
    }

    template <typename Launch>
    void Execute(Launch launch, uint64_t bytes, aclOpExecutor* executor)
    {
        if (!executor || bytes > SIZE_MAX) throw std::runtime_error("invalid executor or workspace");
        void* workspace = bytes ? Allocate(static_cast<size_t>(bytes)) : nullptr;
        inFlight_ = true;
        Check(launch(workspace, bytes, executor, stream_), "aclnn launch");
        Check(aclrtSynchronizeStream(stream_), "aclrtSynchronizeStream");
        inFlight_ = false;
    }

    template <typename T>
    void Expect(aclTensor* tensor, const std::vector<T>& expected, double atol = 0.0)
    {
        size_t index = 0;
        while (index < tensors_.size() && tensors_[index] != tensor) ++index;
        if (index == tensors_.size() || lengths_[index] != expected.size()) throw std::runtime_error("output shape");
        std::vector<T> actual(expected.size());
        const size_t bytes = actual.size() * sizeof(T);
        Check(aclrtMemcpy(actual.data(), bytes, tensorBuffers_[index], bytes, ACL_MEMCPY_DEVICE_TO_HOST), "download");
        for (size_t i = 0; i < actual.size(); ++i)
        {
            const double value = actual[i];
            const bool mismatch = std::is_integral<T>::value ? actual[i] != expected[i] :
                !std::isfinite(value) || !std::isfinite(expected[i]) || std::abs(value - expected[i]) > atol;
            if (mismatch)
            {
                std::fprintf(stderr, "tensor %zu element %zu: %.9g != %.9g\n", index, i, value,
                             static_cast<double>(expected[i]));
                throw std::runtime_error("incorrect result");
            }
        }
    }

   private:
    void* Allocate(size_t bytes)
    {
        buffers_.push_back(nullptr);
        const auto status = aclrtMalloc(&buffers_.back(), bytes, ACL_MEM_MALLOC_NORMAL_ONLY);
        if (status != ACL_SUCCESS) buffers_.pop_back();
        Check(status, "aclrtMalloc");
        return buffers_.back();
    }

    int device_ = 0;
    bool inFlight_ = false;
    bool initialized_ = false;
    bool deviceSet_ = false;
    aclrtStream stream_ = nullptr;
    std::vector<void*> buffers_;
    std::vector<void*> tensorBuffers_;
    std::vector<aclTensor*> tensors_;
    std::vector<size_t> lengths_;
};

inline int Run(void (*test)(Session&))
{
    Session session;
    bool passed = false;
    try
    {
        session.Start();
        test(session);
        passed = true;
    }
    catch (const std::exception& error)
    {
        std::fprintf(stderr, "%s\n", error.what());
    }
    if (!session.Close() || !passed) return 1;
    std::puts("PASS: all ACLNN output elements match");
    return 0;
}
}  // namespace opp_smoke
