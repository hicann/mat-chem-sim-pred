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

#include "aclnn_example_utils.h"

namespace timeseries_examples {

class ProbeRuntime {
public:
    ProbeRuntime() = default;
    ProbeRuntime(const ProbeRuntime&) = delete;
    ProbeRuntime& operator=(const ProbeRuntime&) = delete;

    ~ProbeRuntime()
    {
        if (deviceActive_) {
            aclrtResetDevice(device_);
        }
        if (aclInitialized_) {
            aclFinalize();
        }
        for (auto it = libraries_.rbegin(); it != libraries_.rend(); ++it) {
            dlclose(*it);
        }
    }

    bool Init(const std::vector<const char*>& libraries, bool includeLibraryName = false, int device = 0)
    {
        const auto initStatus = aclInit(nullptr);
        if (!CheckStatus(initStatus, "aclInit(nullptr)")) {
            return false;
        }
        aclInitialized_ = true;
        device_ = device;
        const auto deviceStatus = aclrtSetDevice(device_);
        if (!CheckStatus(deviceStatus, "aclrtSetDevice")) {
            return false;
        }
        deviceActive_ = true;
        for (const char* name : libraries) {
            void* handle = dlopen(name, RTLD_NOW | RTLD_GLOBAL);
            if (handle == nullptr) {
                if (includeLibraryName) {
                    std::cerr << "dlopen " << name << " failed: ";
                }
                std::cerr << dlerror() << std::endl;
                return false;
            }
            libraries_.push_back(handle);
        }
        return true;
    }

    static bool CheckStatus(int status, const char* operation)
    {
        if (status == 0) {
            return true;
        }
        std::cerr << operation << " failed, ret=" << status << std::endl;
        return false;
    }

private:
    int device_ = 0;
    bool aclInitialized_ = false;
    bool deviceActive_ = false;
    std::vector<void*> libraries_;
};

class ProbeStream {
public:
    ProbeStream() = default;
    ProbeStream(const ProbeStream&) = delete;
    ProbeStream& operator=(const ProbeStream&) = delete;

    ~ProbeStream()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
        }
    }

    bool Init() { return ProbeRuntime::CheckStatus(aclrtCreateStream(&stream_), "aclrtCreateStream"); }
    aclrtStream Get() const { return stream_; }

private:
    aclrtStream stream_ = nullptr;
};

class ProbeWorkspace {
public:
    bool Reserve(uint64_t bytes)
    {
        if (bytes <= size_) {
            return true;
        }
        buffer_.Reset();
        if (!buffer_.Allocate(bytes)) {
            std::cerr << "aclrtMalloc workspace failed" << std::endl;
            return false;
        }
        size_ = bytes;
        return true;
    }

    void* Get() const { return buffer_.Get(); }

private:
    DeviceBuffer buffer_;
    uint64_t size_ = 0;
};

}  // namespace timeseries_examples
