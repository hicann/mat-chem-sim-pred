/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_E2E_ACL_UTILS_H
#define PID_E2E_ACL_UTILS_H

#include <cstdio>

#include "../common/pid_acl_bench_utils.h"
#include "../pid_control_performance_metrics/op_host/pid_control_performance_metrics_host.h"
#include "../pid_fopdt_batch_rollout_score/op_host/pid_fopdt_batch_rollout_score_host.h"
#include "../pid_tuning_rule_batch/op_host/pid_tuning_rule_batch_host.h"

namespace pid_e2e {

struct AclFailure {};

inline void CheckAclAt(aclError status, const char* file, int line)
{
    if (status != ACL_SUCCESS) {
        std::fprintf(stderr, "ACL fail %s:%d ret=%d\n", file, line, status);
        throw AclFailure{};
    }
}

}  // namespace pid_e2e

#define CHECK_ACL(expr) pid_e2e::CheckAclAt((expr), __FILE__, __LINE__)

namespace pid_e2e {

inline pid_bench::DeviceBuffer DevH2D(const void* host, size_t bytes)
{
    void* ptr = nullptr;
    CHECK_ACL(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    pid_bench::DeviceBuffer dev(ptr);
    CHECK_ACL(aclrtMemcpy(dev.get(), bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    return dev;
}

inline pid_bench::DeviceBuffer DevZero(size_t bytes)
{
    void* ptr = nullptr;
    CHECK_ACL(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
    pid_bench::DeviceBuffer dev(ptr);
    CHECK_ACL(aclrtMemset(dev.get(), bytes, 0, bytes));
    return dev;
}

class Session {
public:
    explicit Session(int device_id) : device_id_(device_id)
    {
        CHECK_ACL(aclInit(nullptr));
        try {
            CHECK_ACL(aclrtSetDevice(device_id_));
            device_set_ = true;
            CHECK_ACL(aclrtCreateStream(&stream_));
        } catch (...) {
            Release();
            throw;
        }
    }

    ~Session()
    {
        Release();
    }

    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    aclrtStream stream() const
    {
        return stream_;
    }

    void Close()
    {
        const auto stream = stream_;
        stream_ = nullptr;
        CHECK_ACL(aclrtDestroyStream(stream));
        device_set_ = false;
        CHECK_ACL(aclrtResetDevice(device_id_));
        aclFinalize();
        initialized_ = false;
    }

private:
    void Release()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
        }
        if (device_set_) {
            aclrtResetDevice(device_id_);
        }
        if (initialized_) {
            aclFinalize();
        }
    }

    int device_id_;
    bool initialized_ = true;
    bool device_set_ = false;
    aclrtStream stream_ = nullptr;
};

}  // namespace pid_e2e

#endif  // PID_E2E_ACL_UTILS_H
