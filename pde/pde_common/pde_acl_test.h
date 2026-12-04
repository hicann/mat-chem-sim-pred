/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PDE_ACL_TEST_H
#define PDE_ACL_TEST_H

#include "acl/acl.h"
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <vector>

namespace pde {

inline bool CheckAcl(aclError status, const char* operation)
{
    if (status == ACL_SUCCESS) {
        return true;
    }
    std::cerr << operation << " failed: " << status << '\n';
    return false;
}

struct TestOutput {
    size_t bytes;
    float* data;
};

inline TestOutput CopyTestOutput(std::vector<float>& values)
{
    return {values.size() * sizeof(float), values.data()};
}

class AclTestRun {
public:
    AclTestRun(size_t inputCount, size_t outputCount)
        : inputs(inputCount), outputs(outputCount) {}
    AclTestRun(const AclTestRun&) = delete;
    AclTestRun& operator=(const AclTestRun&) = delete;

    ~AclTestRun()
    {
        if (pending_) {
            CheckAcl(aclrtSynchronizeStream(stream), "synchronize during cleanup");
        }
        Release(inputs);
        Release(outputs);
        if (workspace != nullptr) {
            CheckAcl(aclrtFree(workspace), "free workspace");
        }
        if (stream != nullptr) {
            CheckAcl(aclrtDestroyStream(stream), "destroy stream");
        }
        if (deviceSelected_) {
            CheckAcl(aclrtResetDevice(0), "reset device");
        }
        if (initialized_) {
            CheckAcl(aclFinalize(), "finalize ACL");
        }
    }

    bool Start()
    {
        initialized_ = CheckAcl(aclInit(nullptr), "initialize ACL");
        if (!initialized_) {
            return false;
        }
        deviceSelected_ = CheckAcl(aclrtSetDevice(0), "select device");
        return deviceSelected_ && CheckAcl(aclrtCreateStream(&stream), "create stream");
    }

    bool Prepare(std::initializer_list<const std::vector<float>*> hostInputs,
                 std::initializer_list<TestOutput> hostOutputs, size_t workspaceBytes)
    {
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = **(hostInputs.begin() + i);
            if (!Allocate(inputs[i], input.size() * sizeof(float))) {
                return false;
            }
        }
        for (size_t i = 0; i < outputs.size(); ++i) {
            if (!Allocate(outputs[i], (hostOutputs.begin() + i)->bytes)) {
                return false;
            }
        }
        if (!Allocate(workspace, workspaceBytes)) {
            return false;
        }
        pending_ = true;
        for (size_t i = 0; i < inputs.size(); ++i) {
            const auto& input = **(hostInputs.begin() + i);
            const size_t bytes = input.size() * sizeof(float);
            if (!CheckAcl(aclrtMemcpyAsync(inputs[i], bytes, input.data(), bytes,
                                         ACL_MEMCPY_HOST_TO_DEVICE, stream), "copy input")) {
                return false;
            }
        }
        return true;
    }

    bool Read(std::initializer_list<TestOutput> hostOutputs)
    {
        if (!CheckAcl(aclrtSynchronizeStream(stream), "synchronize stream")) {
            return false;
        }
        pending_ = false;
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto& output = *(hostOutputs.begin() + i);
            if (output.data != nullptr &&
                !CheckAcl(aclrtMemcpy(output.data, output.bytes, outputs[i], output.bytes,
                                      ACL_MEMCPY_DEVICE_TO_HOST), "copy output")) {
                return false;
            }
        }
        return true;
    }

    std::vector<void*> inputs;
    std::vector<void*> outputs;
    void* workspace = nullptr;
    aclrtStream stream = nullptr;

private:
    static bool Allocate(void*& address, size_t bytes)
    {
        return CheckAcl(aclrtMalloc(&address, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "allocate device buffer");
    }

    static void Release(const std::vector<void*>& buffers)
    {
        for (auto* address : buffers) {
            if (address != nullptr) {
                CheckAcl(aclrtFree(address), "free device buffer");
            }
        }
    }

    bool initialized_ = false;
    bool deviceSelected_ = false;
    bool pending_ = false;
};

template <typename Launch>
bool RunAclTest(std::initializer_list<const std::vector<float>*> inputs,
                std::initializer_list<TestOutput> outputs, size_t workspaceBytes, Launch launch)
{
    AclTestRun run(inputs.size(), outputs.size());
    return run.Start() && run.Prepare(inputs, outputs, workspaceBytes) &&
           CheckAcl(launch(run), "launch operator") && run.Read(outputs);
}

}  // namespace pde

#endif
