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

#include "../../common/inc/acl_example_utils.h"
#include "acl_probe_utils.h"

#include <iomanip>
#include <initializer_list>
#include <memory>

namespace timeseries_examples {

struct ConstantCase {
    const char* name;
    int64_t totalElements;
    int64_t attribute;
    float eagerMs;
    float torchairMs;
};

inline void PrintBenchmarkResult(const char* name, float eagerMs, float torchairMs, double meanMs, double speedup,
                                 float maxAbs, float maxRel, bool isLast)
{
    std::cout << "  {\"name\": \"" << name << "\", \"eager_ms\": " << eagerMs
              << ", \"torchair_ms\": " << torchairMs
              << ", \"custom_op_ms\": " << std::fixed << std::setprecision(4) << meanMs
              << ", \"speedup_vs_min\": " << std::setprecision(2) << speedup
              << ", \"max_abs_err\": " << std::scientific << std::setprecision(2) << maxAbs
              << ", \"max_rel_err\": " << maxRel << "}" << (isLast ? "" : ",") << std::endl;
}

class ConstantTensors {
public:
    bool Init(const std::vector<int64_t>& shape, size_t count, std::initializer_list<float> constants)
    {
        for (float value : constants) {
            auto buffer = std::make_unique<DeviceBuffer>();
            if (!buffer->CopyFrom(std::vector<float>(count, value), ACL_MEM_MALLOC_HUGE_FIRST)) {
                return false;
            }
            inputs_.push_back(std::make_unique<Tensor>(shape, ACL_FLOAT, buffer->Get()));
            buffers_.push_back(std::move(buffer));
            if (!inputs_.back()->IsValid()) {
                return false;
            }
        }
        if (!outputBuffer_.Allocate(count * sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST)) {
            return false;
        }
        output_ = std::make_unique<Tensor>(shape, ACL_FLOAT, outputBuffer_.Get());
        return output_->IsValid();
    }

    aclTensor* Input(size_t i) const { return inputs_[i]->Get(); }
    aclTensor* Output() const { return output_->Get(); }
    bool CopyOutput(std::vector<float>& host) const { return outputBuffer_.CopyTo(host); }

private:
    std::vector<std::unique_ptr<DeviceBuffer>> buffers_;
    std::vector<std::unique_ptr<Tensor>> inputs_;
    DeviceBuffer outputBuffer_;
    std::unique_ptr<Tensor> output_;
};

template <typename Prepare, typename Launch>
bool RunConstantOp(const ConstantTensors& tensors, int64_t attr, Prepare prepare, Launch launch,
                   aclrtStream stream, double* elapsedMs = nullptr)
{
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    const auto start = std::chrono::high_resolution_clock::now();
    DeviceBuffer workspace;
    if (prepare(tensors, attr, &bytes, &executor) != ACL_SUCCESS ||
        !workspace.Allocate(bytes, ACL_MEM_MALLOC_HUGE_FIRST) ||
        launch(workspace.Get(), bytes, executor, stream) != ACL_SUCCESS) {
        std::cerr << "ACLNN execution failed" << std::endl;
        return false;
    }
    const aclError syncStatus = aclrtSynchronizeStream(stream);
    if (syncStatus != ACL_SUCCESS) {
        // Keep in-flight workspace allocated when stream synchronization fails to avoid device UAF.
        workspace.Detach();
        std::cerr << "aclrtSynchronizeStream failed: " << syncStatus << std::endl;
        return false;
    }
    if (elapsedMs != nullptr) {
        const auto end = std::chrono::high_resolution_clock::now();
        *elapsedMs = std::chrono::duration<double, std::milli>(end - start).count();
    }
    return true;
}

template <typename Prepare, typename Launch>
int RunConstantSmoke(int argc, char** argv, std::initializer_list<float> input, int64_t attribute, float expected,
                     const char* opName, Prepare prepare, Launch launch)
{
    ProbeRuntime runtime;
    ProbeStream stream;
    if (!runtime.Init({}, false, AclExample::DeviceFromArgs(argc, argv)) || !stream.Init()) {
        return -1;
    }
    constexpr size_t count = 4 * 64 * 16;
    ConstantTensors tensors;
    std::vector<float> output(count);
    if (!tensors.Init({4, 64, 16}, count, input) ||
        !RunConstantOp(tensors, attribute, prepare, launch, stream.Get()) || !tensors.CopyOutput(output)) {
        return -1;
    }
    const float error = std::fabs(output[0] - expected);
    if (error > 1e-3f) {
        std::cerr << "Mismatch: got " << output[0] << " expected " << expected << std::endl;
        return -1;
    }
    std::cout << "[SUCCESS] " << opName << " check passed (max_abs_err=" << error << ")." << std::endl;
    return 0;
}

template <typename Prepare, typename Launch>
bool CollectConstantSamples(const ConstantTensors& tensors, int64_t attribute, Prepare prepare, Launch launch,
                            aclrtStream stream, std::vector<double>& samples)
{
    for (int warmup = 0; warmup < 5; ++warmup) {
        if (!RunConstantOp(tensors, attribute, prepare, launch, stream)) {
            return false;
        }
    }
    for (double& sample : samples) {
        if (!RunConstantOp(tensors, attribute, prepare, launch, stream, &sample)) {
            return false;
        }
    }
    return true;
}

inline void PrintConstantResult(const ConstantCase& entry, std::vector<double>& samples,
                                const std::vector<float>& output, float expected, bool isLast, bool guardSpeedup)
{
    std::sort(samples.begin(), samples.end());
    const double meanMs = std::accumulate(samples.begin() + 2, samples.begin() + 18, 0.0) / 16.0;
    const double speedup = guardSpeedup && meanMs <= 0.0 ? 0.0 : std::min(entry.eagerMs, entry.torchairMs) / meanMs;
    float maxAbs = 0.0f;
    float maxRel = 0.0f;
    const size_t count = std::min<size_t>(output.size(), 4096U);
    for (size_t i = 0; i < count; ++i) {
        const float diff = std::fabs(output[i] - expected);
        const float relative = diff / (std::fabs(expected) + 1e-6f);
        maxAbs = std::max(maxAbs, diff);
        maxRel = std::max(maxRel, relative);
    }
    PrintBenchmarkResult(entry.name, entry.eagerMs, entry.torchairMs, meanMs, speedup, maxAbs, maxRel, isLast);
}

template <typename Prepare, typename Launch, typename Reference>
int RunConstantBenchmark(int argc, char** argv, const char* opName, const std::vector<ConstantCase>& cases,
                         std::initializer_list<float> input, Prepare prepare, Launch launch, Reference reference,
                         bool guardSpeedup = true)
{
    ProbeRuntime runtime;
    ProbeStream stream;
    if (!runtime.Init({}, false, AclExample::DeviceFromArgs(argc, argv)) || !stream.Init()) {
        return -1;
    }
    std::cout << "{\"operator\": \"" << opName << "\", \"benchmarks\": [" << std::endl;
    for (size_t i = 0; i < cases.size(); ++i) {
        const auto& entry = cases[i];
        const size_t count = static_cast<size_t>(entry.totalElements);
        ConstantTensors tensors;
        std::vector<float> output(count);
        std::vector<double> samples(20);
        if (!tensors.Init({entry.totalElements / 64, 64}, count, input) ||
            !CollectConstantSamples(tensors, entry.attribute, prepare, launch, stream.Get(), samples) ||
            !tensors.CopyOutput(output)) {
            return -1;
        }
        PrintConstantResult(entry, samples, output, reference(entry.attribute), i + 1 == cases.size(), guardSpeedup);
    }
    std::cout << "]}" << std::endl;
    return 0;
}

}  // namespace timeseries_examples
