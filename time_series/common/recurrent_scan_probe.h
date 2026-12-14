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

#include "acl_probe_utils.h"

#include <cstdint>
#include <exception>
#include <string>

namespace timeseries_examples {

template <typename Prepare, typename Launch>
bool MeasureScan(Prepare prepare, Launch launch, int repeats, double& meanMs)
{
    ProbeWorkspace workspace;
    uint64_t bytes = 0;
    aclOpExecutor* executor = nullptr;
    if (!prepare(&bytes, &executor) || !workspace.Reserve(bytes)) {
        return false;
    }
    ProbeStream stream;
    if (!stream.Init() || !launch(workspace.Get(), bytes, executor, stream.Get()) ||
        !ProbeRuntime::CheckStatus(aclrtSynchronizeStream(stream.Get()), "aclrtSynchronizeStream")) {
        return false;
    }
    if (repeats > 0) {
        const auto start = std::chrono::steady_clock::now();
        for (int iteration = 0; iteration < repeats; ++iteration) {
            bytes = 0;
            executor = nullptr;
            if (!prepare(&bytes, &executor) || !workspace.Reserve(bytes) ||
                !launch(workspace.Get(), bytes, executor, stream.Get())) {
                return false;
            }
        }
        if (!ProbeRuntime::CheckStatus(aclrtSynchronizeStream(stream.Get()), "aclrtSynchronizeStream")) {
            return false;
        }
        meanMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / repeats;
    }
    return true;
}

struct ScanShape {
    int64_t batch;
    int64_t length;
    int64_t input;
    int64_t hidden;
};

template <size_t Period>
void FillScanInput(std::vector<float>& data, int center, float scale)
{
    static_assert(Period > 0, "Scan input pattern requires a positive period");
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = (static_cast<int>(i % Period) - center) * scale;
    }
}

inline std::ostream& PrintScanShape(std::ostream& out, ScanShape shape)
{
    return out << "B=" << shape.batch << " L=" << shape.length << " IN=" << shape.input << " H=" << shape.hidden;
}

template <typename Prepare>
bool RunScanOnDevice(ScanShape shape, const std::vector<int64_t>& weightsShape, const std::vector<float>& input,
                     const std::vector<float>& weights, const std::vector<float>& bias, std::vector<float>& output,
                     Prepare prepare, aclnnStatus (*launch)(void*, uint64_t, aclOpExecutor*, aclrtStream), int repeats,
                     const char* opName)
{
    DeviceBuffer dInput, dWeights, dBias, dOutput;
    if (!dInput.CopyFrom(input) || !dWeights.CopyFrom(weights) || !dBias.CopyFrom(bias) ||
        !dOutput.Allocate(output.size() * sizeof(float))) {
        return false;
    }
    Tensor x({shape.batch, shape.length, shape.input}, ACL_FLOAT, dInput.Get());
    Tensor w(weightsShape, ACL_FLOAT, dWeights.Get());
    Tensor b({static_cast<int64_t>(bias.size())}, ACL_FLOAT, dBias.Get());
    Tensor y({shape.batch, shape.length, shape.hidden}, ACL_FLOAT, dOutput.Get());
    if (!x.IsValid() || !w.IsValid() || !b.IsValid() || !y.IsValid()) {
        return false;
    }
    const std::string workspaceOperation = std::string(opName) + "GetWorkspaceSize";
    auto prepareScan = [&](uint64_t* bytes, aclOpExecutor** executor) {
        return ProbeRuntime::CheckStatus(prepare(x.Get(), w.Get(), b.Get(), y.Get(), bytes, executor),
                                         workspaceOperation.c_str());
    };
    auto launchScan = [&](void* workspace, uint64_t bytes, aclOpExecutor* executor, aclrtStream stream) {
        return ProbeRuntime::CheckStatus(launch(workspace, bytes, executor, stream), opName);
    };
    double meanMs = 0;
    if (!MeasureScan(prepareScan, launchScan, repeats, meanMs)) {
        return false;
    }
    if (repeats > 0) {
        PrintScanShape(std::cout << "PERF ", shape) << " avg_ms=" << meanMs << std::endl;
    }
    return dOutput.CopyTo(output);
}

template <typename Reference, typename Prepare, typename Launch>
int VerifyScan(ScanShape shape, const std::vector<int64_t>& weightsShape, int64_t biasSize, int repeats, bool check,
               Reference reference, Prepare prepare, Launch launch, const char* opName, float tolerance,
               void (*adjustBias)(std::vector<float>&, int64_t) = nullptr)
{
    const auto [B, L, IN, H] = shape;
    std::vector<float> x(B * L * IN), weights(weightsShape[0] * weightsShape[1]), bias(biasSize);
    std::vector<float> output(B * L * H), expected(B * L * H);
    FillScanInput<17>(x, 8, 0.03f);
    FillScanInput<13>(weights, 6, 0.02f);
    FillScanInput<11>(bias, 5, 0.01f);
    if (adjustBias != nullptr) {
        adjustBias(bias, H);
    }
    if (check) {
        reference(B, L, IN, H, x, weights, bias, expected);
    }
    if (!RunScanOnDevice(shape, weightsShape, x, weights, bias, output, prepare, launch, repeats, opName)) {
        return 1;
    }
    if (!check) {
        return 0;
    }
    const float maxDiff = MaxAbsDiff(output, expected);
    PrintScanShape(std::cout << "CHECK ", shape) << " max_diff=" << maxDiff << std::endl;
    return tolerance == 0.0f || maxDiff < tolerance ? 0 : 2;
}

inline bool ParseScanInteger(const char* text, int64_t& value)
{
    if (text == nullptr) {
        return false;
    }
    try {
        size_t consumed = 0;
        const std::string argument(text);
        value = std::stoll(argument, &consumed);
        return consumed == argument.size();
    } catch (const std::exception&) {
        return false;
    }
}

template <typename RunCase>
int RunScanProbe(int argc, char** argv, RunCase runCase)
{
    ScanShape shape{4, 7, 16, 16};
    int repeats = 0;
    bool check = true;
    if (argc >= 5) {
        int64_t batch = 0;
        int64_t length = 0;
        int64_t input = 0;
        int64_t hidden = 0;
        int64_t repeatArgument = 0;
        int64_t checkArgument = 0;
        if (!ParseScanInteger(argv[1], batch) || !ParseScanInteger(argv[2], length) ||
            !ParseScanInteger(argv[3], input) || !ParseScanInteger(argv[4], hidden) ||
            (argc >= 6 && !ParseScanInteger(argv[5], repeatArgument)) ||
            (argc >= 7 && !ParseScanInteger(argv[6], checkArgument))) {
            std::cerr << "Invalid numeric argument; usage: " << argv[0]
                      << " [B L IN H [repeats [check]]]" << std::endl;
            return 1;
        }
        if (batch <= 0 || length <= 0 || input <= 0 || hidden <= 0 || repeatArgument < 0 ||
            repeatArgument > INT32_MAX) {
            std::cerr << "Invalid shape or repeat count; shape dimensions must be positive" << std::endl;
            return 1;
        }
        shape = {batch, length, input, hidden};
        repeats = static_cast<int>(repeatArgument);
        check = argc >= 7 && checkArgument != 0;
    }
    ProbeRuntime runtime;
    if (!runtime.Init({"libascend_all_ops.so", "libcust_opmaster_rt2.0.so", "libcust_opapi.so"})) {
        return 1;
    }
    int status = runCase(shape, repeats, check);
    if (argc < 5) {
        for (ScanShape extra : {ScanShape{8, 33, 21, 32}, {16, 64, 11, 64}, {8, 50, 64, 64}}) {
            status |= runCase(extra, 0, true);
        }
    }
    return status;
}

}  // namespace timeseries_examples
