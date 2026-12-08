/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "../../common/pid_tuning_acl_sample.h"
#include "pid_tuning_rule_batch_host.h"

namespace {


struct TuningCase {
    std::vector<float> gain;
    std::vector<float> tau;
    std::vector<float> theta;
    std::vector<float> lambda;
    int64_t batch = 0;
};

struct TuningResult {
    std::vector<float> pid;
    std::vector<float> diagnostics;
};

struct NpuResult {
    TuningResult values;
    double kernel_ms = 0.0;
    double e2e_ms = 0.0;
};

struct ErrorStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    size_t max_index = 0U;
};

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

float AbsF(float value)
{
    return value >= 0.0f ? value : -value;
}

TuningCase MakeCase(int64_t batch)
{
    TuningCase data;
    data.batch = batch;
    data.gain.resize(static_cast<size_t>(batch));
    data.tau.resize(static_cast<size_t>(batch));
    data.theta.resize(static_cast<size_t>(batch));
    data.lambda.resize(static_cast<size_t>(batch));
    for (int64_t i = 0; i < batch; ++i) {
        const float idx = static_cast<float>(i);
        data.gain[static_cast<size_t>(i)] = 0.6f + 0.013f * static_cast<float>((i * 37) % 185);
        data.tau[static_cast<size_t>(i)] = 5.0f + 0.25f * static_cast<float>((i * 19) % 300);
        const float ratio = 0.04f + 0.002f * static_cast<float>((i * 23) % 380);
        data.theta[static_cast<size_t>(i)] = data.tau[static_cast<size_t>(i)] * ratio;
        data.lambda[static_cast<size_t>(i)] =
            data.theta[static_cast<size_t>(i)] * (1.0f + 0.01f * static_cast<float>((i * 29) % 500));
        if ((i % 9973) == 0) {
            data.gain[static_cast<size_t>(i)] = (i == 0) ? 0.0f : data.gain[static_cast<size_t>(i)];
        }
        (void)idx;
    }
    return data;
}

void ComputeOne(const TuningCase& data, int64_t i, TuningResult& out)
{
    constexpr float kEps = 1.0e-6f;
    const size_t idx = static_cast<size_t>(i);
    const float gain = data.gain[idx];
    const float tau_raw = data.tau[idx];
    const float theta_raw = data.theta[idx];
    const float lambda_raw = data.lambda[idx];
    const bool valid = AbsF(gain) > kEps && tau_raw > kEps && theta_raw > kEps && lambda_raw > kEps;
    const float safe_gain = AbsF(gain) > kEps ? gain : 1.0f;
    const float tau = std::max(tau_raw, kEps);
    const float theta = std::max(theta_raw, kEps);
    const float lambda = std::max(lambda_raw, kEps);
    const float ratio = theta / tau;
    const float lambda_ratio = lambda / theta;

    auto store = [&](int rule, float kp, float ti, float td) {
        const size_t param_base =
            static_cast<size_t>((i * PID_TUNING_RULE_BATCH_RULE_COUNT + rule) * PID_TUNING_RULE_BATCH_PARAM_COUNT);
        const size_t diag_base = static_cast<size_t>(
            (i * PID_TUNING_RULE_BATCH_RULE_COUNT + rule) * PID_TUNING_RULE_BATCH_DIAGNOSTIC_COUNT);
        const float ki = kp / std::max(ti, kEps);
        const float kd = kp * td;
        out.pid[param_base + 0U] = valid ? kp : 0.0f;
        out.pid[param_base + 1U] = valid ? ki : 0.0f;
        out.pid[param_base + 2U] = valid ? kd : 0.0f;
        out.diagnostics[diag_base + 0U] = valid ? 1.0f : 0.0f;
        out.diagnostics[diag_base + 1U] = ratio;
        out.diagnostics[diag_base + 2U] = valid ? AbsF(kp) + tau * AbsF(ki) + AbsF(kd) / tau : 0.0f;
        out.diagnostics[diag_base + 3U] = lambda_ratio;
    };

    float kp = 1.2f * tau / (safe_gain * theta);
    store(0, kp, 2.0f * theta, 0.5f * theta);

    kp = (tau + 0.5f * theta) / (safe_gain * (lambda + 0.5f * theta));
    store(1, kp, tau + 0.5f * theta, tau * theta / std::max(2.0f * tau + theta, kEps));

    kp = (tau / (safe_gain * theta)) * (1.3333333333333333f + theta / (4.0f * tau));
    store(
        2, kp, theta * (32.0f + 6.0f * ratio) / std::max(13.0f + 8.0f * ratio, kEps),
        theta * 4.0f / std::max(11.0f + 2.0f * ratio, kEps));
}

void ComputeRange(const TuningCase& data, int64_t begin, int64_t end, TuningResult& out)
{
    for (int64_t i = begin; i < end; ++i) {
        ComputeOne(data, i, out);
    }
}

TuningResult MakeTuningResult(int64_t batch)
{
    TuningResult out;
    out.pid.assign(
        static_cast<size_t>(batch * PID_TUNING_RULE_BATCH_RULE_COUNT * PID_TUNING_RULE_BATCH_PARAM_COUNT), 0.0f);
    out.diagnostics.assign(
        static_cast<size_t>(batch * PID_TUNING_RULE_BATCH_RULE_COUNT * PID_TUNING_RULE_BATCH_DIAGNOSTIC_COUNT),
        0.0f);
    return out;
}

TuningResult CpuTuning(const TuningCase& data)
{
    TuningResult out = MakeTuningResult(data.batch);
    ComputeRange(data, 0, data.batch, out);
    return out;
}

double MeasureCpuMs(const TuningCase& data, int threads, int iters, const char* guard_label)
{
    TuningResult out = MakeTuningResult(data.batch);
    return pid_bench::MeasureCpuMs(
        data.batch, threads, iters, guard_label,
        [&](int64_t begin, int64_t end) { ComputeRange(data, begin, end, out); },
        [&](int i) { return out.pid[static_cast<size_t>(i) % out.pid.size()]; }, true);
}

template <typename Launch>
double MeasureKernel(aclrtStream stream, aclrtEvent start_event, aclrtEvent end_event, int iters, Launch&& launch)
{
    launch();
    CHECK_ACL(aclrtSynchronizeStream(stream));
    double kernel_sum = 0.0;
    for (int iter = 0; iter < iters; ++iter) {
        CHECK_ACL(aclrtRecordEvent(start_event, stream));
        launch();
        CHECK_ACL(aclrtRecordEvent(end_event, stream));
        CHECK_ACL(aclrtSynchronizeEvent(end_event));
        float elapsed = 0.0f;
        CHECK_ACL(aclrtEventElapsedTime(&elapsed, start_event, end_event));
        kernel_sum += static_cast<double>(elapsed);
    }
    return kernel_sum / static_cast<double>(iters);
}

struct TuningInputPointers {
    void* gain;
    void* tau;
    void* theta;
    void* lambda;
};

void CopyTuningInputs(const TuningCase& data, const TuningInputPointers& dst, size_t input_bytes, aclrtStream stream)
{
    pid_bench::CheckAcl(
        aclrtMemcpyAsync(dst.gain, input_bytes, data.gain.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
        "aclrtMemcpyAsync(d_gain, input_bytes, data.gain.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream)");
    pid_bench::CheckAcl(
        aclrtMemcpyAsync(dst.tau, input_bytes, data.tau.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
        "aclrtMemcpyAsync(d_tau, input_bytes, data.tau.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream)");
    pid_bench::CheckAcl(
        aclrtMemcpyAsync(dst.theta, input_bytes, data.theta.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
        "aclrtMemcpyAsync(d_theta, input_bytes, data.theta.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream)");
    pid_bench::CheckAcl(
        aclrtMemcpyAsync(dst.lambda, input_bytes, data.lambda.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream),
        "aclrtMemcpyAsync( d_lambda, input_bytes, data.lambda.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE, stream)");
}

NpuResult RunNpu(const TuningCase& data, int iters)
{
    NpuResult out;
    out.values = MakeTuningResult(data.batch);

    const size_t input_bytes = data.gain.size() * sizeof(float);
    const size_t pid_bytes = out.values.pid.size() * sizeof(float);
    const size_t diag_bytes = out.values.diagnostics.size() * sizeof(float);
    const uint64_t workspace_size = aclnnPidTuningRuleBatchGetWorkspaceSize(data.batch);
    pid_bench::StreamHandle stream_handle("aclrtCreateStream(&stream)");
    const auto stream = stream_handle.get();
    pid_bench::EventHandle start_handle("aclrtCreateEvent(&start_event)");
    pid_bench::EventHandle end_handle("aclrtCreateEvent(&end_event)");
    const auto start_event = start_handle.get();
    const auto end_event = end_handle.get();
    auto buffers = pid_bench::MakeTuningBuffers(input_bytes, pid_bytes, diag_bytes, workspace_size);
    CHECK_ACL(aclrtMemcpy(buffers.gain.get(), input_bytes, data.gain.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(buffers.tau.get(), input_bytes, data.tau.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(buffers.theta.get(), input_bytes, data.theta.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    CHECK_ACL(aclrtMemcpy(buffers.lambda.get(), input_bytes, data.lambda.data(), input_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    auto launch = [&]() {
        const int32_t ret = aclnnPidTuningRuleBatch(
            buffers.gain.get(), buffers.tau.get(), buffers.theta.get(), buffers.lambda.get(), buffers.pid.get(),
            buffers.diag.get(), data.batch, buffers.workspace.get(), workspace_size, stream);
        if (ret != ACL_SUCCESS) {
            throw std::runtime_error("aclnnPidTuningRuleBatch failed, ret=" + std::to_string(ret));
        }
    };

    out.kernel_ms = MeasureKernel(stream, start_event, end_event, iters, launch);

    const auto copy_inputs = [&]() {
        CopyTuningInputs(data, {buffers.gain.get(), buffers.tau.get(), buffers.theta.get(), buffers.lambda.get()}, input_bytes, stream);
    };
    out.e2e_ms = pid_bench::MeasureIterations(iters, [&](int) {
        copy_inputs();
        launch();
        CHECK_ACL(aclrtMemcpyAsync(out.values.pid.data(), pid_bytes, buffers.pid.get(), pid_bytes,
                                  ACL_MEMCPY_DEVICE_TO_HOST, stream));
        CHECK_ACL(aclrtMemcpyAsync(out.values.diagnostics.data(), diag_bytes, buffers.diag.get(), diag_bytes,
                                  ACL_MEMCPY_DEVICE_TO_HOST, stream));
        CHECK_ACL(aclrtSynchronizeStream(stream));
    });

    end_handle.Close("aclrtDestroyEvent(end_event)");
    start_handle.Close("aclrtDestroyEvent(start_event)");
    buffers.Close();
    stream_handle.Close("aclrtDestroyStream(stream)");
    return out;
}

ErrorStats Compare(const std::vector<float>& lhs, const std::vector<float>& rhs)
{
    ErrorStats stats;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const float abs_err = std::fabs(lhs[i] - rhs[i]);
        const float rel_err = abs_err / std::max(std::fabs(lhs[i]), 1.0e-6f);
        if (abs_err > stats.max_abs) {
            stats.max_abs = abs_err;
            stats.max_rel = rel_err;
            stats.max_index = i;
        }
    }
    return stats;
}

void RunCase(int64_t batch)
{
    const int cpu_iters = batch <= 4096 ? 200 : 50;
    const int npu_iters = batch <= 4096 ? 200 : 50;
    const TuningCase data = MakeCase(batch);
    const TuningResult cpu_ref = CpuTuning(data);
    const double cpu_single_ms = MeasureCpuMs(data, 1, cpu_iters, "cpu_single_guard");
    const double cpu_64_ms = MeasureCpuMs(data, 64, cpu_iters, "cpu_64_guard");
    const NpuResult npu = RunNpu(data, npu_iters);
    const ErrorStats pid_err = Compare(cpu_ref.pid, npu.values.pid);
    const ErrorStats diag_err = Compare(cpu_ref.diagnostics, npu.values.diagnostics);

    std::cout << "CASE B=" << batch << std::endl;
    std::cout << "cpu_single_ms=" << cpu_single_ms << std::endl;
    std::cout << "cpu_64_ms=" << cpu_64_ms << std::endl;
    std::cout << "npu_kernel_ms=" << npu.kernel_ms << std::endl;
    std::cout << "npu_e2e_ms=" << npu.e2e_ms << std::endl;
    std::cout << "speedup_e2e_vs_cpu64=" << (cpu_64_ms / npu.e2e_ms) << std::endl;
    std::cout << "pid_max_abs=" << pid_err.max_abs << " pid_max_rel=" << pid_err.max_rel
              << " pid_idx=" << pid_err.max_index << std::endl;
    std::cout << "diag_max_abs=" << diag_err.max_abs << " diag_max_rel=" << diag_err.max_rel
              << " diag_idx=" << diag_err.max_index << std::endl;
}

}  // namespace

int main(int argc, char** argv)
{
    const int32_t device_id = argc > 1 ? static_cast<int32_t>(std::strtol(argv[1], nullptr, 10)) : 0;
    pid_bench::AclRuntime acl;
    pid_bench::DeviceSelection device(device_id);
    if (argc > 2) {
        RunCase(std::strtoll(argv[2], nullptr, 10));
    } else {
        RunCase(4096);
        RunCase(65536);
        RunCase(262144);
        RunCase(1048576);
    }
    device.Close();
    acl.Finalize();
    return 0;
}
