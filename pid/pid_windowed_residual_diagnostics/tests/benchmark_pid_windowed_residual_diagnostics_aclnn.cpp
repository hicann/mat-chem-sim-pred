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

#include "../../common/pid_acl_bench_utils.h"
#include "../../common/pid_residual_bench_reference.h"
#include "pid_windowed_residual_diagnostics_host.h"

namespace {

struct CaseData {
    std::vector<float> actual;
    std::vector<float> predicted;
    int64_t batch = 0;
    int64_t sample_count = 0;
    int64_t window_size = 0;
    int64_t stride = 0;
    int64_t max_lag = 0;
    int64_t window_count = 0;
};

struct ResultData {
    std::vector<float> metrics;
    std::vector<float> autocorr;
};

struct ErrorStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
};

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

CaseData MakeCase(int64_t batch, int64_t sample_count, int64_t window_size, int64_t stride, int64_t max_lag)
{
    CaseData data;
    data.batch = batch;
    data.sample_count = sample_count;
    data.window_size = window_size;
    data.stride = stride;
    data.max_lag = max_lag;
    data.window_count = aclnnPidWindowedResidualDiagnosticsGetWindowCount(sample_count, window_size, stride);
    pid_bench::MakeResidualInputs(batch, sample_count, data.actual, data.predicted);
    return data;
}

void ComputeTask(const CaseData& data, int64_t task, ResultData& out)
{
    const int64_t b = task / data.window_count;
    const int64_t window = task - b * data.window_count;
    const size_t base = static_cast<size_t>(b * data.sample_count + window * data.stride);
    const size_t out_base = static_cast<size_t>(task * PID_WINDOWED_RESIDUAL_DIAGNOSTICS_METRIC_COUNT);
    const size_t autocorr_base = static_cast<size_t>(task * data.max_lag);
    const float sample_denominator = std::max(static_cast<float>(data.window_size) - 1.0f, 1.0f);
    pid_bench::ComputeResidualMetrics(
        {data.actual.data() + base, data.predicted.data() + base, data.window_size}, data.max_lag,
        sample_denominator, out.metrics.data() + out_base, out.autocorr.data() + autocorr_base);
}

ResultData CpuReference(const CaseData& data, int threads)
{
    const int64_t total_tasks = data.batch * data.window_count;
    ResultData out;
    out.metrics.assign(static_cast<size_t>(total_tasks * PID_WINDOWED_RESIDUAL_DIAGNOSTICS_METRIC_COUNT), 0.0f);
    out.autocorr.assign(static_cast<size_t>(total_tasks * data.max_lag), 0.0f);

    pid_bench::RunParallelTasks(total_tasks, threads, [&](int64_t task) { ComputeTask(data, task, out); });
    return out;
}

double MeasureCpuMs(const CaseData& data, int threads, int iters)
{
    volatile double guard = 0.0;
    const double elapsed = pid_bench::MeasureIterations(iters, [&](int i) {
        const auto out = CpuReference(data, threads);
        guard += out.metrics[static_cast<size_t>(i) % out.metrics.size()];
    });
    std::cout << "cpu_guard=" << guard << std::endl;
    return elapsed;
}

ErrorStats Compare(const std::vector<float>& lhs, const std::vector<float>& rhs)
{
    ErrorStats stats;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const float abs_err = std::fabs(lhs[i] - rhs[i]);
        const float rel_err = abs_err / std::max(std::fabs(rhs[i]), 1.0e-6f);
        stats.max_abs = std::max(stats.max_abs, abs_err);
        stats.max_rel = std::max(stats.max_rel, rel_err);
    }
    return stats;
}

ResultData RunNpu(
    const CaseData& data, int device_id, int iters, double& kernel_ms, double& resident_e2e_ms)
{
    const size_t input_bytes = data.actual.size() * sizeof(float);
    const size_t metrics_bytes =
        static_cast<size_t>(data.batch * data.window_count * PID_WINDOWED_RESIDUAL_DIAGNOSTICS_METRIC_COUNT) *
        sizeof(float);
    const size_t autocorr_bytes = static_cast<size_t>(data.batch * data.window_count * data.max_lag) * sizeof(float);

    const pid_bench::DeviceStream acl(device_id);
    const aclrtStream stream = acl.stream();
    const auto d_actual = pid_bench::AllocateDevice(input_bytes);
    const auto d_predicted = pid_bench::AllocateDevice(input_bytes);
    const auto d_metrics = pid_bench::AllocateDevice(metrics_bytes);
    const auto d_autocorr = pid_bench::AllocateDevice(autocorr_bytes);
    const uint64_t workspace_size = aclnnPidWindowedResidualDiagnosticsGetWorkspaceSize(
        data.batch, data.sample_count, data.window_size, data.stride, data.max_lag);
    const auto workspace = pid_bench::AllocateDevice(workspace_size);

    pid_bench::CopyToDevice(d_actual.get(), data.actual);
    pid_bench::CopyToDevice(d_predicted.get(), data.predicted);

    const auto run_once = [&]() {
        CHECK_ACL(static_cast<aclError>(aclnnPidWindowedResidualDiagnostics(
            d_actual.get(), d_predicted.get(), d_metrics.get(), d_autocorr.get(), data.batch, data.sample_count, data.window_size, data.stride,
            data.max_lag, workspace.get(), workspace_size, stream)));
        CHECK_ACL(aclrtSynchronizeStream(stream));
    };
    run_once();
    const double measured_kernel_ms = pid_bench::MeasureEachIteration(iters, [&](int) { run_once(); });

    ResultData out;
    out.metrics.assign(metrics_bytes / sizeof(float), 0.0f);
    out.autocorr.assign(autocorr_bytes / sizeof(float), 0.0f);
    const double measured_e2e_ms = pid_bench::MeasureEachIteration(iters, [&](int) {
        run_once();
        pid_bench::CopyFromDevice(out.metrics, d_metrics.get());
        pid_bench::CopyFromDevice(out.autocorr, d_autocorr.get());
    });
    kernel_ms = measured_kernel_ms;
    resident_e2e_ms = measured_e2e_ms;
    return out;
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        const int device_id = argc > 1 ? std::atoi(argv[1]) : 0;
        const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 128;
        const int64_t sample_count = argc > 3 ? std::atoll(argv[3]) : 4096;
        const int64_t window_size = argc > 4 ? std::atoll(argv[4]) : 512;
        const int64_t stride = argc > 5 ? std::atoll(argv[5]) : 256;
        const int64_t max_lag = argc > 6 ? std::atoll(argv[6]) : 32;
        const int iters = argc > 7 ? std::atoi(argv[7]) : 5;
        const int cpu_threads = argc > 8 ? std::atoi(argv[8]) : 64;

        pid_bench::AclRuntime acl;
        const CaseData data = MakeCase(batch, sample_count, window_size, stride, max_lag);
        const ResultData cpu = CpuReference(data, cpu_threads);
        const double cpu_ms = MeasureCpuMs(data, cpu_threads, std::max(1, std::min(3, iters)));

        double kernel_ms = 0.0;
        double resident_e2e_ms = 0.0;
        const ResultData npu = RunNpu(data, device_id, iters, kernel_ms, resident_e2e_ms);
        const ErrorStats metric_err = Compare(npu.metrics, cpu.metrics);
        const ErrorStats autocorr_err = Compare(npu.autocorr, cpu.autocorr);
        acl.Finalize();

        std::cout << "B=" << batch << " N=" << sample_count << " windows=" << data.window_count
                  << " window=" << window_size << " stride=" << stride << " lag=" << max_lag
                  << " cpu_" << cpu_threads << "T_ms=" << cpu_ms << " npu_kernel_ms=" << kernel_ms
                  << " npu_resident_e2e_ms=" << resident_e2e_ms << " kernel_speedup=" << (cpu_ms / kernel_ms)
                  << " resident_e2e_speedup=" << (cpu_ms / resident_e2e_ms) << " metric_max_abs=" << metric_err.max_abs
                  << " metric_max_rel=" << metric_err.max_rel << " autocorr_max_abs=" << autocorr_err.max_abs
                  << " autocorr_max_rel=" << autocorr_err.max_rel << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "FAILED: " << ex.what() << std::endl;
        return 1;
    }
    return 0;
}
