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
#include "pid_residual_diagnostics_host.h"

namespace {

struct DiagnosticCase {
    std::vector<float> actual;
    std::vector<float> predicted;
    int64_t batch = 0;
    int64_t sample_count = 0;
    int64_t max_lag = 0;
};

struct DiagnosticResult {
    std::vector<float> metrics;
    std::vector<float> autocorr;
};

struct NpuResult {
    DiagnosticResult values;
    double kernel_ms = 0.0;
    double e2e_ms = 0.0;
};

struct ErrorStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    size_t max_index = 0U;
    float lhs = 0.0f;
    float rhs = 0.0f;
};

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

DiagnosticCase MakeCase(int64_t batch, int64_t sample_count, int64_t max_lag)
{
    DiagnosticCase data;
    data.batch = batch;
    data.sample_count = sample_count;
    data.max_lag = max_lag;
    pid_bench::MakeResidualInputs(batch, sample_count, data.actual, data.predicted);
    return data;
}

void ComputeOne(const DiagnosticCase& data, int64_t b, DiagnosticResult& out)
{
    const size_t base = static_cast<size_t>(b * data.sample_count);
    const size_t out_base = static_cast<size_t>(b * PID_RESIDUAL_DIAGNOSTICS_METRIC_COUNT);
    const size_t autocorr_base = static_cast<size_t>(b * data.max_lag);
    pid_bench::ComputeResidualMetrics(
        {data.actual.data() + base, data.predicted.data() + base, data.sample_count},
        data.max_lag, static_cast<float>(data.sample_count - 1), out.metrics.data() + out_base,
        out.autocorr.data() + autocorr_base);
}

void ComputeRange(const DiagnosticCase& data, int64_t begin, int64_t end, DiagnosticResult& out)
{
    for (int64_t b = begin; b < end; ++b) {
        ComputeOne(data, b, out);
    }
}

DiagnosticResult CpuDiagnostics(const DiagnosticCase& data)
{
    DiagnosticResult out;
    out.metrics.assign(static_cast<size_t>(data.batch * PID_RESIDUAL_DIAGNOSTICS_METRIC_COUNT), 0.0f);
    out.autocorr.assign(static_cast<size_t>(data.batch * data.max_lag), 0.0f);
    ComputeRange(data, 0, data.batch, out);
    return out;
}

double MeasureCpuMs(const DiagnosticCase& data, int threads, int iters, const char* guard_label)
{
    DiagnosticResult out;
    out.metrics.assign(static_cast<size_t>(data.batch * PID_RESIDUAL_DIAGNOSTICS_METRIC_COUNT), 0.0f);
    out.autocorr.assign(static_cast<size_t>(data.batch * data.max_lag), 0.0f);
    return pid_bench::MeasureCpuMs(
        data.batch, threads, iters, guard_label,
        [&](int64_t begin, int64_t end) { ComputeRange(data, begin, end, out); },
        [&](int i) { return out.metrics[static_cast<size_t>(i) % out.metrics.size()]; });
}

NpuResult RunNpu(const DiagnosticCase& data, int device_id, int iters, int warmup)
{
    NpuResult result;
    result.values.metrics.assign(static_cast<size_t>(data.batch * PID_RESIDUAL_DIAGNOSTICS_METRIC_COUNT), 0.0f);
    result.values.autocorr.assign(static_cast<size_t>(data.batch * data.max_lag), 0.0f);
    const pid_bench::AclSession acl(device_id);
    const aclrtStream stream = acl.stream();
    const auto d_actual = pid_bench::AllocateDevice(data.actual.size() * sizeof(float));
    const auto d_predicted = pid_bench::AllocateDevice(data.predicted.size() * sizeof(float));
    const auto d_metrics = pid_bench::AllocateDevice(result.values.metrics.size() * sizeof(float));
    const auto d_autocorr = pid_bench::AllocateDevice(result.values.autocorr.size() * sizeof(float));
    const uint64_t workspace_size =
        aclnnPidResidualDiagnosticsGetWorkspaceSize(data.batch, data.sample_count, data.max_lag);
    const auto workspace = pid_bench::AllocateDevice(workspace_size);

    auto copy_inputs = [&]() {
        pid_bench::CopyToDevice(d_actual.get(), data.actual);
        pid_bench::CopyToDevice(d_predicted.get(), data.predicted);
    };
    auto run_once = [&]() {
        const int32_t ret = aclnnPidResidualDiagnostics(
            d_actual.get(), d_predicted.get(), d_metrics.get(), d_autocorr.get(), data.batch, data.sample_count, data.max_lag, workspace.get(),
            workspace_size, stream);
        CHECK_ACL(static_cast<aclError>(ret));
        CHECK_ACL(aclrtSynchronizeStream(stream));
    };
    const auto copy_outputs = [&]() {
        pid_bench::CopyFromDevice(result.values.metrics, d_metrics.get());
        pid_bench::CopyFromDevice(result.values.autocorr, d_autocorr.get());
    };
    const auto timing = pid_bench::MeasureNpuWithTransfers(iters, warmup, run_once, copy_inputs, copy_outputs);
    result.kernel_ms = timing.kernel_ms;
    result.e2e_ms = timing.e2e_ms;
    return result;
}

ErrorStats ComputeErrorStats(const std::vector<float>& lhs, const std::vector<float>& rhs)
{
    ErrorStats stats;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const float abs_err = std::fabs(lhs[i] - rhs[i]);
        const float rel_err = abs_err / std::max(std::fabs(lhs[i]), 1.0f);
        if (abs_err > stats.max_abs) {
            stats.max_abs = abs_err;
            stats.max_rel = rel_err;
            stats.max_index = i;
            stats.lhs = lhs[i];
            stats.rhs = rhs[i];
        }
    }
    return stats;
}

void PrintMetrics(double cpu_single_ms, const NpuResult& npu, const ErrorStats& metric_err, const ErrorStats& autocorr_err, int64_t max_lag)
{
    std::cout << "speedup_npu_kernel_vs_cpu_single=" << (cpu_single_ms / npu.kernel_ms) << std::endl;
    std::cout << "max_metric_abs_err=" << metric_err.max_abs << std::endl;
    std::cout << "max_metric_rel_err=" << metric_err.max_rel << std::endl;
    std::cout << "max_metric_err_metric_index="
              << (metric_err.max_index % PID_RESIDUAL_DIAGNOSTICS_METRIC_COUNT) << std::endl;
    std::cout << "max_metric_err_cpu=" << metric_err.lhs << std::endl;
    std::cout << "max_metric_err_npu=" << metric_err.rhs << std::endl;
    std::cout << "max_autocorr_abs_err=" << autocorr_err.max_abs << std::endl;
    std::cout << "max_autocorr_rel_err=" << autocorr_err.max_rel << std::endl;
    std::cout << "max_autocorr_err_lag_index=" << (autocorr_err.max_index % static_cast<size_t>(max_lag))
              << std::endl;
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <device_id> [batch=256] [sample_count=2048] [max_lag=32] [iters=10] [warmup=2]"
                     " [cpu_threads=hardware]"
                  << std::endl;
        return 1;
    }
    const int device_id = std::atoi(argv[1]);
    const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 256;
    const int64_t sample_count = argc > 3 ? std::atoll(argv[3]) : 2048;
    const int64_t max_lag = argc > 4 ? std::atoll(argv[4]) : 32;
    const int iters = argc > 5 ? std::atoi(argv[5]) : 10;
    const int warmup = argc > 6 ? std::atoi(argv[6]) : 2;
    const int cpu_threads = pid_bench::ResolveThreadCount(argc > 7 ? std::atoi(argv[7]) : 0);
    if (batch <= 0 || sample_count <= 1 || max_lag <= 0 || max_lag >= sample_count || iters <= 0 || warmup < 0) {
        std::cerr << "invalid benchmark arguments" << std::endl;
        return 1;
    }

    try {
        const DiagnosticCase data = MakeCase(batch, sample_count, max_lag);
        const DiagnosticResult cpu = CpuDiagnostics(data);
        const double cpu_single_ms =
            MeasureCpuMs(data, 1, std::max(1, std::min(3, iters)), "cpu_single_guard");
        const double cpu_parallel_ms = MeasureCpuMs(data, cpu_threads, iters, "cpu_parallel_guard");
        const NpuResult npu = RunNpu(data, device_id, iters, warmup);
        const ErrorStats metric_err = ComputeErrorStats(cpu.metrics, npu.values.metrics);
        const ErrorStats autocorr_err = ComputeErrorStats(cpu.autocorr, npu.values.autocorr);

        std::cout << "op=PidResidualDiagnostics batch=" << batch << " sample_count=" << sample_count
                  << " max_lag=" << max_lag << " iters=" << iters << " warmup=" << warmup << std::endl;
        pid_bench::PrintCpuNpuTimings({cpu_threads, cpu_single_ms, cpu_parallel_ms, npu.kernel_ms, npu.e2e_ms});
        PrintMetrics(cpu_single_ms, npu, metric_err, autocorr_err, max_lag);
        return (metric_err.max_abs < 2.0e-2f && autocorr_err.max_abs < 2.0e-4f) ? 0 : 2;
    } catch (const std::exception& ex) {
        std::cerr << "benchmark failed: " << ex.what() << std::endl;
        return 1;
    }
}
