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
#include "pid_control_performance_metrics_host.h"

namespace {

struct PerformanceCase {
    std::vector<float> pv;
    std::vector<float> sp;
    std::vector<float> lsl;
    std::vector<float> usl;
    std::vector<float> mv_variance;
    int64_t batch = 0;
    int64_t sample_count = 0;
    float sample_interval = 1.0f;
    float settle_band = 0.1f;
};

using NpuResult = pid_bench::MetricBenchmarkResult;

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

PerformanceCase MakeCase(int64_t batch, int64_t sample_count)
{
    PerformanceCase data;
    data.batch = batch;
    data.sample_count = sample_count;
    data.sample_interval = 1.0f;
    data.settle_band = 0.1f;
    data.pv.assign(static_cast<size_t>(batch * sample_count), 0.0f);
    data.sp.assign(static_cast<size_t>(batch * sample_count), 50.0f);
    data.lsl.assign(static_cast<size_t>(batch), 47.0f);
    data.usl.assign(static_cast<size_t>(batch), 53.0f);
    data.mv_variance.assign(static_cast<size_t>(batch), 0.08f);
    for (int64_t b = 0; b < batch; ++b) {
        const float drift = -0.25f + 0.5f * static_cast<float>(b) / static_cast<float>(std::max<int64_t>(1, batch - 1));
        for (int64_t i = 0; i < sample_count; ++i) {
            const float phase = static_cast<float>((i * 17 + b * 13) % 2048) / 2048.0f;
            const float target = 50.0f + 0.35f * std::sin(phase * 6.283185307179586f);
            const float oscillation = 0.6f * std::sin(phase * 12.566370614359172f + static_cast<float>(b) * 0.013f);
            const float ripple = 0.08f * std::cos(phase * 50.26548245743669f + static_cast<float>(b) * 0.031f);
            const size_t offset = static_cast<size_t>(b * sample_count + i);
            data.sp[offset] = target;
            data.pv[offset] = target + drift + oscillation + ripple;
        }
    }
    if (batch > 0 && sample_count > 1) {
        data.pv[0] = 53.8f;
        data.pv[1] = 46.2f;
        data.pv[data.pv.size() - 1U] = 54.0f;
    }
    return data;
}

void StoreMetrics(
    const PerformanceCase& data, int64_t b, double mean, double var_population, double var_sample, double out_count,
    double abs_error_sum, double ise, double itae, double max_abs_error, double max_positive, double max_negative,
    double last_unsettled_time, std::vector<float>& metrics)
{
    constexpr double kEps = 1.0e-6;
    const double n = static_cast<double>(data.sample_count);
    const double lower = data.lsl[static_cast<size_t>(b)];
    const double upper = data.usl[static_cast<size_t>(b)];
    const double width = std::max(upper - lower, kEps);
    const double std_population = std::sqrt(std::max(0.0, var_population));
    const double std_sample = std::sqrt(std::max(0.0, var_sample));
    const double denom_sample = 3.0 * std::max(std_sample, kEps);
    const double denom_population = 3.0 * std::max(std_population, kEps);
    const double cpu = (upper - mean) / denom_sample;
    const double cpl = (mean - lower) / denom_sample;
    const double ppu = (upper - mean) / denom_population;
    const double ppl = (mean - lower) / denom_population;
    const double harris =
        std::min(1.0, std::max(0.0, static_cast<double>(data.mv_variance[static_cast<size_t>(b)]) /
                                      std::max(var_population, kEps)));
    const size_t last = static_cast<size_t>(b * data.sample_count + data.sample_count - 1);
    const double final_error = std::fabs(static_cast<double>(data.sp[last]) - data.pv[last]);
    const size_t out = static_cast<size_t>(b * PID_CONTROL_PERFORMANCE_METRIC_COUNT);
    metrics[out + 0U] = static_cast<float>(mean);
    metrics[out + 1U] = static_cast<float>(std_sample);
    metrics[out + 2U] = static_cast<float>(std_population);
    metrics[out + 3U] = static_cast<float>(width / (2.0 * denom_sample));
    metrics[out + 4U] = static_cast<float>(std::min(cpu, cpl));
    metrics[out + 5U] = static_cast<float>(width / (2.0 * denom_population));
    metrics[out + 6U] = static_cast<float>(std::min(ppu, ppl));
    metrics[out + 7U] = static_cast<float>(harris);
    metrics[out + 8U] = static_cast<float>(abs_error_sum * data.sample_interval);
    metrics[out + 9U] = static_cast<float>(ise);
    metrics[out + 10U] = static_cast<float>(itae);
    metrics[out + 11U] = static_cast<float>(abs_error_sum / n);
    metrics[out + 12U] = static_cast<float>(std::sqrt(ise / std::max(n * data.sample_interval, kEps)));
    metrics[out + 13U] = static_cast<float>(max_abs_error);
    metrics[out + 14U] = static_cast<float>(out_count / n);
    metrics[out + 15U] = static_cast<float>(out_count);
    // CWE-369 fix: Report zero normalized excursions when the specification width is zero.
    if (width == 0.0) {
        metrics[out + 16U] = 0.0f;
        metrics[out + 17U] = 0.0f;
    } else {
        metrics[out + 16U] = static_cast<float>(std::max(max_positive, 0.0) / width);
        metrics[out + 17U] = static_cast<float>(std::max(max_negative, 0.0) / width);
    }
    metrics[out + 18U] = static_cast<float>(last_unsettled_time);
    metrics[out + 19U] = static_cast<float>(final_error);
}

void ComputeRange(const PerformanceCase& data, int64_t begin, int64_t end, std::vector<float>& metrics)
{
    for (int64_t b = begin; b < end; ++b) {
        double mean = 0.0;
        double m2 = 0.0;
        double count = 0.0;
        double out_count = 0.0;
        double abs_error_sum = 0.0;
        double ise = 0.0;
        double itae = 0.0;
        double max_abs_error = 0.0;
        double max_positive = 0.0;
        double max_negative = 0.0;
        double last_unsettled_time = 0.0;
        for (int64_t i = 0; i < data.sample_count; ++i) {
            const size_t offset = static_cast<size_t>(b * data.sample_count + i);
            const double pv = data.pv[offset];
            const double sp = data.sp[offset];
            count += 1.0;
            const double delta = pv - mean;
            mean += delta / count;
            m2 += delta * (pv - mean);
            const double error = sp - pv;
            const double abs_error = std::fabs(error);
            const double time_value = static_cast<double>(i) * data.sample_interval;
            abs_error_sum += abs_error;
            ise += error * error * data.sample_interval;
            itae += time_value * abs_error * data.sample_interval;
            max_abs_error = std::max(max_abs_error, abs_error);
            max_positive = std::max(max_positive, pv - sp);
            max_negative = std::max(max_negative, sp - pv);
            if (abs_error > data.settle_band) {
                last_unsettled_time = time_value + data.sample_interval;
            }
            if (pv < data.lsl[static_cast<size_t>(b)] || pv > data.usl[static_cast<size_t>(b)]) {
                out_count += 1.0;
            }
        }
        const double var_population = std::max(0.0, m2 / std::max(count, 1.0));
        const double var_sample = m2 / std::max(count - 1.0, 1.0);
        StoreMetrics(
            data, b, mean, var_population, var_sample, out_count, abs_error_sum, ise, itae, max_abs_error, max_positive,
            max_negative, last_unsettled_time, metrics);
    }
}

std::vector<float> CpuMetrics(const PerformanceCase& data)
{
    std::vector<float> metrics(static_cast<size_t>(data.batch * PID_CONTROL_PERFORMANCE_METRIC_COUNT), 0.0f);
    ComputeRange(data, 0, data.batch, metrics);
    return metrics;
}

double MeasureCpuMs(const PerformanceCase& data, int threads, int iters, const char* guard_label)
{
    std::vector<float> metrics(static_cast<size_t>(data.batch * PID_CONTROL_PERFORMANCE_METRIC_COUNT), 0.0f);
    return pid_bench::MeasureCpuMs(
        data.batch, threads, iters, guard_label,
        [&](int64_t begin, int64_t end) { ComputeRange(data, begin, end, metrics); },
        [&](int i) { return metrics[static_cast<size_t>(i) % metrics.size()]; });
}

NpuResult RunNpu(const PerformanceCase& data, int device_id, int iters, int warmup)
{
    std::vector<float> metrics(static_cast<size_t>(data.batch * PID_CONTROL_PERFORMANCE_METRIC_COUNT), 0.0f);

    const pid_bench::AclSession acl(device_id);
    const aclrtStream stream = acl.stream();
    const auto d_pv = pid_bench::AllocateDevice(data.pv.size() * sizeof(float));
    const auto d_sp = pid_bench::AllocateDevice(data.sp.size() * sizeof(float));
    const auto d_lsl = pid_bench::AllocateDevice(data.lsl.size() * sizeof(float));
    const auto d_usl = pid_bench::AllocateDevice(data.usl.size() * sizeof(float));
    const auto d_mv_variance = pid_bench::AllocateDevice(data.mv_variance.size() * sizeof(float));
    const auto d_metrics = pid_bench::AllocateDevice(metrics.size() * sizeof(float));
    const uint64_t workspace_size =
        aclnnPidControlPerformanceMetricsGetWorkspaceSize(data.batch, data.sample_count);
    const auto workspace = pid_bench::AllocateDevice(workspace_size);

    auto copy_inputs = [&]() {
        pid_bench::CopyToDevice(d_pv.get(), data.pv);
        pid_bench::CopyToDevice(d_sp.get(), data.sp);
        pid_bench::CopyToDevice(d_lsl.get(), data.lsl);
        pid_bench::CopyToDevice(d_usl.get(), data.usl);
        pid_bench::CopyToDevice(d_mv_variance.get(), data.mv_variance);
    };
    auto run_once = [&]() {
        const int32_t ret = aclnnPidControlPerformanceMetrics(
            d_pv.get(), d_sp.get(), d_lsl.get(), d_usl.get(), d_mv_variance.get(), d_metrics.get(), data.batch, data.sample_count, data.sample_interval,
            data.settle_band, workspace.get(), workspace_size, stream);
        CHECK_ACL(static_cast<aclError>(ret));
        CHECK_ACL(aclrtSynchronizeStream(stream));
    };
    return pid_bench::BenchmarkMetricOutput(iters, warmup, run_once, copy_inputs, std::move(metrics), d_metrics.get());
}

void PrintMetrics(double cpu_single_ms, const NpuResult& npu, const pid_bench::ErrorStats& err)
{
    std::cout << "speedup_npu_kernel_vs_cpu_single=" << (cpu_single_ms / npu.kernel_ms) << std::endl;
    std::cout << "max_abs_err=" << err.max_abs << std::endl;
    std::cout << "max_abs_err_metric_index=" << (err.max_abs_index % PID_CONTROL_PERFORMANCE_METRIC_COUNT)
              << std::endl;
    std::cout << "max_abs_err_loop_index=" << (err.max_abs_index / PID_CONTROL_PERFORMANCE_METRIC_COUNT)
              << std::endl;
    std::cout << "max_abs_err_cpu=" << err.max_abs_lhs << std::endl;
    std::cout << "max_abs_err_npu=" << err.max_abs_rhs << std::endl;
    std::cout << "max_rel_err=" << err.max_rel << std::endl;
    std::cout << "max_rel_err_metric_index=" << (err.max_rel_index % PID_CONTROL_PERFORMANCE_METRIC_COUNT)
              << std::endl;
    std::cout << "max_rel_err_loop_index=" << (err.max_rel_index / PID_CONTROL_PERFORMANCE_METRIC_COUNT)
              << std::endl;
    std::cout << "max_rel_err_cpu=" << err.max_rel_lhs << std::endl;
    std::cout << "max_rel_err_npu=" << err.max_rel_rhs << std::endl;
    std::cout << "metric_order=mean_pv,std_pv_sample,std_pv_population,cp,cpk,pp,ppk,harris_index,iae,ise,"
                 "itae,mae,rmse,max_abs_error,out_ratio,out_count,overshoot,undershoot,settling_time,"
                 "final_abs_error"
              << std::endl;
}

}  // namespace

int main(int argc, char** argv)
{
    return pid_bench::RunMetricBenchmark(argc, argv, [](const pid_bench::MetricBenchmarkArgs& args) {
        const PerformanceCase data = MakeCase(args.batch, args.sample_count);
        const std::vector<float> cpu = CpuMetrics(data);
        const double cpu_single_ms =
            MeasureCpuMs(data, 1, std::max(1, std::min(3, args.iters)), "cpu_single_guard");
        const double cpu_parallel_ms = MeasureCpuMs(data, args.cpu_threads, args.iters, "cpu_parallel_guard");
        const NpuResult npu = RunNpu(data, args.device_id, args.iters, args.warmup);
        const auto err = pid_bench::ComputeErrorStats(cpu, npu.metrics);

        std::cout << "op=PidControlPerformanceMetrics batch=" << args.batch << " sample_count=" << args.sample_count
                  << " iters=" << args.iters << " warmup=" << args.warmup << std::endl;
        pid_bench::PrintCpuNpuTimings({args.cpu_threads, cpu_single_ms, cpu_parallel_ms, npu.kernel_ms, npu.e2e_ms});
        PrintMetrics(cpu_single_ms, npu, err);
        return (err.max_abs < 1.0e-1f || err.max_rel < 1.0e-4f) ? 0 : 2;
    });
}
