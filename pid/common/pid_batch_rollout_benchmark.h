/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_BATCH_ROLLOUT_BENCHMARK_H_
#define PID_BATCH_ROLLOUT_BENCHMARK_H_

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <thread>

#include "pid_batch_rollout_acl_test.h"

namespace pid_rollout {

template <Plant plant>
void SetPlantCoefficients(ClosedLoopCase& data, int64_t i)
{
    const auto idx = static_cast<size_t>(i);
    const float tau = 8.0f + 0.2f * static_cast<float>(i % 160);
    const float gain = 0.6f + 0.01f * static_cast<float>(i % 120);
    const float pole = std::exp(-data.sample_interval / tau);
    if constexpr (plant == Plant::Sopdt) {
        const float tau2 = 3.0f + 0.1f * static_cast<float>(i % 90);
        const float pole2 = std::exp(-data.sample_interval / tau2);
        data.a1[idx] = pole + pole2;
        data.a2[idx] = -pole * pole2;
        data.b[idx] = gain * (1.0f - pole) * (1.0f - pole2);
    } else {
        if constexpr (plant == Plant::Fopdt) {
            data.a1[idx] = pole;
        }
        data.b[idx] = gain * (1.0f - pole);
    }
}

template <Plant plant>
ClosedLoopCase MakeCase(int64_t batch, int64_t candidates, int64_t sim_steps)
{
    ClosedLoopCase data;
    data.batch = batch;
    data.candidates = candidates;
    data.sim_steps = sim_steps;
    const auto size = static_cast<size_t>(batch);
    if constexpr (plant != Plant::Ipdt) {
        data.a1.resize(size);
    }
    if constexpr (plant == Plant::Sopdt) {
        data.a2.resize(size);
    }
    data.b.resize(size);
    data.delay.resize(size);
    data.y0.resize(size);
    data.sp.assign(size, 1.0f);
    data.kp.resize(static_cast<size_t>(candidates));
    data.ki.resize(static_cast<size_t>(candidates));
    data.kd.resize(static_cast<size_t>(candidates));

    for (int64_t i = 0; i < batch; ++i) {
        SetPlantCoefficients<plant>(data, i);
        data.delay[static_cast<size_t>(i)] = static_cast<int32_t>(1 + (i % 16));
        data.y0[static_cast<size_t>(i)] = -0.1f + 0.002f * static_cast<float>(i % 100);
    }
    for (int64_t c = 0; c < candidates; ++c) {
        const float ratio = static_cast<float>(c) / static_cast<float>(std::max<int64_t>(1, candidates - 1));
        data.kp[static_cast<size_t>(c)] = 0.05f + 2.95f * ratio;
        data.ki[static_cast<size_t>(c)] = 0.35f * ratio;
        data.kd[static_cast<size_t>(c)] = 0.25f * ratio;
    }
    return data;
}

struct PlantLoop {
    float a1 = 0.0f;
    float a2 = 0.0f;
    float b = 0.0f;
    int delay_len = 1;
    float initial_y = 0.0f;
    float target = 0.0f;
};

template <Plant plant>
PlantLoop GetPlantLoop(const ClosedLoopCase& data, size_t index)
{
    PlantLoop loop;
    if constexpr (plant != Plant::Ipdt) {
        loop.a1 = data.a1[index];
    }
    if constexpr (plant == Plant::Sopdt) {
        loop.a2 = data.a2[index];
    }
    loop.b = data.b[index];
    loop.delay_len = std::max(1, std::min(32, data.delay[index] + 1));
    loop.initial_y = data.y0[index];
    loop.target = data.sp[index];
    return loop;
}

struct CandidateResult {
    float score = 3.402823466e30f;
    float kp = 0.0f;
    float ki = 0.0f;
    float kd = 0.0f;
    float iae = 0.0f;
    float ise = 0.0f;
    float overshoot = 0.0f;
    float settling = 0.0f;
};

template <Plant plant>
void AdvancePlant(const PlantLoop& loop, float delayed_control, float& y, float& y_prev)
{
    if constexpr (plant == Plant::Fopdt) {
        y = loop.a1 * y + loop.b * delayed_control;
    } else if constexpr (plant == Plant::Ipdt) {
        y = y + loop.b * delayed_control;
    } else {
        const float y_new = loop.a1 * y + loop.a2 * y_prev + loop.b * delayed_control;
        y_prev = y;
        y = y_new;
    }
}

template <Plant plant>
CandidateResult SimulateCandidate(const ClosedLoopCase& data, const PlantLoop& loop, size_t candidate)
{
    const float kp = data.kp[candidate];
    const float ki = data.ki[candidate];
    const float kd = data.kd[candidate];
    float u_hist[32] = {0.0f};
    float y = loop.initial_y;
    float y_prev = loop.initial_y;
    float integral = 0.0f;
    float prev_error = loop.target - y;
    float iae = 0.0f;
    float ise = 0.0f;
    float max_overshoot = 0.0f;
    float settling_time = 0.0f;
    float control_energy = 0.0f;
    float time_value = 0.0f;
    for (int64_t step = 0; step < data.sim_steps; ++step) {
        const float error = loop.target - y;
        integral += error * data.sample_interval;
        const float derivative = (error - prev_error) / data.sample_interval;
        float control = kp * error + ki * integral + kd * derivative;
        control = std::min(std::max(control, -10.0f), 10.0f);
        const float delayed_control = u_hist[0];
        for (int h = 0; h + 1 < loop.delay_len; ++h) {
            u_hist[h] = u_hist[h + 1];
        }
        u_hist[loop.delay_len - 1] = control;
        AdvancePlant<plant>(loop, delayed_control, y, y_prev);
        const float response_error = loop.target - y;
        const float abs_error = std::fabs(response_error);
        iae += abs_error * data.sample_interval;
        ise += response_error * response_error * data.sample_interval;
        max_overshoot = std::max(max_overshoot, y - loop.target);
        control_energy += control * control * data.sample_interval;
        if (abs_error > data.settle_band) {
            settling_time = time_value + data.sample_interval;
        }
        prev_error = error;
        time_value += data.sample_interval;
    }
    const float overshoot = std::max(max_overshoot, 0.0f);
    const float score = iae + data.overshoot_weight * overshoot + data.settling_weight * settling_time +
                        data.control_weight * control_energy;
    return {score, kp, ki, kd, iae, ise, overshoot, settling_time};
}

inline void StoreBest(RolloutOutput& output, int64_t loop, const CandidateResult& best, int32_t idx)
{
    const auto out = static_cast<size_t>(loop * kResultCount);
    output.best_result[out + 0U] = best.score;
    output.best_result[out + 1U] = best.kp;
    output.best_result[out + 2U] = best.ki;
    output.best_result[out + 3U] = best.kd;
    output.best_result[out + 4U] = best.iae;
    output.best_result[out + 5U] = best.ise;
    output.best_result[out + 6U] = best.overshoot;
    output.best_result[out + 7U] = best.settling;
    output.best_idx[static_cast<size_t>(loop)] = idx;
}

template <Plant plant>
void ComputeRange(const ClosedLoopCase& data, int64_t begin, int64_t end, RolloutOutput& output)
{
    for (int64_t loop = begin; loop < end; ++loop) {
        const auto process = GetPlantLoop<plant>(data, static_cast<size_t>(loop));
        CandidateResult best;
        int32_t best_idx = 0;
        for (int64_t candidate = 0; candidate < data.candidates; ++candidate) {
            const auto result = SimulateCandidate<plant>(data, process, static_cast<size_t>(candidate));
            if (result.score < best.score) {
                best = result;
                best_idx = static_cast<int32_t>(candidate);
            }
        }
        StoreBest(output, loop, best, best_idx);
    }
}

template <Plant plant>
void CpuScore(const ClosedLoopCase& data, int threads, RolloutOutput& output)
{
    const int worker_count = static_cast<int>(std::min<int64_t>(std::max(1, threads), data.batch));
    if (worker_count <= 1) {
        ComputeRange<plant>(data, 0, data.batch, output);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(worker_count));
    for (int worker = 0; worker < worker_count; ++worker) {
        const int64_t begin = data.batch * worker / worker_count;
        const int64_t end = data.batch * (worker + 1) / worker_count;
        workers.emplace_back([&, begin, end]() { ComputeRange<plant>(data, begin, end, output); });
    }
    for (auto& worker : workers) {
        worker.join();
    }
}

template <Plant plant>
double MeasureCpuMs(const ClosedLoopCase& data, int threads, int iters, const char* guard_label)
{
    RolloutOutput output(data.batch);
    const auto compute = [&](int64_t begin, int64_t end) { ComputeRange<plant>(data, begin, end, output); };
    const auto read_guard = [&](int i) { return output.best_result[static_cast<size_t>(i) % output.best_result.size()]; };
    return pid_bench::MeasureCpuMs(data.batch, threads, iters, guard_label, compute, read_guard);
}

template <Plant plant, typename Launch>
pid_bench::SectionTimings RunNpu(const ClosedLoopCase& data, int device_id, int iters, int warmup,
                                WorkspaceFn get_workspace, Launch launch, RolloutOutput& output)
{
    pid_bench::AclSession acl(device_id);
    const DeviceRollout device(data, output, get_workspace);
    const auto copy_inputs = [&]() { device.CopyInputs(data); };
    const auto launch_once = [&]() { device.Run<plant>(data, acl.stream(), launch); };
    const auto copy_outputs = [&]() { device.CopyOutputs(output); };
    return pid_bench::MeasureNpuSections(acl.stream(), iters, warmup, copy_inputs, launch_once, copy_outputs);
}

inline pid_bench::ErrorStats ComputeQualityErrorStats(const std::vector<float>& lhs, const std::vector<float>& rhs)
{
    pid_bench::ErrorStats stats;
    constexpr size_t kQualityIndices[] = {0, 4, 5, 6, 7};
    const size_t loop_count = lhs.size() / kResultCount;
    for (size_t loop = 0; loop < loop_count; ++loop) {
        const size_t base = loop * kResultCount;
        for (size_t index : kQualityIndices) {
            const size_t offset = base + index;
            stats.Observe(offset, lhs[offset], rhs[offset]);
        }
    }
    return stats;
}

inline int CountZeroScores(const std::vector<float>& values)
{
    int count = 0;
    const size_t loop_count = values.size() / kResultCount;
    for (size_t loop = 0; loop < loop_count; ++loop) {
        if (values[loop * kResultCount] == 0.0f) {
            ++count;
        }
    }
    return count;
}

inline void PrintBenchmark(const char* op_name, const ClosedLoopCase& data, int iters, int warmup, int cpu_threads,
                           double cpu_single_ms, double cpu_parallel_ms, const pid_bench::SectionTimings& npu,
                           const pid_bench::ErrorStats& err, const pid_bench::ErrorStats& quality_err,
                           int idx_diff, int npu_zero_scores)
{
    const auto batch = data.batch;
    const auto candidates = data.candidates;
    const auto sim_steps = data.sim_steps;
    const auto candidate_tile = data.candidate_tile;
    std::cout << "op=" << op_name << " batch=" << batch << " candidates=" << candidates
              << " sim_steps=" << sim_steps << " candidate_tile=" << candidate_tile << " iters=" << iters
              << " warmup=" << warmup << std::endl;
    std::cout << "simulated_steps=" << (static_cast<double>(batch) * candidates * sim_steps) << std::endl;
    std::cout << "cpu_threads=" << cpu_threads << std::endl;
    std::cout << "cpu_single_ms_avg=" << cpu_single_ms << std::endl;
    std::cout << "cpu_parallel_ms_avg=" << cpu_parallel_ms << std::endl;
    std::cout << "npu_h2d_ms_avg=" << npu.h2d_ms << std::endl;
    std::cout << "npu_kernel_ms_avg=" << npu.kernel_ms << std::endl;
    std::cout << "npu_d2h_ms_avg=" << npu.d2h_ms << std::endl;
    std::cout << "npu_e2e_ms_avg=" << npu.e2e_ms << std::endl;
    std::cout << "speedup_npu_kernel_vs_cpu_parallel=" << (cpu_parallel_ms / npu.kernel_ms) << std::endl;
    std::cout << "speedup_npu_e2e_vs_cpu_parallel=" << (cpu_parallel_ms / npu.e2e_ms) << std::endl;
    std::cout << "speedup_npu_kernel_vs_cpu_single=" << (cpu_single_ms / npu.kernel_ms) << std::endl;
    std::cout << "max_abs_err=" << err.max_abs << std::endl;
    std::cout << "max_rel_err=" << err.max_rel << std::endl;
    std::cout << "max_quality_abs_err=" << quality_err.max_abs << std::endl;
    std::cout << "max_quality_rel_err=" << quality_err.max_rel << std::endl;
    std::cout << "best_idx_diff_count=" << idx_diff << std::endl;
    std::cout << "npu_zero_score_count=" << npu_zero_scores << std::endl;
    std::cout << "result_order=best_score,best_kp,best_ki,best_kd,best_iae,best_ise,best_overshoot,"
                 "best_settling_time"
              << std::endl;
}

template <Plant plant, typename Launch>
int RunBenchmark(int argc, char** argv, const char* op_name, WorkspaceFn get_workspace, Launch launch)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <device_id> [batch=128] [candidates=1024] [sim_steps=1024] [candidate_tile=0:auto] [iters=5]"
                     " [warmup=2] [cpu_threads=hardware]"
                  << std::endl;
        return 1;
    }
    const int device_id = std::atoi(argv[1]);
    const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 128;
    const int64_t candidates = argc > 3 ? std::atoll(argv[3]) : 1024;
    const int64_t sim_steps = argc > 4 ? std::atoll(argv[4]) : 1024;
    const int64_t candidate_tile = argc > 5 ? std::atoll(argv[5]) : 0;  // 0 => auto: host picks min(C, kLane=768)
    const int iters = argc > 6 ? std::atoi(argv[6]) : 5;
    const int warmup = argc > 7 ? std::atoi(argv[7]) : 2;
    const int cpu_threads = pid_bench::ResolveThreadCount(argc > 8 ? std::atoi(argv[8]) : 0);
    if (batch <= 0 || candidates <= 0 || sim_steps <= 0 || iters <= 0 || warmup < 0) {
        std::cerr << "batch/candidates/sim_steps/candidate_tile/iters must be positive; warmup must be non-negative"
                  << std::endl;
        return 1;
    }

    try {
        ClosedLoopCase data = MakeCase<plant>(batch, candidates, sim_steps);
        data.candidate_tile = candidate_tile;
        RolloutOutput cpu(data.batch);
        CpuScore<plant>(data, cpu_threads, cpu);
        const double cpu_single_ms = MeasureCpuMs<plant>(data, 1, std::max(1, std::min(2, iters)), "cpu_single_guard");
        const double cpu_parallel_ms = MeasureCpuMs<plant>(data, cpu_threads, iters, "cpu_parallel_guard");
        RolloutOutput output(data.batch);
        const auto npu = RunNpu<plant>(data, device_id, iters, warmup, get_workspace, launch, output);
        const auto err = pid_bench::ComputeErrorStats(cpu.best_result, output.best_result);
        const auto quality_err = ComputeQualityErrorStats(cpu.best_result, output.best_result);
        const int idx_diff = pid_bench::CountDifferentIdx(cpu.best_idx, output.best_idx);
        const int npu_zero_scores = CountZeroScores(output.best_result);
        PrintBenchmark(op_name, data, iters, warmup, cpu_threads, cpu_single_ms, cpu_parallel_ms, npu,
                       err, quality_err, idx_diff, npu_zero_scores);
        return (quality_err.max_rel < 1.0e-3f && npu_zero_scores == 0) ? 0 : 2;
    } catch (const std::exception& ex) {
        std::cerr << "benchmark failed: " << ex.what() << std::endl;
        return 1;
    }
}

}  // namespace pid_rollout

#endif  // PID_BATCH_ROLLOUT_BENCHMARK_H_
