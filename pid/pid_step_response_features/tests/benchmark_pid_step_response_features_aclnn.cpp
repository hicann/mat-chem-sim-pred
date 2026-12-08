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
#include "pid_step_response_features_host.h"

namespace {

struct CaseData {
    std::vector<float> pv;
    std::vector<float> sp;
    int64_t batch = 0;
    int64_t candidates = 0;
    int64_t sample_count = 0;
    float sample_interval = 1.0f;
    float settle_band_ratio = 0.02f;
};

struct NpuResult {
    std::vector<float> features;
    double kernel_ms = 0.0;
    double resident_e2e_ms = 0.0;
};

struct ErrorStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
};

#define CHECK_ACL(expr) pid_bench::CheckAcl((expr), #expr)

float AbsF(float value)
{
    return value >= 0.0f ? value : -value;
}

CaseData MakeCase(int64_t batch, int64_t candidates, int64_t sample_count)
{
    CaseData data;
    data.batch = batch;
    data.candidates = candidates;
    data.sample_count = sample_count;
    data.sample_interval = 1.0f;
    data.settle_band_ratio = 0.02f;
    data.pv.assign(static_cast<size_t>(batch * candidates * sample_count), 0.0f);
    data.sp.assign(static_cast<size_t>(batch * sample_count), 0.0f);
    for (int64_t b = 0; b < batch; ++b) {
        const float sp_initial = 45.0f + 0.05f * static_cast<float>(b % 7);
        const float sp_final = 50.0f + 0.1f * static_cast<float>(b % 5);
        for (int64_t i = 0; i < sample_count; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(std::max<int64_t>(1, sample_count - 1));
            data.sp[static_cast<size_t>(b * sample_count + i)] = t >= 0.05f ? sp_final : sp_initial;
        }
        const float target_delta = sp_final - sp_initial;
        for (int64_t c = 0; c < candidates; ++c) {
            const float cand = static_cast<float>(c);
            const float tau = 0.08f + 0.22f * (cand + 1.0f) / static_cast<float>(std::max<int64_t>(1, candidates));
            const float damping = 0.04f + 0.18f * static_cast<float>(c % 9) / 8.0f;
            for (int64_t i = 0; i < sample_count; ++i) {
                const float t =
                    static_cast<float>(i) / static_cast<float>(std::max<int64_t>(1, sample_count - 1));
                const float shifted = std::max(t - 0.05f, 0.0f);
                const float response = 1.0f - std::exp(-shifted / tau);
                const float ring = damping * std::exp(-3.0f * shifted) *
                                   std::sin(6.283185307179586f * (3.0f + cand * 0.03f) * t);
                const size_t offset = static_cast<size_t>((b * candidates + c) * sample_count + i);
                data.pv[offset] = sp_initial + target_delta * (response + ring);
            }
        }
    }
    return data;
}

struct ResponseStats {
    float peak;
    float trough;
    int64_t peak_idx;
    int64_t rise10;
    int64_t rise90;
    int64_t last_unsettled;
    float iae;
    float ise;
};

float NormalizeStepDelta(float value, float abs_delta)
{
    // CWE-369 fix: A zero step amplitude has no normalized response.
    if (abs_delta == 0.0f) {
        return 0.0f;
    }
    return value / abs_delta;
}

ResponseStats ScanResponse(
    const CaseData& data, size_t pv_base, size_t sp_base, float initial, float abs_delta, float direction, float band)
{
    float peak = initial;
    float trough = initial;
    int64_t peak_idx = 0;
    int64_t rise10 = data.sample_count - 1;
    int64_t rise90 = data.sample_count - 1;
    bool found10 = false;
    bool found90 = false;
    int64_t last_unsettled = -1;
    float iae = 0.0f;
    float ise = 0.0f;
    for (int64_t i = 0; i < data.sample_count; ++i) {
        const float pv_value = data.pv[pv_base + static_cast<size_t>(i)];
        if (pv_value > peak) {
            peak = pv_value;
            peak_idx = i;
        }
        trough = std::min(trough, pv_value);
        const float normalized = NormalizeStepDelta(direction * (pv_value - initial), abs_delta);
        if (!found10 && normalized >= 0.1f) {
            rise10 = i;
            found10 = true;
        }
        if (!found90 && normalized >= 0.9f) {
            rise90 = i;
            found90 = true;
        }
        const float error = AbsF(data.sp[sp_base + static_cast<size_t>(i)] - pv_value);
        iae += error * data.sample_interval;
        ise += error * error * data.sample_interval;
        if (error > band) {
            last_unsettled = i;
        }
    }

    return {peak, trough, peak_idx, rise10, rise90, last_unsettled, iae, ise};
}

void ComputeTask(const CaseData& data, int64_t task, std::vector<float>& out)
{
    const int64_t b = task / data.candidates;
    const int64_t c = task - b * data.candidates;
    const size_t pv_base = static_cast<size_t>((b * data.candidates + c) * data.sample_count);
    const size_t sp_base = static_cast<size_t>(b * data.sample_count);
    const float target = data.sp[sp_base + static_cast<size_t>(data.sample_count - 1)];
    const float initial = data.pv[pv_base];
    const float final_value = data.pv[pv_base + static_cast<size_t>(data.sample_count - 1)];
    const float delta = target - initial;
    const float abs_delta = std::max(AbsF(delta), 1.0e-6f);
    const float direction = delta >= 0.0f ? 1.0f : -1.0f;
    const float band = std::max(abs_delta * data.settle_band_ratio, 1.0e-4f);

    const auto stats = ScanResponse(data, pv_base, sp_base, initial, abs_delta, direction, band);
    const size_t out_base = static_cast<size_t>(task * PID_STEP_RESPONSE_FEATURE_COUNT);
    out[out_base + 0U] = initial;
    out[out_base + 1U] = final_value;
    out[out_base + 2U] = AbsF(target - final_value);
    out[out_base + 3U] = stats.peak;
    out[out_base + 4U] = stats.trough;
    out[out_base + 5U] = NormalizeStepDelta(std::max(direction * (stats.peak - target), 0.0f), abs_delta);
    out[out_base + 6U] = NormalizeStepDelta(std::max(direction * (target - stats.trough), 0.0f), abs_delta);
    out[out_base + 7U] = std::max<int64_t>(stats.rise90 - stats.rise10, 0) * data.sample_interval;
    out[out_base + 8U] = static_cast<float>(stats.peak_idx) * data.sample_interval;
    out[out_base + 9U] = stats.last_unsettled >= 0 ? static_cast<float>(stats.last_unsettled + 1) * data.sample_interval : 0.0f;
    out[out_base + 10U] = stats.iae;
    out[out_base + 11U] = stats.ise;
}

std::vector<float> CpuReference(const CaseData& data, int threads)
{
    const int64_t total_tasks = data.batch * data.candidates;
    std::vector<float> out(static_cast<size_t>(total_tasks * PID_STEP_RESPONSE_FEATURE_COUNT), 0.0f);
    pid_bench::RunParallelTasks(total_tasks, threads, [&](int64_t task) { ComputeTask(data, task, out); });
    return out;
}

double MeasureCpuMs(const CaseData& data, int threads, int iters)
{
    volatile double guard = 0.0;
    const double elapsed = pid_bench::MeasureIterations(iters, [&](int i) {
        const auto out = CpuReference(data, threads);
        guard += out[static_cast<size_t>(i) % out.size()];
    });
    std::cout << "cpu_guard=" << guard << std::endl;
    return elapsed;
}

ErrorStats Compare(const std::vector<float>& lhs, const std::vector<float>& rhs)
{
    ErrorStats stats;
    for (size_t i = 0; i < lhs.size(); ++i) {
        const float abs_err = AbsF(lhs[i] - rhs[i]);
        const float rel_err = abs_err / std::max(AbsF(rhs[i]), 1.0e-6f);
        stats.max_abs = std::max(stats.max_abs, abs_err);
        stats.max_rel = std::max(stats.max_rel, rel_err);
    }
    return stats;
}

NpuResult RunNpu(const CaseData& data, int device_id, int iters)
{
    const size_t pv_bytes = data.pv.size() * sizeof(float);
    const size_t sp_bytes = data.sp.size() * sizeof(float);
    const size_t features_bytes =
        static_cast<size_t>(data.batch * data.candidates * PID_STEP_RESPONSE_FEATURE_COUNT) * sizeof(float);

    const pid_bench::DeviceStream acl(device_id);
    const aclrtStream stream = acl.stream();
    const auto d_pv = pid_bench::AllocateDevice(pv_bytes);
    const auto d_sp = pid_bench::AllocateDevice(sp_bytes);
    const auto d_features = pid_bench::AllocateDevice(features_bytes);
    const uint64_t workspace_size =
        aclnnPidStepResponseFeaturesGetWorkspaceSize(data.batch, data.candidates, data.sample_count);
    const auto workspace = pid_bench::AllocateDevice(workspace_size);

    pid_bench::CopyToDevice(d_pv.get(), data.pv);
    pid_bench::CopyToDevice(d_sp.get(), data.sp);
    const auto run_once = [&]() {
        CHECK_ACL(static_cast<aclError>(aclnnPidStepResponseFeatures(
            d_pv.get(), d_sp.get(), d_features.get(), data.batch, data.candidates, data.sample_count, data.sample_interval,
            data.settle_band_ratio, workspace.get(), workspace_size, stream)));
        CHECK_ACL(aclrtSynchronizeStream(stream));
    };
    run_once();
    const double measured_kernel_ms = pid_bench::MeasureEachIteration(iters, [&](int) { run_once(); });

    NpuResult result;
    result.features.assign(features_bytes / sizeof(float), 0.0f);
    const double measured_e2e_ms = pid_bench::MeasureEachIteration(iters, [&](int) {
        run_once();
        pid_bench::CopyFromDevice(result.features, d_features.get());
    });
    result.kernel_ms = measured_kernel_ms;
    result.resident_e2e_ms = measured_e2e_ms;
    return result;
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        const int device_id = argc > 1 ? std::atoi(argv[1]) : 0;
        const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 64;
        const int64_t candidates = argc > 3 ? std::atoll(argv[3]) : 32;
        const int64_t sample_count = argc > 4 ? std::atoll(argv[4]) : 1024;
        const int iters = argc > 5 ? std::atoi(argv[5]) : 5;
        const int cpu_threads = argc > 6 ? std::atoi(argv[6]) : 64;

        pid_bench::AclRuntime acl;
        const CaseData data = MakeCase(batch, candidates, sample_count);
        const auto cpu = CpuReference(data, cpu_threads);
        const double cpu_ms = MeasureCpuMs(data, cpu_threads, std::max(1, std::min(3, iters)));
        const NpuResult npu = RunNpu(data, device_id, iters);
        const ErrorStats err = Compare(npu.features, cpu);
        acl.Finalize();

        std::cout << "B=" << batch << " C=" << candidates << " N=" << sample_count
                  << " cpu_" << cpu_threads << "T_ms=" << cpu_ms << " npu_kernel_ms=" << npu.kernel_ms
                  << " npu_resident_e2e_ms=" << npu.resident_e2e_ms
                  << " kernel_speedup=" << (cpu_ms / npu.kernel_ms)
                  << " resident_e2e_speedup=" << (cpu_ms / npu.resident_e2e_ms)
                  << " feature_max_abs=" << err.max_abs << " feature_max_rel=" << err.max_rel << std::endl;
    } catch (const std::exception& ex) {
        std::cerr << "FAILED: " << ex.what() << std::endl;
        return 1;
    }
    return 0;
}
