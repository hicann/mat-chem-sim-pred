/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_BASIS_GEMM_BENCH_UTILS_H_
#define PID_BASIS_GEMM_BENCH_UTILS_H_

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <thread>

#include "pid_basis_gemm_acl_test.h"

namespace pid_basis_gemm {

struct ErrorStats {
    float max_abs_sse = 0.0f;
    float max_rel_sse = 0.0f;
    float max_abs_k = 0.0f;
    int idx_diff = 0;
};


template <typename DotAt>
void CpuReduceRange(const std::vector<float>& basis_norm, const std::vector<float>& y_energy,
                    int64_t begin, int64_t end, FitOutput& out, DotAt dot_at)
{
    constexpr float kEpsilon = 1.0e-6f;
    constexpr float kLargeSse = std::numeric_limits<float>::max();
    for (int64_t b = begin; b < end; ++b) {
        const float energy = y_energy[static_cast<size_t>(b)];
        float best_sse = kLargeSse;
        float best_k = 0.0f;
        int32_t best_idx = 0;
        for (size_t c = 0; c < basis_norm.size(); ++c) {
            const float dot = dot_at(b, c);
            const float norm = basis_norm[c];
            float gain = 0.0f;
            float sse = energy;
            if (norm > kEpsilon) {
                gain = dot / norm;
                sse = energy - dot * dot / norm;
                if (sse < 0.0f && sse > -1.0e-3f) {
                    sse = 0.0f;
                }
            }
            if (!std::isfinite(sse)) {
                sse = kLargeSse;
                gain = 0.0f;
            }
            if (sse < best_sse) {
                best_sse = sse;
                best_k = gain;
                best_idx = static_cast<int32_t>(c);
            }
        }
        out.best_sse[static_cast<size_t>(b)] = best_sse;
        out.best_k[static_cast<size_t>(b)] = best_k;
        out.best_idx[static_cast<size_t>(b)] = best_idx;
    }
}

template <typename ComputeRange>
FitOutput CpuFit(int64_t batch, int threads, ComputeRange compute_range)
{
    FitOutput out(batch);
    int worker_count = threads;
    // CWE-369 fix: A nonpositive thread request still uses one worker.
    if (worker_count == 0 || worker_count < 0) {
        worker_count = 1;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(worker_count));
    for (int worker = 0; worker < worker_count; ++worker) {
        const int64_t begin = batch * worker / worker_count;
        const int64_t end = batch * (worker + 1) / worker_count;
        workers.emplace_back([&, begin, end]() { compute_range(begin, end, out); });
    }
    for (auto& worker : workers) {
        worker.join();
    }
    return out;
}

template <typename ComputeFit>
double MeasureCpuMs(int threads, int iters, ComputeFit compute_fit)
{
    FitOutput guard(0);
    const auto start = pid_bench::Clock::now();
    for (int i = 0; i < iters; ++i) {
        guard = compute_fit(threads);
    }
    const auto end = pid_bench::Clock::now();
    if (!guard.best_sse.empty()) {
        std::cout << "cpu_guard=" << guard.best_sse[0] << std::endl;
    }
    return pid_bench::MsSince(start, end) / static_cast<double>(iters);
}

inline ErrorStats ComputeErrors(const FitOutput& cpu, const FitOutput& npu)
{
    ErrorStats stats;
    for (size_t i = 0; i < cpu.best_sse.size(); ++i) {
        const float abs_sse = std::fabs(cpu.best_sse[i] - npu.best_sse[i]);
        const float rel_sse = abs_sse / std::max(std::fabs(cpu.best_sse[i]), 1.0f);
        stats.max_abs_sse = std::max(stats.max_abs_sse, abs_sse);
        stats.max_rel_sse = std::max(stats.max_rel_sse, rel_sse);
        stats.max_abs_k = std::max(stats.max_abs_k, std::fabs(cpu.best_k[i] - npu.best_k[i]));
        if (cpu.best_idx[i] != npu.best_idx[i]) {
            ++stats.idx_diff;
        }
    }
    return stats;
}

inline void PrintErrors(const ErrorStats& err)
{
    std::cout << "max_abs_sse=" << err.max_abs_sse << std::endl;
    std::cout << "max_rel_sse=" << err.max_rel_sse << std::endl;
    std::cout << "max_abs_k=" << err.max_abs_k << std::endl;
    std::cout << "idx_diff_count=" << err.idx_diff << std::endl;
}

template <typename Launch>
void LaunchAndSynchronize(aclrtStream stream, int count, Launch launch)
{
    for (int i = 0; i < count; ++i) {
        launch();
        pid_bench::CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream(stream)");
    }
}

}  // namespace pid_basis_gemm

#endif  // PID_BASIS_GEMM_BENCH_UTILS_H_
