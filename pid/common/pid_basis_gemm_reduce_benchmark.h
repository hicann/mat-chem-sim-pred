/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_BASIS_GEMM_REDUCE_BENCHMARK_H_
#define PID_BASIS_GEMM_REDUCE_BENCHMARK_H_

#include <cstdlib>
#include <exception>
#include <stdexcept>

#include "pid_basis_gemm_bench_utils.h"

namespace pid_basis_gemm {

struct ReduceCase {
    std::vector<float> dot;
    std::vector<float> basis_norm;
    std::vector<float> y_energy;
    int64_t batch = 0;
    int64_t candidates = 0;
};

inline ReduceCase MakeCase(int64_t batch, int64_t candidates)
{
    // CWE-369 fix: The candidate index requires a positive divisor.
    if (candidates == 0 || candidates < 0) {
        throw std::invalid_argument("candidates must be positive");
    }
    ReduceCase data;
    data.batch = batch;
    data.candidates = candidates;
    data.dot.assign(static_cast<size_t>(batch * candidates), 0.0f);
    data.basis_norm.assign(static_cast<size_t>(candidates), 0.0f);
    data.y_energy.assign(static_cast<size_t>(batch), 0.0f);

    for (int64_t c = 0; c < candidates; ++c) {
        data.basis_norm[static_cast<size_t>(c)] = 1.0f + 0.01f * static_cast<float>(c % 251);
    }

    for (int64_t b = 0; b < batch; ++b) {
        const int64_t best = (b * 131 + 17) % candidates;
        const float energy = 1000.0f + 0.5f * static_cast<float>(b % 127);
        data.y_energy[static_cast<size_t>(b)] = energy;
        for (int64_t c = 0; c < candidates; ++c) {
            const float norm = data.basis_norm[static_cast<size_t>(c)];
            const float small = static_cast<float>(((b + 3) * (c + 11)) % 97) * 0.01f;
            data.dot[static_cast<size_t>(b * candidates + c)] = small * norm;
        }
        const float best_norm = data.basis_norm[static_cast<size_t>(best)];
        data.dot[static_cast<size_t>(b * candidates + best)] = std::sqrt(energy * best_norm) * 0.95f;
    }
    return data;
}

inline FitOutput CpuReduce(const ReduceCase& data, int threads)
{
    return CpuFit(data.batch, threads, [&](int64_t begin, int64_t end, FitOutput& out) {
        CpuReduceRange(data.basis_norm, data.y_energy, begin, end, out, [&](int64_t b, size_t c) {
            return data.dot[static_cast<size_t>(b * data.candidates) + c];
        });
    });
}

inline pid_bench::SectionTimings RunReduceNpu(const ReduceCase& data, int device_id, int iters, int warmup,
                                             GetWorkspaceSizeFn get_workspace, LaunchFn launch, FitOutput& output)
{
    pid_bench::AclSession acl(device_id);
    const BasisDeviceBuffers buffers(data.dot.size(), data.basis_norm.size(), data.y_energy.size(), output,
                                     get_workspace(data.batch, data.candidates));
    const auto copy_inputs = [&]() {
        pid_bench::CopyToDevice(buffers.dot.get(), data.dot);
        buffers.CopyInputs(data.basis_norm, data.y_energy);
    };
    const auto launch_once = [&]() {
        const int32_t ret = buffers.Launch(launch, data.batch, data.candidates, acl.stream());
        pid_bench::CheckAcl(static_cast<aclError>(ret), "static_cast<aclError>(ret)");
    };
    const auto copy_outputs = [&]() { buffers.CopyOutput(output); };

    copy_inputs();
    LaunchAndSynchronize(acl.stream(), warmup, launch_once);
    // Preserve the compute-only launches before re-copying and timing each section.
    LaunchAndSynchronize(acl.stream(), iters, launch_once);
    const auto timing = pid_bench::MeasureNpuSections(acl.stream(), iters, copy_inputs, launch_once, copy_outputs);
    copy_outputs();
    return timing;
}

inline int RunReduceBenchmark(int argc, char** argv, const char* op_name, GetWorkspaceSizeFn get_workspace,
                              LaunchFn launch)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <device_id> [batch=1024] [candidates=4096] [iters=10] [warmup=2] [cpu_threads=hardware]"
                  << std::endl;
        return 1;
    }
    const int device_id = std::atoi(argv[1]);
    const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 1024;
    const int64_t candidates = argc > 3 ? std::atoll(argv[3]) : 4096;
    const int iters = argc > 4 ? std::atoi(argv[4]) : 10;
    const int warmup = argc > 5 ? std::atoi(argv[5]) : 2;
    const int cpu_threads = pid_bench::ResolveThreadCount(argc > 6 ? std::atoi(argv[6]) : 0);
    if (batch <= 0 || candidates <= 0 || iters <= 0 || warmup < 0) {
        std::cerr << "batch/candidates/iters must be positive; warmup must be non-negative" << std::endl;
        return 1;
    }

    try {
        const ReduceCase data = MakeCase(batch, candidates);
        const auto compute_fit = [&](int threads) { return CpuReduce(data, threads); };
        const FitOutput cpu = compute_fit(cpu_threads);
        const double cpu_single_ms = MeasureCpuMs(1, std::max(1, std::min(3, iters)), compute_fit);
        const double cpu_parallel_ms = MeasureCpuMs(cpu_threads, iters, compute_fit);
        FitOutput output(batch);
        const auto npu = RunReduceNpu(data, device_id, iters, warmup, get_workspace, launch, output);
        const ErrorStats err = ComputeErrors(cpu, output);

        std::cout << "op=" << op_name << " batch=" << batch << " candidates=" << candidates
                  << " iters=" << iters << " warmup=" << warmup << std::endl;
        std::cout << "cpu_threads=" << cpu_threads << std::endl;
        std::cout << "work_items=" << static_cast<double>(batch) * static_cast<double>(candidates) << std::endl;
        std::cout << "cpu_single_ms_avg=" << cpu_single_ms << std::endl;
        std::cout << "cpu_parallel_ms_avg=" << cpu_parallel_ms << std::endl;
        std::cout << "npu_h2d_ms_avg=" << npu.h2d_ms << std::endl;
        std::cout << "npu_kernel_ms_avg=" << npu.kernel_ms << std::endl;
        std::cout << "npu_d2h_ms_avg=" << npu.d2h_ms << std::endl;
        std::cout << "npu_e2e_ms_avg=" << npu.e2e_ms << std::endl;
        std::cout << "speedup_npu_kernel_vs_cpu_parallel=" << (cpu_parallel_ms / npu.kernel_ms) << std::endl;
        std::cout << "speedup_npu_e2e_vs_cpu_parallel=" << (cpu_parallel_ms / npu.e2e_ms) << std::endl;
        PrintErrors(err);
        return (err.max_rel_sse < 1.0e-3f && err.max_abs_k < 1.0e-3f && err.idx_diff == 0) ? 0 : 2;
    } catch (const std::exception& ex) {
        std::cerr << "benchmark failed: " << ex.what() << std::endl;
        return 1;
    }
}

}  // namespace pid_basis_gemm

#endif  // PID_BASIS_GEMM_REDUCE_BENCHMARK_H_
