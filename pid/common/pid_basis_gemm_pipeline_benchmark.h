/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_BASIS_GEMM_PIPELINE_BENCHMARK_H_
#define PID_BASIS_GEMM_PIPELINE_BENCHMARK_H_

#include <cstdlib>
#include <exception>
#include <memory>
#include <stdexcept>

#include "aclnn/acl_meta.h"
#include "aclnnop/level2/aclnn_matmul.h"
#include "pid_basis_gemm_bench_utils.h"

namespace pid_basis_gemm {

struct FitCase {
    std::vector<float> y_centered;
    std::vector<float> basis_t;
    std::vector<float> basis_norm;
    std::vector<float> y_energy;
    int64_t batch = 0;
    int64_t n = 0;
    int64_t candidates = 0;
    int64_t truth_index = 0;
};

struct NpuTiming {
    double resident_compute_ms = 0.0;
    double resident_d2h_ms = 0.0;
    double resident_e2e_ms = 0.0;
    double cold_h2d_ms = 0.0;
    double cold_compute_ms = 0.0;
    double cold_d2h_ms = 0.0;
    double cold_e2e_ms = 0.0;
    uint64_t matmul_workspace_bytes = 0;
};

inline void CheckAclnn(aclnnStatus ret, const char* expr)
{
    if (ret != OK) {
        throw std::runtime_error(std::string(expr) + " failed, ret=" + std::to_string(ret));
    }
}

inline float SyntheticStepResponse(int64_t index, int64_t delay, float time_constant)
{
    if (index < delay) {
        return 0.0f;
    }
    // CWE-369 fix: A zero time constant gives an instantaneous post-delay response.
    if (time_constant == 0.0f) {
        return 1.0f;
    }
    const float t = static_cast<float>(index - delay + 1);
    return 1.0f - std::exp(-t / time_constant);
}

inline FitCase MakeCase(int64_t batch, int64_t n, int64_t candidates)
{
    FitCase data;
    data.batch = batch;
    data.n = n;
    data.candidates = candidates;
    data.truth_index = candidates / 2;
    data.y_centered.assign(static_cast<size_t>(batch * n), 0.0f);
    data.basis_t.assign(static_cast<size_t>(n * candidates), 0.0f);
    data.basis_norm.assign(static_cast<size_t>(candidates), 0.0f);
    data.y_energy.assign(static_cast<size_t>(batch), 0.0f);

    const int64_t max_delay = std::max<int64_t>(2, std::min<int64_t>(64, n / 8));
    constexpr float kTruthTimeConstant = 18.0f;
    constexpr int64_t kTruthDelay = 4;

    for (int64_t c = 0; c < candidates; ++c) {
        float time_constant = 6.0f + 0.17f * static_cast<float>((c * 37) % 251);
        int64_t delay = (c * 11) % max_delay;
        if (c == data.truth_index) {
            time_constant = kTruthTimeConstant;
            delay = kTruthDelay;
        } else if (std::fabs(time_constant - kTruthTimeConstant) < 1.0e-3f && delay == kTruthDelay) {
            delay = (delay + 1) % max_delay;
        }

        float norm = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            float value = SyntheticStepResponse(i, delay, time_constant);
            if (c != data.truth_index) {
                const float ripple =
                    0.003f * std::sin(0.011f * static_cast<float>((i + 1) * ((c % 17) + 1)));
                value += ripple;
            }
            data.basis_t[static_cast<size_t>(i * candidates + c)] = value;
            norm += value * value;
        }
        data.basis_norm[static_cast<size_t>(c)] = std::max(norm, 1.0e-6f);
    }

    for (int64_t b = 0; b < batch; ++b) {
        const float gain = 1.2f + 0.03f * static_cast<float>(b % 11);
        float energy = 0.0f;
        for (int64_t i = 0; i < n; ++i) {
            const float base = data.basis_t[static_cast<size_t>(i * candidates + data.truth_index)];
            const float noise = 0.002f * std::sin(0.017f * static_cast<float>((i + 1) * ((b % 7) + 1)));
            const float value = gain * base + noise;
            data.y_centered[static_cast<size_t>(b * n + i)] = value;
            energy += value * value;
        }
        data.y_energy[static_cast<size_t>(b)] = energy;
    }
    return data;
}

inline FitOutput CpuFit(const FitCase& data, int threads)
{
    return CpuFit(data.batch, threads, [&](int64_t begin, int64_t end, FitOutput& out) {
        CpuReduceRange(data.basis_norm, data.y_energy, begin, end, out, [&](int64_t b, size_t c) {
            const float* y = data.y_centered.data() + static_cast<size_t>(b * data.n);
            float dot = 0.0f;
            for (int64_t i = 0; i < data.n; ++i) {
                dot += y[static_cast<size_t>(i)] * data.basis_t[static_cast<size_t>(i * data.candidates) + c];
            }
            return dot;
        });
    });
}

struct TensorDeleter {
    void operator()(aclTensor* tensor) const
    {
        aclDestroyTensor(tensor);
    }
};

using Tensor = std::unique_ptr<aclTensor, TensorDeleter>;

inline Tensor CreateTensor2D(void* data, int64_t rows, int64_t cols)
{
    const int64_t dims[2] = {rows, cols};
    const int64_t strides[2] = {cols, 1};
    Tensor tensor(aclCreateTensor(dims, 2, ACL_FLOAT, strides, 0, ACL_FORMAT_ND, dims, 2, data));
    if (tensor == nullptr) {
        throw std::runtime_error("aclCreateTensor failed");
    }
    return tensor;
}

class Matmul {
public:
    Matmul(const FitCase& data, void* y, void* basis, void* dot)
        : y_(CreateTensor2D(y, data.batch, data.n)), basis_(CreateTensor2D(basis, data.n, data.candidates)),
          dot_(CreateTensor2D(dot, data.batch, data.candidates))
    {
        aclOpExecutor* executor = nullptr;
        workspace_size_ = QueryWorkspace(&executor);
        if (workspace_size_ != 0U) {
            workspace_ = pid_bench::AllocateDevice(workspace_size_);
        }
    }

    uint64_t workspace_size() const
    {
        return workspace_size_;
    }

    void Launch(aclrtStream stream) const
    {
        aclOpExecutor* executor = nullptr;
        const uint64_t workspace_size = QueryWorkspace(&executor);
        if (workspace_size > workspace_size_) {
            throw std::runtime_error("aclnnMatmul workspace size grew unexpectedly");
        }
        CheckAclnn(aclnnMatmul(workspace_.get(), workspace_size, executor, stream), "aclnnMatmul");
    }

private:
    uint64_t QueryWorkspace(aclOpExecutor** executor) const
    {
        uint64_t bytes = 0;
        CheckAclnn(aclnnMatmulGetWorkspaceSize(y_.get(), basis_.get(), dot_.get(), 0, &bytes, executor),
                   "aclnnMatmulGetWorkspaceSize");
        return bytes;
    }

    Tensor y_;
    Tensor basis_;
    Tensor dot_;
    pid_bench::DeviceBuffer workspace_;
    uint64_t workspace_size_ = 0;
};

template <typename Launch, typename CopyOutputs>
void MeasureResident(NpuTiming& timing, aclrtStream stream, int iters, Launch launch, CopyOutputs copy_outputs)
{
    using pid_bench::Clock;
    using pid_bench::MsSince;
    const auto start = Clock::now();
    LaunchAndSynchronize(stream, iters, launch);
    const auto end = Clock::now();
    timing.resident_compute_ms = MsSince(start, end) / static_cast<double>(iters);

    double d2h_total = 0.0;
    double e2e_total = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto e2e_start = Clock::now();
        launch();
        pid_bench::CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream(stream)");
        const auto section_start = Clock::now();
        copy_outputs();
        const auto section_end = Clock::now();
        d2h_total += MsSince(section_start, section_end);
        e2e_total += MsSince(e2e_start, section_end);
    }
    timing.resident_d2h_ms = d2h_total / static_cast<double>(iters);
    timing.resident_e2e_ms = e2e_total / static_cast<double>(iters);
}

inline NpuTiming RunPipelineNpu(const FitCase& data, int device_id, int iters, int warmup,
                                 GetWorkspaceSizeFn get_workspace, LaunchFn launch, FitOutput& output)
{
    pid_bench::AclSession acl(device_id);
    const auto y = pid_bench::AllocateDevice(data.y_centered.size() * sizeof(float));
    const auto basis = pid_bench::AllocateDevice(data.basis_t.size() * sizeof(float));
    const BasisDeviceBuffers buffers(static_cast<size_t>(data.batch * data.candidates), data.basis_norm.size(),
                                     data.y_energy.size(), output, get_workspace(data.batch, data.candidates));
    const Matmul matmul(data, y.get(), basis.get(), buffers.dot.get());

    const auto copy_inputs = [&]() {
        pid_bench::CopyToDevice(y.get(), data.y_centered);
        pid_bench::CopyToDevice(basis.get(), data.basis_t);
        buffers.CopyInputs(data.basis_norm, data.y_energy);
    };
    const auto launch_pipeline = [&]() {
        matmul.Launch(acl.stream());
        const int32_t ret = buffers.Launch(launch, data.batch, data.candidates, acl.stream());
        pid_bench::CheckAcl(static_cast<aclError>(ret), "static_cast<aclError>(ret)");
    };
    const auto copy_outputs = [&]() { buffers.CopyOutput(output); };

    NpuTiming timing;
    timing.matmul_workspace_bytes = matmul.workspace_size();
    copy_inputs();
    LaunchAndSynchronize(acl.stream(), warmup, launch_pipeline);
    MeasureResident(timing, acl.stream(), iters, launch_pipeline, copy_outputs);
    const auto cold = pid_bench::MeasureNpuSections(acl.stream(), iters, copy_inputs, launch_pipeline, copy_outputs);
    timing.cold_h2d_ms = cold.h2d_ms;
    timing.cold_compute_ms = cold.kernel_ms;
    timing.cold_d2h_ms = cold.d2h_ms;
    timing.cold_e2e_ms = cold.e2e_ms;
    copy_outputs();
    return timing;
}

inline void PrintPipelineTimings(const char* op_name, const FitCase& data, int iters, int warmup, int cpu_threads,
                                 double cpu_single_ms, double cpu_parallel_ms, const NpuTiming& npu)
{
    const auto batch = data.batch;
    const auto n = data.n;
    const auto candidates = data.candidates;
    std::cout << "op=" << op_name << " batch=" << batch << " n=" << n
              << " candidates=" << candidates << " iters=" << iters << " warmup=" << warmup << std::endl;
    std::cout << "cpu_threads=" << cpu_threads << std::endl;
    std::cout << "matmul_flops=" << (2.0 * static_cast<double>(batch) * static_cast<double>(n) *
                                      static_cast<double>(candidates))
              << std::endl;
    std::cout << "cpu_single_ms_avg=" << cpu_single_ms << std::endl;
    std::cout << "cpu_parallel_ms_avg=" << cpu_parallel_ms << std::endl;
    std::cout << "npu_matmul_workspace_bytes=" << npu.matmul_workspace_bytes << std::endl;
    std::cout << "npu_resident_compute_ms_avg=" << npu.resident_compute_ms << std::endl;
    std::cout << "npu_resident_d2h_ms_avg=" << npu.resident_d2h_ms << std::endl;
    std::cout << "npu_resident_e2e_ms_avg=" << npu.resident_e2e_ms << std::endl;
    std::cout << "npu_cold_h2d_ms_avg=" << npu.cold_h2d_ms << std::endl;
    std::cout << "npu_cold_compute_ms_avg=" << npu.cold_compute_ms << std::endl;
    std::cout << "npu_cold_d2h_ms_avg=" << npu.cold_d2h_ms << std::endl;
    std::cout << "npu_cold_e2e_ms_avg=" << npu.cold_e2e_ms << std::endl;
    std::cout << "speedup_npu_resident_compute_vs_cpu_parallel="
              << (cpu_parallel_ms / npu.resident_compute_ms) << std::endl;
    std::cout << "speedup_npu_resident_e2e_vs_cpu_parallel=" << (cpu_parallel_ms / npu.resident_e2e_ms)
              << std::endl;
    std::cout << "speedup_npu_cold_e2e_vs_cpu_parallel=" << (cpu_parallel_ms / npu.cold_e2e_ms) << std::endl;
}

inline int RunPipelineBenchmark(int argc, char** argv, const char* op_name, GetWorkspaceSizeFn get_workspace,
                                LaunchFn launch)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <device_id> [batch=64] [n=1024] [candidates=256] [iters=5] [warmup=2]"
                     " [cpu_threads=hardware]"
                  << std::endl;
        return 1;
    }
    const int device_id = std::atoi(argv[1]);
    const int64_t batch = argc > 2 ? std::atoll(argv[2]) : 64;
    const int64_t n = argc > 3 ? std::atoll(argv[3]) : 1024;
    const int64_t candidates = argc > 4 ? std::atoll(argv[4]) : 256;
    const int iters = argc > 5 ? std::atoi(argv[5]) : 5;
    const int warmup = argc > 6 ? std::atoi(argv[6]) : 2;
    const int cpu_threads = pid_bench::ResolveThreadCount(argc > 7 ? std::atoi(argv[7]) : 0);
    if (batch <= 0 || n <= 0 || candidates <= 0 || iters <= 0 || warmup < 0) {
        std::cerr << "batch/n/candidates/iters must be positive; warmup must be non-negative" << std::endl;
        return 1;
    }

    try {
        const FitCase data = MakeCase(batch, n, candidates);
        const auto compute_fit = [&](int threads) { return CpuFit(data, threads); };
        const FitOutput cpu = compute_fit(cpu_threads);
        const double cpu_single_ms = MeasureCpuMs(1, std::max(1, std::min(3, iters)), compute_fit);
        const double cpu_parallel_ms = MeasureCpuMs(cpu_threads, iters, compute_fit);
        FitOutput output(batch);
        const NpuTiming npu = RunPipelineNpu(data, device_id, iters, warmup, get_workspace, launch, output);
        const ErrorStats err = ComputeErrors(cpu, output);

        PrintPipelineTimings(op_name, data, iters, warmup, cpu_threads, cpu_single_ms, cpu_parallel_ms, npu);
        PrintErrors(err);
        return (err.max_rel_sse < 5.0e-2f && err.max_abs_k < 1.0e-2f && err.idx_diff == 0) ? 0 : 2;
    } catch (const std::exception& ex) {
        std::cerr << "benchmark failed: " << ex.what() << std::endl;
        return 1;
    }
}

}  // namespace pid_basis_gemm

#endif  // PID_BASIS_GEMM_PIPELINE_BENCHMARK_H_
