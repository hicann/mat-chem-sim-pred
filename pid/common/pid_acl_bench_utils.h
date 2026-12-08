/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_COMMON_PID_ACL_BENCH_UTILS_H
#define PID_COMMON_PID_ACL_BENCH_UTILS_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "acl/acl.h"
#include "pid_cpu_bench_utils.h"

namespace pid_bench {

inline int RunSmokeMain(int argc, char** argv, int (*run)(int))
{
    try {
        return run(argc > 1 ? std::atoi(argv[1]) : 0);
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}

inline void CheckAcl(aclError status, const char* expression)
{
    if (status != ACL_SUCCESS) {
        throw std::runtime_error(std::string(expression) + " failed, ret=" + std::to_string(status));
    }
}

class AclRuntime {
public:
    AclRuntime()
    {
        CheckAcl(aclInit(nullptr), "aclInit(nullptr)");
    }

    ~AclRuntime()
    {
        if (active_) {
            aclFinalize();
        }
    }

    AclRuntime(const AclRuntime&) = delete;
    AclRuntime& operator=(const AclRuntime&) = delete;

    void Finalize()
    {
        active_ = false;
        CheckAcl(aclFinalize(), "aclFinalize()");
    }

private:
    bool active_ = true;
};

class DeviceSelection {
public:
    explicit DeviceSelection(int device_id) : device_id_(device_id)
    {
        CheckAcl(aclrtSetDevice(device_id_), "aclrtSetDevice(device_id)");
    }

    ~DeviceSelection()
    {
        if (active_) {
            aclrtResetDevice(device_id_);
        }
    }

    DeviceSelection(const DeviceSelection&) = delete;
    DeviceSelection& operator=(const DeviceSelection&) = delete;

    void Close()
    {
        active_ = false;
        CheckAcl(aclrtResetDevice(device_id_), "aclrtResetDevice(device_id)");
    }

private:
    int device_id_;
    bool active_ = true;
};

template <typename Handle, aclError (*Create)(Handle*), aclError (*Destroy)(Handle)>
class AclHandle {
public:
    explicit AclHandle(const char* create_expression)
    {
        CheckAcl(Create(&handle_), create_expression);
    }

    ~AclHandle()
    {
        if (handle_ != nullptr) {
            Destroy(handle_);
        }
    }

    AclHandle(const AclHandle&) = delete;
    AclHandle& operator=(const AclHandle&) = delete;

    Handle get() const
    {
        return handle_;
    }

    void Close(const char* destroy_expression)
    {
        const auto handle = handle_;
        handle_ = nullptr;
        CheckAcl(Destroy(handle), destroy_expression);
    }

private:
    Handle handle_ = nullptr;
};

using StreamHandle = AclHandle<aclrtStream, aclrtCreateStream, aclrtDestroyStream>;
using EventHandle = AclHandle<aclrtEvent, aclrtCreateEvent, aclrtDestroyEvent>;

class DeviceStream {
public:
    explicit DeviceStream(int device_id) : device_(device_id), stream_("aclrtCreateStream(&stream)") {}

    aclrtStream stream() const
    {
        return stream_.get();
    }

private:
    DeviceSelection device_;
    StreamHandle stream_;
};

class AclSession {
public:
    explicit AclSession(int device_id) : device_(device_id) {}

    aclrtStream stream() const
    {
        return device_.stream();
    }

private:
    AclRuntime runtime_;
    DeviceStream device_;
};

inline void* MallocDevice(size_t bytes)
{
    void* ptr = nullptr;
    CheckAcl(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST),
             "aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST)");
    return ptr;
}

struct DeviceBufferDeleter {
    void operator()(void* ptr) const
    {
        aclrtFree(ptr);
    }
};

using DeviceBuffer = std::unique_ptr<void, DeviceBufferDeleter>;

inline DeviceBuffer AllocateDevice(size_t bytes)
{
    return DeviceBuffer(MallocDevice(bytes));
}

inline DeviceBuffer AllocateDevice(size_t bytes, const char* label)
{
    void* ptr = nullptr;
    CheckAcl(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), label);
    return DeviceBuffer(ptr);
}

template <typename T>
void CopyToDevice(void* dst, const std::vector<T>& src, const char* label = "aclrtMemcpy")
{
    const size_t bytes = src.size() * sizeof(T);
    CheckAcl(aclrtMemcpy(dst, bytes, src.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE), label);
}

template <typename T>
void CopyFromDevice(std::vector<T>& dst, const void* src, const char* label = "aclrtMemcpy")
{
    const size_t bytes = dst.size() * sizeof(T);
    CheckAcl(aclrtMemcpy(dst.data(), bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST), label);
}

template <typename Launch>
void LaunchAndSync(aclrtStream stream, Launch&& launch)
{
    launch();
    CheckAcl(aclrtSynchronizeStream(stream), "aclrtSynchronizeStream(stream)");
}

struct KernelTimings {
    double kernel_ms = 0.0;
    double e2e_ms = 0.0;
};

template <typename Launch, typename BeforeLaunch, typename AfterLaunch>
KernelTimings MeasureNpuKernelAndE2e(
    int iters, Launch&& launch, BeforeLaunch&& before_launch, AfterLaunch&& after_launch)
{
    const double kernel_ms = MeasureIterations(iters, [&](int) { launch(); });
    const double e2e_ms = MeasureIterations(iters, [&](int) {
        before_launch();
        launch();
        after_launch();
    });
    return {kernel_ms, e2e_ms};
}

template <typename Launch, typename CopyInputs, typename CopyOutputs>
KernelTimings MeasureNpuWithTransfers(
    int iters, int warmup, Launch&& launch, CopyInputs&& copy_inputs, CopyOutputs&& copy_outputs)
{
    copy_inputs();
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    const auto timing = MeasureNpuKernelAndE2e(iters, launch, copy_inputs, copy_outputs);
    copy_outputs();
    return timing;
}

struct MetricBenchmarkArgs {
    int device_id;
    int64_t batch;
    int64_t sample_count;
    int iters;
    int warmup;
    int cpu_threads;
};

inline bool ReadMetricBenchmarkArgs(int argc, char** argv, MetricBenchmarkArgs& args)
{
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0]
                  << " <device_id> [batch=128] [sample_count=4096] [iters=20] [warmup=3] [cpu_threads=hardware]"
                  << std::endl;
        return false;
    }
    args = {
        std::atoi(argv[1]),
        argc > 2 ? std::atoll(argv[2]) : 128,
        argc > 3 ? std::atoll(argv[3]) : 4096,
        argc > 4 ? std::atoi(argv[4]) : 20,
        argc > 5 ? std::atoi(argv[5]) : 3,
        ResolveThreadCount(argc > 6 ? std::atoi(argv[6]) : 0),
    };
    if (args.batch <= 0 || args.sample_count <= 1 || args.iters <= 0 || args.warmup < 0) {
        std::cerr << "batch and iters must be positive; sample_count must be > 1; warmup must be non-negative"
                  << std::endl;
        return false;
    }
    return true;
}

template <typename Benchmark>
int RunMetricBenchmark(int argc, char** argv, Benchmark&& benchmark)
{
    MetricBenchmarkArgs args{};
    if (!ReadMetricBenchmarkArgs(argc, argv, args)) {
        return 1;
    }

    try {
        return benchmark(args);
    } catch (const std::exception& ex) {
        std::cerr << "benchmark failed: " << ex.what() << std::endl;
        return 1;
    }
}

struct MetricBenchmarkResult {
    std::vector<float> metrics;
    double kernel_ms;
    double e2e_ms;
};

template <typename Launch, typename CopyInputs>
MetricBenchmarkResult BenchmarkMetricOutput(
    int iters, int warmup, Launch&& launch, CopyInputs&& copy_inputs, std::vector<float> metrics, const void* device)
{
    const auto timing = MeasureNpuWithTransfers(iters, warmup, launch, copy_inputs, [&]() {
        CopyFromDevice(metrics, device);
    });
    return {std::move(metrics), timing.kernel_ms, timing.e2e_ms};
}

struct CpuNpuTimings {
    int cpu_threads;
    double cpu_single_ms;
    double cpu_parallel_ms;
    double npu_kernel_ms;
    double npu_e2e_ms;
};

template <typename PrintAdditionalCpuTimings>
void PrintCpuNpuTimings(const CpuNpuTimings& timing, PrintAdditionalCpuTimings&& print_additional_cpu)
{
    std::cout << "cpu_threads=" << timing.cpu_threads << std::endl;
    std::cout << "cpu_single_ms_avg=" << timing.cpu_single_ms << std::endl;
    std::cout << "cpu_parallel_ms_avg=" << timing.cpu_parallel_ms << std::endl;
    print_additional_cpu();
    std::cout << "npu_kernel_ms_avg=" << timing.npu_kernel_ms << std::endl;
    std::cout << "npu_e2e_ms_avg=" << timing.npu_e2e_ms << std::endl;
    std::cout << "speedup_npu_kernel_vs_cpu_parallel=" << (timing.cpu_parallel_ms / timing.npu_kernel_ms) << std::endl;
    std::cout << "speedup_npu_e2e_vs_cpu_parallel=" << (timing.cpu_parallel_ms / timing.npu_e2e_ms) << std::endl;
}

inline void PrintCpuNpuTimings(const CpuNpuTimings& timing)
{
    PrintCpuNpuTimings(timing, []() {});
}

struct SectionTimings {
    double h2d_ms = 0.0;
    double kernel_ms = 0.0;
    double d2h_ms = 0.0;
    double e2e_ms = 0.0;
};

template <typename CopyInputs, typename Launch, typename CopyOutputs>
SectionTimings MeasureNpuSections(
    aclrtStream stream, int iters, CopyInputs&& copy_inputs, Launch&& launch, CopyOutputs&& copy_outputs)
{
    SectionTimings timing;
    for (int i = 0; i < iters; ++i) {
        const auto e2e_start = Clock::now();
        const auto copy_start = Clock::now();
        copy_inputs();
        timing.h2d_ms += MsSince(copy_start, Clock::now());

        const auto kernel_start = Clock::now();
        LaunchAndSync(stream, launch);
        timing.kernel_ms += MsSince(kernel_start, Clock::now());

        const auto output_start = Clock::now();
        copy_outputs();
        const auto end = Clock::now();
        timing.d2h_ms += MsSince(output_start, end);
        timing.e2e_ms += MsSince(e2e_start, end);
    }
    const double count = static_cast<double>(iters);
    return {timing.h2d_ms / count, timing.kernel_ms / count, timing.d2h_ms / count, timing.e2e_ms / count};
}

template <typename CopyInputs, typename Launch, typename CopyOutputs>
SectionTimings MeasureNpuSections(
    aclrtStream stream, int iters, int warmup, CopyInputs&& copy_inputs, Launch&& launch, CopyOutputs&& copy_outputs)
{
    copy_inputs();
    for (int i = 0; i < warmup; ++i) {
        LaunchAndSync(stream, launch);
    }
    const SectionTimings timing = MeasureNpuSections(stream, iters, copy_inputs, launch, copy_outputs);
    copy_outputs();
    return timing;
}

struct ErrorStats {
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    size_t max_abs_index = 0U;
    size_t max_rel_index = 0U;
    float max_abs_lhs = 0.0f;
    float max_abs_rhs = 0.0f;
    float max_rel_lhs = 0.0f;
    float max_rel_rhs = 0.0f;

    void Observe(size_t index, float lhs, float rhs)
    {
        const float abs_err = std::fabs(lhs - rhs);
        const float rel_err = abs_err / std::max(std::fabs(lhs), 1.0f);
        if (abs_err > max_abs) {
            max_abs = abs_err;
            max_abs_index = index;
            max_abs_lhs = lhs;
            max_abs_rhs = rhs;
        }
        if (rel_err > max_rel) {
            max_rel = rel_err;
            max_rel_index = index;
            max_rel_lhs = lhs;
            max_rel_rhs = rhs;
        }
    }
};

inline ErrorStats ComputeErrorStats(const std::vector<float>& lhs, const std::vector<float>& rhs)
{
    ErrorStats stats;
    for (size_t i = 0; i < lhs.size(); ++i) {
        stats.Observe(i, lhs[i], rhs[i]);
    }
    return stats;
}

inline int CountDifferentIdx(const std::vector<int32_t>& lhs, const std::vector<int32_t>& rhs)
{
    int count = 0;
    for (size_t i = 0; i < lhs.size(); ++i) {
        if (lhs[i] != rhs[i]) {
            ++count;
        }
    }
    return count;
}

}  // namespace pid_bench

#endif  // PID_COMMON_PID_ACL_BENCH_UTILS_H
