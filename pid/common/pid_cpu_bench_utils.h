/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PID_COMMON_PID_CPU_BENCH_UTILS_H
#define PID_COMMON_PID_CPU_BENCH_UTILS_H

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace pid_bench {

using Clock = std::chrono::steady_clock;

inline double MsSince(Clock::time_point start, Clock::time_point end)
{
    return std::chrono::duration<double, std::milli>(end - start).count();
}

inline int ResolveThreadCount(int requested)
{
    if (requested > 0) {
        return requested;
    }
    const unsigned int hardware_threads = std::thread::hardware_concurrency();
    return hardware_threads == 0 ? 1 : static_cast<int>(hardware_threads);
}

template <typename Work>
double MeasureIterations(int iters, Work&& work)
{
    const auto start = Clock::now();
    for (int i = 0; i < iters; ++i) {
        work(i);
    }
    return MsSince(start, Clock::now()) / static_cast<double>(iters);
}

template <typename Work>
double MeasureEachIteration(int iters, Work&& work)
{
    double elapsed_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        const auto start = Clock::now();
        work(i);
        elapsed_ms += MsSince(start, Clock::now());
    }
    return elapsed_ms / static_cast<double>(iters);
}

namespace detail {

class RangeWorkers {
public:
    template <typename ComputeRange>
    RangeWorkers(int64_t work_items, int worker_count, ComputeRange& compute, bool notify_each_worker)
        : worker_count_(worker_count), notify_each_worker_(notify_each_worker)
    {
        // CWE-369 fix: Reject an empty worker pool before partitioning work.
        if (worker_count == 0) {
            throw std::invalid_argument("worker count must be nonzero");
        }
        workers_.reserve(static_cast<size_t>(worker_count));
        try {
            for (int worker = 0; worker < worker_count; ++worker) {
                const int64_t begin = work_items * worker / worker_count;
                const int64_t end = work_items * (worker + 1) / worker_count;
                workers_.emplace_back([this, &compute, begin, end]() {
                    int seen_epoch = 0;
                    while (WaitForWork(seen_epoch)) {
                        compute(begin, end);
                        FinishWork();
                    }
                });
            }
        } catch (...) {
            Stop();
            throw;
        }
    }

    ~RangeWorkers()
    {
        Stop();
    }

    void Run()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            completed_ = 0;
            ++epoch_;
        }
        start_cv_.notify_all();
        std::unique_lock<std::mutex> lock(mutex_);
        done_cv_.wait(lock, [&]() { return completed_ == worker_count_; });
    }

private:
    bool WaitForWork(int& seen_epoch)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        start_cv_.wait(lock, [&]() { return stop_ || epoch_ != seen_epoch; });
        seen_epoch = epoch_;
        return !stop_;
    }

    void FinishWork()
    {
        std::lock_guard<std::mutex> lock(mutex_);
        ++completed_;
        if (notify_each_worker_ || completed_ == worker_count_) {
            done_cv_.notify_one();
        }
    }

    void Stop()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        start_cv_.notify_all();
        for (auto& worker : workers_) {
            worker.join();
        }
    }

    const int worker_count_;
    const bool notify_each_worker_;
    std::mutex mutex_;
    std::condition_variable start_cv_;
    std::condition_variable done_cv_;
    int epoch_ = 0;
    int completed_ = 0;
    bool stop_ = false;
    std::vector<std::thread> workers_;
};

}  // namespace detail

template <typename ComputeRange, typename ReadGuard>
double MeasureCpuMs(
    int64_t work_items, int threads, int iters, const char* guard_label, ComputeRange&& compute,
    ReadGuard&& read_guard, bool notify_each_worker = false)
{
    const int worker_count = static_cast<int>(std::min<int64_t>(std::max(1, threads), work_items));
    volatile double guard = 0.0;
    double elapsed_ms;
    if (worker_count <= 1) {
        elapsed_ms = MeasureIterations(iters, [&](int i) {
            compute(0, work_items);
            guard += read_guard(i);
        });
    } else {
        detail::RangeWorkers workers(work_items, worker_count, compute, notify_each_worker);
        elapsed_ms = MeasureIterations(iters, [&](int i) {
            workers.Run();
            guard += read_guard(i);
        });
    }
    if (guard_label != nullptr) {
        std::cout << guard_label << "=" << guard << std::endl;
    }
    return elapsed_ms;
}

template <typename Work>
void RunParallelRanges(int64_t total, int threads, Work&& compute)
{
    const int count = static_cast<int>(std::min<int64_t>(std::max(1, threads), total));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(count));
    auto join = [&]() {
        for (auto& worker : workers) {
            worker.join();
        }
    };
    try {
        for (int worker = 0; worker < count; ++worker) {
            const int64_t begin = total * worker / count;
            const int64_t end = total * (worker + 1) / count;
            workers.emplace_back([&, begin, end]() { compute(begin, end); });
        }
    } catch (...) {
        join();
        throw;
    }
    join();
}

template <typename Task>
void RunParallelTasks(int64_t total, int threads, Task&& compute)
{
    RunParallelRanges(total, threads, [&](int64_t begin, int64_t end) {
        for (int64_t task = begin; task < end; ++task) {
            compute(task);
        }
    });
}

}  // namespace pid_bench

#endif  // PID_COMMON_PID_CPU_BENCH_UTILS_H
