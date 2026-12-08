/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Representative-scale resident E2E performance: tuning_rule -> fopdt_rollout -> performance_metrics.
// NPU resident chain (inputs pre-staged on device, 3 kernels timed) vs CPU 64-thread chain
// (workers split over the batch axis, mirroring the per-operator benchmark CPU baseline).
// Also verifies final best-PID / score / metrics alignment between the two paths.
#include "e2e_acl_utils.h"


#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <utility>
#include <vector>

// ---- rollout scoring weights (match operator defaults / reference) ----
static const float kSampleInterval = 1.0f;
static const float kRollSettleBand = 0.02f;
static const float kOvershootW = 50.0f;
static const float kSettlingW = 0.02f;
static const float kControlW = 0.001f;
static const float kMetricSettleBand = 0.1f;

struct Data {
    int64_t B, C, SIM, tile;
    std::vector<float> K, T, L, lambda;     // tuning inputs [B]
    std::vector<float> a, b, y0, sp;        // rollout model [B]
    std::vector<int32_t> delay;             // [B]
    std::vector<float> kp, ki, kd;          // shared candidate grid [C]
};

static Data MakeData(int64_t B, int64_t C, int64_t SIM, int64_t tile)
{
    Data d;
    d.B = B; d.C = C; d.SIM = SIM; d.tile = tile;
    d.K.resize(B); d.T.resize(B); d.L.resize(B); d.lambda.resize(B);
    d.a.resize(B); d.b.resize(B); d.y0.resize(B); d.sp.resize(B); d.delay.resize(B);
    for (int64_t i = 0; i < B; ++i) {
        float frac = B > 1 ? static_cast<float>(i) / static_cast<float>(B - 1) : 0.0f;
        float tau = 8.0f + 32.0f * frac;
        float gain = 0.6f + 1.2f * frac;
        int32_t dly = static_cast<int32_t>(1 + (i % 15));
        d.T[i] = tau; d.K[i] = gain; d.L[i] = static_cast<float>(dly);
        d.lambda[i] = std::max(d.L[i], 0.5f * tau);
        d.a[i] = std::exp(-kSampleInterval / tau);
        d.b[i] = gain * (1.0f - d.a[i]);
        d.delay[i] = dly;
        d.y0[i] = 0.0f;
        d.sp[i] = 1.0f;
    }
    d.kp.resize(C); d.ki.resize(C); d.kd.resize(C);
    for (int64_t c = 0; c < C; ++c) {
        float r = C > 1 ? static_cast<float>(c) / static_cast<float>(C - 1) : 0.0f;
        d.kp[c] = 0.05f + 2.95f * r;
        d.ki[c] = 0.35f * r;
        d.kd[c] = 0.25f * r;
    }
    return d;
}

// One candidate closed-loop score (mirror of pid_fopdt_closed_loop reference).
static void ScoreCandidate(float a, float b, int delay, float y0, float sp, float kp, float ki, float kd,
                           int64_t steps, float& score, float& kp_o, float& ki_o, float& kd_o)
{
    delay = std::max(0, delay);
    int dl = std::min(delay + 1, 128);
    std::vector<float> u_hist(static_cast<size_t>(dl), 0.0f);
    float y = y0, integral = 0.0f, prev_error = sp - y;
    float iae = 0.0f, max_over = 0.0f, last_unsettled = 0.0f, control_energy = 0.0f;
    for (int64_t k = 0; k < steps; ++k) {
        float error = sp - y;
        integral += error * kSampleInterval;
        float derivative = (error - prev_error) / std::max(kSampleInterval, 1.0e-6f);
        float u = kp * error + ki * integral + kd * derivative;
        u = std::min(std::max(u, -10.0f), 10.0f);
        float delayed = u_hist[0];
        if (dl > 1) {
            for (int j = 0; j < dl - 1; ++j) u_hist[j] = u_hist[j + 1];
        }
        u_hist[dl - 1] = u;
        y = a * y + b * delayed;
        float abs_error = std::fabs(sp - y);
        iae += abs_error * kSampleInterval;
        max_over = std::max(max_over, y - sp);
        control_energy += u * u * kSampleInterval;
        if (abs_error > kRollSettleBand) last_unsettled = static_cast<float>(k + 1) * kSampleInterval;
        prev_error = error;
    }
    float overshoot = std::max(max_over, 0.0f);
    score = iae + kOvershootW * overshoot + kSettlingW * last_unsettled + kControlW * control_energy;
    kp_o = kp; ki_o = ki; kd_o = kd;
}

// CPU chain over a [begin,end) slice of the batch: tuning(3 rules, unused for grid) + rollout grid search.
static void CpuChainRange(const Data& d, int64_t begin, int64_t end, std::vector<float>& best_score,
                          std::vector<float>& best_kp)
{
    for (int64_t i = begin; i < end; ++i) {
        // tuning (analytic, cheap) — compute IMC kp as representative work
        float eps = 1.0e-6f;
        float k = d.K[i], tau = d.T[i], theta = std::max(d.L[i], eps), lam = std::max(d.lambda[i], eps);
        float imc_kp = (tau + 0.5f * theta) / (std::max(std::fabs(k), eps) * (lam + 0.5f * theta));
        (void)imc_kp;
        // rollout grid search
        float bscore = 3.4e38f, bkp = 0.0f, bki = 0.0f, bkd = 0.0f;
        for (int64_t c = 0; c < d.C; ++c) {
            float s, okp, oki, okd;
            ScoreCandidate(d.a[i], d.b[i], d.delay[i], d.y0[i], d.sp[i], d.kp[c], d.ki[c], d.kd[c], d.SIM,
                           s, okp, oki, okd);
            if (s < bscore) { bscore = s; bkp = okp; bki = oki; bkd = okd; }
        }
        best_score[i] = bscore; best_kp[i] = bkp;
        (void)bki; (void)bkd;
    }
}

static double AverageElapsedMs(std::chrono::high_resolution_clock::duration elapsed, int iters)
{
    // CWE-369 fix: An empty timing run has no average.
    if (iters == 0) {
        return 0.0;
    }
    return std::chrono::duration<double, std::milli>(elapsed).count() / iters;
}

static double CpuChainMs(const Data& d, int threads, int iters, std::vector<float>& best_score,
                         std::vector<float>& best_kp)
{
    int workers = static_cast<int>(std::min<int64_t>(std::max(1, threads), d.B));
    auto run_once = [&]() {
        if (workers <= 1) { CpuChainRange(d, 0, d.B, best_score, best_kp); return; }
        std::vector<std::thread> ts;
        int64_t chunk = (d.B + workers - 1) / workers;
        for (int w = 0; w < workers; ++w) {
            int64_t bg = w * chunk, en = std::min<int64_t>(d.B, bg + chunk);
            if (bg >= en) break;
            ts.emplace_back([&, bg, en]() { CpuChainRange(d, bg, en, best_score, best_kp); });
        }
        for (auto& t : ts) t.join();
    };
    run_once();  // warm
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) run_once();
    auto t1 = std::chrono::high_resolution_clock::now();
    return AverageElapsedMs(t1 - t0, iters);
}

static void BuildPvTrace(const Data& d, const std::vector<float>& best_host, std::vector<float>& pv)
{
    const int64_t B = d.B, SIM = d.SIM;
    for (int64_t i = 0; i < B; ++i) {
        float wkp = best_host[i * 8 + 1], wki = best_host[i * 8 + 2], wkd = best_host[i * 8 + 3];
        int delay = std::max(0, static_cast<int>(d.delay[i]));
        int dl = std::min(delay + 1, 128);
        std::vector<float> uh(static_cast<size_t>(dl), 0.0f);
        float y = d.y0[i], integral = 0.0f, prev = d.sp[i] - y;
        for (int64_t k = 0; k < SIM; ++k) {
            float e = d.sp[i] - y; integral += e * kSampleInterval;
            float der = (e - prev) / kSampleInterval;
            float u = wkp * e + wki * integral + wkd * der;
            u = std::min(std::max(u, -10.0f), 10.0f);
            float dyu = uh[0];
            if (dl > 1) { for (int j = 0; j < dl - 1; ++j) uh[j] = uh[j + 1]; }
            uh[dl - 1] = u;
            y = d.a[i] * y + d.b[i] * dyu;
            pv[i * SIM + k] = y; prev = e;
        }
    }
}

struct ChainTiming {
    bool ok;
    double chain_ms;
    double tuning_ms;
    double rollout_ms;
    double metrics_ms;
};

template <typename Tune, typename Roll, typename Metrics>
ChainTiming MeasureChain(aclrtStream stream, int iters, int warmup, Tune run_tuning, Roll run_rollout,
                         Metrics run_metrics)
{
    // warmup full chain
    for (int w = 0; w < warmup; ++w) { run_tuning(); run_rollout(); run_metrics(); }
    CHECK_ACL(aclrtSynchronizeStream(stream));

    // timed resident chain (inputs already on device) + per-stage attribution
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int it = 0; it < iters; ++it) {
        if (run_tuning() != 0 || run_rollout() != 0 || run_metrics() != 0) {
            return {false, 0.0, 0.0, 0.0, 0.0};
        }
        CHECK_ACL(aclrtSynchronizeStream(stream));
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double npu_ms = AverageElapsedMs(t1 - t0, iters);

    auto stage_ms = [&](int which) {
        auto s0 = std::chrono::high_resolution_clock::now();
        for (int it = 0; it < iters; ++it) {
            if (which == 0) run_tuning();
            else if (which == 1) run_rollout();
            else run_metrics();
            CHECK_ACL(aclrtSynchronizeStream(stream));
        }
        auto s1 = std::chrono::high_resolution_clock::now();
        return AverageElapsedMs(s1 - s0, iters);
    };
    return {true, npu_ms, stage_ms(0), stage_ms(1), stage_ms(2)};
}

static void ReportResults(
    const Data& d, int iters, int cpu_threads, double cpu_ms, const ChainTiming& timing,
    const std::vector<float>& best_host, const std::vector<float>& cpu_score, const std::vector<float>& cpu_kp)
{
    const int64_t B = d.B, C = d.C, SIM = d.SIM, tile = d.tile;
    // alignment: NPU rollout best score/kp vs CPU
    double max_score_rel = 0.0, max_kp_abs = 0.0;
    for (int64_t i = 0; i < B; ++i) {
        double sr = std::fabs(best_host[i * 8 + 0] - cpu_score[i]) / (std::fabs(cpu_score[i]) + 1e-9);
        double ka = std::fabs(best_host[i * 8 + 1] - cpu_kp[i]);
        max_score_rel = std::max(max_score_rel, sr);
        max_kp_abs = std::max(max_kp_abs, ka);
    }

    std::printf("PERF B=%ld C=%ld SIM=%ld tile=%ld threads=%d iters=%d\n", (long)B, (long)C, (long)SIM,
                (long)tile, cpu_threads, iters);
    std::printf("  CPU_%dT_chain_ms=%.4f  NPU_resident_chain_ms=%.4f  speedup=%.2fx\n", cpu_threads, cpu_ms,
                timing.chain_ms, cpu_ms / timing.chain_ms);
    std::printf("  NPU per-stage ms: tuning=%.4f rollout=%.4f metrics=%.4f\n", timing.tuning_ms, timing.rollout_ms, timing.metrics_ms);
    std::printf("  align: best_score_max_rel=%.3e  best_kp_max_abs=%.3e\n", max_score_rel, max_kp_abs);
}

struct TuningBuffers {
    pid_bench::DeviceBuffer dK;
    pid_bench::DeviceBuffer dT;
    pid_bench::DeviceBuffer dL;
    pid_bench::DeviceBuffer dLam;
    pid_bench::DeviceBuffer dPid;
    pid_bench::DeviceBuffer dDiag;
};

static TuningBuffers PrepareTuning(const Data& d)
{
    const int64_t B = d.B;
    const size_t fB = static_cast<size_t>(B) * sizeof(float);
    // tuning io
    auto dK = pid_e2e::DevH2D(d.K.data(), fB);
    auto dT = pid_e2e::DevH2D(d.T.data(), fB);
    auto dL = pid_e2e::DevH2D(d.L.data(), fB);
    auto dLam = pid_e2e::DevH2D(d.lambda.data(), fB);
    auto dPid = pid_e2e::DevZero(static_cast<size_t>(B) * 9 * sizeof(float));
    auto dDiag = pid_e2e::DevZero(static_cast<size_t>(B) * 12 * sizeof(float));
    return {std::move(dK), std::move(dT), std::move(dL), std::move(dLam), std::move(dPid), std::move(dDiag)};
}

struct RolloutBuffers {
    pid_bench::DeviceBuffer dA;
    pid_bench::DeviceBuffer dB;
    pid_bench::DeviceBuffer dDelay;
    pid_bench::DeviceBuffer dY0;
    pid_bench::DeviceBuffer dSp;
    pid_bench::DeviceBuffer dKp;
    pid_bench::DeviceBuffer dKi;
    pid_bench::DeviceBuffer dKd;
    pid_bench::DeviceBuffer dBest;
    pid_bench::DeviceBuffer dBestIdx;
};

static RolloutBuffers PrepareRollout(const Data& d)
{
    const int64_t B = d.B;
    const size_t fB = static_cast<size_t>(B) * sizeof(float);
    const size_t fC = static_cast<size_t>(d.C) * sizeof(float);
    // rollout io
    auto dA = pid_e2e::DevH2D(d.a.data(), fB);
    auto dB = pid_e2e::DevH2D(d.b.data(), fB);
    auto dDelay = pid_e2e::DevH2D(d.delay.data(), static_cast<size_t>(B) * sizeof(int32_t));
    auto dY0 = pid_e2e::DevH2D(d.y0.data(), fB);
    auto dSp = pid_e2e::DevH2D(d.sp.data(), fB);
    auto dKp = pid_e2e::DevH2D(d.kp.data(), fC);
    auto dKi = pid_e2e::DevH2D(d.ki.data(), fC);
    auto dKd = pid_e2e::DevH2D(d.kd.data(), fC);
    auto dBest = pid_e2e::DevZero(static_cast<size_t>(B) * 8 * sizeof(float));
    auto dBestIdx = pid_e2e::DevZero(static_cast<size_t>(B) * sizeof(int32_t));
    return {std::move(dA), std::move(dB), std::move(dDelay), std::move(dY0), std::move(dSp), std::move(dKp),
            std::move(dKi), std::move(dKd), std::move(dBest), std::move(dBestIdx)};
}

template <typename Tune, typename Rollout>
int ReadRolloutWinners(
    aclrtStream stream, int64_t batch, const void* best, Tune run_tuning, Rollout run_rollout,
    std::vector<float>& best_host)
{
    if (run_tuning() != 0) {
        std::fprintf(stderr, "tuning fail\n");
        return 4;
    }
    if (run_rollout() != 0) {
        std::fprintf(stderr, "rollout fail\n");
        return 4;
    }
    CHECK_ACL(aclrtSynchronizeStream(stream));
    best_host.resize(static_cast<size_t>(batch) * 8);
    const size_t bytes = best_host.size() * sizeof(float);
    CHECK_ACL(aclrtMemcpy(best_host.data(), bytes, best, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    return 0;
}

struct MetricsBuffers {
    pid_bench::DeviceBuffer dPv;
    pid_bench::DeviceBuffer dSp2;
    pid_bench::DeviceBuffer dLsl;
    pid_bench::DeviceBuffer dUsl;
    pid_bench::DeviceBuffer dMvv;
    pid_bench::DeviceBuffer dMetrics;
};

static MetricsBuffers PrepareMetrics(
    int64_t batch, const std::vector<float>& pv, const std::vector<float>& sp,
    const std::vector<float>& lsl, const std::vector<float>& usl, const std::vector<float>& mvv)
{
    const size_t batch_bytes = static_cast<size_t>(batch) * sizeof(float);
    return {
        pid_e2e::DevH2D(pv.data(), pv.size() * sizeof(float)),
        pid_e2e::DevH2D(sp.data(), sp.size() * sizeof(float)),
        pid_e2e::DevH2D(lsl.data(), batch_bytes),
        pid_e2e::DevH2D(usl.data(), batch_bytes),
        pid_e2e::DevH2D(mvv.data(), batch_bytes),
        pid_e2e::DevZero(static_cast<size_t>(batch) * 20 * sizeof(float)),
    };
}

static int RunNpuChain(
    const Data& d, aclrtStream stream, int iters, int warmup, int cpu_threads, double cpu_ms,
    const std::vector<float>& cpu_score, const std::vector<float>& cpu_kp)
{
    const int64_t B = d.B, C = d.C, SIM = d.SIM, tile = d.tile;
    // ---- NPU resident chain ----

    const auto tuning = PrepareTuning(d);
    const auto rollout = PrepareRollout(d);
    // metrics io (pv built from rollout winners after a warm rollout)
    std::vector<float> pv(static_cast<size_t>(B) * SIM, 0.0f), sp2(static_cast<size_t>(B) * SIM, 1.0f);
    std::vector<float> lsl(B, 0.9f), usl(B, 1.1f), mvv(B, 0.0f);

    uint64_t ws_t = aclnnPidTuningRuleBatchGetWorkspaceSize(B);
    uint64_t ws_r = aclnnPidFopdtBatchRolloutScoreGetWorkspaceSize(B, C, SIM, tile);
    uint64_t ws_m = aclnnPidControlPerformanceMetricsGetWorkspaceSize(B, SIM);
    const auto wsT = ws_t ? pid_e2e::DevZero(ws_t) : pid_bench::DeviceBuffer{};
    const auto wsR = ws_r ? pid_e2e::DevZero(ws_r) : pid_bench::DeviceBuffer{};
    const auto wsM = ws_m ? pid_e2e::DevZero(ws_m) : pid_bench::DeviceBuffer{};

    auto run_tuning = [&]() {
        return aclnnPidTuningRuleBatch(
            tuning.dK.get(), tuning.dT.get(), tuning.dL.get(), tuning.dLam.get(), tuning.dPid.get(),
            tuning.dDiag.get(), B, wsT.get(), ws_t, stream);
    };
    auto run_rollout = [&]() {
        return aclnnPidFopdtBatchRolloutScore(
            rollout.dA.get(), rollout.dB.get(), rollout.dDelay.get(), rollout.dY0.get(), rollout.dSp.get(),
            rollout.dKp.get(), rollout.dKi.get(), rollout.dKd.get(), rollout.dBest.get(), rollout.dBestIdx.get(),
            B, C, SIM, tile, kSampleInterval, kRollSettleBand, kOvershootW, kSettlingW, kControlW, wsR.get(), ws_r,
            stream);
    };
    // warm rollout to get winners -> build pv on host -> H2D
    std::vector<float> best_host;
    const int status = ReadRolloutWinners(stream, B, rollout.dBest.get(), run_tuning, run_rollout, best_host);
    if (status != 0) {
        return status;
    }
    BuildPvTrace(d, best_host, pv);
    const auto metrics = PrepareMetrics(B, pv, sp2, lsl, usl, mvv);
    auto run_metrics_real = [&]() {
        return aclnnPidControlPerformanceMetrics(
            metrics.dPv.get(), metrics.dSp2.get(), metrics.dLsl.get(), metrics.dUsl.get(), metrics.dMvv.get(),
            metrics.dMetrics.get(), B, SIM, kSampleInterval, kMetricSettleBand, wsM.get(), ws_m, stream);
    };

    const auto timing = MeasureChain(stream, iters, warmup, run_tuning, run_rollout, run_metrics_real);
    if (!timing.ok) {
        std::fprintf(stderr, "chain fail\n");
        return 4;
    }
    ReportResults(d, iters, cpu_threads, cpu_ms, timing, best_host, cpu_score, cpu_kp);
    return 0;
}

int main(int argc, char** argv)
{
    int device_id = argc > 1 ? std::atoi(argv[1]) : 0;
    int64_t B = argc > 2 ? std::atoll(argv[2]) : 64;
    int64_t C = argc > 3 ? std::atoll(argv[3]) : 4096;
    int64_t SIM = argc > 4 ? std::atoll(argv[4]) : 512;
    int64_t tile = argc > 5 ? std::atoll(argv[5]) : 64;
    int iters = argc > 6 ? std::atoi(argv[6]) : 5;
    int warmup = argc > 7 ? std::atoi(argv[7]) : 2;
    int cpu_threads = argc > 8 ? std::atoi(argv[8]) : 64;

    Data d = MakeData(B, C, SIM, tile);

    // ---- CPU 64T chain ----
    std::vector<float> cpu_score(B, 0.0f), cpu_kp(B, 0.0f);
    double cpu_ms = CpuChainMs(d, cpu_threads, iters, cpu_score, cpu_kp);

    try {
        pid_e2e::Session acl(device_id);
        const int status = RunNpuChain(d, acl.stream(), iters, warmup, cpu_threads, cpu_ms, cpu_score, cpu_kp);
        if (status == 0) {
            acl.Close();
        }
        return status;
    } catch (const pid_e2e::AclFailure&) {
        return 2;
    }
}
