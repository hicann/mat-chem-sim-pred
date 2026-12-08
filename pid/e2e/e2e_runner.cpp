/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// FOPDT full-chain E2E NPU runner.
// Dispatches one operator stage per invocation, reading/writing raw float32/int32 .bin files.
// Links the 4 prebuilt operator host .so libraries; aclnn entrypoints declared below.
#include "e2e_acl_utils.h"
#include "../pid_fopdt_basis_gemm_fit/op_host/pid_fopdt_basis_gemm_fit_host.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct FileFailure {};

static std::vector<char> ReadAll(const std::string& path)
{
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", path.c_str());
        throw FileFailure{};
    }
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<char> buf(static_cast<size_t>(n));
    if (n > 0 && std::fread(buf.data(), 1, static_cast<size_t>(n), f) != static_cast<size_t>(n)) {
        std::fclose(f);
        std::fprintf(stderr, "short read %s\n", path.c_str());
        throw FileFailure{};
    }
    std::fclose(f);
    return buf;
}

static void WriteAll(const std::string& path, const void* data, size_t bytes)
{
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        throw FileFailure{};
    }
    std::fwrite(data, 1, bytes, f);
    std::fclose(f);
}

static pid_bench::DeviceBuffer DevFromFile(const std::string& path)
{
    const auto host = ReadAll(path);
    return pid_e2e::DevH2D(host.data(), host.size());
}

static void Dump(const std::string& path, void* dev, size_t bytes)
{
    std::vector<char> host(bytes);
    CHECK_ACL(aclrtMemcpy(host.data(), bytes, dev, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    WriteAll(path, host.data(), bytes);
}

static int RunFit(char** argv, const std::string& dir, aclrtStream stream)
{
    const auto P = [&](const char* name) { return dir + "/" + name; };
    int64_t B = std::atoll(argv[3]);
    int64_t C = std::atoll(argv[4]);
    const auto dot = DevFromFile(P("dot.bin"));
    const auto bn = DevFromFile(P("basis_norm.bin"));
    const auto ye = DevFromFile(P("y_energy.bin"));
    const auto bs = pid_e2e::DevZero(static_cast<size_t>(B) * sizeof(float));
    const auto bk = pid_e2e::DevZero(static_cast<size_t>(B) * sizeof(float));
    const auto bi = pid_e2e::DevZero(static_cast<size_t>(B) * sizeof(int32_t));
    uint64_t wss = aclnnPidFopdtBasisGemmFitGetWorkspaceSize(B, C);
    const auto ws = wss > 0 ? pid_e2e::DevZero(wss) : pid_bench::DeviceBuffer{};
    int32_t ret = aclnnPidFopdtBasisGemmFit(dot.get(), bn.get(), ye.get(), bs.get(), bk.get(), bi.get(), B, C, ws.get(), wss, stream);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    if (ret != 0) {
        std::fprintf(stderr, "fit ret=%d\n", ret);
        return 4;
    }
    Dump(P("fit_best_sse.bin"), bs.get(), static_cast<size_t>(B) * sizeof(float));
    Dump(P("fit_best_k.bin"), bk.get(), static_cast<size_t>(B) * sizeof(float));
    Dump(P("fit_best_idx.bin"), bi.get(), static_cast<size_t>(B) * sizeof(int32_t));
    return 0;
}

static int RunTuning(char** argv, const std::string& dir, aclrtStream stream)
{
    const auto P = [&](const char* name) { return dir + "/" + name; };
    int64_t B = std::atoll(argv[3]);
    const auto pg = DevFromFile(P("tune_K.bin"));
    const auto tc = DevFromFile(P("tune_T.bin"));
    const auto dt = DevFromFile(P("tune_L.bin"));
    const auto lv = DevFromFile(P("tune_lambda.bin"));
    const auto pid = pid_e2e::DevZero(static_cast<size_t>(B) * 3 * 3 * sizeof(float));
    const auto diag = pid_e2e::DevZero(static_cast<size_t>(B) * 3 * 4 * sizeof(float));
    uint64_t wss = aclnnPidTuningRuleBatchGetWorkspaceSize(B);
    const auto ws = wss > 0 ? pid_e2e::DevZero(wss) : pid_bench::DeviceBuffer{};
    int32_t ret = aclnnPidTuningRuleBatch(pg.get(), tc.get(), dt.get(), lv.get(), pid.get(), diag.get(), B, ws.get(), wss, stream);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    if (ret != 0) {
        std::fprintf(stderr, "tuning ret=%d\n", ret);
        return 4;
    }
    Dump(P("tune_pid.bin"), pid.get(), static_cast<size_t>(B) * 3 * 3 * sizeof(float));
    Dump(P("tune_diag.bin"), diag.get(), static_cast<size_t>(B) * 3 * 4 * sizeof(float));
    return 0;
}

static int RunRollout(char** argv, const std::string& dir, aclrtStream stream)
{
    const auto P = [&](const char* name) { return dir + "/" + name; };
    int64_t B = std::atoll(argv[3]);
    int64_t C = std::atoll(argv[4]);
    int64_t S = std::atoll(argv[5]);
    int64_t tile = std::atoll(argv[6]);
    const auto a = DevFromFile(P("roll_a.bin"));
    const auto b = DevFromFile(P("roll_b.bin"));
    const auto delay = DevFromFile(P("roll_delay.bin"));
    const auto y0 = DevFromFile(P("roll_y0.bin"));
    const auto sp = DevFromFile(P("roll_sp.bin"));
    const auto kp = DevFromFile(P("roll_kp.bin"));
    const auto ki = DevFromFile(P("roll_ki.bin"));
    const auto kd = DevFromFile(P("roll_kd.bin"));
    const auto br = pid_e2e::DevZero(static_cast<size_t>(B) * 8 * sizeof(float));
    const auto bi = pid_e2e::DevZero(static_cast<size_t>(B) * sizeof(int32_t));
    uint64_t wss = aclnnPidFopdtBatchRolloutScoreGetWorkspaceSize(B, C, S, tile);
    const auto ws = wss > 0 ? pid_e2e::DevZero(wss) : pid_bench::DeviceBuffer{};
    int32_t ret = aclnnPidFopdtBatchRolloutScore(a.get(), b.get(), delay.get(), y0.get(), sp.get(), kp.get(), ki.get(), kd.get(), br.get(), bi.get(), B, C, S, tile,
                                                 1.0f, 0.02f, 50.0f, 0.02f, 0.001f, ws.get(), wss, stream);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    if (ret != 0) {
        std::fprintf(stderr, "rollout ret=%d\n", ret);
        return 4;
    }
    Dump(P("roll_best_result.bin"), br.get(), static_cast<size_t>(B) * 8 * sizeof(float));
    Dump(P("roll_best_idx.bin"), bi.get(), static_cast<size_t>(B) * sizeof(int32_t));
    return 0;
}

static int RunMetrics(char** argv, const std::string& dir, aclrtStream stream)
{
    const auto P = [&](const char* name) { return dir + "/" + name; };
    int64_t B = std::atoll(argv[3]);
    int64_t N = std::atoll(argv[4]);
    const auto pv = DevFromFile(P("perf_pv.bin"));
    const auto sp = DevFromFile(P("perf_sp.bin"));
    const auto lsl = DevFromFile(P("perf_lsl.bin"));
    const auto usl = DevFromFile(P("perf_usl.bin"));
    const auto mvv = DevFromFile(P("perf_mvv.bin"));
    const auto metrics = pid_e2e::DevZero(static_cast<size_t>(B) * 20 * sizeof(float));
    uint64_t wss = aclnnPidControlPerformanceMetricsGetWorkspaceSize(B, N);
    const auto ws = wss > 0 ? pid_e2e::DevZero(wss) : pid_bench::DeviceBuffer{};
    int32_t ret = aclnnPidControlPerformanceMetrics(pv.get(), sp.get(), lsl.get(), usl.get(), mvv.get(), metrics.get(), B, N, 1.0f, 0.1f, ws.get(), wss,
                                                    stream);
    CHECK_ACL(aclrtSynchronizeStream(stream));
    if (ret != 0) {
        std::fprintf(stderr, "metrics ret=%d\n", ret);
        return 4;
    }
    Dump(P("perf_metrics.bin"), metrics.get(), static_cast<size_t>(B) * 20 * sizeof(float));
    return 0;
}

static int RunStage(int argc, char** argv)
{
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <stage> <dir> [dims...]\n", argv[0]);
        return 1;
    }
    const std::string stage = argv[1];
    const std::string dir = argv[2];
    const char* device = std::getenv("E2E_DEVICE");
    pid_e2e::Session acl(device == nullptr ? 0 : std::atoi(device));
    const auto stream = acl.stream();
    int status = 1;
    if (stage == "fit" && argc >= 5) {
        status = RunFit(argv, dir, stream);
    } else if (stage == "tuning" && argc >= 4) {
        status = RunTuning(argv, dir, stream);
    } else if (stage == "rollout" && argc >= 7) {
        status = RunRollout(argv, dir, stream);
    } else if (stage == "metrics" && argc >= 5) {
        status = RunMetrics(argv, dir, stream);
    } else {
        std::fprintf(stderr, "unknown stage %s\n", stage.c_str());
    }
    if (status == 0) {
        CHECK_ACL(aclrtSynchronizeStream(stream));
        acl.Close();
        std::fprintf(stderr, "stage %s OK\n", stage.c_str());
    }
    return status;
}

int main(int argc, char** argv)
{
    try {
        return RunStage(argc, argv);
    } catch (const pid_e2e::AclFailure&) {
        return 2;
    } catch (const FileFailure&) {
        return 3;
    }
}
