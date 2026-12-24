/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Minimal ACL smoke for MaceConvTpFused: one path (d_in, d_out) with one 4-edge tile, checked against
// the closed-form tensor product on the host. The plan and index tables are built here for the
// single-path case; reference/reference.py is the full builder.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "acl/acl.h"
#include "mace_conv_tp_fused_host.h"
#include "../../mace_conv_tp_fused_tiling.h"

namespace
{
constexpr uint32_t MUL = 128;
constexpr uint32_t TILE = 4;
constexpr uint32_t PLAN_WORDS = 128;

void Check(aclError value, const char* name)
{
    if (value != ACL_SUCCESS)
    {
        std::fprintf(stderr, "%s failed (%d)\n", name, static_cast<int>(value));
        std::exit(1);
    }
}

void CopyIn(void** device, const void* host, size_t bytes)
{
    Check(aclrtMalloc(device, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "malloc");
    Check(aclrtMemcpy(*device, bytes, host, bytes, ACL_MEMCPY_HOST_TO_DEVICE), "copy in");
}

struct Plan
{
    std::vector<uint32_t> words;
    std::vector<uint32_t> idx;
};

Plan BuildPlan(uint32_t dIn, uint32_t dOut)
{
    Plan plan;
    const uint32_t K = dOut * dIn;
    for (uint32_t d : {1U, 3U, 5U, 7U})  // A: planar -> interleaved
        for (uint32_t i = 0U; i < d * MUL; ++i) plan.idx.push_back(((i % d) * MUL + i / d) * 4U);
    for (uint32_t d : {1U, 3U, 5U, 7U})  // B: interleaved -> planar
        for (uint32_t p = 0U; p < d * MUL; ++p) plan.idx.push_back(((p % MUL) * d + p / MUL) * 4U);
    for (uint32_t d : {2U, 3U})  // X: (j, edge, u) <-> (u, j)
        for (uint32_t j = 0U; j < d; ++j)
            for (uint32_t u = 0U; u < MUL; ++u) plan.idx.push_back((u * d + j) * 4U);
    for (uint32_t c = 0U; c < K; ++c)  // broadcast: (coefficient, edge) twice
        for (uint32_t e = 0U; e < TILE; ++e)
            for (uint32_t repeat = 0U; repeat < 2U; ++repeat) plan.idx.push_back((e * K + c) * 4U);
    const uint32_t kPad = (K + 7U) / 8U * 8U;
    for (uint32_t slot = 0U; slot < 2U; ++slot)  // grad_Yt rows: partial sums 2e and 2e+1
        for (uint32_t e = 0U; e < TILE; ++e)
        {
            for (uint32_t c = 0U; c < K; ++c) plan.idx.push_back((c * 8U + 2U * e + slot) * 4U);
            for (uint32_t pad = K; pad < kPad; ++pad) plan.idx.push_back(0U);
        }
    plan.words.assign(PLAN_WORDS, 0U);
    plan.words[0] = 1U;          // nPaths
    plan.words[1] = 1U;          // nBlocks
    plan.words[2] = 1U;          // nIn1
    plan.words[3] = MUL * dIn;   // dimIn1
    plan.words[4] = MUL * dOut;  // dimOut
    plan.words[5] = K;           // ytLen
    plan.words[6] = MUL;
    plan.words[7] = static_cast<uint32_t>(plan.idx.size());
    plan.words[8] = 8U * K;  // nBcast
    plan.words[9] = kPad;
    plan.words[11] = dIn;   // inDesc[0] = {xOff = 0, dIn}
    plan.words[14] = dOut;  // block[0] = {dOut, outOff, inBlk, wOff, ytOff, pathIdx, bcastOff}
    return plan;
}

// Exercise the same validation as the kernel without submitting invalid device work.
struct TableView
{
    const std::vector<uint32_t>& words;
    uint32_t GetValue(uint32_t i) const { return words.at(i); }
};

bool CheckPlanGuard()
{
    Plan plan = BuildPlan(3, 3);
    TableView words{plan.words}, indices{plan.idx};
    auto valid = [&]() { return MctPlanValid(words, indices, 384, 384, 1, 9, plan.words[7]); };
    if (!valid()) return false;
    for (uint32_t field : {1U, 2U, 7U, 8U, 9U, 10U, 11U, 14U, 15U, 16U, 17U, 18U, 19U, 20U})
    {
        const auto saved = plan.words[field];
        plan.words[field] = field == 7U ? 8U : UINT32_MAX;
        if (valid()) return false;
        plan.words[field] = saved;
    }
    for (uint32_t offset : {MCT_OFF_BCAST, MCT_OFF_BCAST + 72U, MCT_OFF_X + MctIdxXOff(3), MCT_OFF_B + MctIdxOff(3)})
    {
        const auto saved = plan.idx[offset];
        plan.idx[offset] = UINT32_MAX - 3U;
        if (valid()) return false;
        plan.idx[offset] = saved;
    }
    return valid();
}

float Sample(uint32_t index) { return static_cast<float>(std::sin(0.37 * static_cast<double>(index) + 1.3)); }

// One 4-edge tile of a single-path tensor product.
struct Case
{
    uint32_t dIn = 0U;
    uint32_t dOut = 0U;
    uint32_t K = 0U;  // ytLen
    int64_t dimIn1 = 0;
    int64_t dimOut = 0;
    int64_t nIdx = 0;
    std::vector<float> x, yt, w, gradOut;
};

void Fill(std::vector<float>& values, uint32_t offset)
{
    for (size_t i = 0U; i < values.size(); ++i)
    {
        values[i] = Sample(static_cast<uint32_t>(i) + offset);
    }
}

Case MakeCase(uint32_t dIn, uint32_t dOut, const Plan& plan)
{
    Case c;
    c.dIn = dIn;
    c.dOut = dOut;
    c.K = dOut * dIn;
    c.dimIn1 = static_cast<int64_t>(MUL) * dIn;
    c.dimOut = static_cast<int64_t>(MUL) * dOut;
    c.nIdx = static_cast<int64_t>(plan.idx.size());
    c.x.resize(TILE * static_cast<size_t>(c.dimIn1));
    c.yt.resize(TILE * c.K);
    c.w.resize(TILE * MUL);
    c.gradOut.resize(TILE * static_cast<size_t>(c.dimOut));
    Fill(c.x, 0U);
    Fill(c.yt, 5000U);
    Fill(c.w, 9000U);
    Fill(c.gradOut, 13000U);
    return c;
}

struct Buffers
{
    void* device[10] = {};  // x, yt, w, plan, idx, out, gradOut, gradX, gradW, gradYt
    void* workspace = nullptr;
    uint64_t workspaceBytes = 0U;
};

void Upload(const Case& c, const Plan& plan, Buffers& b)
{
    const size_t floats = sizeof(float);
    CopyIn(&b.device[0], c.x.data(), c.x.size() * floats);
    CopyIn(&b.device[1], c.yt.data(), c.yt.size() * floats);
    CopyIn(&b.device[2], c.w.data(), c.w.size() * floats);
    CopyIn(&b.device[3], plan.words.data(), plan.words.size() * sizeof(uint32_t));
    CopyIn(&b.device[4], plan.idx.data(), plan.idx.size() * sizeof(uint32_t));
    CopyIn(&b.device[6], c.gradOut.data(), c.gradOut.size() * floats);
    const size_t outBytes = TILE * static_cast<size_t>(c.dimOut) * floats;
    Check(aclrtMalloc(&b.device[5], outBytes, ACL_MEM_MALLOC_HUGE_FIRST), "out");
    Check(aclrtMalloc(&b.device[7], TILE * static_cast<size_t>(c.dimIn1) * floats, ACL_MEM_MALLOC_HUGE_FIRST), "gradX");
    Check(aclrtMalloc(&b.device[8], TILE * MUL * floats, ACL_MEM_MALLOC_HUGE_FIRST), "gradW");
    Check(aclrtMalloc(&b.device[9], TILE * c.K * floats, ACL_MEM_MALLOC_HUGE_FIRST), "gradYt");
    b.workspaceBytes = aclnnMaceConvTpFusedForwardGetWorkspaceSize(TILE, c.dimIn1, c.dimOut, 1, c.K, c.nIdx);
    Check(aclrtMalloc(&b.workspace, b.workspaceBytes, ACL_MEM_MALLOC_HUGE_FIRST), "workspace");
}

void Download(void* device, std::vector<float>& host)
{
    const size_t bytes = host.size() * sizeof(float);
    Check(aclrtMemcpy(host.data(), bytes, device, bytes, ACL_MEMCPY_DEVICE_TO_HOST), "copy out");
}

// Launches forward and backward, including two calls that must be rejected; returns the failures.
size_t Launch(const Case& c, const Buffers& b, aclrtStream stream)
{
    const auto forward = [&](uint64_t workspaceSize, void* xPointer)
    {
        return aclnnMaceConvTpFusedForward(xPointer, b.device[1], b.device[2], b.device[3], b.device[4], b.device[5],
                                           TILE, c.dimIn1, c.dimOut, 1, c.K, c.nIdx, b.workspace, workspaceSize,
                                           stream);
    };
    size_t failures = 0U;
    if (forward(0U, b.device[0]) != ACL_ERROR_INVALID_PARAM ||
        forward(b.workspaceBytes, nullptr) != ACL_ERROR_INVALID_PARAM)
    {
        std::fprintf(stderr, "forward did not reject invalid parameters\n");
        ++failures;
    }
    if (forward(b.workspaceBytes, b.device[0]) != ACL_SUCCESS)
    {
        std::fprintf(stderr, "forward launch failed\n");
        ++failures;
    }
    if (aclnnMaceConvTpFusedBackward(b.device[6], b.device[0], b.device[1], b.device[2], b.device[3], b.device[4],
                                     b.device[7], b.device[8], b.device[9], TILE, c.dimIn1, c.dimOut, 1, c.K, c.nIdx,
                                     b.workspace, b.workspaceBytes, stream) != ACL_SUCCESS)
    {
        std::fprintf(stderr, "backward launch failed\n");
        ++failures;
    }
    Check(aclrtSynchronizeStream(stream), "sync");
    return failures;
}

struct Errors
{
    size_t mismatches = 0U;
    double out = 0.0;
    double gradX = 0.0;
    double gradW = 0.0;
    double gradYt = 0.0;
};

// NaN never passes the comparison, so nan_count stays inside mismatches.
void Compare(float got, double want, Errors& errors, double Errors::* maxErr)
{
    const double err = std::fabs(static_cast<double>(got) - want);
    if (!(err <= 5e-5 * (1.0 + std::fabs(want))))
    {
        ++errors.mismatches;
    }
    if (err > errors.*maxErr)
    {
        errors.*maxErr = err;
    }
}

struct Outputs
{
    std::vector<float> out, gradX, gradW, gradYt;
};

// grad_x sums over m, grad_yt sums over u, grad_w sums over m: accumulate the wanted values
// across the loops and compare each output element once.
Errors Verify(const Case& c, const Outputs& got)
{
    Errors errors;
    std::vector<double> gradXWanted(c.dIn);
    std::vector<double> gradYtWanted(c.K);
    for (uint32_t e = 0U; e < TILE; ++e)
    {
        std::fill(gradYtWanted.begin(), gradYtWanted.end(), 0.0);
        for (uint32_t u = 0U; u < MUL; ++u)
        {
            std::fill(gradXWanted.begin(), gradXWanted.end(), 0.0);
            double gradWanted = 0.0;
            const double wu = c.w[e * MUL + u];
            for (uint32_t m = 0U; m < c.dOut; ++m)
            {
                double contracted = 0.0;
                const double gj = c.gradOut[e * c.dimOut + u * c.dOut + m];
                for (uint32_t j = 0U; j < c.dIn; ++j)
                {
                    const double xj = c.x[e * c.dimIn1 + u * c.dIn + j];
                    const double yj = c.yt[e * c.K + m * c.dIn + j];
                    contracted += xj * yj;
                    gradXWanted[j] += wu * yj * gj;
                    gradYtWanted[m * c.dIn + j] += wu * xj * gj;
                }
                Compare(got.out[e * c.dimOut + u * c.dOut + m], wu * contracted, errors, &Errors::out);
                gradWanted += gj * contracted;
            }
            for (uint32_t j = 0U; j < c.dIn; ++j)
            {
                Compare(got.gradX[e * c.dimIn1 + u * c.dIn + j], gradXWanted[j], errors, &Errors::gradX);
            }
            Compare(got.gradW[e * MUL + u], gradWanted, errors, &Errors::gradW);
        }
        for (uint32_t k = 0U; k < c.K; ++k)
        {
            Compare(got.gradYt[e * c.K + k], gradYtWanted[k], errors, &Errors::gradYt);
        }
    }
    return errors;
}

void Release(Buffers& b)
{
    aclrtFree(b.workspace);
    for (void* pointer : b.device)
    {
        aclrtFree(pointer);
    }
}

// Returns the number of failures.
size_t RunCase(aclrtStream stream, uint32_t dIn, uint32_t dOut)
{
    const Plan plan = BuildPlan(dIn, dOut);
    const Case c = MakeCase(dIn, dOut, plan);
    Buffers buffers;
    Upload(c, plan, buffers);
    size_t failures = Launch(c, buffers, stream);
    Outputs got;
    got.out.resize(TILE * static_cast<size_t>(c.dimOut));
    got.gradX.resize(TILE * static_cast<size_t>(c.dimIn1));
    got.gradW.resize(TILE * MUL);
    got.gradYt.resize(TILE * c.K);
    Download(buffers.device[5], got.out);
    Download(buffers.device[7], got.gradX);
    Download(buffers.device[8], got.gradW);
    Download(buffers.device[9], got.gradYt);
    const Errors errors = Verify(c, got);
    failures += errors.mismatches;
    Release(buffers);
    std::printf(
        "d_in=%u d_out=%u numEdges=%u nIdx=%lld: mismatches=%zu max_abs_err out=%.3e grad_x=%.3e "
        "grad_w=%.3e grad_yt=%.3e: %s\n",
        dIn, dOut, TILE, static_cast<long long>(c.nIdx), errors.mismatches, errors.out, errors.gradX, errors.gradW,
        errors.gradYt, failures == 0U ? "PASS" : "FAIL");
    return failures;
}
}  // namespace

int main(int argc, char** argv)
{
    if (!CheckPlanGuard())
    {
        std::fprintf(stderr, "ConvTP plan guard regression\n");
        return 1;
    }
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    Check(aclInit(nullptr), "init");
    Check(aclrtSetDevice(device), "device");
    aclrtStream stream = nullptr;
    Check(aclrtCreateStream(&stream), "stream");
    size_t failures = RunCase(stream, 1U, 1U);
    failures += RunCase(stream, 3U, 3U);
    aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return failures == 0U ? 0 : 10;
}
