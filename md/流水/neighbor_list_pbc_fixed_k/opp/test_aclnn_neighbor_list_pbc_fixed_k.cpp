/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_neighbor_list_pbc_fixed_k.h"
#include "../../../../common/inc/opp_smoke.h"

#include <acl/acl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

struct RefOut
{
    std::vector<int32_t> idx;
    std::vector<float> dist;
    std::vector<int32_t> num;
};

static void InvertCell3x3(const std::vector<float>& box, int64_t bi, double (&cell)[9], double (&inv)[9])
{
    for (int t = 0; t < 9; ++t)
    {
        cell[t] = static_cast<double>(box[static_cast<size_t>(bi * 9 + t)]);
    }
    const double det = cell[0] * (cell[4] * cell[8] - cell[5] * cell[7]) -
                       cell[1] * (cell[3] * cell[8] - cell[5] * cell[6]) +
                       cell[2] * (cell[3] * cell[7] - cell[4] * cell[6]);
    if (det == 0.0)
    {
        throw std::runtime_error("singular box matrix");
    }
    const double invDet = 1.0 / det;
    inv[0] = (cell[4] * cell[8] - cell[5] * cell[7]) * invDet;
    inv[1] = (cell[2] * cell[7] - cell[1] * cell[8]) * invDet;
    inv[2] = (cell[1] * cell[5] - cell[2] * cell[4]) * invDet;
    inv[3] = (cell[5] * cell[6] - cell[3] * cell[8]) * invDet;
    inv[4] = (cell[0] * cell[8] - cell[2] * cell[6]) * invDet;
    inv[5] = (cell[2] * cell[3] - cell[0] * cell[5]) * invDet;
    inv[6] = (cell[3] * cell[7] - cell[4] * cell[6]) * invDet;
    inv[7] = (cell[1] * cell[6] - cell[0] * cell[7]) * invDet;
    inv[8] = (cell[0] * cell[4] - cell[1] * cell[3]) * invDet;
}

static void ComputeAtomRef(int64_t bi, int64_t i, int64_t n, int64_t k, float rCut, const std::vector<float>& pos,
                           const double (&cell)[9], const double (&inv)[9],
                           std::vector<std::pair<double, int32_t>>& cand, RefOut& out)
{
    const double xi = pos[static_cast<size_t>((bi * n + i) * 3 + 0)];
    const double yi = pos[static_cast<size_t>((bi * n + i) * 3 + 1)];
    const double zi = pos[static_cast<size_t>((bi * n + i) * 3 + 2)];
    cand.clear();
    for (int64_t j = 0; j < n; ++j)
    {
        if (i == j)
        {
            continue;
        }
        const double dx = pos[static_cast<size_t>((bi * n + j) * 3 + 0)] - xi;
        const double dy = pos[static_cast<size_t>((bi * n + j) * 3 + 1)] - yi;
        const double dz = pos[static_cast<size_t>((bi * n + j) * 3 + 2)] - zi;
        double fx = dx * inv[0] + dy * inv[3] + dz * inv[6];
        double fy = dx * inv[1] + dy * inv[4] + dz * inv[7];
        double fz = dx * inv[2] + dy * inv[5] + dz * inv[8];
        fx -= std::nearbyint(fx);
        fy -= std::nearbyint(fy);
        fz -= std::nearbyint(fz);
        const double rx = fx * cell[0] + fy * cell[3] + fz * cell[6];
        const double ry = fx * cell[1] + fy * cell[4] + fz * cell[7];
        const double rz = fx * cell[2] + fy * cell[5] + fz * cell[8];
        const double d = std::sqrt(rx * rx + ry * ry + rz * rz);
        if (d < static_cast<double>(rCut))
        {
            cand.emplace_back(d, static_cast<int32_t>(j));
        }
    }
    std::sort(cand.begin(), cand.end(), [](const auto& u, const auto& v) {
        return (u.first != v.first) ? (u.first < v.first) : (u.second < v.second);
    });
    const int64_t cnt = std::min<int64_t>(static_cast<int64_t>(cand.size()), k);
    out.num[static_cast<size_t>(bi * n + i)] = static_cast<int32_t>(cnt);
    for (int64_t s = 0; s < cnt; ++s)
    {
        const size_t dst = static_cast<size_t>((bi * n + i) * k + s);
        out.idx[dst] = cand[static_cast<size_t>(s)].second;
        out.dist[dst] = static_cast<float>(cand[static_cast<size_t>(s)].first);
    }
}

static RefOut ComputeRef(int64_t b, int64_t n, int64_t k, float rCut,
                         const std::vector<float>& pos, const std::vector<float>& box)
{
    RefOut out;
    out.idx.assign(static_cast<size_t>(b * n * k), -1);
    out.dist.assign(static_cast<size_t>(b * n * k), std::numeric_limits<float>::infinity());
    out.num.assign(static_cast<size_t>(b * n), 0);

    std::vector<std::pair<double, int32_t>> cand;
    cand.reserve(static_cast<size_t>(n));
    for (int64_t bi = 0; bi < b; ++bi)
    {
        double cell[9];
        double inv[9];
        InvertCell3x3(box, bi, cell, inv);
        for (int64_t i = 0; i < n; ++i)
        {
            ComputeAtomRef(bi, i, n, k, rCut, pos, cell, inv, cand, out);
        }
    }
    return out;
}

static aclTensor* MakeTensor(const std::vector<int64_t>& shape, aclDataType dt, void* devPtr)
{
    std::vector<int64_t> strides(shape.size());
    int64_t s = 1;
    for (size_t i = shape.size(); i > 0; --i)
    {
        strides[i - 1] = s;
        s *= shape[i - 1];
    }
    aclTensor* t = aclCreateTensor(shape.data(), shape.size(), dt, strides.data(), 0, ACL_FORMAT_ND,
                                   shape.data(), shape.size(), devPtr);
    if (t == nullptr)
    {
        throw std::runtime_error("aclCreateTensor failed");
    }
    return t;
}

static void VerifyRefOut(const RefOut& ref, const std::vector<int32_t>& gotIdx, const std::vector<float>& gotDist,
                         const std::vector<int32_t>& gotNum, bool checkDistOnly)
{
    for (size_t i = 0; i < ref.num.size(); ++i)
    {
        if (gotNum[i] != ref.num[i])
        {
            std::fprintf(stderr, "num mismatch at %zu: %d != %d\n", i, gotNum[i], ref.num[i]);
            throw std::runtime_error("num mismatch");
        }
    }
    for (size_t i = 0; i < ref.idx.size(); ++i)
    {
        if (!checkDistOnly && gotIdx[i] != ref.idx[i])
        {
            std::fprintf(stderr, "idx mismatch at %zu: %d != %d\n", i, gotIdx[i], ref.idx[i]);
            throw std::runtime_error("idx mismatch");
        }
        if (ref.idx[i] == -1)
        {
            if (gotIdx[i] != -1 || !std::isinf(gotDist[i]) || gotDist[i] <= 0.0F)
            {
                std::fprintf(stderr, "empty slot mismatch at %zu: idx=%d dist=%g\n", i, gotIdx[i], gotDist[i]);
                throw std::runtime_error("empty slot mismatch");
            }
        }
        else if (!std::isfinite(gotDist[i]) || std::fabs(gotDist[i] - ref.dist[i]) > 1e-3F)
        {
            std::fprintf(stderr, "dist mismatch at %zu: %g != %g\n", i, gotDist[i], ref.dist[i]);
            throw std::runtime_error("dist mismatch");
        }
    }
}

struct CaseDevState
{
    void* dPos = nullptr;
    void* dBox = nullptr;
    void* dIdx = nullptr;
    void* dDist = nullptr;
    void* dNum = nullptr;
    void* dWs = nullptr;
    aclTensor* tPos = nullptr;
    aclTensor* tBox = nullptr;
    aclTensor* tIdx = nullptr;
    aclTensor* tDist = nullptr;
    aclTensor* tNum = nullptr;
};

static void AllocCaseState(int64_t b, int64_t n, int64_t k, const std::vector<float>& pos,
                           const std::vector<float>& box, size_t idxBytes, size_t distBytes,
                           size_t numBytes, CaseDevState& st)
{
    const size_t posBytes = pos.size() * sizeof(float);
    const size_t boxBytes = box.size() * sizeof(float);
    opp_smoke::Check(aclrtMalloc(&st.dPos, posBytes, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc pos");
    opp_smoke::Check(aclrtMalloc(&st.dBox, boxBytes, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc box");
    opp_smoke::Check(aclrtMalloc(&st.dIdx, idxBytes, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc idx");
    opp_smoke::Check(aclrtMalloc(&st.dDist, distBytes, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc dist");
    opp_smoke::Check(aclrtMalloc(&st.dNum, numBytes, ACL_MEM_MALLOC_NORMAL_ONLY), "malloc num");
    opp_smoke::Check(aclrtMemcpy(st.dPos, posBytes, pos.data(), posBytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d pos");
    opp_smoke::Check(aclrtMemcpy(st.dBox, boxBytes, box.data(), boxBytes, ACL_MEMCPY_HOST_TO_DEVICE), "h2d box");
    opp_smoke::Check(aclrtMemset(st.dIdx, idxBytes, 0x5A, idxBytes), "memset idx");
    opp_smoke::Check(aclrtMemset(st.dDist, distBytes, 0x5A, distBytes), "memset dist");
    opp_smoke::Check(aclrtMemset(st.dNum, numBytes, 0x5A, numBytes), "memset num");
    st.tPos = MakeTensor({b, n, 3}, ACL_FLOAT, st.dPos);
    st.tBox = MakeTensor({b, 3, 3}, ACL_FLOAT, st.dBox);
    st.tIdx = MakeTensor({b, n, k}, ACL_INT32, st.dIdx);
    st.tDist = MakeTensor({b, n, k}, ACL_FLOAT, st.dDist);
    st.tNum = MakeTensor({b, n}, ACL_INT32, st.dNum);
}

static void ReleaseCaseState(const CaseDevState& st)
{
    aclDestroyTensor(st.tPos);
    aclDestroyTensor(st.tBox);
    aclDestroyTensor(st.tIdx);
    aclDestroyTensor(st.tDist);
    aclDestroyTensor(st.tNum);
    if (st.dWs != nullptr)
    {
        (void)aclrtFree(st.dWs);
    }
    (void)aclrtFree(st.dNum);
    (void)aclrtFree(st.dDist);
    (void)aclrtFree(st.dIdx);
    (void)aclrtFree(st.dBox);
    (void)aclrtFree(st.dPos);
}

static void ExecuteCaseDevice(aclrtStream stream, int64_t b, int64_t n, int64_t k, float rCut,
                              const std::vector<float>& pos, const std::vector<float>& box,
                              std::vector<int32_t>& gotIdx, std::vector<float>& gotDist, std::vector<int32_t>& gotNum)
{
    const size_t idxBytes = gotIdx.size() * sizeof(int32_t);
    const size_t distBytes = gotDist.size() * sizeof(float);
    const size_t numBytes = gotNum.size() * sizeof(int32_t);
    CaseDevState st{};
    AllocCaseState(b, n, k, pos, box, idxBytes, distBytes, numBytes, st);
    uint64_t wsBytes = 0;
    aclOpExecutor* executor = nullptr;
    opp_smoke::Check(aclnnNeighborListPbcFixedKGetWorkspaceSize(
                         st.tPos, st.tBox, static_cast<double>(rCut), k, st.tIdx, st.tDist, st.tNum,
                         &wsBytes, &executor),
                     "GetWorkspaceSize");
    if (wsBytes > 0)
    {
        opp_smoke::Check(aclrtMalloc(&st.dWs, static_cast<size_t>(wsBytes), ACL_MEM_MALLOC_NORMAL_ONLY), "malloc ws");
    }
    opp_smoke::Check(aclnnNeighborListPbcFixedK(st.dWs, wsBytes, executor, stream), "aclnn launch");
    opp_smoke::Check(aclrtSynchronizeStream(stream), "sync");
    opp_smoke::Check(aclrtMemcpy(gotIdx.data(), idxBytes, st.dIdx, idxBytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h idx");
    opp_smoke::Check(aclrtMemcpy(gotDist.data(), distBytes, st.dDist, distBytes, ACL_MEMCPY_DEVICE_TO_HOST),
                     "d2h dist");
    opp_smoke::Check(aclrtMemcpy(gotNum.data(), numBytes, st.dNum, numBytes, ACL_MEMCPY_DEVICE_TO_HOST), "d2h num");
    ReleaseCaseState(st);
}

static void RunCase(aclrtStream stream, int64_t b, int64_t n, int64_t k, float rCut,
                    const std::vector<float>& pos, const std::vector<float>& box, bool checkDistOnly = false)
{
    const RefOut ref = ComputeRef(b, n, k, rCut, pos, box);
    std::vector<int32_t> gotIdx(ref.idx.size());
    std::vector<float> gotDist(ref.dist.size());
    std::vector<int32_t> gotNum(ref.num.size());
    ExecuteCaseDevice(stream, b, n, k, rCut, pos, box, gotIdx, gotDist, gotNum);
    VerifyRefOut(ref, gotIdx, gotDist, gotNum, checkDistOnly);
}

static void RunSmallCases(aclrtStream stream)
{
    RunCase(stream, 1, 1, 8, 5.0F, {5.0F, 5.0F, 5.0F}, {10, 0, 0, 0, 10, 0, 0, 0, 10});

    const std::vector<float> pos{
        1.0F, 1.0F, 1.0F, 9.2F, 1.0F, 1.0F, 2.1F, 1.5F, 1.0F,
        5.0F, 5.0F, 5.0F, 5.0F, 6.4F, 5.0F, 8.5F, 8.5F, 8.5F,
        0.5F, 0.5F, 0.5F, 9.8F, 0.5F, 0.5F, 4.0F, 4.0F, 4.0F,
        4.0F, 5.2F, 4.0F, 7.0F, 7.0F, 7.0F, 7.3F, 7.9F, 7.0F};
    const std::vector<float> box{
        10, 0, 0, 0, 10, 0, 0, 0, 10,
        10, 0, 0, 0, 10, 0, 0, 0, 10};
    RunCase(stream, 2, 6, 8, 3.0F, pos, box);
}

static void RunTriclinicCase(aclrtStream stream)
{
    const int64_t b = 2;
    const int64_t n = 32;
    const int64_t k = 16;
    const double invN = 1.0 / 32.0;
    const std::vector<float> box{
        16, 0, 0, 4, 16, 0, 2.5F, 3, 16,
        16, 0, 0, 4, 16, 0, 2.5F, 3, 16};
    std::vector<float> pos(static_cast<size_t>(b * n * 3));
    for (int64_t bi = 0; bi < b; ++bi)
    {
        for (int64_t i = 0; i < n; ++i)
        {
            const double fx = std::fmod(0.5 + 0.43 * std::sin(i * 1.37 + bi * 2.1 + 0.3) + 0.05 * i * invN, 1.0);
            const double fy = std::fmod(0.5 + 0.41 * std::cos(i * 1.91 + bi * 1.7 - 0.5) + 0.03 * i * invN, 1.0);
            const double fz = std::fmod(0.5 + 0.47 * std::sin(i * 2.53 - bi * 0.9 + 0.8) + 0.07 * i * invN, 1.0);
            const size_t base = static_cast<size_t>((bi * n + i) * 3);
            pos[base + 0] = static_cast<float>(fx * 16.0 + fy * 4.0 + fz * 2.5);
            pos[base + 1] = static_cast<float>(fy * 16.0 + fz * 3.0);
            pos[base + 2] = static_cast<float>(fz * 16.0);
        }
    }
    RunCase(stream, b, n, k, 5.0F, pos, box);
}

static void RunMediumAndGridCases(aclrtStream stream)
{
    const int64_t nMed = 200;
    const std::vector<float> boxMed{20, 0, 0, 0, 20, 0, 0, 0, 20};
    std::vector<float> posMed(static_cast<size_t>(nMed * 3));
    for (int64_t i = 0; i < nMed; ++i)
    {
        posMed[static_cast<size_t>(i * 3 + 0)] = static_cast<float>(10.0 + 9.2 * std::sin(i * 1.13 + 0.1));
        posMed[static_cast<size_t>(i * 3 + 1)] = static_cast<float>(10.0 + 9.1 * std::cos(i * 1.71 - 0.3));
        posMed[static_cast<size_t>(i * 3 + 2)] = static_cast<float>(10.0 + 9.3 * std::sin(i * 2.29 + 0.7));
    }
    RunCase(stream, 1, nMed, 16, 4.0F, posMed, boxMed);

    const int64_t nGrid = 2100;
    const std::vector<float> boxGrid{40, 0, 0, 0, 40, 0, 0, 0, 40};
    std::vector<float> posGrid(static_cast<size_t>(nGrid * 3));
    for (int64_t i = 0; i < nGrid; ++i)
    {
        posGrid[static_cast<size_t>(i * 3 + 0)] = static_cast<float>(20.0 + 19.3 * std::sin(i * 0.731 + 0.13));
        posGrid[static_cast<size_t>(i * 3 + 1)] = static_cast<float>(20.0 + 19.1 * std::cos(i * 1.173 - 0.27));
        posGrid[static_cast<size_t>(i * 3 + 2)] = static_cast<float>(20.0 + 19.5 * std::sin(i * 1.619 + 0.41));
    }
    RunCase(stream, 1, nGrid, 16, 4.0F, posGrid, boxGrid);
}

static void CleanupAcl(aclrtStream stream, bool devSet, bool init, int device)
{
    if (stream != nullptr)
    {
        (void)aclrtDestroyStream(stream);
    }
    if (devSet)
    {
        (void)aclrtResetDevice(device);
    }
    if (init)
    {
        (void)aclFinalize();
    }
}

int main()
{
    int device = 0;
    if (const char* text = std::getenv("MATCHEM_SMOKE_DEVICE"))
    {
        device = std::atoi(text);
    }
    bool init = false;
    bool devSet = false;
    bool passed = false;
    aclrtStream stream = nullptr;
    try
    {
        opp_smoke::Check(aclInit(nullptr), "aclInit");
        init = true;
        opp_smoke::Check(aclrtSetDevice(device), "aclrtSetDevice");
        devSet = true;
        opp_smoke::Check(aclrtCreateStream(&stream), "aclrtCreateStream");
        RunSmallCases(stream);
        RunTriclinicCase(stream);
        RunMediumAndGridCases(stream);
        passed = true;
    }
    catch (const std::exception& err)
    {
        std::fprintf(stderr, "%s\n", err.what());
    }
    CleanupAcl(stream, devSet, init, device);
    if (!passed)
    {
        return 1;
    }
    std::puts("PASS: all ACLNN output elements match");
    return 0;
}
