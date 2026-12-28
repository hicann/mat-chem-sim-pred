/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <vector>

#include "acl/acl.h"
#include "aclnn_neighbor_list_pbc_fixed_k.h"

namespace {

struct NlCaseCfg {
    const char* name;
    int64_t b;
    int64_t n;
    int64_t k;
    float rCut;
    int mode;
};

struct NlDevResources {
    void* dp = nullptr;
    void* db = nullptr;
    void* di = nullptr;
    void* dd = nullptr;
    void* dn = nullptr;
    void* ws = nullptr;
    aclTensor* tp = nullptr;
    aclTensor* tb = nullptr;
    aclTensor* ti = nullptr;
    aclTensor* td = nullptr;
    aclTensor* tn = nullptr;

    ~NlDevResources()
    {
        if (tp) aclDestroyTensor(tp);
        if (tb) aclDestroyTensor(tb);
        if (ti) aclDestroyTensor(ti);
        if (td) aclDestroyTensor(td);
        if (tn) aclDestroyTensor(tn);
        if (ws) aclrtFree(ws);
        if (dp) aclrtFree(dp);
        if (db) aclrtFree(db);
        if (di) aclrtFree(di);
        if (dd) aclrtFree(dd);
        if (dn) aclrtFree(dn);
    }
};

bool CheckAcl(aclError ret, const char* what)
{
    if (ret != ACL_SUCCESS) {
        std::cerr << "[FAIL] " << what << " ret=" << ret << "\n";
        return false;
    }
    return true;
}

aclTensor* MakeTensor(const std::vector<int64_t>& shape, aclDataType dtype, void* devPtr)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    return aclCreateTensor(
        shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(), shape.size(), devPtr);
}

bool Invert3x3(const double m[9], double inv[9])
{
    const double det = m[0] * (m[4] * m[8] - m[5] * m[7])
                     - m[1] * (m[3] * m[8] - m[5] * m[6])
                     + m[2] * (m[3] * m[7] - m[4] * m[6]);
    if (std::abs(det) < 1e-18) {
        return false;
    }
    inv[0] = (m[4] * m[8] - m[5] * m[7]) / det;
    inv[1] = (m[2] * m[7] - m[1] * m[8]) / det;
    inv[2] = (m[1] * m[5] - m[2] * m[4]) / det;
    inv[3] = (m[5] * m[6] - m[3] * m[8]) / det;
    inv[4] = (m[0] * m[8] - m[2] * m[6]) / det;
    inv[5] = (m[2] * m[3] - m[0] * m[5]) / det;
    inv[6] = (m[3] * m[7] - m[4] * m[6]) / det;
    inv[7] = (m[1] * m[6] - m[0] * m[7]) / det;
    inv[8] = (m[0] * m[4] - m[1] * m[3]) / det;
    return true;
}

void FillCaseInputs(const NlCaseCfg& cfg, std::vector<float>& hPos, std::vector<float>& hBox)
{
    const float exactCoords[4][3] = {
        {0.0f, 0.0f, 0.0f}, {cfg.rCut, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}, {-2.0f, 0.0f, 0.0f}};
    for (int64_t bi = 0; bi < cfg.b; ++bi) {
        double bx[9] = {12.0, 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 0.0, 12.0};
        if (cfg.mode == 2) {
            bx[0] = 14.0; bx[3] = 3.0; bx[4] = 14.0; bx[6] = 2.0; bx[7] = 1.5; bx[8] = 14.0;
        }
        for (int t = 0; t < 9; ++t) hBox[static_cast<size_t>(bi * 9 + t)] = static_cast<float>(bx[t]);
        for (int64_t i = 0; i < cfg.n; ++i) {
            const size_t base = static_cast<size_t>((bi * cfg.n + i) * 3);
            if (cfg.mode == 1 && i < 4) {
                hPos[base] = exactCoords[i][0];
                hPos[base + 1] = exactCoords[i][1];
                hPos[base + 2] = exactCoords[i][2];
            } else {
                hPos[base] = std::fmod(static_cast<float>(i * 2.3 + bi), 11.0f);
                hPos[base + 1] = std::fmod(static_cast<float>(i * 3.1 + bi), 11.0f);
                hPos[base + 2] = std::fmod(static_cast<float>(i * 1.7 + bi), 11.0f);
            }
        }
    }
}

void ComputeAtomRef(
    const double bx[9], const double inv[9], const std::vector<float>& hPos,
    int64_t bi, int64_t n, int64_t i, float rCut, std::vector<std::pair<float, int32_t>>& cand)
{
    double fi[3] = {0.0, 0.0, 0.0};
    const size_t iBase = static_cast<size_t>((bi * n + i) * 3);
    for (int c = 0; c < 3; ++c) {
        for (int r = 0; r < 3; ++r) fi[c] += hPos[iBase + static_cast<size_t>(r)] * inv[r * 3 + c];
    }
    const double rCutSq = static_cast<double>(rCut) * static_cast<double>(rCut);
    for (int64_t j = 0; j < n; ++j) {
        if (j == i) continue;
        double fj[3] = {0.0, 0.0, 0.0};
        const size_t jBase = static_cast<size_t>((bi * n + j) * 3);
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 3; ++r) fj[c] += hPos[jBase + static_cast<size_t>(r)] * inv[r * 3 + c];
        }
        double fd[3] = {fj[0] - fi[0], fj[1] - fi[1], fj[2] - fi[2]};
        for (int c = 0; c < 3; ++c) fd[c] -= std::rint(fd[c]);
        double dv[3] = {0.0, 0.0, 0.0};
        for (int c = 0; c < 3; ++c) {
            for (int r = 0; r < 3; ++r) dv[c] += fd[r] * bx[r * 3 + c];
        }
        const double d2 = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2];
        if (d2 < rCutSq) cand.push_back({static_cast<float>(std::sqrt(d2)), static_cast<int32_t>(j)});
    }
    std::sort(cand.begin(), cand.end(), [](const auto& lhs, const auto& rhs) {
        return (lhs.first < rhs.first) || (lhs.first == rhs.first && lhs.second < rhs.second);
    });
}

void CompareAtomRow(
    const NlCaseCfg& cfg, int64_t bi, int64_t i,
    const std::vector<std::pair<float, int32_t>>& cand,
    const std::vector<int32_t>& hIdx, const std::vector<float>& hDist, const std::vector<int32_t>& hNum,
    int64_t& idxDiff, int64_t& numDiff, double& maxDistDiff)
{
    const int32_t refNum = static_cast<int32_t>(std::min<int64_t>(cfg.k, cand.size()));
    if (hNum[static_cast<size_t>(bi * cfg.n + i)] != refNum) ++numDiff;
    for (int64_t s = 0; s < cfg.k; ++s) {
        const size_t off = static_cast<size_t>((bi * cfg.n + i) * cfg.k + s);
        const int32_t refIdx = (s < refNum) ? cand[static_cast<size_t>(s)].second : -1;
        const float refD = (s < refNum) ? cand[static_cast<size_t>(s)].first : std::numeric_limits<float>::infinity();
        if (hIdx[off] != refIdx) ++idxDiff;
        if (std::isinf(refD)) {
            if (!std::isinf(hDist[off]) || hDist[off] < 0.0f) maxDistDiff = 1.0;
        } else {
            maxDistDiff = std::max(maxDistDiff, static_cast<double>(std::abs(hDist[off] - refD)));
        }
    }
}

bool VerifyCaseOutputs(
    const NlCaseCfg& cfg, const std::vector<float>& hPos, const std::vector<float>& hBox,
    const std::vector<int32_t>& hIdx, const std::vector<float>& hDist, const std::vector<int32_t>& hNum)
{
    int64_t idxDiff = 0;
    int64_t numDiff = 0;
    double maxDistDiff = 0.0;
    for (int64_t bi = 0; bi < cfg.b; ++bi) {
        double bx[9], inv[9];
        for (int t = 0; t < 9; ++t) bx[t] = hBox[static_cast<size_t>(bi * 9 + t)];
        if (!Invert3x3(bx, inv)) return false;
        for (int64_t i = 0; i < cfg.n; ++i) {
            std::vector<std::pair<float, int32_t>> cand;
            ComputeAtomRef(bx, inv, hPos, bi, cfg.n, i, cfg.rCut, cand);
            CompareAtomRow(cfg, bi, i, cand, hIdx, hDist, hNum, idxDiff, numDiff, maxDistDiff);
        }
    }
    if (idxDiff != 0 || numDiff != 0 || maxDistDiff > 1e-4) {
        std::cerr << "[FAIL] " << cfg.name << " idx_diff=" << idxDiff
                  << " num_diff=" << numDiff << " max_d=" << maxDistDiff << "\n";
        return false;
    }
    std::cout << "[PASS] " << cfg.name << " (idx_diff=0, num_diff=0, max_d=" << maxDistDiff << ")\n";
    return true;
}

bool AllocateAndBind(const NlCaseCfg& cfg, const std::vector<float>& hPos,
                     const std::vector<float>& hBox, NlDevResources& res)
{
    const size_t oCnt = static_cast<size_t>(cfg.b * cfg.n * cfg.k);
    const size_t numCnt = static_cast<size_t>(cfg.b * cfg.n);
    if (!CheckAcl(aclrtMalloc(&res.dp, hPos.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc p") ||
        !CheckAcl(aclrtMalloc(&res.db, hBox.size() * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc b") ||
        !CheckAcl(aclrtMalloc(&res.di, oCnt * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc i") ||
        !CheckAcl(aclrtMalloc(&res.dd, oCnt * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc d") ||
        !CheckAcl(aclrtMalloc(&res.dn, numCnt * 4, ACL_MEM_MALLOC_HUGE_FIRST), "malloc n") ||
        !CheckAcl(aclrtMemcpy(res.dp, hPos.size() * 4, hPos.data(), hPos.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D p") ||
        !CheckAcl(aclrtMemcpy(res.db, hBox.size() * 4, hBox.data(), hBox.size() * 4, ACL_MEMCPY_HOST_TO_DEVICE), "H2D b")) {
        return false;
    }
    res.tp = MakeTensor({cfg.b, cfg.n, 3}, ACL_FLOAT, res.dp);
    res.tb = MakeTensor({cfg.b, 3, 3}, ACL_FLOAT, res.db);
    res.ti = MakeTensor({cfg.b, cfg.n, cfg.k}, ACL_INT32, res.di);
    res.td = MakeTensor({cfg.b, cfg.n, cfg.k}, ACL_FLOAT, res.dd);
    res.tn = MakeTensor({cfg.b, cfg.n}, ACL_INT32, res.dn);
    return res.tp && res.tb && res.ti && res.td && res.tn;
}

bool RunCase(aclrtStream stream, const NlCaseCfg& cfg)
{
    std::vector<float> hPos(static_cast<size_t>(cfg.b * cfg.n * 3), 0.0f);
    std::vector<float> hBox(static_cast<size_t>(cfg.b * 9), 0.0f);
    FillCaseInputs(cfg, hPos, hBox);
    NlDevResources res;
    if (!AllocateAndBind(cfg, hPos, hBox, res)) return false;
    uint64_t wsSize = 0;
    aclOpExecutor* exec = nullptr;
    if (!CheckAcl(aclnnNeighborListPbcFixedKGetWorkspaceSize(
            res.tp, res.tb, static_cast<double>(cfg.rCut), cfg.k, res.ti, res.td, res.tn, &wsSize, &exec), "GetWS")) {
        return false;
    }
    if (wsSize > 0 && !CheckAcl(aclrtMalloc(&res.ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST), "malloc ws")) return false;
    if (!CheckAcl(aclnnNeighborListPbcFixedK(res.ws, wsSize, exec, stream), "aclnn") ||
        !CheckAcl(aclrtSynchronizeStream(stream), "sync")) {
        return false;
    }
    const size_t oCnt = static_cast<size_t>(cfg.b * cfg.n * cfg.k);
    const size_t numCnt = static_cast<size_t>(cfg.b * cfg.n);
    std::vector<int32_t> hIdx(oCnt), hNum(numCnt);
    std::vector<float> hDist(oCnt);
    if (!CheckAcl(aclrtMemcpy(hIdx.data(), oCnt * 4, res.di, oCnt * 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H i") ||
        !CheckAcl(aclrtMemcpy(hDist.data(), oCnt * 4, res.dd, oCnt * 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H d") ||
        !CheckAcl(aclrtMemcpy(hNum.data(), numCnt * 4, res.dn, numCnt * 4, ACL_MEMCPY_DEVICE_TO_HOST), "D2H n")) {
        return false;
    }
    return VerifyCaseOutputs(cfg, hPos, hBox, hIdx, hDist, hNum);
}

}  // namespace

int main(int argc, char** argv)
{
    int device = (argc >= 2) ? std::atoi(argv[1]) : 0;
    if (argc < 2) {
        if (const char* envDev = std::getenv("MATCHEM_SMOKE_DEVICE")) device = std::atoi(envDev);
    }
    if (!CheckAcl(aclInit(nullptr), "aclInit")) return 1;
    aclrtStream stream = nullptr;
    if (!CheckAcl(aclrtSetDevice(device), "setDevice") || !CheckAcl(aclrtCreateStream(&stream), "createStream")) {
        aclFinalize();
        return 1;
    }
    bool allOk = true;
    allOk &= RunCase(stream, {"ortho_B2_N10_K8", 2, 10, 8, 5.0f, 0});
    allOk &= RunCase(stream, {"exact_cutoff_and_tie", 1, 4, 8, 5.0f, 1});
    allOk &= RunCase(stream, {"triclinic_B2_N16_K8", 2, 16, 8, 5.0f, 2});
    allOk &= RunCase(stream, {"single_atom_empty", 1, 1, 8, 5.0f, 0});
    allOk &= RunCase(stream, {"unaligned_N7_K1", 1, 7, 1, 5.0f, 0});
    aclrtDestroyStream(stream);
    aclrtResetDevice(device);
    aclFinalize();
    return allOk ? 0 : 1;
}
