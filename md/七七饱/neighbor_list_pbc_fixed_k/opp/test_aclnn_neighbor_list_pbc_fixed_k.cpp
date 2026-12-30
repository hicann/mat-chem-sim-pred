/**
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

// clang-format off
#include "acl/acl.h"
#include "aclnn_neighbor_list_pbc_fixed_k.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

struct AclEnv
{
    int32_t deviceId = 0;
    aclrtStream stream = nullptr;
    bool ready = false;

    explicit AclEnv(int32_t dev) : deviceId(dev)
    {
        ready = (aclInit(nullptr) == ACL_SUCCESS) && (aclrtSetDevice(deviceId) == ACL_SUCCESS) &&
                (aclrtCreateStream(&stream) == ACL_SUCCESS);
    }
    ~AclEnv()
    {
        if (stream != nullptr)
        {
            (void)aclrtDestroyStream(stream);
        }
        (void)aclrtResetDevice(deviceId);
        (void)aclFinalize();
    }
};

template <typename T>
struct DevTensor
{
    void* ptr = nullptr;
    aclTensor* tensor = nullptr;
    size_t bytes = 0;

    bool Init(const std::vector<int64_t>& shape, aclDataType dtype, const std::vector<T>* initData)
    {
        int64_t count = 1;
        for (int64_t d : shape)
        {
            count *= d;
        }
        bytes = static_cast<size_t>(count) * sizeof(T);
        const size_t allocBytes = (bytes > 0) ? bytes : 64U;
        if (aclrtMalloc(&ptr, allocBytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return false;
        }
        if (initData != nullptr && bytes > 0 &&
            aclrtMemcpy(ptr, bytes, initData->data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        {
            return false;
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i)
        {
            strides[static_cast<size_t>(i)] =
                strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        }
        tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                 shape.size(), ptr);
        return tensor != nullptr;
    }

    bool Download(std::vector<T>* out) const
    {
        return bytes == 0 || aclrtMemcpy(out->data(), bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }

    ~DevTensor()
    {
        if (tensor != nullptr)
        {
            (void)aclDestroyTensor(tensor);
        }
        if (ptr != nullptr)
        {
            (void)aclrtFree(ptr);
        }
    }
};

void Invert3x3D(const double b[9], double inv[9])
{
    const double c00 = b[4] * b[8] - b[5] * b[7];
    const double c01 = b[5] * b[6] - b[3] * b[8];
    const double c02 = b[3] * b[7] - b[4] * b[6];
    const double c10 = b[7] * b[2] - b[8] * b[1];
    const double c11 = b[8] * b[0] - b[6] * b[2];
    const double c12 = b[6] * b[1] - b[7] * b[0];
    const double c20 = b[1] * b[5] - b[2] * b[4];
    const double c21 = b[2] * b[3] - b[0] * b[5];
    const double c22 = b[0] * b[4] - b[1] * b[3];
    const double det = b[0] * c00 + b[1] * c01 + b[2] * c02;
    const double id = (det != 0.0) ? (1.0 / det) : 0.0;
    inv[0] = c00 * id;
    inv[1] = c10 * id;
    inv[2] = c20 * id;
    inv[3] = c01 * id;
    inv[4] = c11 * id;
    inv[5] = c21 * id;
    inv[6] = c02 * id;
    inv[7] = c12 * id;
    inv[8] = c22 * id;
}

void SolveAtomRef(const std::vector<double>& frac, const double bL[9], int64_t b, int64_t n, int64_t i, int64_t kCap,
                  double rCut, std::vector<int32_t>* refIdx, std::vector<double>* refDist, std::vector<int32_t>* refNum)
{
    std::vector<std::pair<double, int32_t>> nbrs;
    for (int64_t j = 0; j < n; ++j)
    {
        if (j == i)
        {
            continue;
        }
        double dfx = frac[static_cast<size_t>(i * 3 + 0)] - frac[static_cast<size_t>(j * 3 + 0)];
        double dfy = frac[static_cast<size_t>(i * 3 + 1)] - frac[static_cast<size_t>(j * 3 + 1)];
        double dfz = frac[static_cast<size_t>(i * 3 + 2)] - frac[static_cast<size_t>(j * 3 + 2)];
        dfx -= std::nearbyint(dfx);
        dfy -= std::nearbyint(dfy);
        dfz -= std::nearbyint(dfz);
        const double dx = dfx * bL[0] + dfy * bL[3] + dfz * bL[6];
        const double dy = dfx * bL[1] + dfy * bL[4] + dfz * bL[7];
        const double dz = dfx * bL[2] + dfy * bL[5] + dfz * bL[8];
        const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
        if (d < rCut)
        {
            nbrs.emplace_back(d, static_cast<int32_t>(j));
        }
    }
    std::sort(nbrs.begin(), nbrs.end());
    const int64_t take = std::min(kCap, static_cast<int64_t>(nbrs.size()));
    (*refNum)[static_cast<size_t>(b * n + i)] = static_cast<int32_t>(take);
    for (int64_t s = 0; s < take; ++s)
    {
        (*refIdx)[static_cast<size_t>((b * n + i) * kCap + s)] = nbrs[static_cast<size_t>(s)].second;
        (*refDist)[static_cast<size_t>((b * n + i) * kCap + s)] = nbrs[static_cast<size_t>(s)].first;
    }
}

void ComputeBatchRef(const std::vector<float>& pos, const std::vector<float>& box, int64_t b, int64_t n, int64_t kCap,
                     double rCut, std::vector<int32_t>* refIdx, std::vector<double>* refDist,
                     std::vector<int32_t>* refNum)
{
    double bL[9];
    double invL[9];
    for (int i = 0; i < 9; ++i)
    {
        bL[i] = static_cast<double>(box[static_cast<size_t>(b * 9 + i)]);
    }
    Invert3x3D(bL, invL);
    std::vector<double> frac(static_cast<size_t>(n * 3));
    for (int64_t i = 0; i < n; ++i)
    {
        const double px = pos[static_cast<size_t>((b * n + i) * 3 + 0)];
        const double py = pos[static_cast<size_t>((b * n + i) * 3 + 1)];
        const double pz = pos[static_cast<size_t>((b * n + i) * 3 + 2)];
        frac[static_cast<size_t>(i * 3 + 0)] = px * invL[0] + py * invL[3] + pz * invL[6];
        frac[static_cast<size_t>(i * 3 + 1)] = px * invL[1] + py * invL[4] + pz * invL[7];
        frac[static_cast<size_t>(i * 3 + 2)] = px * invL[2] + py * invL[5] + pz * invL[8];
    }
    for (int64_t i = 0; i < n; ++i)
    {
        SolveAtomRef(frac, bL, b, n, i, kCap, rCut, refIdx, refDist, refNum);
    }
}

bool ExecAclnn(const aclTensor* pos, const aclTensor* box, float rCut, int64_t kCap, aclTensor* idx, aclTensor* dist,
               aclTensor* num, aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnNeighborListPbcFixedKGetWorkspaceSize(pos, box, rCut, kCap, idx, dist, num, &wsSize, &executor) !=
        ACL_SUCCESS)
    {
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0 && aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool ok = (aclnnNeighborListPbcFixedK(ws, wsSize, executor, stream) == ACL_SUCCESS) &&
                    (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    if (ws != nullptr)
    {
        (void)aclrtFree(ws);
    }
    return ok;
}

bool CompareOutputs(const char* name, const std::vector<int32_t>& gotIdx, const std::vector<float>& gotDist,
                    const std::vector<int32_t>& gotNum, const std::vector<int32_t>& refIdx,
                    const std::vector<double>& refDist, const std::vector<int32_t>& refNum)
{
    if (gotIdx != refIdx || gotNum != refNum)
    {
        std::cerr << "FAIL [" << name << "]: idx/num mismatch\n";
        return false;
    }
    double err2 = 0.0;
    double norm2 = 0.0;
    for (size_t i = 0; i < gotIdx.size(); ++i)
    {
        if (refIdx[i] == -1)
        {
            if (!std::isinf(gotDist[i]) || gotDist[i] < 0.0F)
            {
                std::cerr << "FAIL [" << name << "]: empty slot dist not +inf\n";
                return false;
            }
            continue;
        }
        const double diff = static_cast<double>(gotDist[i]) - refDist[i];
        err2 += diff * diff;
        norm2 += refDist[i] * refDist[i];
    }
    const double err = std::sqrt(err2);
    const double norm = std::sqrt(norm2);
    if ((norm == 0.0 && err > 1e-6) || (norm > 0.0 && err / norm > 1e-5))
    {
        std::cerr << "FAIL [" << name << "]: dist rel_err=" << (norm > 0.0 ? err / norm : err) << '\n';
        return false;
    }
    return true;
}

bool RunCase(const char* name, int64_t b, int64_t n, int64_t kCap, float rCut, const std::vector<float>& pos,
             const std::vector<float>& box, aclrtStream stream)
{
    std::vector<int32_t> refIdx(static_cast<size_t>(b * n * kCap), -1);
    std::vector<double> refDist(static_cast<size_t>(b * n * kCap), std::numeric_limits<double>::infinity());
    std::vector<int32_t> refNum(static_cast<size_t>(b * n), 0);
    for (int64_t bi = 0; bi < b; ++bi)
    {
        ComputeBatchRef(pos, box, bi, n, kCap, rCut, &refIdx, &refDist, &refNum);
    }
    DevTensor<float> posD, boxD, distD;
    DevTensor<int32_t> idxD, numD;
    bool ok = posD.Init({b, n, 3}, ACL_FLOAT, &pos) && boxD.Init({b, 3, 3}, ACL_FLOAT, &box) &&
              idxD.Init({b, n, kCap}, ACL_INT32, nullptr) && distD.Init({b, n, kCap}, ACL_FLOAT, nullptr) &&
              numD.Init({b, n}, ACL_INT32, nullptr) &&
              ExecAclnn(posD.tensor, boxD.tensor, rCut, kCap, idxD.tensor, distD.tensor, numD.tensor, stream);
    std::vector<int32_t> gotIdx(refIdx.size(), 0);
    std::vector<float> gotDist(refDist.size(), 0.0F);
    std::vector<int32_t> gotNum(refNum.size(), 0);
    ok = ok && idxD.Download(&gotIdx) && distD.Download(&gotDist) && numD.Download(&gotNum);
    if (!ok)
    {
        std::cerr << "FAIL [" << name << "]: init/exec/download failed\n";
    }
    return ok && CompareOutputs(name, gotIdx, gotDist, gotNum, refIdx, refDist, refNum);
}

bool CheckInvalidRejected()
{
    const std::vector<float> pos = {0.0F, 0.0F, 0.0F};
    const std::vector<float> box = {10.0F, 0.0F, 0.0F, 0.0F, 10.0F, 0.0F, 0.0F, 0.0F, 10.0F};
    DevTensor<float> posD, boxD, distD;
    DevTensor<int32_t> idxD, numD;
    if (!posD.Init({1, 1, 3}, ACL_FLOAT, &pos) || !boxD.Init({1, 3, 3}, ACL_FLOAT, &box) ||
        !idxD.Init({1, 1, 8}, ACL_INT32, nullptr) || !distD.Init({1, 1, 8}, ACL_FLOAT, nullptr) ||
        !numD.Init({1, 1}, ACL_INT32, nullptr))
    {
        std::cerr << "FAIL [invalid]: init failed\n";
        return false;
    }
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    const bool rej = aclnnNeighborListPbcFixedKGetWorkspaceSize(posD.tensor, boxD.tensor, -1.0F, 8, idxD.tensor,
                                                                distD.tensor, numD.tensor, &wsSize,
                                                                &executor) != ACL_SUCCESS;
    if (!rej)
    {
        std::cerr << "FAIL [invalid]: negative rCut was not rejected\n";
    }
    return rej;
}

bool RunAllCases(aclrtStream stream)
{
    const std::vector<float> box10 = {10.0F, 0.0F, 0.0F, 0.0F, 10.0F, 0.0F, 0.0F, 0.0F, 10.0F};
    const std::vector<float> posPbc = {1.0F, 1.0F, 1.0F, 9.0F, 1.0F, 1.0F, 4.0F, 1.0F, 1.0F, 1.0F, 3.0F, 1.0F};
    if (!RunCase("pbc_tie_boundary", 1, 4, 8, 3.0F, posPbc, box10, stream) ||
        !RunCase("single_atom", 1, 1, 8, 5.0F, {1.0F, 2.0F, 3.0F}, box10, stream))
    {
        return false;
    }
    const std::vector<float> boxTri = {12.0F, 0.0F, 0.0F, 3.0F, 11.5F, 0.0F, 1.5F, 2.0F, 12.0F};
    std::vector<float> posCell(600 * 3);
    uint32_t seed = 0x13579BDFU;
    for (size_t k = 0; k < posCell.size(); ++k)
    {
        seed = seed * 1664525U + 1013904223U;
        posCell[k] = static_cast<float>(seed >> 8) * (11.0F / 16777216.0F);
    }
    return RunCase("cell_list_triclinic_600", 1, 600, 16, 3.5F, posCell, boxTri, stream) && CheckInvalidRejected();
}

}  // namespace

int main(int argc, char** argv)
{
    int32_t deviceId = 0;
    const char* envDev = std::getenv("MATCHEM_SMOKE_DEVICE");
    if (envDev != nullptr && envDev[0] != '\0')
    {
        deviceId = std::atoi(envDev);
    }
    else if (argc > 1)
    {
        deviceId = std::atoi(argv[1]);
    }
    AclEnv env(deviceId);
    if (!env.ready || !RunAllCases(env.stream))
    {
        return 1;
    }
    std::cout << "PASS: all ACLNN output elements match\n";
    return 0;
}
