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
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

#include "aclnn/acl_meta.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn_mace_sc_bwd.h"
#include "aclnn_mace_sc_bwd_a.h"
#include "aclnn_mace_sc_bwd_b.h"
#include "aclnn_mace_sc_bwd_prepare.h"

#ifdef ACLNN_WITH_BINARY
#include "MaceScBwd_op_resource.h"
#include "aclnn/opdev/op_dfx.h"
#endif

namespace
{
constexpr int64_t kD = 16;
constexpr int64_t kK1 = 23;
constexpr int64_t kK2 = 4;
constexpr int64_t kC = 96;
constexpr int64_t kMaxNodes = 500000;
constexpr int64_t kMaxP = 1024;
constexpr int64_t kMaxP2 = 64;
constexpr uint64_t kWorkspaceAlign = 64U;

struct PhaseWorkspace
{
    uint64_t xtmOffset = 0;
    uint64_t xtmSize = 0;
    uint64_t z1tOffset = 0;
    uint64_t z1tSize = 0;
    uint64_t z2tOffset = 0;
    uint64_t z2tSize = 0;
    uint64_t t2Offset = 0;
    uint64_t t2Size = 0;
    uint64_t t3Offset = 0;
    uint64_t t3Size = 0;
    std::array<uint64_t, 6> tableOffsets{};
    std::array<uint64_t, 6> tableSizes{};
    uint64_t intermediateEnd = 0;
    uint64_t prepareOffset = 0;
    uint64_t prepareSize = 0;
    uint64_t aOffset = 0;
    uint64_t aSize = 0;
    uint64_t bOffset = 0;
    uint64_t bSize = 0;
    uint64_t totalSize = 0;
};

struct TensorPool
{
    std::vector<aclTensor*> owned;
    ~TensorPool()
    {
        for (auto it = owned.rbegin(); it != owned.rend(); ++it) (void)aclDestroyTensor(*it);
    }
    aclTensor* Add(const std::vector<int64_t>& dims, aclDataType dtype, void* data)
    {
        std::vector<int64_t> strides(dims.size(), 1);
        for (int64_t i = static_cast<int64_t>(dims.size()) - 2; i >= 0; --i)
        {
            strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * dims[static_cast<size_t>(i + 1)];
        }
        aclTensor* tensor = aclCreateTensor(dims.data(), dims.size(), dtype, strides.data(), 0, ACL_FORMAT_ND,
                                            dims.data(), dims.size(), data);
        if (tensor != nullptr) owned.push_back(tensor);
        return tensor;
    }
};

struct PhaseTensors
{
    aclTensor* go = nullptr;
    aclTensor* z3 = nullptr;
    aclTensor* xtm = nullptr;
    aclTensor* z1t = nullptr;
    aclTensor* z2t = nullptr;
    aclTensor* t2 = nullptr;
    aclTensor* t3 = nullptr;
    std::array<aclTensor*, 6> tables{};
};

struct PhaseExecutors
{
    aclOpExecutor* prepare = nullptr;
    aclOpExecutor* a = nullptr;
    aclOpExecutor* b = nullptr;
    ~PhaseExecutors()
    {
        if (b != nullptr) (void)aclDestroyAclOpExecutor(b);
        if (a != nullptr) (void)aclDestroyAclOpExecutor(a);
        if (prepare != nullptr) (void)aclDestroyAclOpExecutor(prepare);
    }
};

uint64_t AlignUp(uint64_t size) { return (size + kWorkspaceAlign - 1U) / kWorkspaceAlign * kWorkspaceAlign; }

int64_t PadTable(int64_t size)
{
    const int64_t nonzero = size == 0 ? 1 : size;
    return (nonzero + 7) / 8 * 8;
}

std::vector<int64_t> Dims(const aclTensor* tensor, bool view = false)
{
    if (tensor == nullptr) return {};
    int64_t* rawDims = nullptr;
    uint64_t count = 0;
    const aclnnStatus status =
        view ? aclGetViewShape(tensor, &rawDims, &count) : aclGetStorageShape(tensor, &rawDims, &count);
    // CWE-401 fix: guard ACL-owned metadata before vector allocation can throw.
    const std::unique_ptr<int64_t[]> dims(rawDims);
    if (status != ACL_SUCCESS || dims == nullptr) return {};
    try
    {
        return std::vector<int64_t>(dims.get(), dims.get() + count);
    }
    catch (...)
    {
        // CWE-755 fix: turn metadata allocation failure into validation failure.
        return {};
    }
}

bool IsContiguousNd(const aclTensor* tensor)
{
    if (tensor == nullptr) return false;
    aclFormat format = ACL_FORMAT_ND;
    if (aclGetFormat(tensor, &format) != ACL_SUCCESS || format != ACL_FORMAT_ND) return false;
    const auto dims = Dims(tensor, true);
    int64_t* rawStrides = nullptr;
    uint64_t strideCount = 0;
    const aclnnStatus status = aclGetViewStrides(tensor, &rawStrides, &strideCount);
    // CWE-401 fix: release ACL-owned stride metadata on every return path.
    const std::unique_ptr<int64_t[]> strides(rawStrides);
    if (status != ACL_SUCCESS || strides == nullptr || strideCount != dims.size()) return false;
    int64_t expected = 1;
    for (size_t reverse = dims.size(); reverse > 0; --reverse)
    {
        const size_t i = reverse - 1U;
        if (strides[i] != expected || dims[i] < 0 ||
            (dims[i] != 0 && expected > std::numeric_limits<int64_t>::max() / dims[i]))
        {
            return false;
        }
        expected *= dims[i];
    }
    return true;
}

bool IsType(const aclTensor* tensor, aclDataType expected)
{
    aclDataType actual = ACL_DT_UNDEFINED;
    return tensor != nullptr && aclGetDataType(tensor, &actual) == ACL_SUCCESS && actual == expected;
}

bool Check2D(const aclTensor* tensor, int64_t rows, int64_t width, aclDataType dtype)
{
    const auto dims = Dims(tensor);
    return dims.size() == 2U && dims[0] == rows && dims[1] == width && IsType(tensor, dtype);
}

bool Check3D(const aclTensor* tensor, int64_t d0, int64_t d1, int64_t d2, aclDataType dtype)
{
    const auto dims = Dims(tensor);
    return dims.size() == 3U && dims[0] == d0 && dims[1] == d1 && dims[2] == d2 && IsType(tensor, dtype);
}

bool TableDims(const aclTensor* tensor, aclDataType dtype, int64_t& size)
{
    const auto dims = Dims(tensor);
    if (dims.size() != 1U || dims[0] < 0 || !IsType(tensor, dtype)) return false;
    size = dims[0];
    return true;
}

bool ValidateX(const aclTensor* x, int64_t& n)
{
    const auto xDims = Dims(x);
    if (xDims.size() != 3U || xDims[1] != kC || xDims[2] != kD) return false;
    n = xDims[0];
    return n >= 0 && n <= kMaxNodes && IsType(x, ACL_FLOAT);
}

bool ValidateDataShapes(const aclTensor* gradOut, const aclTensor* z1, const aclTensor* z2, const aclTensor* z3,
                        const aclTensor* u1, const aclTensor* gxt, int64_t n)
{
    const int64_t m = n * kC;
    if (!Check2D(gradOut, n, kC, ACL_FLOAT) || !Check3D(z1, n, kK1, kC, ACL_FLOAT) ||
        !Check3D(z2, n, kK2, kC, ACL_FLOAT) || !Check2D(z3, n, kC, ACL_FLOAT) || !Check2D(gxt, kD, m, ACL_FLOAT))
    {
        return false;
    }
    const auto u1Dims = Dims(u1);
    return u1Dims.size() == 1U && u1Dims[0] == kD && IsType(u1, ACL_FLOAT);
}

bool CheckTableTriplet(const aclTensor* indices, const aclTensor* positions, const aclTensor* values, int64_t& size)
{
    int64_t otherSize = 0;
    if (!TableDims(indices, ACL_INT32, size) || !TableDims(positions, ACL_INT32, otherSize) || otherSize != size)
    {
        return false;
    }
    return TableDims(values, ACL_FLOAT, otherSize) && otherSize == size;
}

bool ValidateTables(const aclTensor* tabJ, const aclTensor* tabP, const aclTensor* tabV, const aclTensor* tab2K,
                    const aclTensor* tab2P, const aclTensor* tab2V, int64_t& p, int64_t& p2)
{
    return CheckTableTriplet(tabJ, tabP, tabV, p) && CheckTableTriplet(tab2K, tab2P, tab2V, p2) && p <= kMaxP &&
           p2 <= kMaxP2;
}

bool Validate(const aclTensor* gradOut, const aclTensor* x, const aclTensor* z1, const aclTensor* z2,
              const aclTensor* z3, const aclTensor* u1, const aclTensor* tabJ, const aclTensor* tabP,
              const aclTensor* tabV, const aclTensor* tab2K, const aclTensor* tab2P, const aclTensor* tab2V,
              const aclTensor* gxt, int64_t& n, int64_t& p, int64_t& p2)
{
    // CWE-787 fix: raw-address phases require dense ND layouts on every public tensor.
    const std::array<const aclTensor*, 13> publicTensors = {gradOut, x,    z1,    z2,    z3,    u1, tabJ,
                                                            tabP,    tabV, tab2K, tab2P, tab2V, gxt};
    return std::all_of(publicTensors.begin(), publicTensors.end(), IsContiguousNd) && ValidateX(x, n) &&
           ValidateDataShapes(gradOut, z1, z2, z3, u1, gxt, n) &&
           ValidateTables(tabJ, tabP, tabV, tab2K, tab2P, tab2V, p, p2);
}

void AddRegion(uint64_t& cursor, uint64_t bytes, uint64_t& offset, uint64_t& size)
{
    offset = cursor;
    size = bytes;
    cursor += AlignUp(bytes);
}

void InitializeDataLayout(int64_t m, int64_t p, int64_t p2, PhaseWorkspace& layout)
{
    uint64_t cursor = 0;
    const uint64_t m64 = static_cast<uint64_t>(m);
    AddRegion(cursor, m64 * kD * sizeof(float), layout.xtmOffset, layout.xtmSize);
    AddRegion(cursor, m64 * kK1 * sizeof(float), layout.z1tOffset, layout.z1tSize);
    AddRegion(cursor, m64 * kK2 * sizeof(float), layout.z2tOffset, layout.z2tSize);
    AddRegion(cursor, m64 * kD * sizeof(float), layout.t2Offset, layout.t2Size);
    AddRegion(cursor, m64 * kD * sizeof(float), layout.t3Offset, layout.t3Size);
    const uint64_t pBytes = static_cast<uint64_t>(PadTable(p)) * sizeof(float);
    const uint64_t p2Bytes = static_cast<uint64_t>(PadTable(p2)) * sizeof(float);
    for (size_t i = 0; i < 3U; ++i) AddRegion(cursor, pBytes, layout.tableOffsets[i], layout.tableSizes[i]);
    for (size_t i = 3; i < 6U; ++i) AddRegion(cursor, p2Bytes, layout.tableOffsets[i], layout.tableSizes[i]);
    layout.intermediateEnd = cursor;
}

bool RawAddress(const aclTensor* tensor, void*& address)
{
    address = nullptr;
    return tensor != nullptr && aclGetRawTensorAddr(tensor, &address) == ACL_SUCCESS && address != nullptr;
}

bool CreatePhaseTensors(const std::vector<const aclTensor*>& inputs, int64_t m, int64_t p, int64_t p2,
                        const PhaseWorkspace& layout, void* intermediateBase, bool query, TensorPool& pool,
                        PhaseTensors& tensors)
{
    void* goData = nullptr;
    void* z3Data = nullptr;
    if (!RawAddress(inputs[0], goData) || !RawAddress(inputs[4], z3Data)) return false;
    const auto address = [&](uint64_t offset) -> void*
    { return query ? intermediateBase : static_cast<uint8_t*>(intermediateBase) + offset; };
    tensors.go = pool.Add({m}, ACL_FLOAT, goData);
    tensors.z3 = pool.Add({m}, ACL_FLOAT, z3Data);
    tensors.xtm = pool.Add({kD, m}, ACL_FLOAT, address(layout.xtmOffset));
    tensors.z1t = pool.Add({kK1, m}, ACL_FLOAT, address(layout.z1tOffset));
    tensors.z2t = pool.Add({kK2, m}, ACL_FLOAT, address(layout.z2tOffset));
    tensors.t2 = pool.Add({kD, m}, ACL_FLOAT, address(layout.t2Offset));
    tensors.t3 = pool.Add({kD, m}, ACL_FLOAT, address(layout.t3Offset));
    const std::array<aclDataType, 6> types = {ACL_INT32, ACL_INT32, ACL_FLOAT, ACL_INT32, ACL_INT32, ACL_FLOAT};
    for (size_t i = 0; i < tensors.tables.size(); ++i)
    {
        const int64_t length = i < 3U ? PadTable(p) : PadTable(p2);
        tensors.tables[i] = pool.Add({length}, types[i], address(layout.tableOffsets[i]));
    }
    return tensors.go != nullptr && tensors.z3 != nullptr && tensors.xtm != nullptr && tensors.z1t != nullptr &&
           tensors.z2t != nullptr && tensors.t2 != nullptr && tensors.t3 != nullptr &&
           std::all_of(tensors.tables.begin(), tensors.tables.end(), [](const aclTensor* t) { return t != nullptr; });
}

aclnnStatus QueryPhases(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                        const PhaseTensors& tensors, PhaseWorkspace& layout, PhaseExecutors& executors)
{
    aclnnStatus status = aclnnMaceScBwdPrepareGetWorkspaceSize(
        inputs[1], inputs[2], inputs[3], inputs[6], inputs[7], inputs[8], inputs[9], inputs[10], inputs[11],
        tensors.xtm, tensors.z1t, tensors.z2t, tensors.tables[0], tensors.tables[1], tensors.tables[2],
        tensors.tables[3], tensors.tables[4], tensors.tables[5], &layout.prepareSize, &executors.prepare);
    if (status != ACL_SUCCESS) return status;
    status = aclnnMaceScBwdAGetWorkspaceSize(tensors.xtm, tensors.z1t, tensors.z2t, tensors.go, tensors.tables[0],
                                             tensors.tables[1], tensors.tables[2], tensors.tables[3], tensors.tables[4],
                                             tensors.tables[5], tensors.t2, tensors.t3, &layout.aSize, &executors.a);
    if (status != ACL_SUCCESS) return status;
    status = aclnnMaceScBwdBGetWorkspaceSize(tensors.xtm, tensors.z1t, tensors.z2t, tensors.go, tensors.z3, inputs[5],
                                             tensors.t2, tensors.t3, tensors.tables[0], tensors.tables[1],
                                             tensors.tables[2], tensors.tables[3], tensors.tables[4], tensors.tables[5],
                                             outputs[0], &layout.bSize, &executors.b);
    return status;
}

aclnnStatus LayoutWorkspace(const std::vector<const aclTensor*>& inputs, const std::vector<const aclTensor*>& outputs,
                            int64_t m, int64_t p, int64_t p2, void* intermediateBase, bool query,
                            PhaseWorkspace& layout, TensorPool& pool, PhaseTensors& tensors, PhaseExecutors& executors)
{
    InitializeDataLayout(m, p, p2, layout);
    if (!CreatePhaseTensors(inputs, m, p, p2, layout, intermediateBase, query, pool, tensors))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    const aclnnStatus status = QueryPhases(inputs, outputs, tensors, layout, executors);
    if (status != ACL_SUCCESS) return status;
    layout.prepareOffset = layout.intermediateEnd;
    layout.aOffset = layout.prepareOffset + AlignUp(layout.prepareSize);
    layout.bOffset = layout.aOffset + AlignUp(layout.aSize);
    layout.totalSize = layout.bOffset + layout.bSize;
    return ACL_SUCCESS;
}

void* PhaseAddress(void* workspace, uint64_t offset, uint64_t size)
{
    return size == 0U ? nullptr : static_cast<uint8_t*>(workspace) + offset;
}
}  // namespace

aclnnStatus aclnnMaceScBwdGetWorkspaceSize(const aclTensor* gradOut, const aclTensor* x, const aclTensor* z1,
                                           const aclTensor* z2, const aclTensor* z3, const aclTensor* u1,
                                           const aclTensor* tabJ, const aclTensor* tabP, const aclTensor* tabV,
                                           const aclTensor* tab2K, const aclTensor* tab2P, const aclTensor* tab2V,
                                           const aclTensor* gxt, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr) return ACL_ERROR_INVALID_PARAM;
    int64_t n = 0, p = 0, p2 = 0;
    if (!Validate(gradOut, x, z1, z2, z3, u1, tabJ, tabP, tabV, tab2K, tab2P, tab2V, gxt, n, p, p2))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
#ifdef ACLNN_WITH_BINARY
    static const uint32_t opTypeId = op::GenOpTypeId("MaceScBwd", MaceScBwd_RESOURCES);
    (void)opTypeId;
#endif
    UniqueExecutor publicExecutor("aclnnMaceScBwd");
    if (publicExecutor.get() == nullptr) return ACL_ERROR_INVALID_PARAM;
    auto& publicInputs = publicExecutor->GetInputTensors();
    auto& publicOutputs = publicExecutor->GetOutputTensors();
    publicInputs = {gradOut, x, z1, z2, z3, u1, tabJ, tabP, tabV, tab2K, tab2P, tab2V};
    publicOutputs = {gxt};
    if (n == 0)
    {
        *workspaceSize = 0;
        publicExecutor.ReleaseTo(executor);
        return ACL_SUCCESS;
    }
    void* queryAddress = nullptr;
    if (!RawAddress(gxt, queryAddress)) return ACL_ERROR_INVALID_PARAM;
    PhaseWorkspace layout{};
    TensorPool pool;
    PhaseTensors tensors;
    PhaseExecutors executors;
    const aclnnStatus status = LayoutWorkspace(publicInputs, publicOutputs, n * kC, p, p2, queryAddress, true, layout,
                                               pool, tensors, executors);
    if (status != ACL_SUCCESS) return status;
    *workspaceSize = layout.totalSize;
    publicExecutor.ReleaseTo(executor);
    return ACL_SUCCESS;
}

aclnnStatus aclnnMaceScBwd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    if (executor == nullptr || stream == nullptr) return ACL_ERROR_INVALID_PARAM;
    const auto& inputs = executor->GetInputTensors();
    const auto& outputs = executor->GetOutputTensors();
    if (inputs.size() != 12U || outputs.size() != 1U) return ACL_ERROR_INVALID_PARAM;
    int64_t n = 0, p = 0, p2 = 0;
    if (!Validate(inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], inputs[5], inputs[6], inputs[7], inputs[8],
                  inputs[9], inputs[10], inputs[11], outputs[0], n, p, p2))
    {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (n == 0) return ACL_SUCCESS;
    if (workspace == nullptr) return ACL_ERROR_INVALID_PARAM;
    PhaseWorkspace layout{};
    TensorPool pool;
    PhaseTensors tensors;
    PhaseExecutors executors;
    aclnnStatus status =
        LayoutWorkspace(inputs, outputs, n * kC, p, p2, workspace, false, layout, pool, tensors, executors);
    if (status == ACL_SUCCESS && workspaceSize < layout.totalSize) status = ACL_ERROR_INVALID_PARAM;
    if (status == ACL_SUCCESS)
    {
        status = aclnnMaceScBwdPrepare(PhaseAddress(workspace, layout.prepareOffset, layout.prepareSize),
                                       layout.prepareSize, executors.prepare, stream);
    }
    if (status == ACL_SUCCESS)
    {
        status =
            aclnnMaceScBwdA(PhaseAddress(workspace, layout.aOffset, layout.aSize), layout.aSize, executors.a, stream);
    }
    if (status == ACL_SUCCESS)
    {
        status =
            aclnnMaceScBwdB(PhaseAddress(workspace, layout.bOffset, layout.bSize), layout.bSize, executors.b, stream);
    }
    return status;
}
