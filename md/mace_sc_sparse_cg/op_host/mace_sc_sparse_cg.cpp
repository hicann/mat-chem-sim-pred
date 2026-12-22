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
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

#include "acl/acl_rt.h"
#include "aclnn/acl_meta.h"
#include "aclnn/opdev/op_executor.h"
#include "aclnn_mace_sc_gen_a.h"
#include "aclnn_mace_sc_sparse_cg.h"
#include "aclnn_mace_sc_sparse_mm.h"
#include "aclnn_mace_sc_tail2.h"

#ifdef ACLNN_WITH_BINARY
#include "MaceScSparseCg_op_resource.h"
#include "aclnn/opdev/op_dfx.h"
#endif

namespace
{
constexpr int64_t kChannels = 96;
constexpr int64_t kDim = 16;
constexpr int64_t kK1 = 23;
constexpr int64_t kK2 = 4;
constexpr int64_t kJ = 372;
constexpr int64_t kJPad = 384;
constexpr int64_t kMaxNodes = 500000;
constexpr int64_t kChunkNodes = 512;
constexpr uint64_t kMaxTable = 1024;
constexpr uint64_t kWorkspaceAlign = 64U;
constexpr size_t kInputCount = 11U;

struct PublicDescription
{
    int64_t nodes = 0;
    int64_t mTotal = 0;
    int64_t chunkNodes = 0;
    std::array<uint64_t, 4> rawTableCounts{};
    uint64_t pPad = 0;
    bool copyTables = false;
};

struct PublicLayout
{
    uint64_t aTOffset = 0;
    uint64_t aTCapacity = 0;
    uint64_t out2Offset = 0;
    uint64_t out2Capacity = 0;
    std::array<uint64_t, 4> tableOffsets{};
    uint64_t genOffset = 0;
    uint64_t genSize = 0;
    uint64_t mmOffset = 0;
    uint64_t mmSize = 0;
    uint64_t tailOffset = 0;
    uint64_t tailSize = 0;
    uint64_t staticSize = 0;
    uint64_t totalSize = 0;
};

struct PhaseSizes
{
    uint64_t gen = 0;
    uint64_t mm = 0;
    uint64_t tail = 0;
};

struct PhaseExecutors
{
    aclOpExecutor* gen = nullptr;
    aclOpExecutor* mm = nullptr;
    aclOpExecutor* tail = nullptr;
    ~PhaseExecutors()
    {
        if (gen != nullptr) (void)aclDestroyAclOpExecutor(gen);
        if (mm != nullptr) (void)aclDestroyAclOpExecutor(mm);
        if (tail != nullptr) (void)aclDestroyAclOpExecutor(tail);
    }
};

enum ChunkTensorIndex
{
    XT = 0,
    Z1,
    Z2,
    AT,
    XTM,
    OUT2,
    X,
    Z3,
    U1,
    OUT,
    TAB_J,
    TAB_V,
    TAB_W,
    TAB_VAL,
    TENSOR_COUNT
};

struct ChunkTensors
{
    std::array<aclTensor*, TENSOR_COUNT> values{};
    ~ChunkTensors()
    {
        for (aclTensor* tensor : values)
        {
            if (tensor != nullptr) (void)aclDestroyTensor(tensor);
        }
    }
};

uint64_t AlignUp(uint64_t size) { return (size + kWorkspaceAlign - 1U) / kWorkspaceAlign * kWorkspaceAlign; }

std::vector<int64_t> Dims(const aclTensor* tensor)
{
    if (tensor == nullptr) return {};
    int64_t* rawDims = nullptr;
    uint64_t count = 0;
    const aclnnStatus status = aclGetViewShape(tensor, &rawDims, &count);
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

bool IsType(const aclTensor* tensor, aclDataType expected)
{
    aclDataType actual = ACL_DT_UNDEFINED;
    return tensor != nullptr && aclGetDataType(tensor, &actual) == ACL_SUCCESS && actual == expected;
}

bool IsContiguousNd(const aclTensor* tensor)
{
    if (tensor == nullptr) return false;
    aclFormat format = ACL_FORMAT_ND;
    if (aclGetFormat(tensor, &format) != ACL_SUCCESS || format != ACL_FORMAT_ND) return false;
    const auto dims = Dims(tensor);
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

bool ShapeIs(const aclTensor* tensor, std::initializer_list<int64_t> expected, aclDataType dtype)
{
    if (!IsType(tensor, dtype) || !IsContiguousNd(tensor)) return false;
    const auto dims = Dims(tensor);
    return dims.size() == expected.size() && std::equal(dims.begin(), dims.end(), expected.begin());
}

bool Numel(const aclTensor* tensor, uint64_t limit, uint64_t& count)
{
    count = 1;
    if (!IsContiguousNd(tensor)) return false;
    const auto dims = Dims(tensor);
    for (const int64_t dim : dims)
    {
        if (dim < 0 || static_cast<uint64_t>(dim) > limit || count > limit) return false;
        count *= static_cast<uint64_t>(dim);
    }
    return count <= limit;
}

uint64_t Pad8(uint64_t count) { return count == 0U ? 8U : (count + 7U) / 8U * 8U; }

bool ValidateTypes(const std::vector<const aclTensor*>& inputs, const aclTensor* output)
{
    if (inputs.size() != kInputCount) return false;
    for (size_t i = 0; i < 7U; ++i)
    {
        if (!IsType(inputs[i], ACL_FLOAT)) return false;
    }
    for (size_t i = 7U; i < 10U; ++i)
    {
        if (!IsType(inputs[i], ACL_INT32)) return false;
    }
    return IsType(inputs[10], ACL_FLOAT) && IsType(output, ACL_FLOAT);
}

bool ValidateShapes(const std::vector<const aclTensor*>& inputs, const aclTensor* output,
                    PublicDescription& description)
{
    const auto xDims = Dims(inputs[0]);
    if (xDims.size() != 3U || xDims[1] != kChannels || xDims[2] != kDim) return false;
    const int64_t n = xDims[0];
    if (n < 0 || n > kMaxNodes || n > std::numeric_limits<int64_t>::max() / kChannels) return false;
    const int64_t m = n * kChannels;
    if (!ShapeIs(inputs[0], {n, kChannels, kDim}, ACL_FLOAT) || !ShapeIs(inputs[1], {n, kDim, kChannels}, ACL_FLOAT) ||
        !ShapeIs(inputs[2], {kDim, m}, ACL_FLOAT) || !ShapeIs(inputs[3], {n, kK1, kChannels}, ACL_FLOAT) ||
        !ShapeIs(inputs[4], {n, kK2, kChannels}, ACL_FLOAT) || !ShapeIs(inputs[5], {n, kChannels}, ACL_FLOAT) ||
        !ShapeIs(output, {n, kChannels}, ACL_FLOAT))
    {
        return false;
    }
    description.nodes = n;
    description.mTotal = m;
    description.chunkNodes = std::min(n, kChunkNodes);
    return true;
}

bool ValidateTables(const std::vector<const aclTensor*>& inputs, PublicDescription& description)
{
    uint64_t padded = 0;
    for (size_t i = 0; i < 4U; ++i)
    {
        uint64_t count = 0;
        if (!Numel(inputs[7U + i], kMaxTable, count)) return false;
        const uint64_t current = Pad8(count);
        if (current > kMaxTable || (i != 0U && current != padded)) return false;
        if (i == 0U) padded = current;
        description.rawTableCounts[i] = count;
        description.copyTables = description.copyTables || count != current;
    }
    description.pPad = padded;
    return true;
}

bool Validate(const std::vector<const aclTensor*>& inputs, const aclTensor* output, PublicDescription& description)
{
    description = {};
    if (!ValidateTypes(inputs, output) || !ValidateShapes(inputs, output, description)) return false;
    uint64_t u1Count = 0;
    if (!Numel(inputs[6], kDim, u1Count) || u1Count != kDim) return false;
    return description.nodes == 0 || ValidateTables(inputs, description);
}

PublicLayout StaticLayout(const PublicDescription& description)
{
    PublicLayout layout;
    if (description.nodes == 0) return layout;
    const uint64_t mc = static_cast<uint64_t>(description.chunkNodes) * kChannels;
    layout.aTOffset = 0;
    layout.aTCapacity = static_cast<uint64_t>(kJPad) * mc * sizeof(float);
    layout.out2Offset = AlignUp(layout.aTCapacity);
    layout.out2Capacity = static_cast<uint64_t>(kDim) * mc * sizeof(float);
    uint64_t cursor = AlignUp(layout.out2Offset + layout.out2Capacity);
    if (description.copyTables)
    {
        for (size_t i = 0; i < 4U; ++i)
        {
            layout.tableOffsets[i] = cursor;
            cursor = AlignUp(cursor + description.pPad * sizeof(uint32_t));
        }
    }
    layout.staticSize = cursor;
    layout.totalSize = cursor;
    return layout;
}

void* RawAddress(const aclTensor* tensor, uint64_t byteOffset = 0)
{
    void* base = nullptr;
    if (tensor == nullptr || aclGetRawTensorAddr(tensor, &base) != ACL_SUCCESS || base == nullptr)
    {
        return nullptr;
    }
    return static_cast<uint8_t*>(base) + byteOffset;
}

void* WorkspaceAddress(void* workspace, uint64_t offset, uint64_t size)
{
    return size == 0U ? nullptr : static_cast<uint8_t*>(workspace) + offset;
}

aclTensor* CreateTensor(std::initializer_list<int64_t> shape, aclDataType dtype, void* data)
{
    if (data == nullptr) return nullptr;
    const std::vector<int64_t> dims(shape);
    std::vector<int64_t> strides(dims.size(), 1);
    for (size_t reverse = dims.size(); reverse > 1U; --reverse)
    {
        const size_t i = reverse - 1U;
        strides[i - 1U] = strides[i] * dims[i];
    }
    return aclCreateTensor(dims.data(), dims.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, dims.data(), dims.size(),
                           data);
}

void CreateChunkDataTensors(const std::vector<const aclTensor*>& inputs, const aclTensor* output,
                            const PublicDescription& description, const PublicLayout& layout, int64_t node0,
                            int64_t validNodes, void* workspace, bool queryOnly, ChunkTensors& chunk)
{
    const int64_t mc = validNodes * kChannels;
    const uint64_t nodeOffset = static_cast<uint64_t>(node0);
    void* const intermediate = workspace;
    void* const aT = queryOnly ? intermediate : WorkspaceAddress(workspace, layout.aTOffset, layout.aTCapacity);
    void* const out2 = queryOnly ? intermediate : WorkspaceAddress(workspace, layout.out2Offset, layout.out2Capacity);
    chunk.values[XT] = CreateTensor({validNodes, kDim, kChannels}, ACL_FLOAT,
                                    RawAddress(inputs[1], nodeOffset * kDim * kChannels * sizeof(float)));
    chunk.values[Z1] = CreateTensor({validNodes, kK1, kChannels}, ACL_FLOAT,
                                    RawAddress(inputs[3], nodeOffset * kK1 * kChannels * sizeof(float)));
    chunk.values[Z2] = CreateTensor({validNodes, kK2, kChannels}, ACL_FLOAT,
                                    RawAddress(inputs[4], nodeOffset * kK2 * kChannels * sizeof(float)));
    chunk.values[AT] = CreateTensor({kJPad, mc}, ACL_FLOAT, aT);
    // The shifted xtm base selects this chunk; its row stride remains the global M=N*96.
    chunk.values[XTM] = CreateTensor({kDim, description.mTotal}, ACL_FLOAT,
                                     RawAddress(inputs[2], nodeOffset * kChannels * sizeof(float)));
    chunk.values[OUT2] = CreateTensor({kDim, mc}, ACL_FLOAT, out2);
    chunk.values[X] = CreateTensor({validNodes, kChannels, kDim}, ACL_FLOAT,
                                   RawAddress(inputs[0], nodeOffset * kChannels * kDim * sizeof(float)));
    chunk.values[Z3] =
        CreateTensor({validNodes, kChannels}, ACL_FLOAT, RawAddress(inputs[5], nodeOffset * kChannels * sizeof(float)));
    chunk.values[U1] = CreateTensor({kDim}, ACL_FLOAT, RawAddress(inputs[6]));
    chunk.values[OUT] =
        CreateTensor({validNodes, kChannels}, ACL_FLOAT, RawAddress(output, nodeOffset * kChannels * sizeof(float)));
}

aclnnStatus CreateChunkTensors(const std::vector<const aclTensor*>& inputs, const aclTensor* output,
                               const PublicDescription& description, const PublicLayout& layout, int64_t node0,
                               int64_t validNodes, void* workspace, bool queryOnly, ChunkTensors& chunk)
{
    CreateChunkDataTensors(inputs, output, description, layout, node0, validNodes, workspace, queryOnly, chunk);
    void* const intermediate = workspace;
    const std::array<aclDataType, 4> tableTypes = {ACL_INT32, ACL_INT32, ACL_INT32, ACL_FLOAT};
    for (size_t i = 0; i < 4U; ++i)
    {
        void* address = nullptr;
        if (description.copyTables)
        {
            address = queryOnly ? intermediate : static_cast<uint8_t*>(workspace) + layout.tableOffsets[i];
        }
        else
        {
            address = RawAddress(inputs[7U + i]);
        }
        chunk.values[TAB_J + i] = CreateTensor({static_cast<int64_t>(description.pPad)}, tableTypes[i], address);
    }
    for (const aclTensor* tensor : chunk.values)
    {
        if (tensor == nullptr) return ACL_ERROR_INVALID_PARAM;
    }
    return ACL_SUCCESS;
}

aclnnStatus QueryPhases(const ChunkTensors& chunk, PhaseSizes& sizes, PhaseExecutors& executors)
{
    aclnnStatus status = aclnnMaceScGenAGetWorkspaceSize(chunk.values[XT], chunk.values[Z1], chunk.values[Z2],
                                                         chunk.values[AT], &sizes.gen, &executors.gen);
    if (status != ACL_SUCCESS) return status;
    status = aclnnMaceScSparseMmGetWorkspaceSize(chunk.values[AT], chunk.values[XTM], chunk.values[TAB_J],
                                                 chunk.values[TAB_V], chunk.values[TAB_W], chunk.values[TAB_VAL],
                                                 chunk.values[OUT2], &sizes.mm, &executors.mm);
    if (status != ACL_SUCCESS) return status;
    return aclnnMaceScTail2GetWorkspaceSize(chunk.values[OUT2], chunk.values[XTM], chunk.values[X], chunk.values[Z3],
                                            chunk.values[U1], chunk.values[OUT], &sizes.tail, &executors.tail);
}

aclnnStatus QueryLayout(const std::vector<const aclTensor*>& inputs, const aclTensor* output,
                        const PublicDescription& description, void* workspace, bool queryOnly, PublicLayout& layout)
{
    if (description.nodes == 0) return ACL_SUCCESS;
    ChunkTensors chunk;
    PhaseExecutors executors;
    PhaseSizes sizes;
    aclnnStatus status =
        CreateChunkTensors(inputs, output, description, layout, 0, description.chunkNodes, workspace, queryOnly, chunk);
    if (status != ACL_SUCCESS) return status;
    status = QueryPhases(chunk, sizes, executors);
    if (status != ACL_SUCCESS) return status;
    uint64_t cursor = layout.staticSize;
    layout.genOffset = AlignUp(cursor);
    layout.genSize = sizes.gen;
    cursor = layout.genOffset + layout.genSize;
    layout.mmOffset = AlignUp(cursor);
    layout.mmSize = sizes.mm;
    cursor = layout.mmOffset + layout.mmSize;
    layout.tailOffset = AlignUp(cursor);
    layout.tailSize = sizes.tail;
    layout.totalSize = layout.tailOffset + layout.tailSize;
    return ACL_SUCCESS;
}

aclnnStatus MaterializeTables(const std::vector<const aclTensor*>& inputs, const PublicDescription& description,
                              const PublicLayout& layout, void* workspace, aclrtStream stream)
{
    if (!description.copyTables) return ACL_SUCCESS;
    for (size_t i = 0; i < 4U; ++i)
    {
        void* const destination = static_cast<uint8_t*>(workspace) + layout.tableOffsets[i];
        const size_t paddedBytes = static_cast<size_t>(description.pPad * sizeof(uint32_t));
        aclError status = aclrtMemsetAsync(destination, paddedBytes, 0, paddedBytes, stream);
        if (status != ACL_SUCCESS) return status;
        const size_t rawBytes = static_cast<size_t>(description.rawTableCounts[i] * sizeof(uint32_t));
        if (rawBytes != 0U)
        {
            void* const source = RawAddress(inputs[7U + i]);
            if (source == nullptr) return ACL_ERROR_INVALID_PARAM;
            status = aclrtMemcpyAsync(destination, rawBytes, source, rawBytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream);
            if (status != ACL_SUCCESS) return status;
        }
    }
    return ACL_SUCCESS;
}

aclnnStatus ExecuteChunk(const std::vector<const aclTensor*>& inputs, const aclTensor* output,
                         const PublicDescription& description, const PublicLayout& layout, void* workspace,
                         aclrtStream stream, int64_t chunkIndex)
{
    const int64_t node0 = chunkIndex * kChunkNodes;
    const int64_t validNodes = std::min(kChunkNodes, description.nodes - node0);
    const int64_t mc = validNodes * kChannels;
    ChunkTensors chunk;
    PhaseExecutors executors;
    PhaseSizes sizes;
    aclnnStatus status =
        CreateChunkTensors(inputs, output, description, layout, node0, validNodes, workspace, false, chunk);
    if (status != ACL_SUCCESS) return status;
    status = QueryPhases(chunk, sizes, executors);
    if (status != ACL_SUCCESS) return status;
    if (sizes.gen > layout.genSize || sizes.mm > layout.mmSize || sizes.tail > layout.tailSize)
    {
        return ACL_ERROR_INVALID_PARAM;
    }

    // GenA writes rows [0,372); preserve the original zeroed [372,384) workspace rows.
    void* const aTPadding =
        static_cast<uint8_t*>(workspace) + layout.aTOffset + static_cast<uint64_t>(kJ) * mc * sizeof(float);
    const size_t paddingBytes = static_cast<size_t>((kJPad - kJ) * mc * sizeof(float));
    status = aclrtMemsetAsync(aTPadding, paddingBytes, 0, paddingBytes, stream);
    if (status != ACL_SUCCESS) return status;
    status = aclnnMaceScGenA(WorkspaceAddress(workspace, layout.genOffset, layout.genSize), layout.genSize,
                             executors.gen, stream);
    if (status != ACL_SUCCESS) return status;
    status = aclnnMaceScSparseMm(WorkspaceAddress(workspace, layout.mmOffset, layout.mmSize), layout.mmSize,
                                 executors.mm, stream);
    if (status != ACL_SUCCESS) return status;
    return aclnnMaceScTail2(WorkspaceAddress(workspace, layout.tailOffset, layout.tailSize), layout.tailSize,
                            executors.tail, stream);
}
}  // namespace

aclnnStatus aclnnMaceScSparseCgGetWorkspaceSize(const aclTensor* x, const aclTensor* xt, const aclTensor* xtm,
                                                const aclTensor* z1, const aclTensor* z2, const aclTensor* z3,
                                                const aclTensor* u1, const aclTensor* tabfJ, const aclTensor* tabfV,
                                                const aclTensor* tabfW, const aclTensor* tabfVal, const aclTensor* out,
                                                uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (workspaceSize == nullptr || executor == nullptr) return ACL_ERROR_INVALID_PARAM;
    const std::vector<const aclTensor*> inputs = {x, xt, xtm, z1, z2, z3, u1, tabfJ, tabfV, tabfW, tabfVal};
    PublicDescription description;
    if (!Validate(inputs, out, description)) return ACL_ERROR_INVALID_PARAM;
#ifdef ACLNN_WITH_BINARY
    static const uint32_t opTypeId = op::GenOpTypeId("MaceScSparseCg", MaceScSparseCg_RESOURCES);
    (void)opTypeId;
#endif
    PublicLayout layout = StaticLayout(description);
    if (description.nodes != 0)
    {
        void* const queryAddress = RawAddress(out);
        if (queryAddress == nullptr) return ACL_ERROR_INVALID_PARAM;
        const aclnnStatus status = QueryLayout(inputs, out, description, queryAddress, true, layout);
        if (status != ACL_SUCCESS) return status;
    }
    UniqueExecutor publicExecutor("aclnnMaceScSparseCg");
    if (publicExecutor.get() == nullptr) return ACL_ERROR_INVALID_PARAM;
    publicExecutor->GetInputTensors() = inputs;
    publicExecutor->GetOutputTensors() = {out};
    *workspaceSize = layout.totalSize;
    publicExecutor.ReleaseTo(executor);
    return ACL_SUCCESS;
}

aclnnStatus aclnnMaceScSparseCg(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    if (executor == nullptr || stream == nullptr) return ACL_ERROR_INVALID_PARAM;
    const auto& inputs = executor->GetInputTensors();
    const auto& outputs = executor->GetOutputTensors();
    if (inputs.size() != kInputCount || outputs.size() != 1U) return ACL_ERROR_INVALID_PARAM;
    PublicDescription description;
    if (!Validate(inputs, outputs[0], description)) return ACL_ERROR_INVALID_PARAM;
    PublicLayout layout = StaticLayout(description);
    if (description.nodes == 0) return ACL_SUCCESS;
    if (workspace == nullptr || workspaceSize < layout.staticSize) return ACL_ERROR_INVALID_PARAM;
    aclnnStatus status = QueryLayout(inputs, outputs[0], description, workspace, false, layout);
    if (status != ACL_SUCCESS) return status;
    if (workspaceSize < layout.totalSize) return ACL_ERROR_INVALID_PARAM;
    status = MaterializeTables(inputs, description, layout, workspace, stream);
    if (status != ACL_SUCCESS) return status;

    const int64_t chunkCount = (description.nodes + kChunkNodes - 1) / kChunkNodes;
    for (int64_t chunkIndex = 0; chunkIndex < chunkCount; ++chunkIndex)
    {
        status = ExecuteChunk(inputs, outputs[0], description, layout, workspace, stream, chunkIndex);
        if (status != ACL_SUCCESS) return status;
    }
    return ACL_SUCCESS;
}
