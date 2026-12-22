/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Torch direct-invoke path: three AIV kernels per 512-node chunk on one stream.
// Device workspace, batched tiling and four host staging slots stay persistent because
// eager launches are asynchronous. Non-contiguous inputs and unpadded tables are
// materialized before launch; N=0 returns without launching a kernel.

#include <torch/extension.h>

#include <array>
#include <cstdlib>
#include <memory>

#include "../../common/mace_sc_sparse_cg_tiling.h"
#include "../../common/mace_symmetric_contraction_tiling.h"
#include "ops.h"
#include "third_party/acl/inc/acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

// Direct-launch declarations intentionally use C++ linkage to match the verified ASC host stubs.
void mace_sc_gen_a(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* xt, uint8_t* z1, uint8_t* z2, uint8_t* aT,
                   uint8_t* tiling);
void mace_sc_sparse_mm(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* aT, uint8_t* xtm, uint8_t* out2,
                       uint8_t* tabJ, uint8_t* tabV, uint8_t* tabW, uint8_t* tabVal, uint8_t* tiling);
void mace_sc_tail2(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* out2, uint8_t* xtm, uint8_t* x, uint8_t* z3,
                   uint8_t* u1, uint8_t* out, uint8_t* tiling);

namespace ascend_kernel
{
namespace
{

using mace_sc_sparse_cg::MaceScgKernelTiling;

constexpr uint32_t SCG_CHUNK_NODES = MACE_SC_MC_NODES;
constexpr uint32_t SCG_MC = MACE_SC_MC;
constexpr uint32_t SCG_TILING_RING = 4;
constexpr uint64_t nodeXt = MACE_SC_D * MACE_SC_C * sizeof(float);
constexpr uint64_t nodeZ1 = MACE_SC_K1 * MACE_SC_C * sizeof(float);
constexpr uint64_t nodeZ2 = MACE_SC_K2 * MACE_SC_C * sizeof(float);
constexpr uint64_t nodeZ3 = MACE_SC_C * sizeof(float);
constexpr uint64_t nodeX = MACE_SC_C * MACE_SC_D * sizeof(float);

enum ScgDataIndex
{
    SCG_X = 0,
    SCG_XT,
    SCG_XTM,
    SCG_Z1,
    SCG_Z2,
    SCG_Z3,
    SCG_U1,
    SCG_DATA_COUNT
};

enum ScgTableIndex
{
    SCG_TAB_J = 0,
    SCG_TAB_V,
    SCG_TAB_W,
    SCG_TAB_VAL,
    SCG_TABLE_COUNT
};

using ScgDataTensors = std::array<at::Tensor, SCG_DATA_COUNT>;
using ScgTableTensors = std::array<at::Tensor, SCG_TABLE_COUNT>;

uint32_t ScgEnvVt()
{
    using mace_sc_sparse_cg::MACE_SCG_VT_DEFAULT;
    using mace_sc_sparse_cg::MACE_SCG_VT_MAX;
    using mace_sc_sparse_cg::MACE_SCG_VT_MIN;
    const char* s = std::getenv("CANNBOT_SCG_VT");
    if (s == nullptr || *s == '\0')
    {
        return MACE_SCG_VT_DEFAULT;
    }
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    TORCH_CHECK(end != nullptr && *end == '\0' && v >= static_cast<long>(MACE_SCG_VT_MIN) &&
                    v <= static_cast<long>(MACE_SCG_VT_MAX),
                "CANNBOT_SCG_VT must be an integer in [", MACE_SCG_VT_MIN, ", ", MACE_SCG_VT_MAX,
                "] (multiple of 8), got '", s, "'");
    return (static_cast<uint32_t>(v) + 7u) & ~7u;
}

at::Tensor ScgPad8(const at::Tensor& t)
{
    const int64_t n = t.numel();
    int64_t np = (n + 7) / 8 * 8;
    if (np == 0)
    {
        np = 8;
    }
    if (np == n && t.is_contiguous() && t.storage_offset() == 0)
    {
        return t;
    }
    at::Tensor out = at::zeros({np}, t.options());
    if (n > 0)
    {
        out.narrow(0, 0, n).copy_(t.reshape({n}));
    }
    return out;
}

void ValidateScgTypes(const ScgDataTensors& inputs, const ScgTableTensors& tables)
{
    const auto f32 = at::kFloat;
    TORCH_CHECK(inputs[SCG_X].scalar_type() == f32 && inputs[SCG_XT].scalar_type() == f32 &&
                    inputs[SCG_XTM].scalar_type() == f32 && inputs[SCG_Z1].scalar_type() == f32 &&
                    inputs[SCG_Z2].scalar_type() == f32 && inputs[SCG_Z3].scalar_type() == f32 &&
                    inputs[SCG_U1].scalar_type() == f32 && tables[SCG_TAB_VAL].scalar_type() == f32,
                "data/value tensors must be FP32");
    TORCH_CHECK(tables[SCG_TAB_J].scalar_type() == at::kInt && tables[SCG_TAB_V].scalar_type() == at::kInt &&
                    tables[SCG_TAB_W].scalar_type() == at::kInt,
                "index tables must be int32");
}

int64_t ValidateScgShapes(const ScgDataTensors& inputs)
{
    const at::Tensor& x = inputs[SCG_X];
    TORCH_CHECK(x.dim() == 3 && x.size(1) == MACE_SC_C && x.size(2) == MACE_SC_D, "x must be [N,96,16], got ",
                x.sizes());
    const int64_t n = x.size(0);
    TORCH_CHECK(inputs[SCG_XT].dim() == 3 && inputs[SCG_XT].size(0) == n && inputs[SCG_XT].size(1) == MACE_SC_D &&
                    inputs[SCG_XT].size(2) == MACE_SC_C,
                "xt must be [N,16,96], got ", inputs[SCG_XT].sizes());
    TORCH_CHECK(
        inputs[SCG_XTM].dim() == 2 && inputs[SCG_XTM].size(0) == MACE_SC_D && inputs[SCG_XTM].size(1) == n * MACE_SC_C,
        "xtm must be [16, N*96], got ", inputs[SCG_XTM].sizes());
    TORCH_CHECK(inputs[SCG_Z1].dim() == 3 && inputs[SCG_Z1].sizes() == (at::IntArrayRef{n, MACE_SC_K1, MACE_SC_C}),
                "z1 must be [N,23,96], got ", inputs[SCG_Z1].sizes());
    TORCH_CHECK(inputs[SCG_Z2].dim() == 3 && inputs[SCG_Z2].sizes() == (at::IntArrayRef{n, MACE_SC_K2, MACE_SC_C}),
                "z2 must be [N,4,96], got ", inputs[SCG_Z2].sizes());
    TORCH_CHECK(inputs[SCG_Z3].dim() == 2 && inputs[SCG_Z3].sizes() == (at::IntArrayRef{n, MACE_SC_C}),
                "z3 must be [N,96], got ", inputs[SCG_Z3].sizes());
    TORCH_CHECK(inputs[SCG_U1].numel() == MACE_SC_D, "u1 must be [16], got ", inputs[SCG_U1].sizes());
    TORCH_CHECK(n >= 0, "N must be >= 0");
    TORCH_CHECK(n <= 500000, "N too large (M=N*96 must keep GM row offsets sane), got ", n);
    return n;
}

void ValidateScgDevices(const ScgDataTensors& inputs)
{
    TORCH_CHECK(inputs[SCG_X].is_privateuseone() && inputs[SCG_XT].is_privateuseone() &&
                    inputs[SCG_XTM].is_privateuseone() && inputs[SCG_Z1].is_privateuseone() &&
                    inputs[SCG_Z2].is_privateuseone() && inputs[SCG_Z3].is_privateuseone() &&
                    inputs[SCG_U1].is_privateuseone(),
                "data tensors must be on NPU");
    const int64_t dev = inputs[SCG_X].get_device();
    for (size_t i = SCG_XT; i < SCG_DATA_COUNT; ++i)
    {
        TORCH_CHECK(inputs[i].get_device() == dev, "all data tensors must be on the same NPU device");
    }
}

int64_t ValidateScgInputs(const ScgDataTensors& inputs, const ScgTableTensors& tables)
{
    ValidateScgTypes(inputs, tables);
    const int64_t n = ValidateScgShapes(inputs);
    ValidateScgDevices(inputs);
    return n;
}

struct ScgPreparedInputs
{
    ScgDataTensors data;
    ScgTableTensors tables;
    int64_t nodes = 0;
    int64_t m = 0;
    int64_t pPad = 0;
};

ScgPreparedInputs PrepareScgInputs(const ScgDataTensors& inputs, const ScgTableTensors& inputTables, int64_t n)
{
    ScgPreparedInputs prepared;
    prepared.nodes = n;
    prepared.m = n * static_cast<int64_t>(MACE_SC_C);
    for (size_t i = 0; i < SCG_TABLE_COUNT; ++i)
    {
        prepared.tables[i] = ScgPad8(inputTables[i]);
    }
    prepared.pPad = prepared.tables[SCG_TAB_J].numel();
    using mace_sc_sparse_cg::MACE_SCG_P_MAX;
    TORCH_CHECK(prepared.pPad <= static_cast<int64_t>(MACE_SCG_P_MAX),
                "sparse_cg table too large (P <= ", MACE_SCG_P_MAX, "), got ", prepared.pPad);
    TORCH_CHECK(prepared.tables[SCG_TAB_V].numel() == prepared.pPad &&
                    prepared.tables[SCG_TAB_W].numel() == prepared.pPad &&
                    prepared.tables[SCG_TAB_VAL].numel() == prepared.pPad,
                "tabf_v/tabf_w/tabf_val must match tabf_j length");
    const int64_t dev = inputs[SCG_X].get_device();
    for (const at::Tensor& table : prepared.tables)
    {
        TORCH_CHECK(table.is_privateuseone() && table.get_device() == dev, "nnz tables must be on the same NPU device");
    }
    for (size_t i = 0; i < SCG_DATA_COUNT; ++i)
    {
        prepared.data[i] = inputs[i].is_contiguous() ? inputs[i] : inputs[i].contiguous();
    }
    return prepared;
}

struct ScgPersistentState
{
    at::Tensor aTWs;
    at::Tensor out2Ws;
    at::Tensor tiling;
    uint32_t capacity = 0;
    int64_t sigN = -1;
    int64_t sigP = -1;
    int64_t sigVt = -1;
    uint32_t ringIdx = 0;
    std::array<std::unique_ptr<uint8_t[]>, SCG_TILING_RING> ring;
    uint32_t aivBlockNum = 0;
    uint32_t vt = 0;
    bool initialized = false;
};

ScgPersistentState& GetScgState()
{
    static ScgPersistentState st;
    return st;
}

void InitializeScgState(ScgPersistentState& st, const at::TensorOptions& opts)
{
    if (st.initialized) return;
    int32_t deviceId = -1;
    aclrtGetDevice(&deviceId);
    int64_t vecCoreNum = 0;
    const aclError ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &vecCoreNum);
    TORCH_CHECK(ret == ACL_SUCCESS && vecCoreNum > 0, "failed to get NPU vector core count");
    st.aivBlockNum = static_cast<uint32_t>(vecCoreNum);
    st.aTWs = at::zeros({static_cast<int64_t>(MACE_SC_J_PAD), static_cast<int64_t>(SCG_MC)}, opts);
    st.out2Ws = at::empty({static_cast<int64_t>(MACE_SC_D), static_cast<int64_t>(SCG_MC)}, opts);
    st.tiling = at::empty({static_cast<int64_t>(sizeof(MaceScgKernelTiling))}, opts.dtype(at::kByte));
    for (auto& slot : st.ring)
    {
        slot.reset(new uint8_t[sizeof(MaceScgKernelTiling)]);
    }
    st.capacity = 1;
    st.sigN = -1;
    st.sigP = -1;
    st.sigVt = -1;
    st.ringIdx = 0;
    st.initialized = true;
}

void EnsureScgTilingCapacity(ScgPersistentState& st, int64_t numChunks, const at::TensorOptions& opts)
{
    if (numChunks <= static_cast<int64_t>(st.capacity)) return;
    st.tiling = at::empty({numChunks * static_cast<int64_t>(sizeof(MaceScgKernelTiling))}, opts.dtype(at::kByte));
    for (auto& slot : st.ring)
    {
        slot.reset(new uint8_t[numChunks * sizeof(MaceScgKernelTiling)]);
    }
    st.capacity = static_cast<uint32_t>(numChunks);
    st.sigN = -1;
}

void UploadScgTiling(ScgPersistentState& st, const ScgPreparedInputs& prepared, int64_t numChunks,
                     aclrtStream aclStream)
{
    if (st.sigN == prepared.nodes && st.sigP == prepared.pPad && st.sigVt == static_cast<int64_t>(st.vt)) return;
    st.ringIdx = (st.ringIdx + 1) % SCG_TILING_RING;
    uint8_t* staging = st.ring[st.ringIdx].get();
    for (int64_t c = 0; c < numChunks; ++c)
    {
        const int64_t node0 = c * SCG_CHUNK_NODES;
        const int64_t validNodes =
            (prepared.nodes - node0 < SCG_CHUNK_NODES) ? (prepared.nodes - node0) : SCG_CHUNK_NODES;
        auto* t = reinterpret_cast<MaceScgKernelTiling*>(staging + c * sizeof(MaceScgKernelTiling));
        t->base.blockNum = st.aivBlockNum;
        t->base.node0 = static_cast<uint32_t>(node0);
        t->base.validNodes = static_cast<uint32_t>(validNodes);
        t->base.mc = MACE_SC_C * static_cast<uint32_t>(validNodes);
        t->base.pad0 = 0;
        t->base.pad1 = 0;
        t->mTotal = static_cast<uint32_t>(prepared.m);
        t->pPad = static_cast<uint32_t>(prepared.pPad);
        t->vt = st.vt;
        t->pad2 = 0;
    }
    const aclError mcRet =
        aclrtMemcpyAsync(st.tiling.mutable_data_ptr(), numChunks * sizeof(MaceScgKernelTiling), staging,
                         numChunks * sizeof(MaceScgKernelTiling), ACL_MEMCPY_HOST_TO_DEVICE, aclStream);
    TORCH_CHECK(mcRet == ACL_SUCCESS, "scg tiling batch H2D failed: ", static_cast<int>(mcRet));
    st.sigN = prepared.nodes;
    st.sigP = prepared.pPad;
    st.sigVt = static_cast<int64_t>(st.vt);
}

void LaunchScgChunks(const ScgPreparedInputs& prepared, at::Tensor& out, ScgPersistentState& st, aclrtStream aclStream)
{
    uint8_t* xtBase = reinterpret_cast<uint8_t*>(prepared.data[SCG_XT].mutable_data_ptr());
    uint8_t* z1Base = reinterpret_cast<uint8_t*>(prepared.data[SCG_Z1].mutable_data_ptr());
    uint8_t* z2Base = reinterpret_cast<uint8_t*>(prepared.data[SCG_Z2].mutable_data_ptr());
    uint8_t* z3Base = reinterpret_cast<uint8_t*>(prepared.data[SCG_Z3].mutable_data_ptr());
    uint8_t* xBase = reinterpret_cast<uint8_t*>(prepared.data[SCG_X].mutable_data_ptr());
    uint8_t* xtmBase = reinterpret_cast<uint8_t*>(prepared.data[SCG_XTM].mutable_data_ptr());
    uint8_t* u1Base = reinterpret_cast<uint8_t*>(prepared.data[SCG_U1].mutable_data_ptr());
    uint8_t* outBase = reinterpret_cast<uint8_t*>(out.mutable_data_ptr());
    uint8_t* aTWs = reinterpret_cast<uint8_t*>(st.aTWs.mutable_data_ptr());
    uint8_t* out2Ws = reinterpret_cast<uint8_t*>(st.out2Ws.mutable_data_ptr());
    uint8_t* tabJPtr = reinterpret_cast<uint8_t*>(prepared.tables[SCG_TAB_J].mutable_data_ptr());
    uint8_t* tabVPtr = reinterpret_cast<uint8_t*>(prepared.tables[SCG_TAB_V].mutable_data_ptr());
    uint8_t* tabWPtr = reinterpret_cast<uint8_t*>(prepared.tables[SCG_TAB_W].mutable_data_ptr());
    uint8_t* tabValPtr = reinterpret_cast<uint8_t*>(prepared.tables[SCG_TAB_VAL].mutable_data_ptr());
    uint8_t* tilingBase = reinterpret_cast<uint8_t*>(st.tiling.mutable_data_ptr());
    const uint64_t nodeM = static_cast<uint64_t>(MACE_SC_C) * sizeof(float);
    const int64_t numChunks = (prepared.nodes + SCG_CHUNK_NODES - 1) / SCG_CHUNK_NODES;
    for (int64_t c = 0; c < numChunks; ++c)
    {
        const int64_t node0 = c * SCG_CHUNK_NODES;
        uint8_t* chunkTiling = tilingBase + c * sizeof(MaceScgKernelTiling);
        uint8_t* xtmChunk = xtmBase + static_cast<uint64_t>(node0) * nodeM;
        mace_sc_gen_a(st.aivBlockNum, nullptr, aclStream, xtBase + static_cast<uint64_t>(node0) * nodeXt,
                      z1Base + static_cast<uint64_t>(node0) * nodeZ1, z2Base + static_cast<uint64_t>(node0) * nodeZ2,
                      aTWs, chunkTiling);
        mace_sc_sparse_mm(st.aivBlockNum, nullptr, aclStream, aTWs, xtmChunk, out2Ws, tabJPtr, tabVPtr, tabWPtr,
                          tabValPtr, chunkTiling);
        mace_sc_tail2(st.aivBlockNum, nullptr, aclStream, out2Ws, xtmChunk,
                      xBase + static_cast<uint64_t>(node0) * nodeX, z3Base + static_cast<uint64_t>(node0) * nodeZ3,
                      u1Base, outBase + static_cast<uint64_t>(node0) * nodeZ3, chunkTiling);
    }
}

}  // namespace

at::Tensor mace_sc_sparse_cg_torch(const at::Tensor& x, const at::Tensor& xt, const at::Tensor& xtm,
                                   const at::Tensor& z1, const at::Tensor& z2, const at::Tensor& z3,
                                   const at::Tensor& u1, const at::Tensor& tabf_j, const at::Tensor& tabf_v,
                                   const at::Tensor& tabf_w, const at::Tensor& tabf_val)
{
    const ScgDataTensors inputs = {x, xt, xtm, z1, z2, z3, u1};
    const ScgTableTensors inputTables = {tabf_j, tabf_v, tabf_w, tabf_val};
    const int64_t n = ValidateScgInputs(inputs, inputTables);
    if (n == 0)
    {
        return at::empty({0, static_cast<int64_t>(MACE_SC_C)}, x.options());
    }
    ScgPreparedInputs prepared = PrepareScgInputs(inputs, inputTables, n);

    // Preserve the TASK_QUEUE flush point before direct kernel launches.
    auto u1Flush = prepared.data[SCG_U1].to(at::kCPU);
    (void)u1Flush;
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    const c10_npu::NPUGuard deviceGuard(x.device());
    auto& st = GetScgState();
    st.vt = ScgEnvVt();
    const auto opts = prepared.data[SCG_X].options();
    InitializeScgState(st, opts);
    auto out = at::empty({n, static_cast<int64_t>(MACE_SC_C)}, opts);
    const int64_t numChunks = (n + SCG_CHUNK_NODES - 1) / SCG_CHUNK_NODES;
    EnsureScgTilingCapacity(st, numChunks, opts);
    UploadScgTiling(st, prepared, numChunks, aclStream);
    LaunchScgChunks(prepared, out, st, aclStream);
    return out;
}

}  // namespace ascend_kernel
