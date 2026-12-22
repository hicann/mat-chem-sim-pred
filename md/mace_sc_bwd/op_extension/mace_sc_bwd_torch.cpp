/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Torch direct-invoke path. Input transposes and all intermediate tensors remain internal.
// K_A and K_B are launched on the same stream. Tiling H2D uses that stream, and the small
// u1 D2H flush followed by stream(true) preserves the existing task-queue discipline.
// Non-contiguous public inputs are materialized with contiguous() before raw access.

#include <torch/extension.h>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>

#include "../../common/mace_sc_bwd_tiling.h"
#include "ops.h"
#include "third_party/acl/inc/acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

// Direct-launch declarations and their Torch-only definitions use C++ linkage to match the ASC host stubs.
void mace_sc_a_kernel(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* xtm, uint8_t* z1t, uint8_t* z2t,
                      uint8_t* go, uint8_t* t2, uint8_t* t3, uint8_t* tabJ, uint8_t* tabP, uint8_t* tabV,
                      uint8_t* tab2K, uint8_t* tab2P, uint8_t* tab2V, uint8_t* tiling);
void mace_sc_b_kernel(uint32_t blockDim, void* l2Ctrl, void* stream, uint8_t* xtm, uint8_t* z1t, uint8_t* z2t,
                      uint8_t* go, uint8_t* z3, uint8_t* u1, uint8_t* t2, uint8_t* t3, uint8_t* gxt, uint8_t* tabJ,
                      uint8_t* tabP, uint8_t* tabV, uint8_t* tab2K, uint8_t* tab2P, uint8_t* tab2V, uint8_t* tiling);

namespace ascend_kernel
{

namespace
{

uint32_t ScbEnvMc(const char* name, uint32_t defVal, uint32_t maxVal)
{
    const char* text = std::getenv(name);
    if (text == nullptr || *text == '\0')
    {
        return defVal;
    }
    const long value = std::strtol(text, nullptr, 10);
    if (value <= 0)
    {
        return defVal;
    }
    uint32_t mc = static_cast<uint32_t>(value);
    if (mc > maxVal)
    {
        mc = maxVal;
    }
    if (mc < MACE_SCB_MC_MIN)
    {
        mc = MACE_SCB_MC_MIN;
    }
    mc = (mc + 7U) & ~7U;
    if (mc > maxVal)
    {
        mc = maxVal & ~7U;
    }
    return mc;
}

at::Tensor ScbPad8(const at::Tensor& tensor)
{
    const int64_t n = tensor.numel();
    int64_t padded = (n + 7) / 8 * 8;
    if (padded == 0)
    {
        padded = 8;
    }
    if (padded == n && tensor.is_contiguous() && tensor.storage_offset() == 0)
    {
        return tensor;
    }
    at::Tensor out = at::zeros({padded}, tensor.options());
    if (n > 0)
    {
        out.narrow(0, 0, n).copy_(tensor.reshape({n}));
    }
    return out;
}

struct TorchInputs
{
    const at::Tensor& gradOut;
    const at::Tensor& x;
    const at::Tensor& z1;
    const at::Tensor& z2;
    const at::Tensor& z3;
    const at::Tensor& u1;
    const at::Tensor& tabJ;
    const at::Tensor& tabP;
    const at::Tensor& tabV;
    const at::Tensor& tab2K;
    const at::Tensor& tab2P;
    const at::Tensor& tab2V;
};

void ValidateFloatTypes(const TorchInputs& input)
{
    TORCH_CHECK(input.gradOut.scalar_type() == at::kFloat && input.x.scalar_type() == at::kFloat &&
                    input.z1.scalar_type() == at::kFloat && input.z2.scalar_type() == at::kFloat &&
                    input.z3.scalar_type() == at::kFloat && input.u1.scalar_type() == at::kFloat,
                "data tensors must be FP32");
    TORCH_CHECK(input.tabV.scalar_type() == at::kFloat && input.tab2V.scalar_type() == at::kFloat,
                "value tables must be FP32");
}

void ValidateIndexTypes(const TorchInputs& input)
{
    TORCH_CHECK(input.tabJ.scalar_type() == at::kInt && input.tabP.scalar_type() == at::kInt &&
                    input.tab2K.scalar_type() == at::kInt && input.tab2P.scalar_type() == at::kInt,
                "index tables must be int32");
}

void ValidateShapes(const TorchInputs& input)
{
    TORCH_CHECK(input.x.dim() == 3 && input.x.size(1) == MACE_SCB_C && input.x.size(2) == MACE_SCB_D,
                "x must be [N,96,16], got ", input.x.sizes());
    const int64_t n = input.x.size(0);
    TORCH_CHECK(input.z1.dim() == 3 && input.z1.sizes() == (at::IntArrayRef{n, MACE_SCB_K1, MACE_SCB_C}),
                "z1 must be [N,23,96], got ", input.z1.sizes());
    TORCH_CHECK(input.z2.dim() == 3 && input.z2.sizes() == (at::IntArrayRef{n, MACE_SCB_K2, MACE_SCB_C}),
                "z2 must be [N,4,96], got ", input.z2.sizes());
    TORCH_CHECK(input.gradOut.dim() == 2 && input.gradOut.sizes() == (at::IntArrayRef{n, MACE_SCB_C}),
                "grad_out must be [N,96], got ", input.gradOut.sizes());
    TORCH_CHECK(input.z3.dim() == 2 && input.z3.sizes() == (at::IntArrayRef{n, MACE_SCB_C}), "z3 must be [N,96], got ",
                input.z3.sizes());
    TORCH_CHECK(input.u1.numel() == MACE_SCB_D, "u1 must be [16], got ", input.u1.sizes());
    TORCH_CHECK(n >= 0, "N must be >= 0");
    TORCH_CHECK(n <= 500000, "N too large (M=N*96 must keep GM row offsets sane), got ", n);
}

void ValidateDevices(const TorchInputs& input)
{
    TORCH_CHECK(input.x.is_privateuseone() && input.z1.is_privateuseone() && input.z2.is_privateuseone() &&
                    input.z3.is_privateuseone() && input.gradOut.is_privateuseone() && input.u1.is_privateuseone(),
                "data tensors must be on NPU");
    const int64_t device = input.x.get_device();
    TORCH_CHECK(input.z1.get_device() == device && input.z2.get_device() == device && input.z3.get_device() == device &&
                    input.gradOut.get_device() == device && input.u1.get_device() == device,
                "all data tensors must be on the same NPU device");
}

void ValidateInputs(const TorchInputs& input)
{
    ValidateFloatTypes(input);
    ValidateIndexTypes(input);
    ValidateShapes(input);
    ValidateDevices(input);
}

struct ScbTableTensors
{
    at::Tensor tabJ;
    at::Tensor tabP;
    at::Tensor tabV;
    at::Tensor tab2K;
    at::Tensor tab2P;
    at::Tensor tab2V;
    int64_t pPad = 0;
    int64_t p2Pad = 0;
};

ScbTableTensors PrepareTables(const TorchInputs& input)
{
    ScbTableTensors tables;
    tables.tabJ = ScbPad8(input.tabJ);
    tables.tabP = ScbPad8(input.tabP);
    tables.tabV = ScbPad8(input.tabV);
    tables.tab2K = ScbPad8(input.tab2K);
    tables.tab2P = ScbPad8(input.tab2P);
    tables.tab2V = ScbPad8(input.tab2V);
    tables.pPad = tables.tabJ.numel();
    tables.p2Pad = tables.tab2K.numel();
    TORCH_CHECK(tables.pPad >= 1, "u3p table must be non-empty (P >= 1; empty -> shim path)");
    TORCH_CHECK(tables.pPad <= MACE_SCB_P_MAX, "u3p table too large (P <= ", MACE_SCB_P_MAX, "), got ", tables.pPad);
    TORCH_CHECK(tables.p2Pad <= MACE_SCB_P2_MAX, "u2p table too large (P2 <= ", MACE_SCB_P2_MAX, "), got ",
                tables.p2Pad);
    TORCH_CHECK(tables.tabP.numel() == tables.pPad && tables.tabV.numel() == tables.pPad,
                "tab_p/tab_v must match tab_j");
    TORCH_CHECK(tables.tab2P.numel() == tables.p2Pad && tables.tab2V.numel() == tables.p2Pad,
                "tab2_p/tab2_v must match tab2_k");
    const int64_t device = input.x.get_device();
    for (const at::Tensor* tensor :
         {&tables.tabJ, &tables.tabP, &tables.tabV, &tables.tab2K, &tables.tab2P, &tables.tab2V})
    {
        TORCH_CHECK(tensor->is_privateuseone() && tensor->get_device() == device,
                    "nnz tables must be on the same NPU device");
    }
    return tables;
}

struct ScbContiguousTensors
{
    at::Tensor go;
    at::Tensor x;
    at::Tensor z1;
    at::Tensor z2;
    at::Tensor z3;
    at::Tensor u1;
};

ScbContiguousTensors MakeContiguous(const TorchInputs& input)
{
    ScbContiguousTensors result;
    result.go = input.gradOut.is_contiguous() ? input.gradOut : input.gradOut.contiguous();
    result.x = input.x.is_contiguous() ? input.x : input.x.contiguous();
    result.z1 = input.z1.is_contiguous() ? input.z1 : input.z1.contiguous();
    result.z2 = input.z2.is_contiguous() ? input.z2 : input.z2.contiguous();
    result.z3 = input.z3.is_contiguous() ? input.z3 : input.z3.contiguous();
    result.u1 = input.u1.is_contiguous() ? input.u1 : input.u1.contiguous();
    return result;
}

struct ScbComputeTensors
{
    at::Tensor xtm;
    at::Tensor z1t;
    at::Tensor z2t;
    at::Tensor go;
    at::Tensor z3;
    at::Tensor gxt;
    at::Tensor t2;
    at::Tensor t3;
};

ScbComputeTensors PrepareLayout(const ScbContiguousTensors& input, int64_t m)
{
    ScbComputeTensors result;
    result.xtm = input.x.permute({2, 0, 1}).contiguous().view({MACE_SCB_D, m});
    result.z1t = input.z1.permute({1, 0, 2}).contiguous().view({MACE_SCB_K1, m});
    result.z2t = input.z2.permute({1, 0, 2}).contiguous().view({MACE_SCB_K2, m});
    result.go = input.go.reshape({m});
    result.z3 = input.z3.reshape({m});
    result.gxt = at::empty({MACE_SCB_D, m}, input.x.options());
    result.t2 = at::empty({MACE_SCB_D, m}, input.x.options());
    result.t3 = at::empty({MACE_SCB_D, m}, input.x.options());
    return result;
}

uint32_t QueryBlockNum()
{
    int32_t deviceId = -1;
    aclrtGetDevice(&deviceId);
    int64_t availableCoreNum = 0;
    const auto ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &availableCoreNum);
    TORCH_CHECK(ret == ACL_SUCCESS && availableCoreNum > 0, "failed to get NPU vector core count");
    return static_cast<uint32_t>(availableCoreNum);
}

MaceScBwdKernelTiling MakeTiling(uint32_t blockNum, int64_t m, int64_t pPad, int64_t p2Pad)
{
    MaceScBwdKernelTiling tiling{};
    tiling.blockNum = blockNum;
    tiling.mTotal = static_cast<uint32_t>(m);
    tiling.mcA = ScbEnvMc("CANNBOT_SCBWD_MCA", MACE_SCB_MCA_DEFAULT, MACE_SCB_MCA_MAX);
    tiling.mcB = ScbEnvMc("CANNBOT_SCBWD_MCB", MACE_SCB_MCB_DEFAULT, MACE_SCB_MCB_MAX);
    tiling.pPad = static_cast<uint32_t>(pPad);
    tiling.p2Pad = static_cast<uint32_t>(p2Pad);
    return tiling;
}

at::Tensor UploadTiling(const MaceScBwdKernelTiling& tiling, const at::TensorOptions& options, aclrtStream stream)
{
    at::Tensor tensor = at::empty({static_cast<int64_t>(sizeof(MaceScBwdKernelTiling))}, options.dtype(at::kByte));
    const aclError ret = aclrtMemcpyAsync(tensor.mutable_data_ptr(), sizeof(MaceScBwdKernelTiling), &tiling,
                                          sizeof(MaceScBwdKernelTiling), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    TORCH_CHECK(ret == ACL_ERROR_NONE, "tiling H2D failed: ", static_cast<int>(ret));
    return tensor;
}

void LaunchKernels(const ScbComputeTensors& tensors, const ScbTableTensors& tables, const at::Tensor& u1,
                   const at::Tensor& tiling, uint32_t blockNum, aclrtStream stream)
{
    mace_sc_a_kernel(blockNum, nullptr, stream, reinterpret_cast<uint8_t*>(tensors.xtm.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.z1t.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.z2t.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.go.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.t2.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.t3.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tabJ.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tabP.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tabV.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tab2K.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tab2P.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tab2V.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tiling.mutable_data_ptr()));
    mace_sc_b_kernel(blockNum, nullptr, stream, reinterpret_cast<uint8_t*>(tensors.xtm.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.z1t.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.z2t.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.go.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.z3.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(u1.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.t2.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.t3.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tensors.gxt.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tabJ.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tabP.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tabV.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tab2K.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tab2P.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tables.tab2V.mutable_data_ptr()),
                     reinterpret_cast<uint8_t*>(tiling.mutable_data_ptr()));
}

}  // namespace

at::Tensor mace_sc_bwd_torch(const at::Tensor& grad_out, const at::Tensor& x, const at::Tensor& z1,
                             const at::Tensor& z2, const at::Tensor& z3, const at::Tensor& u1, const at::Tensor& tab_j,
                             const at::Tensor& tab_p, const at::Tensor& tab_v, const at::Tensor& tab2_k,
                             const at::Tensor& tab2_p, const at::Tensor& tab2_v)
{
    const TorchInputs input{grad_out, x, z1, z2, z3, u1, tab_j, tab_p, tab_v, tab2_k, tab2_p, tab2_v};
    ValidateInputs(input);
    const int64_t n = x.size(0);
    if (n == 0)
    {
        return at::empty({MACE_SCB_D, 0}, x.options());
    }
    const int64_t m = n * static_cast<int64_t>(MACE_SCB_C);
    ScbTableTensors tables = PrepareTables(input);
    ScbContiguousTensors contiguous = MakeContiguous(input);
    ScbComputeTensors tensors = PrepareLayout(contiguous, m);

    auto u1Flush = contiguous.u1.to(at::kCPU);
    (void)u1Flush;
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    const uint32_t blockNum = QueryBlockNum();
    const MaceScBwdKernelTiling tiling = MakeTiling(blockNum, m, tables.pPad, tables.p2Pad);
    at::Tensor tilingTensor = UploadTiling(tiling, x.options(), stream);
    LaunchKernels(tensors, tables, contiguous.u1, tilingTensor, blockNum, stream);
    return tensors.gxt;
}

}  // namespace ascend_kernel
