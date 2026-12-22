/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// mace_sma_bwd 的 torch 通路（direct-invoke）
//
// 架构（DESIGN §3.1，Phase-1 前向 torch.cpp 纪律照抄）:
//   ★ CSR 全 host 侧 device torch 算子构建（零 D2H/同步）:
//       receiver-CSR: ctx 提供 → 直接复用（storage padding guard）；缺省 → 自建
//         perm = stable sort(rcv as f32) + offsets = searchsorted(sorted, arange(N+1))
//         + csr_e = perm + csr_snd = snd[perm]（前向同配方，AiCore 原生 1.3ms 级）
//       sender-CSR（B2 用，恒自建）: 同配方按 snd→f32 stable sort。
//   ★ gxe [E,96] 为唯一 GM 中间量（B1 写 → B2 读，同 stream 顺序保证依赖）。
//   ★ TASK_QUEUE 纪律（507035 根因）: CSR 构建 aclnn 之后、直接 launch 之前显式
//     getCurrentNPUStream().stream(true) flush（清空 task queue，把 aclnn 真正入队）。
//   ★ invPerm 逆置换表 host 一次性构建 H2D（gT[p·96+u] = gradRow[off_B+u·d_B+m]，
//     字节偏移口径——Gather srcOffset 单位 = 字节，前向 perm 同构）。
//
// guard 全部 fail-loud（TORCH_CHECK）；输出 at::empty（kernel 全行写出含空段零行）。
// op 签名以 op_extension/register.cpp 的 m.def 为准（三可空 CSR 参数 all-or-none）。

#include <torch/extension.h>

#include <array>
#include <cstdint>
#include <limits>
#include <tuple>
#include <vector>

#include "../../common/mace_sma_bwd_tiling.h"
#include "ops.h"
#include "third_party/acl/inc/acl/acl.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"

namespace ascend_kernel
{

namespace
{

// gT 读入的逆置换表（host 一次性构建，与 kernel Gather 字节偏移契约一致）：
//   gT[p][u] = gradRow[off_B + u·d_B + m]（p = yoff_B + m）
//   invPerm[p·96 + u] = (off_B + u·d_B + m) · 4  —— Gather 的 srcOffset 单位 = 字节
//   （前向 perm 表的逆置换；WALKTHROUGH §0-12 独立重推导闭环）
const std::vector<int32_t>& SmInvPermTable()
{
    static const std::vector<int32_t> table = []
    {
        std::vector<int32_t> inv(MACE_SMA_BWD_OUT_DIM, 0);
        const std::array<uint32_t, 4> dims = {MACE_SMA_BWD_BLOCK_DIMS[0], MACE_SMA_BWD_BLOCK_DIMS[1],
                                              MACE_SMA_BWD_BLOCK_DIMS[2], MACE_SMA_BWD_BLOCK_DIMS[3]};
        const std::array<uint32_t, 4> offs = {MACE_SMA_BWD_BLOCK_OFFS[0], MACE_SMA_BWD_BLOCK_OFFS[1],
                                              MACE_SMA_BWD_BLOCK_OFFS[2], MACE_SMA_BWD_BLOCK_OFFS[3]};
        const std::array<uint32_t, 4> yoffs = {MACE_SMA_BWD_YBLOCK_OFFS[0], MACE_SMA_BWD_YBLOCK_OFFS[1],
                                               MACE_SMA_BWD_YBLOCK_OFFS[2], MACE_SMA_BWD_YBLOCK_OFFS[3]};
        for (uint32_t b = 0; b < 4; ++b)
        {
            for (uint32_t u = 0; u < MACE_SMA_BWD_NUM_U; ++u)
            {
                for (uint32_t m = 0; m < dims[b]; ++m)
                {
                    const uint32_t p = yoffs[b] + m;
                    inv[p * MACE_SMA_BWD_NUM_U + u] = static_cast<int32_t>((offs[b] + u * dims[b] + m) * sizeof(float));
                }
            }
        }
        return inv;
    }();
    return table;
}

// host 侧 CSR 构建（前向同配方：f32 stable sort + searchsorted，零 D2H）
//   返回 padded 底储张量（8 元素网格 padding 契约；对 Python 层由调用方 narrow 履约）
//   receiver 变体（bySender=false）返回三元组；sender 变体 sndPadT 为空
//   （B2 只需 snd_e，段主隐含）
struct CsrPadded
{
    at::Tensor offsetsPad;
    at::Tensor ePadT;
    at::Tensor sndPadT;
};

CsrPadded BuildSortedCsr(const at::Tensor& eiC, int64_t n, int64_t e, bool bySender, int64_t nOffPad, int64_t ePad,
                         const at::TensorOptions& intOpts)
{
    at::Tensor keyF = eiC.select(0, bySender ? 0 : 1).to(at::kFloat);
    at::Tensor sortedKey;
    at::Tensor perm;
    std::tie(sortedKey, perm) = at::sort(keyF, /*stable=*/true, /*dim=*/0, /*descending=*/false);
    at::Tensor bnd = at::arange(nOffPad, keyF.options());
    at::Tensor offsetsPad = at::searchsorted(sortedKey, bnd, /*out_int32=*/true, /*right=*/false);
    at::Tensor csrEPad = at::zeros({ePad}, intOpts);
    csrEPad.narrow(0, 0, e).copy_(perm);  // i64 → i32（段内边 id 升序 = stable sort）
    at::Tensor csrSndPad;
    if (!bySender)
    {
        csrSndPad = at::zeros({ePad}, intOpts);
        csrSndPad.narrow(0, 0, e).copy_(eiC.select(0, 0).index_select(0, perm));
    }
    return {offsetsPad, csrEPad, csrSndPad};
}

struct ShapeInfo
{
    int64_t n;
    int64_t e;
    int64_t device;
};

struct CsrContext
{
    int64_t n;
    int64_t e;
    int64_t device;
    int64_t nOffPad;
    int64_t ePad;
    at::TensorOptions intOpts;
};

struct ContiguousInputs
{
    at::Tensor gradOut;
    at::Tensor nodeFeats;
    at::Tensor edgeAttrs;
    at::Tensor tpWeights;
    at::Tensor edgeIndex;
};

struct BackwardOutputs
{
    at::Tensor gnf;
    at::Tensor gw;
    at::Tensor gy;
    at::Tensor gxe;
};

struct DeviceMetadata
{
    at::Tensor tiling;
    at::Tensor invPerm;
};

void ValidateDtypes(const at::Tensor& grad_out, const at::Tensor& node_feats, const at::Tensor& edge_attrs,
                    const at::Tensor& tp_weights, const at::Tensor& edge_index)
{
    TORCH_CHECK(grad_out.scalar_type() == at::kFloat, "grad_out must be FP32, got ", grad_out.scalar_type());
    TORCH_CHECK(node_feats.scalar_type() == at::kFloat, "node_feats must be FP32, got ", node_feats.scalar_type());
    TORCH_CHECK(edge_attrs.scalar_type() == at::kFloat, "edge_attrs must be FP32, got ", edge_attrs.scalar_type());
    TORCH_CHECK(tp_weights.scalar_type() == at::kFloat, "tp_weights must be FP32, got ", tp_weights.scalar_type());
    const bool idxI64 = edge_index.scalar_type() == at::kLong;
    TORCH_CHECK(idxI64 || edge_index.scalar_type() == at::kInt, "edge_index dtype must be int64 or int32, got ",
                edge_index.scalar_type());
}

void ValidateShapes(const at::Tensor& grad_out, const at::Tensor& node_feats, const at::Tensor& edge_attrs,
                    const at::Tensor& tp_weights, const at::Tensor& edge_index)
{
    TORCH_CHECK(grad_out.dim() == 2 && grad_out.size(1) == MACE_SMA_BWD_OUT_DIM, "grad_out must be (N,",
                MACE_SMA_BWD_OUT_DIM, "), got ", grad_out.sizes());
    TORCH_CHECK(node_feats.dim() == 2 && node_feats.size(1) == MACE_SMA_BWD_NUM_U, "node_feats must be (N,",
                MACE_SMA_BWD_NUM_U, "), got ", node_feats.sizes());
    TORCH_CHECK(edge_attrs.dim() == 2 && edge_attrs.size(1) == MACE_SMA_BWD_NUM_L, "edge_attrs must be (E,",
                MACE_SMA_BWD_NUM_L, "), got ", edge_attrs.sizes());
    TORCH_CHECK(tp_weights.dim() == 2 && tp_weights.size(1) == MACE_SMA_BWD_W_STRIDE, "tp_weights must be (E,",
                MACE_SMA_BWD_W_STRIDE, "), got ", tp_weights.sizes());
    TORCH_CHECK(edge_index.dim() == 2 && edge_index.size(0) == 2, "edge_index must be (2,E), got ", edge_index.sizes());
}

ShapeInfo ValidateInputs(const at::Tensor& grad_out, const at::Tensor& node_feats, const at::Tensor& edge_attrs,
                         const at::Tensor& tp_weights, const at::Tensor& edge_index)
{
    ValidateDtypes(grad_out, node_feats, edge_attrs, tp_weights, edge_index);
    ValidateShapes(grad_out, node_feats, edge_attrs, tp_weights, edge_index);
    TORCH_CHECK(grad_out.is_privateuseone() && node_feats.is_privateuseone() && edge_attrs.is_privateuseone() &&
                    tp_weights.is_privateuseone() && edge_index.is_privateuseone(),
                "all inputs must be on NPU");
    const int64_t dev = node_feats.get_device();
    TORCH_CHECK(grad_out.get_device() == dev && edge_attrs.get_device() == dev && tp_weights.get_device() == dev &&
                    edge_index.get_device() == dev,
                "all inputs must be on the same NPU device");
    const int64_t n = node_feats.size(0);
    const int64_t e = edge_index.size(1);
    TORCH_CHECK(grad_out.size(0) == n, "grad_out N mismatch: ", grad_out.sizes(), " vs node_feats ",
                node_feats.sizes());
    TORCH_CHECK(edge_attrs.size(0) == e && tp_weights.size(0) == e, "edge count mismatch: edge_index E=", e,
                ", edge_attrs ", edge_attrs.sizes(), ", tp_weights ", tp_weights.sizes());
    TORCH_CHECK(n <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()) &&
                    e <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
                "N/E must fit int32 (kernel CSR index type)");
    TORCH_CHECK(n < (int64_t{1} << 24), "N must be < 2^24 (f32 CSR sort key exactness), got ", n);
    TORCH_CHECK(n <= MACE_SMA_BWD_N_MAX, "N too large for kernel offsets window, got ", n);
    return {n, e, dev};
}

void ValidateProvidedCsr(const at::Tensor& offT, const at::Tensor& eT, const at::Tensor& sT, const CsrContext& context)
{
    TORCH_CHECK(offT.scalar_type() == at::kInt && eT.scalar_type() == at::kInt && sT.scalar_type() == at::kInt,
                "CSR tensors must be int32 (mace_scatter_mul_add product contract)");
    TORCH_CHECK(offT.dim() == 1 && offT.numel() == context.n + 1, "csr_offsets must be [N+1], got ", offT.sizes());
    TORCH_CHECK(eT.dim() == 1 && eT.numel() == context.e, "csr_e must be [E], got ", eT.sizes());
    TORCH_CHECK(sT.dim() == 1 && sT.numel() == context.e, "csr_snd must be [E], got ", sT.sizes());
    TORCH_CHECK(offT.is_privateuseone() && eT.is_privateuseone() && sT.is_privateuseone(),
                "CSR tensors must be on NPU");
    TORCH_CHECK(
        offT.get_device() == context.device && eT.get_device() == context.device && sT.get_device() == context.device,
        "CSR tensors must be on the same NPU device");
}

bool StorageOk(const at::Tensor& tensor, int64_t needElems, int64_t device)
{
    return tensor.storage_offset() == 0 && static_cast<int64_t>(tensor.storage().nbytes()) >= needElems * 4 &&
           tensor.get_device() == device;
}

CsrPadded MaterializeCsrPads(const at::Tensor& offT, const at::Tensor& eT, const at::Tensor& sT,
                             const CsrContext& context)
{
    at::Tensor offPad = at::zeros({context.nOffPad}, context.intOpts);
    offPad.narrow(0, 0, context.n + 1).copy_(offT);
    at::Tensor csrEPad = at::zeros({context.ePad}, context.intOpts);
    csrEPad.narrow(0, 0, context.e).copy_(eT);
    at::Tensor csrSndPad = at::zeros({context.ePad}, context.intOpts);
    csrSndPad.narrow(0, 0, context.e).copy_(sT);
    return {offPad, csrEPad, csrSndPad};
}

CsrPadded PrepareProvidedCsr(const std::optional<at::Tensor>& csr_offsets, const std::optional<at::Tensor>& csr_e,
                             const std::optional<at::Tensor>& csr_snd, const CsrContext& context, bool& reused)
{
    const bool hasAny = csr_offsets.has_value() || csr_e.has_value() || csr_snd.has_value();
    TORCH_CHECK(!hasAny || (csr_offsets.has_value() && csr_e.has_value() && csr_snd.has_value()),
                "CSR tensors must be provided together (all three or none)");
    if (!hasAny) return {};
    const at::Tensor& offT = *csr_offsets;
    const at::Tensor& eT = *csr_e;
    const at::Tensor& sT = *csr_snd;
    ValidateProvidedCsr(offT, eT, sT, context);
    if (StorageOk(offT, context.nOffPad, context.device) && StorageOk(eT, context.ePad, context.device) &&
        StorageOk(sT, context.ePad, context.device))
    {
        reused = true;
        return {offT, eT, sT};
    }
    return MaterializeCsrPads(offT, eT, sT, context);
}

ContiguousInputs MakeContiguous(const at::Tensor& grad_out, const at::Tensor& node_feats, const at::Tensor& edge_attrs,
                                const at::Tensor& tp_weights, const at::Tensor& edge_index)
{
    return {grad_out.is_contiguous() ? grad_out : grad_out.contiguous(),
            node_feats.is_contiguous() ? node_feats : node_feats.contiguous(),
            edge_attrs.is_contiguous() ? edge_attrs : edge_attrs.contiguous(),
            tp_weights.is_contiguous() ? tp_weights : tp_weights.contiguous(),
            edge_index.is_contiguous() ? edge_index : edge_index.contiguous()};
}

BackwardOutputs AllocateOutputs(int64_t n, int64_t e, const at::TensorOptions& opts)
{
    auto gnf = at::empty({n, MACE_SMA_BWD_NUM_U}, opts);
    auto gw = at::empty({e, MACE_SMA_BWD_W_STRIDE}, opts);
    auto gy = at::empty({e, MACE_SMA_BWD_NUM_L}, opts);
    auto gxe = at::empty({e, MACE_SMA_BWD_NUM_U}, opts);
    return {gnf, gw, gy, gxe};
}

uint32_t QueryBlockNum(int64_t n)
{
    int32_t deviceId = -1;
    aclrtGetDevice(&deviceId);
    int64_t availableCoreNum = 0;
    auto ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &availableCoreNum);
    TORCH_CHECK(ret == ACL_SUCCESS && availableCoreNum > 0, "failed to get NPU vector core count");
    return static_cast<uint32_t>(availableCoreNum < n ? availableCoreNum : n);
}

DeviceMetadata UploadMetadata(int64_t n, int64_t e, uint32_t blockNum, const at::TensorOptions& opts,
                              const at::TensorOptions& intOpts, aclrtStream stream)
{
    MaceSmaBwdKernelTiling tilingData{};
    tilingData.blockNum = blockNum;
    tilingData.nTotal = static_cast<uint32_t>(n);
    tilingData.eTotal = static_cast<uint32_t>(e);
    at::Tensor tiling = at::empty({static_cast<int64_t>(sizeof(MaceSmaBwdKernelTiling))}, opts.dtype(at::kByte));
    aclrtMemcpyAsync(tiling.mutable_data_ptr(), sizeof(MaceSmaBwdKernelTiling), &tilingData,
                     sizeof(MaceSmaBwdKernelTiling), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    at::Tensor invPerm = at::empty({MACE_SMA_BWD_OUT_DIM}, intOpts);
    aclrtMemcpyAsync(invPerm.mutable_data_ptr(), MACE_SMA_BWD_OUT_DIM * sizeof(int32_t), SmInvPermTable().data(),
                     MACE_SMA_BWD_OUT_DIM * sizeof(int32_t), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    return {tiling, invPerm};
}

void LaunchEdge(const ContiguousInputs& inputs, const CsrPadded& receiver, const BackwardOutputs& outputs,
                const DeviceMetadata& metadata, uint32_t blockNum, aclrtStream stream)
{
    mace_sma_bwd_edge_kernel(blockNum, nullptr, stream, reinterpret_cast<uint8_t*>(inputs.gradOut.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(inputs.nodeFeats.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(inputs.edgeAttrs.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(inputs.tpWeights.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(outputs.gw.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(outputs.gxe.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(outputs.gy.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(receiver.offsetsPad.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(receiver.ePadT.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(receiver.sndPadT.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(metadata.tiling.mutable_data_ptr()),
                             reinterpret_cast<uint8_t*>(metadata.invPerm.mutable_data_ptr()));
}

void LaunchSender(const CsrPadded& sender, const BackwardOutputs& outputs, const DeviceMetadata& metadata,
                  uint32_t blockNum, aclrtStream stream)
{
    mace_sma_bwd_sender_kernel(blockNum, nullptr, stream, reinterpret_cast<uint8_t*>(outputs.gxe.mutable_data_ptr()),
                               reinterpret_cast<uint8_t*>(outputs.gnf.mutable_data_ptr()),
                               reinterpret_cast<uint8_t*>(sender.offsetsPad.mutable_data_ptr()),
                               reinterpret_cast<uint8_t*>(sender.ePadT.mutable_data_ptr()),
                               reinterpret_cast<uint8_t*>(metadata.tiling.mutable_data_ptr()));
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> ExecuteBackward(const ContiguousInputs& inputs,
                                                               const CsrPadded& receiver, const CsrPadded& sender,
                                                               const ShapeInfo& shape, const at::TensorOptions& opts,
                                                               const at::TensorOptions& intOpts)
{
    BackwardOutputs outputs = AllocateOutputs(shape.n, shape.e, opts);
    auto stream = c10_npu::getCurrentNPUStream().stream(true);
    const uint32_t blockNum = QueryBlockNum(shape.n);
    DeviceMetadata metadata = UploadMetadata(shape.n, shape.e, blockNum, opts, intOpts, stream);
    LaunchEdge(inputs, receiver, outputs, metadata, blockNum, stream);
    LaunchSender(sender, outputs, metadata, blockNum, stream);
    return {outputs.gnf, outputs.gw, outputs.gy};
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> mace_sma_bwd_torch(
    const at::Tensor& grad_out, const at::Tensor& node_feats, const at::Tensor& edge_attrs,
    const at::Tensor& tp_weights, const at::Tensor& edge_index, const std::optional<at::Tensor>& csr_offsets,
    const std::optional<at::Tensor>& csr_e, const std::optional<at::Tensor>& csr_snd)
{
    const ShapeInfo shape = ValidateInputs(grad_out, node_feats, edge_attrs, tp_weights, edge_index);
    auto opts = node_feats.options();
    auto intOpts = opts.dtype(at::kInt);
    if (shape.n == 0 || shape.e == 0)
    {
        auto gnf = at::zeros({shape.n, MACE_SMA_BWD_NUM_U}, opts);
        auto gw = at::zeros({shape.e, MACE_SMA_BWD_W_STRIDE}, opts);
        auto gy = at::zeros({shape.e, MACE_SMA_BWD_NUM_L}, opts);
        return {gnf, gw, gy};
    }

    const int64_t nOffPad = (shape.n + 8 + 7) / 8 * 8;
    const int64_t ePad = (shape.e + 7) / 8 * 8;
    const CsrContext csrContext{shape.n, shape.e, shape.device, nOffPad, ePad, intOpts};
    bool csrReused = false;
    CsrPadded receiver = PrepareProvidedCsr(csr_offsets, csr_e, csr_snd, csrContext, csrReused);
    ContiguousInputs inputs = MakeContiguous(grad_out, node_feats, edge_attrs, tp_weights, edge_index);
    if (!csrReused)
    {
        receiver = BuildSortedCsr(inputs.edgeIndex, shape.n, shape.e, false, nOffPad, ePad, intOpts);
    }
    CsrPadded sender = BuildSortedCsr(inputs.edgeIndex, shape.n, shape.e, true, nOffPad, ePad, intOpts);
    return ExecuteBackward(inputs, receiver, sender, shape, opts, intOpts);
}

}  // namespace ascend_kernel
