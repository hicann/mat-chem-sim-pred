/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

struct PbcInputInfo
{
    int64_t n = 0;
    int64_t numShifts = 0;
};

PbcInputInfo ValidateInputs(const at::Tensor& positions, const at::Tensor& ptr, const at::Tensor& cell,
                            const at::Tensor& shifts)
{
    TORCH_CHECK(positions.scalar_type() == at::kFloat, "positions must be FP32, got ", positions.scalar_type());
    TORCH_CHECK(positions.dim() == 2 && positions.size(1) == 3, "positions must be (N,3), got ", positions.sizes());
    TORCH_CHECK(positions.is_contiguous(), "positions must be contiguous (call .contiguous() first)");
    TORCH_CHECK(positions.is_privateuseone(), "positions must be on NPU");
    TORCH_CHECK(ptr.numel() == 0 || ptr.scalar_type() == at::kInt,
                "ptr must be int32 (kernel reads raw int32 bytes; got ", ptr.scalar_type(),
                ") — pass int32 (call .to(torch.int32))");
    TORCH_CHECK(ptr.numel() != 1, "ptr.numel()==1 is ambiguous (expected 0 or B+1 elements)");
    TORCH_CHECK(ptr.numel() == 0 || ptr.is_contiguous(), "ptr must be contiguous");
    TORCH_CHECK(ptr.numel() < static_cast<int64_t>(MACE_PBC_NL_MAX_GRAPHS) + 2, "too many graphs, B=", ptr.numel() - 1);
    if (ptr.numel() > 0)
    {
        TORCH_CHECK(ptr.is_privateuseone(), "ptr must be on NPU");
        TORCH_CHECK(ptr.get_device() == positions.get_device(),
                    "ptr and positions must be on the same NPU device, ptr=", ptr.get_device(),
                    ", positions=", positions.get_device());
    }
    TORCH_CHECK(cell.scalar_type() == at::kFloat, "cell must be FP32, got ", cell.scalar_type());
    TORCH_CHECK(cell.dim() == 2 || cell.dim() == 3, "cell must be (B,3,3) or (3,3), got dim=", cell.dim());
    TORCH_CHECK(cell.size(-1) == 3 && cell.size(-2) == 3, "cell must be (B,3,3) or (3,3), got ", cell.sizes());
    TORCH_CHECK(cell.is_contiguous(), "cell must be contiguous (call .contiguous() first)");
    TORCH_CHECK(cell.is_privateuseone(), "cell must be on NPU");
    TORCH_CHECK(cell.get_device() == positions.get_device(), "cell and positions must be on the same NPU device");
    TORCH_CHECK(shifts.scalar_type() == at::kInt, "shifts must be int32, got ", shifts.scalar_type());
    TORCH_CHECK(shifts.dim() == 2 && shifts.size(1) == 3, "shifts must be (S,3), got ", shifts.sizes());
    TORCH_CHECK(shifts.is_contiguous(), "shifts must be contiguous");
    TORCH_CHECK(shifts.is_privateuseone(), "shifts must be on NPU");
    TORCH_CHECK(shifts.get_device() == positions.get_device(), "shifts and positions must be on the same NPU device");
    const int64_t numShifts = shifts.size(0);
    TORCH_CHECK(numShifts >= 1, "shifts must contain at least the (0,0,0) row, got S=", numShifts);
    TORCH_CHECK(numShifts <= static_cast<int64_t>(MACE_PBC_NL_MAX_SHIFTS),
                "too many shifts (mirror images), S=", numShifts, " > ", MACE_PBC_NL_MAX_SHIFTS);
    const int64_t n = positions.size(0);
    TORCH_CHECK(n >= 1, "positions must contain at least one atom, got N=", n);
    TORCH_CHECK(n <= static_cast<int64_t>(MACE_PBC_NL_MAX_N), "N exceeds the correctness upper bound ",
                MACE_PBC_NL_MAX_N, ", got N=", n);
    PbcInputInfo result;
    result.n = n;
    result.numShifts = numShifts;
    return result;
}

at::Tensor NormalizeCell(const at::Tensor& cell, int64_t graphs)
{
    at::Tensor normalized = (cell.dim() == 2) ? cell.unsqueeze(0) : cell;
    if (normalized.size(0) == 1 && graphs > 1)
    {
        normalized = normalized.expand({graphs, 3, 3}).contiguous();
    }
    TORCH_CHECK(normalized.size(0) == graphs, "cell batch ", normalized.size(0), " != ptr graphs ", graphs);
    TORCH_CHECK(normalized.is_contiguous(), "normalized cell must be contiguous");
    return normalized;
}

void ValidateCapacityArgs(int64_t eMax, int64_t maxGraphN, int64_t n, int64_t numShifts)
{
    TORCH_CHECK(eMax >= 0, "e_max must be >= 0, got ", eMax);
    TORCH_CHECK(eMax <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()), "e_max exceeds INT32_MAX, got ",
                eMax);
    TORCH_CHECK(maxGraphN >= 1, "max_graph_n must be >= 1, got ", maxGraphN);
    TORCH_CHECK(maxGraphN <= n, "max_graph_n must be <= N, got ", maxGraphN, " > ", n);
    TORCH_CHECK(maxGraphN <= static_cast<int64_t>(MACE_PBC_NL_MAX_GRAPH_N), "max_graph_n ", maxGraphN,
                " exceeds the feasible single-graph width ", MACE_PBC_NL_MAX_GRAPH_N,
                " on this hardware (tileJ must stay 256: wider tileJ breaks the 32B bitmap-segment alignment or the "
                "192KB AIV UB); split the graph");
    TORCH_CHECK(
        n * (n - 1) * numShifts + n * (numShifts - 1) <= static_cast<int64_t>(std::numeric_limits<int32_t>::max()),
        "N*(N-1)*S exceeds INT32_MAX, N=", n, " S=", numShifts);
}

struct PbcTilingInfo
{
    MacePbcNlKernelTiling data{};
    uint64_t maskBytes = 0;
};

PbcTilingInfo BuildTiling(int64_t n, int64_t graphs, int64_t numShifts, int64_t eMax, int64_t maxGraphN, double cutoff,
                          bool hasPtr)
{
    PbcTilingInfo result;
    uint32_t tileJ = (static_cast<uint32_t>(maxGraphN) + 63) / 64 * 64;
    tileJ = std::max(tileJ, static_cast<uint32_t>(MACE_PBC_NL_TILE_J_MIN));
    tileJ = std::min(tileJ, static_cast<uint32_t>(MACE_PBC_NL_TILE_J_MAX));
    const uint32_t segBitmapBytes = tileJ / 8;
    result.maskBytes = static_cast<uint64_t>(n) * static_cast<uint64_t>(numShifts) * segBitmapBytes;
    TORCH_CHECK(result.maskBytes <= MACE_PBC_NL_MAX_MASK_BYTES, "mask scratch exceeds ", MACE_PBC_NL_MAX_MASK_BYTES,
                " bytes: N=", n, " S=", numShifts, " segBitmapBytes=", segBitmapBytes);
    result.data.eMax = static_cast<uint32_t>(eMax);
    result.data.maskStrideRow = AlignUp32(static_cast<uint32_t>(maxGraphN) * 2);
    result.data.rowsPerBatch = std::min<uint32_t>(MACE_PBC_NL_ROWS_PER_BATCH_MAX, MACE_PBC_NL_MAX_VEC_LANES / tileJ);
    const float cutoffF = static_cast<float>(cutoff);
    result.data.cutoffSq = cutoffF * cutoffF;
    result.data.nTotal = static_cast<uint32_t>(n);
    result.data.numGraphs = static_cast<uint32_t>(graphs);
    result.data.hasPtr = hasPtr ? 1U : 0U;
    result.data.numShifts = static_cast<uint32_t>(numShifts);
    result.data.tileJ = tileJ;
    return result;
}

struct PbcBuffers
{
    at::Tensor edgeIndex;
    at::Tensor unitShifts;
    at::Tensor numPg;
    at::Tensor numTot;
    at::Tensor maskBuf;
    at::Tensor sidBuf;
    at::Tensor rowCnt;
    at::Tensor rowGrp;
};

PbcBuffers AllocateBuffers(const at::Tensor& positions, int64_t eMax, int64_t graphs, uint64_t maskBytes, int64_t n)
{
    PbcBuffers buffers;
    buffers.edgeIndex = at::empty({2, eMax}, positions.options().dtype(at::kInt));
    buffers.unitShifts = at::empty({3, eMax}, positions.options().dtype(at::kInt));
    buffers.numPg = at::empty({graphs}, positions.options().dtype(at::kInt));
    buffers.numTot = at::empty({1}, positions.options().dtype(at::kInt));
    buffers.maskBuf = at::empty({static_cast<int64_t>(maskBytes)}, positions.options().dtype(at::kByte));
    buffers.sidBuf = at::empty({eMax}, positions.options().dtype(at::kInt));
    buffers.rowCnt = at::empty({n}, positions.options().dtype(at::kInt));
    buffers.rowGrp = at::empty({n}, positions.options().dtype(at::kInt));
    return buffers;
}

uint32_t GetBlockNum(int64_t n)
{
    int32_t deviceId = -1;
    aclrtGetDevice(&deviceId);
    int64_t availableCoreNum = 0;
    const auto ret = aclrtGetDeviceInfo(deviceId, ACL_DEV_ATTR_VECTOR_CORE_NUM, &availableCoreNum);
    TORCH_CHECK(ret == ACL_SUCCESS && availableCoreNum > 0, "failed to get NPU vector core count");
    const uint32_t blockNum = static_cast<uint32_t>(availableCoreNum < n ? availableCoreNum : n);
    return blockNum > 0 ? blockNum : 1U;
}

void CheckUbBudget(int64_t n, int64_t numShifts, int64_t graphs, uint32_t tileJ, uint32_t blockNum)
{
    const auto align32 = [](uint64_t v) { return (v + 31) / 32 * 32; };
    const uint32_t nU = static_cast<uint32_t>(n);
    const uint32_t sU = static_cast<uint32_t>(numShifts);
    const uint32_t gU = static_cast<uint32_t>(graphs);
    const uint32_t lanesMax = MACE_PBC_NL_ROWS_PER_BATCH_MAX * tileJ;
    uint64_t ubA = 0;
    ubA += static_cast<uint64_t>(tileJ) * 3 * 4;
    ubA += static_cast<uint64_t>(tileJ) * 3 * 4;
    ubA += static_cast<uint64_t>(3) * lanesMax * 4;
    ubA += static_cast<uint64_t>(3) * lanesMax * 4;
    ubA += static_cast<uint64_t>(tileJ) * 3 * 4;
    ubA += static_cast<uint64_t>(lanesMax) * 4 * 4;
    ubA += static_cast<uint64_t>(tileJ) * 4;
    ubA += align32(static_cast<uint64_t>(sU) * tileJ);
    ubA += static_cast<uint64_t>(tileJ) * 2;
    ubA += static_cast<uint64_t>(tileJ) * 2;
    ubA += 8192 + 64 + 256 + 64 + 64;
    const uint32_t rowsPerCore = (nU + blockNum - 1) / blockNum;
    ubA += align32(static_cast<uint64_t>(rowsPerCore) * 4) * 2;
    ubA += align32(static_cast<uint64_t>(gU + 1) * 4);
    ubA += align32(static_cast<uint64_t>(sU) * 12);
    ubA += static_cast<uint64_t>(MACE_PBC_NL_MAX_VEC_LANES) * 4;
    const uint32_t scanLen =
        (nU + 1 + MACE_PBC_NL_CMP_ALIGN_LANES - 1) / MACE_PBC_NL_CMP_ALIGN_LANES * MACE_PBC_NL_CMP_ALIGN_LANES;
    uint32_t kLast = 1;
    while ((kLast << 1) < scanLen)
    {
        kLast <<= 1;
    }
    const uint32_t scanZ = (kLast + 7) / 8 * 8;
    uint64_t ubB = 0;
    ubB += static_cast<uint64_t>(scanZ + scanLen) * 4;
    ubB += static_cast<uint64_t>(scanLen) * 4;
    ubB += std::max<uint64_t>(scanLen, static_cast<uint64_t>(gU) + 8) * 4;
    ubB += align32(static_cast<uint64_t>(gU + 1) * 4);
    ubB += align32(static_cast<uint64_t>(sU) * tileJ / 8);
    ubB += static_cast<uint64_t>(MACE_PBC_NL_GM_CHUNK) * 4 * 3;
    ubB += static_cast<uint64_t>(MACE_PBC_NL_STAGING_EDGES) * 4 * 3;
    ubB += align32(static_cast<uint64_t>(rowsPerCore) * 4);
    ubB += 32;
    ubB += align32(static_cast<uint64_t>(sU) * 12);
    const uint64_t ubMax = std::max(ubA, ubB);
    TORCH_CHECK(ubMax <= static_cast<uint64_t>(MACE_PBC_NL_UB_BUDGET_BYTES), "kernel UB budget ", ubMax,
                " bytes exceeds the feasible AIV envelope ", MACE_PBC_NL_UB_BUDGET_BYTES, " bytes (tileJ=", tileJ,
                " S=", numShifts, " G=", graphs, " N=", n,
                ") — the device-side failure mode is an undiagnosable vector-core exception; split the pool or "
                "reduce mirror images");
}

void LaunchPbcKernels(const at::Tensor& positions, const at::Tensor& ptr, const at::Tensor& cell,
                      const at::Tensor& shifts, PbcBuffers& buffers, MacePbcNlKernelTiling td, uint32_t blockNum)
{
    auto aclStream = c10_npu::getCurrentNPUStream().stream(true);
    td.blockNum = blockNum;
    at::Tensor tilingTensor =
        at::empty({static_cast<int64_t>(sizeof(MacePbcNlKernelTiling))}, positions.options().dtype(at::kByte));
    aclrtMemcpyAsync(tilingTensor.mutable_data_ptr(), sizeof(MacePbcNlKernelTiling), &td, sizeof(MacePbcNlKernelTiling),
                     ACL_MEMCPY_HOST_TO_DEVICE, aclStream);
    uint8_t* ptrDev = (ptr.numel() > 0) ? reinterpret_cast<uint8_t*>(ptr.mutable_data_ptr()) : nullptr;
    mace_pbc_radius_nl_mask_kernel(
        blockNum, nullptr, aclStream, reinterpret_cast<uint8_t*>(positions.mutable_data_ptr()), ptrDev,
        reinterpret_cast<uint8_t*>(cell.mutable_data_ptr()), reinterpret_cast<uint8_t*>(shifts.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(buffers.maskBuf.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(buffers.rowCnt.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(buffers.rowGrp.mutable_data_ptr()),
        reinterpret_cast<uint8_t*>(tilingTensor.mutable_data_ptr()));
    mace_pbc_radius_nl_emit_kernel(blockNum, nullptr, aclStream, ptrDev,
                                   reinterpret_cast<uint8_t*>(shifts.mutable_data_ptr()),
                                   reinterpret_cast<uint8_t*>(buffers.maskBuf.mutable_data_ptr()),
                                   reinterpret_cast<uint8_t*>(buffers.rowCnt.mutable_data_ptr()),
                                   reinterpret_cast<uint8_t*>(buffers.rowGrp.mutable_data_ptr()),
                                   reinterpret_cast<uint8_t*>(buffers.edgeIndex.mutable_data_ptr()),
                                   reinterpret_cast<uint8_t*>(buffers.unitShifts.mutable_data_ptr()),
                                   reinterpret_cast<uint8_t*>(buffers.numPg.mutable_data_ptr()),
                                   reinterpret_cast<uint8_t*>(buffers.numTot.mutable_data_ptr()),
                                   reinterpret_cast<uint8_t*>(tilingTensor.mutable_data_ptr()),
                                   reinterpret_cast<uint8_t*>(buffers.sidBuf.mutable_data_ptr()));
    mace_pbc_radius_nl_expand_kernel(blockNum, nullptr, aclStream,
                                     reinterpret_cast<uint8_t*>(buffers.unitShifts.mutable_data_ptr()),
                                     reinterpret_cast<uint8_t*>(buffers.numTot.mutable_data_ptr()),
                                     reinterpret_cast<uint8_t*>(shifts.mutable_data_ptr()),
                                     reinterpret_cast<uint8_t*>(buffers.sidBuf.mutable_data_ptr()),
                                     reinterpret_cast<uint8_t*>(tilingTensor.mutable_data_ptr()));
}
