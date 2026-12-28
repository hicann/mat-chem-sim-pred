/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "bucket_pack_mask_host.h"

namespace {

void BpExCheck(aclError err, const char* tag)
{
    if (err != ACL_SUCCESS) {
        throw std::runtime_error(std::string(tag) + " failed: " + std::to_string(err));
    }
}

struct BpExBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    explicit BpExBuf(size_t nbytes) : bytes(nbytes > 0 ? nbytes : 1)
    {
        BpExCheck(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST), "aclrtMalloc");
    }

    ~BpExBuf()
    {
        if (ptr) {
            aclrtFree(ptr);
        }
    }

    void Upload(const void* src, size_t nbytes) const
    {
        if (nbytes > 0) {
            BpExCheck(aclrtMemcpy(ptr, bytes, src, nbytes, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
        }
    }

    void Download(void* dst, size_t nbytes) const
    {
        if (nbytes > 0) {
            BpExCheck(aclrtMemcpy(dst, nbytes, ptr, nbytes, ACL_MEMCPY_DEVICE_TO_HOST), "download");
        }
    }
};

struct BpExRuntime {
    int32_t devId = 0;
    aclrtStream stream = nullptr;

    explicit BpExRuntime(int32_t dev) : devId(dev)
    {
        BpExCheck(aclInit(nullptr), "aclInit");
        BpExCheck(aclrtSetDevice(devId), "aclrtSetDevice");
        BpExCheck(aclrtCreateStream(&stream), "aclrtCreateStream");
    }

    ~BpExRuntime()
    {
        if (stream) {
            aclrtDestroyStream(stream);
        }
        aclrtResetDevice(devId);
        aclFinalize();
    }
};

int64_t BpExQueryCores(int32_t devId)
{
    int64_t cores = 1;
    if (aclrtGetDeviceInfo(
            static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &cores) != ACL_SUCCESS) {
        return 1;
    }
    return (cores > 0) ? cores : 1;
}

void BpExVerifyResults(
    const std::vector<float>& packed, const std::vector<int8_t>& mask,
    const std::vector<int32_t>& inv, const std::vector<int32_t>& caps)
{
    const std::vector<int32_t> expInv = {0, -1, 13, 21};
    const std::vector<int32_t> expCaps = {3, 13};
    if (inv != expInv || caps != expCaps) {
        throw std::runtime_error("inverse or caps mismatch");
    }
    for (size_t i = 0; i < 13; ++i) {
        const int8_t expM0 = (i < 3) ? 1 : 0;
        if (mask[i] != expM0 || mask[13 + i] != 1) {
            throw std::runtime_error("mask mismatch");
        }
    }
    for (size_t i = 0; i < 3; ++i) {
        if (std::fabs(packed[i] - static_cast<float>(i)) > 1e-5f) {
            throw std::runtime_error("bucket 0 data mismatch");
        }
    }
    for (size_t i = 0; i < 13; ++i) {
        if (std::fabs(packed[13 + i] - static_cast<float>(3 + i)) > 1e-5f) {
            throw std::runtime_error("bucket 1 data mismatch");
        }
    }
}

struct BpExDualShapes {
    std::vector<int64_t> dSeqs = {16, 1};
    std::vector<int64_t> dOff = {5};
    std::vector<int64_t> dPacked = {2, 13, 1};
    std::vector<int64_t> dMask = {2, 13};
    std::vector<int64_t> dInv = {4};
    std::vector<int64_t> dCaps = {2};
    std::vector<int64_t> bounds = {4, 8};
};

qiji_bp_host::BpLaunchArgs BpExMakeDualArgs(
    const BpExDualShapes& sh, const BpExBuf& dS, const BpExBuf& dO,
    const BpExBuf& dP, const BpExBuf& dM, const BpExBuf& dI, const BpExBuf& dC, int32_t devId)
{
    qiji_bp_host::BpLaunchArgs args = {};
    args.seqs = dS.ptr;
    args.offsets = dO.ptr;
    args.packed = dP.ptr;
    args.mask = dM.ptr;
    args.inverse = dI.ptr;
    args.caps = dC.ptr;
    args.seqsSpec = {sh.dSeqs.data(), 2, 0};
    args.offsetsSpec = {sh.dOff.data(), 1, 5};
    args.packedSpec = {sh.dPacked.data(), 3, 0};
    args.maskSpec = {sh.dMask.data(), 2, 3};
    args.inverseSpec = {sh.dInv.data(), 1, 5};
    args.capsSpec = {sh.dCaps.data(), 1, 5};
    args.boundaries = sh.bounds.data();
    args.boundariesLen = static_cast<int64_t>(sh.bounds.size());
    args.padValue = 0.0f;
    args.availableCoreNum = BpExQueryCores(devId);
    return args;
}

void RunDualBucketExample(const BpExRuntime& rt)
{
    BpExDualShapes sh;
    std::vector<float> hSeqs(16);
    for (size_t i = 0; i < hSeqs.size(); ++i) {
        hSeqs[i] = static_cast<float>(i);
    }
    const std::vector<int32_t> hOff = {0, 3, 3, 11, 16};

    BpExBuf dS(16 * sizeof(float));
    BpExBuf dO(5 * sizeof(int32_t));
    BpExBuf dP(26 * sizeof(float));
    BpExBuf dM(26 * sizeof(int8_t));
    BpExBuf dI(4 * sizeof(int32_t));
    BpExBuf dC(2 * sizeof(int32_t));
    dS.Upload(hSeqs.data(), hSeqs.size() * sizeof(float));
    dO.Upload(hOff.data(), hOff.size() * sizeof(int32_t));

    const qiji_bp_host::BpLaunchArgs args = BpExMakeDualArgs(sh, dS, dO, dP, dM, dI, dC, rt.devId);
    uint64_t wsSize = 0;
    qiji_bp_host::BpDispatchTiling tiling = {};
    BpExCheck(qiji_bp_host::aclnnBucketPackMaskGetWorkspaceSize(&args, &wsSize, &tiling), "getWs");
    BpExBuf ws(static_cast<size_t>(wsSize));
    BpExCheck(qiji_bp_host::aclnnBucketPackMask(ws.ptr, wsSize, &tiling, &args, rt.stream), "run");
    BpExCheck(aclrtSynchronizeStream(rt.stream), "sync");

    std::vector<float> hPacked(26, -9.0f);
    std::vector<int8_t> hMask(26, -1);
    std::vector<int32_t> hInv(4, -9);
    std::vector<int32_t> hCaps(2, -9);
    dP.Download(hPacked.data(), hPacked.size() * sizeof(float));
    dM.Download(hMask.data(), hMask.size() * sizeof(int8_t));
    dI.Download(hInv.data(), hInv.size() * sizeof(int32_t));
    dC.Download(hCaps.data(), hCaps.size() * sizeof(int32_t));
    BpExVerifyResults(hPacked, hMask, hInv, hCaps);
}

}

int main()
{
    try {
        BpExRuntime rt(0);
        RunDualBucketExample(rt);
        std::puts("PASS: example bucket_pack_mask verified");
        return 0;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "FAIL: %s\n", ex.what());
        return 1;
    }
}
