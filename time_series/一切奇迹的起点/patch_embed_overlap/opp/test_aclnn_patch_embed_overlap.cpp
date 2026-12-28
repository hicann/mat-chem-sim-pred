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
#include <iostream>
#include <string>
#include <vector>

#include "acl/acl.h"
#include "aclnn_patch_embed_overlap.h"

#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

namespace {

std::vector<int64_t> ComputeContigStrides(const std::vector<int64_t> &shape)
{
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] =
            strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
    }
    return strides;
}

class PeFloatTensor {
public:
    PeFloatTensor() = default;
    ~PeFloatTensor()
    {
        if (tensor_ != nullptr) {
            aclDestroyTensor(tensor_);
        }
        if (devPtr_ != nullptr) {
            aclrtFree(devPtr_);
        }
    }

    bool Init(const std::vector<int64_t> &shape, const std::vector<float> *hostInit)
    {
        shape_ = shape;
        size_t total = 1;
        for (int64_t d : shape_) {
            total *= static_cast<size_t>(d);
        }
        bytes_ = total * sizeof(float);
        if (aclrtMalloc(&devPtr_, (bytes_ > 0) ? bytes_ : 1u, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            return false;
        }
        if (hostInit != nullptr && bytes_ > 0) {
            if (aclrtMemcpy(devPtr_, bytes_, hostInit->data(), bytes_, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
                return false;
            }
        }
        std::vector<int64_t> strides = ComputeContigStrides(shape_);
        tensor_ = aclCreateTensor(
            shape_.data(), static_cast<uint64_t>(shape_.size()), ACL_FLOAT,
            strides.data(), 0, ACL_FORMAT_ND,
            shape_.data(), static_cast<uint64_t>(shape_.size()), devPtr_);
        return tensor_ != nullptr;
    }

    bool CopyToHost(std::vector<float> &out) const
    {
        out.resize(bytes_ / sizeof(float));
        if (bytes_ == 0) {
            return true;
        }
        return aclrtMemcpy(out.data(), bytes_, devPtr_, bytes_, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }

    aclTensor *Get() const
    {
        return tensor_;
    }

private:
    std::vector<int64_t> shape_;
    size_t bytes_ = 0;
    void *devPtr_ = nullptr;
    aclTensor *tensor_ = nullptr;
};

class PeInt8Out {
public:
    PeInt8Out() = default;
    ~PeInt8Out()
    {
        if (maskHandle_ != nullptr) {
            aclDestroyTensor(maskHandle_);
        }
        if (maskDev_ != nullptr) {
            aclrtFree(maskDev_);
        }
    }

    bool Allocate(int64_t dimB, int64_t dimC, int64_t dimP)
    {
        dims_ = {dimB, dimC, dimP};
        count_ = static_cast<size_t>(dimB * dimC * dimP);
        if (aclrtMalloc(&maskDev_, (count_ > 0) ? count_ : 1u, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
            return false;
        }
        std::vector<int64_t> st = {dimC * dimP, dimP, 1};
        maskHandle_ = aclCreateTensor(
            dims_.data(), 3u, ACL_INT8, st.data(), 0, ACL_FORMAT_ND,
            dims_.data(), 3u, maskDev_);
        return maskHandle_ != nullptr;
    }

    bool Fetch(std::vector<int8_t> &hostMask) const
    {
        hostMask.resize(count_);
        if (count_ == 0) {
            return true;
        }
        return aclrtMemcpy(hostMask.data(), count_, maskDev_, count_, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS;
    }

    aclTensor *Handle() const
    {
        return maskHandle_;
    }

private:
    std::vector<int64_t> dims_;
    size_t count_ = 0;
    void *maskDev_ = nullptr;
    aclTensor *maskHandle_ = nullptr;
};

void BuildGolden(
    const std::vector<float> &xHost,
    int64_t b, int64_t c, int64_t l, int64_t patchLen, int64_t stride, bool padLast,
    std::vector<float> &zRef, std::vector<int8_t> &mRef)
{
    int64_t rows = b * c;
    if (l < patchLen) {
        zRef.assign(static_cast<size_t>(rows * patchLen), 0.0f);
        mRef.assign(static_cast<size_t>(rows), 0);
        for (int64_t r = 0; r < rows; ++r) {
            float fill = padLast ? xHost[static_cast<size_t>(r * l + l - 1)] : 0.0f;
            for (int64_t d = 0; d < patchLen; ++d) {
                zRef[static_cast<size_t>(r * patchLen + d)] =
                    (d < l) ? xHost[static_cast<size_t>(r * l + d)] : fill;
            }
        }
        return;
    }
    if (stride == 0 || stride < 0) {
        return;
    }
    int64_t numP = (l - patchLen) / stride + 1;
    zRef.assign(static_cast<size_t>(rows * numP * patchLen), 0.0f);
    mRef.assign(static_cast<size_t>(rows * numP), 1);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t p = 0; p < numP; ++p) {
            for (int64_t d = 0; d < patchLen; ++d) {
                zRef[static_cast<size_t>((r * numP + p) * patchLen + d)] =
                    xHost[static_cast<size_t>(r * l + p * stride + d)];
            }
        }
    }
}

bool LaunchOppCase(
    aclrtStream stream, aclTensor *xTen, aclTensor *zTen, aclTensor *maskTen,
    int64_t patchLen, int64_t stride, const std::string &padStr)
{
    std::vector<char> padBuf(padStr.begin(), padStr.end());
    padBuf.push_back('\0');
    uint64_t wsSize = 0;
    aclOpExecutor *executor = nullptr;
    if (aclnnPatchEmbedOverlapGetWorkspaceSize(
            xTen, patchLen, stride, padBuf.data(),
            zTen, maskTen, &wsSize, &executor) != ACL_SUCCESS) {
        return false;
    }
    void *wsAddr = nullptr;
    if (wsSize > 0 && aclrtMalloc(&wsAddr, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    aclError runRet = aclnnPatchEmbedOverlap(wsAddr, wsSize, executor, stream);
    aclError syncRet = (runRet == ACL_SUCCESS) ? aclrtSynchronizeStream(stream) : runRet;
    if (wsAddr != nullptr) {
        aclrtFree(wsAddr);
    }
    return syncRet == ACL_SUCCESS;
}

bool CompareOutputs(
    const std::vector<float> &zOut, const std::vector<float> &zRef,
    const std::vector<int8_t> &mOut, const std::vector<int8_t> &mRef)
{
    for (size_t i = 0; i < zRef.size(); ++i) {
        if (std::fabs(zOut[i] - zRef[i]) > 1e-5f) {
            return false;
        }
    }
    for (size_t i = 0; i < mRef.size(); ++i) {
        if (mOut[i] != mRef[i]) {
            return false;
        }
    }
    return true;
}

bool VerifyCase(
    aclrtStream stream,
    int64_t b, int64_t c, int64_t l, int64_t patchLen, int64_t stride, const std::string &padStr)
{
    if (stride == 0 || stride < 0 || patchLen <= 0) {
        return false;
    }
    int64_t numP = (l < patchLen) ? 1 : (((stride == 0) ? 0 : (l - patchLen) / stride) + 1);
    std::vector<float> xHost(static_cast<size_t>(b * c * l));
    for (size_t i = 0; i < xHost.size(); ++i) {
        xHost[i] = static_cast<float>((static_cast<int64_t>(i) % 29) - 14) * 0.25f;
    }
    PeFloatTensor xTen;
    PeFloatTensor zTen;
    PeInt8Out maskTen;
    if (!xTen.Init({b, c, l}, &xHost) ||
        !zTen.Init({b, c, numP, patchLen}, nullptr) ||
        !maskTen.Allocate(b, c, numP)) {
        return false;
    }
    if (!LaunchOppCase(stream, xTen.Get(), zTen.Get(), maskTen.Handle(), patchLen, stride, padStr)) {
        return false;
    }
    std::vector<float> zOut;
    std::vector<int8_t> mOut;
    if (!zTen.CopyToHost(zOut) || !maskTen.Fetch(mOut)) {
        return false;
    }
    std::vector<float> zRef;
    std::vector<int8_t> mRef;
    BuildGolden(xHost, b, c, l, patchLen, stride, padStr == "last", zRef, mRef);
    return CompareOutputs(zOut, zRef, mOut, mRef);
}

}

int main()
{
    if (aclInit(nullptr) != ACL_SUCCESS) {
        return 1;
    }
    int32_t devId = 0;
    if (aclrtSetDevice(devId) != ACL_SUCCESS) {
        aclFinalize();
        return 1;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        aclrtResetDevice(devId);
        aclFinalize();
        return 1;
    }
    bool ok = VerifyCase(stream, 1, 1, 8, 4, 4, "zero") &&
        VerifyCase(stream, 2, 1, 10, 4, 3, "zero") &&
        VerifyCase(stream, 1, 1, 2, 4, 2, "last") &&
        VerifyCase(stream, 1, 1, 3, 8, 2, "zero") &&
        VerifyCase(stream, 3, 5, 37, 6, 4, "zero") &&
        VerifyCase(stream, 5, 63, 97, 8, 3, "zero") &&
        VerifyCase(stream, 4, 8, 336, 16, 8, "zero");
    aclrtDestroyStream(stream);
    aclrtResetDevice(devId);
    aclFinalize();
    if (!ok) {
        std::cerr << "PatchEmbedOverlap OPP smoke test FAILED\n";
        return 1;
    }
    std::cout << "PatchEmbedOverlap OPP smoke test PASSED\n";
    return 0;
}
