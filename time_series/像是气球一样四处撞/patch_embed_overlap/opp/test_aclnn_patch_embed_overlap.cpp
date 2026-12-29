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
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// clang-format off
#include "acl/acl.h"
#include "aclnn_patch_embed_overlap.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

union FloatBits
{
    float f;
    uint32_t u;
};

uint32_t FloatToBits(float v)
{
    FloatBits b{};
    b.f = v;
    return b.u;
}

template <typename T>
struct DevTensor
{
    void* ptr = nullptr;
    aclTensor* tensor = nullptr;
    size_t count = 0U;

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

    bool Init(const std::vector<T>& host, const std::vector<int64_t>& shape, aclDataType dtype)
    {
        count = host.size();
        const size_t bytes = (count == 0U) ? 1U : count * sizeof(T);
        if (aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
        {
            return false;
        }
        if (count > 0U && aclrtMemcpy(ptr, bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS)
        {
            return false;
        }
        std::vector<int64_t> strides(shape.size(), 1);
        for (size_t i = shape.size(); i > 1U; --i)
        {
            strides[i - 2U] = strides[i - 1U] * shape[i - 1U];
        }
        tensor = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0, ACL_FORMAT_ND, shape.data(),
                                 shape.size(), ptr);
        return tensor != nullptr;
    }

    bool Download(std::vector<T>* out) const
    {
        out->assign(count, T{});
        if (count == 0U)
        {
            return true;
        }
        return aclrtMemcpy(out->data(), count * sizeof(T), ptr, count * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST) ==
               ACL_SUCCESS;
    }
};

struct CaseSpec
{
    std::string name;
    int64_t batch;
    int64_t channels;
    int64_t length;
    int64_t patchLen;
    int64_t stride;
    int64_t padMode;
    bool injectNan;
};

void ComputeReference(const std::vector<float>& x, const CaseSpec& c, int64_t patches, std::vector<float>* refZ,
                      std::vector<int8_t>* refMask)
{
    const int64_t rows = c.batch * c.channels;
    refZ->assign(static_cast<size_t>(rows * patches * c.patchLen), 0.0F);
    refMask->assign(static_cast<size_t>(rows * patches), static_cast<int8_t>((c.length < c.patchLen) ? 0 : 1));
    for (int64_t r = 0; r < rows; ++r)
    {
        const int64_t xOff = r * c.length;
        if (c.length < c.patchLen)
        {
            const float fill = (c.padMode == 1) ? x[static_cast<size_t>(xOff + c.length - 1)] : 0.0F;
            for (int64_t d = 0; d < c.patchLen; ++d)
            {
                (*refZ)[static_cast<size_t>(r * c.patchLen + d)] =
                    (d < c.length) ? x[static_cast<size_t>(xOff + d)] : fill;
            }
            continue;
        }
        for (int64_t p = 0; p < patches; ++p)
        {
            for (int64_t d = 0; d < c.patchLen; ++d)
            {
                (*refZ)[static_cast<size_t>((r * patches + p) * c.patchLen + d)] =
                    x[static_cast<size_t>(xOff + p * c.stride + d)];
            }
        }
    }
}

bool VerifyOutputs(const std::vector<float>& gotZ, const std::vector<float>& refZ, const std::vector<int8_t>& gotMask,
                   const std::vector<int8_t>& refMask, const std::string& name)
{
    if (gotZ.size() != refZ.size() || gotMask.size() != refMask.size())
    {
        std::cerr << "FAIL [" << name << "]: output size mismatch\n";
        return false;
    }
    for (size_t i = 0; i < refZ.size(); ++i)
    {
        const bool bothNan = std::isnan(gotZ[i]) && std::isnan(refZ[i]);
        if (!bothNan && FloatToBits(gotZ[i]) != FloatToBits(refZ[i]))
        {
            std::cerr << "FAIL [" << name << "]: z mismatch at " << i << " got=" << gotZ[i] << " ref=" << refZ[i]
                      << '\n';
            return false;
        }
    }
    for (size_t i = 0; i < refMask.size(); ++i)
    {
        if (gotMask[i] != refMask[i])
        {
            std::cerr << "FAIL [" << name << "]: pad_mask mismatch at " << i << '\n';
            return false;
        }
    }
    return true;
}

bool LaunchAclnnOp(const DevTensor<float>& xDev, const DevTensor<float>& zDev, const DevTensor<int8_t>& mDev,
                   const CaseSpec& c, aclrtStream stream)
{
    uint64_t wsSize = 0U;
    aclOpExecutor* executor = nullptr;
    if (aclnnPatchEmbedOverlapGetWorkspaceSize(xDev.tensor, c.patchLen, c.stride, c.padMode, zDev.tensor, mDev.tensor,
                                               &wsSize, &executor) != ACL_SUCCESS)
    {
        std::cerr << "FAIL [" << c.name << "]: GetWorkspaceSize failed\n";
        return false;
    }
    void* wsDev = nullptr;
    if (wsSize > 0U && aclrtMalloc(&wsDev, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const aclError execRet = aclnnPatchEmbedOverlap(wsDev, wsSize, executor, stream);
    const aclError syncRet = (execRet == ACL_SUCCESS) ? aclrtSynchronizeStream(stream) : execRet;
    if (wsDev != nullptr)
    {
        (void)aclrtFree(wsDev);
    }
    if (syncRet != ACL_SUCCESS)
    {
        std::cerr << "FAIL [" << c.name << "]: kernel execution failed\n";
        return false;
    }
    return true;
}

bool RunValidCase(const CaseSpec& c, aclrtStream stream)
{
    if (c.stride <= 0)
    {
        return false;
    }
    const int64_t patches = (c.length < c.patchLen) ? 1 : ((c.length - c.patchLen) / c.stride + 1);
    const size_t xCount = static_cast<size_t>(c.batch * c.channels * c.length);
    const size_t zCount = static_cast<size_t>(c.batch * c.channels * patches * c.patchLen);
    const size_t mCount = static_cast<size_t>(c.batch * c.channels * patches);

    std::vector<float> hostX(xCount);
    for (size_t i = 0; i < xCount; ++i)
    {
        hostX[i] = static_cast<float>((static_cast<int64_t>(i % 97U) - 48)) * 0.25F;
    }
    if (c.injectNan && xCount > 3U)
    {
        hostX[1] = std::numeric_limits<float>::quiet_NaN();
        hostX[xCount - 2U] = std::numeric_limits<float>::quiet_NaN();
    }

    DevTensor<float> xDev;
    DevTensor<float> zDev;
    DevTensor<int8_t> mDev;
    if (!xDev.Init(hostX, {c.batch, c.channels, c.length}, ACL_FLOAT) ||
        !zDev.Init(std::vector<float>(zCount, -99.0F), {c.batch, c.channels, patches, c.patchLen}, ACL_FLOAT) ||
        !mDev.Init(std::vector<int8_t>(mCount, 7), {c.batch, c.channels, patches}, ACL_INT8))
    {
        return false;
    }
    if (!LaunchAclnnOp(xDev, zDev, mDev, c, stream))
    {
        return false;
    }
    std::vector<float> gotZ;
    std::vector<int8_t> gotMask;
    if (!zDev.Download(&gotZ) || !mDev.Download(&gotMask))
    {
        return false;
    }
    std::vector<float> refZ;
    std::vector<int8_t> refMask;
    ComputeReference(hostX, c, patches, &refZ, &refMask);
    return VerifyOutputs(gotZ, refZ, gotMask, refMask, c.name);
}

bool CheckInvalidPadModeRejected()
{
    DevTensor<float> xDev;
    DevTensor<float> zDev;
    DevTensor<int8_t> mDev;
    if (!xDev.Init(std::vector<float>(8, 1.0F), {1, 1, 8}, ACL_FLOAT) ||
        !zDev.Init(std::vector<float>(8, 0.0F), {1, 1, 2, 4}, ACL_FLOAT) ||
        !mDev.Init(std::vector<int8_t>(2, 0), {1, 1, 2}, ACL_INT8))
    {
        return false;
    }
    uint64_t wsSize = 0U;
    aclOpExecutor* executor = nullptr;
    return aclnnPatchEmbedOverlapGetWorkspaceSize(xDev.tensor, 4, 4, 2, zDev.tensor, mDev.tensor, &wsSize, &executor) !=
           ACL_SUCCESS;
}

int32_t ResolveDeviceId(int argc, char** argv)
{
    if (const char* envDev = std::getenv("MATCHEM_SMOKE_DEVICE"); envDev != nullptr && envDev[0] != '\0')
    {
        return static_cast<int32_t>(std::strtol(envDev, nullptr, 10));
    }
    if (argc > 1)
    {
        return static_cast<int32_t>(std::strtol(argv[1], nullptr, 10));
    }
    return 0;
}

bool RunAllCases(aclrtStream stream)
{
    const std::vector<CaseSpec> cases = {
        {"small_flat_exact", 1, 1, 8, 4, 4, 0, false},
        {"tiny_overlap_drop_tail", 2, 1, 11, 4, 3, 0, false},
        {"pad_last_small", 1, 1, 2, 4, 2, 1, false},
        {"pad_zero_short_d8", 1, 1, 3, 8, 2, 0, false},
        {"pad_last_len1", 1, 1, 1, 4, 2, 1, false},
        {"pad_last_vg_d12", 1, 1, 5, 12, 4, 1, false},
        {"nan_passthrough", 2, 2, 16, 4, 4, 0, true},
        {"unit_stride_d8", 2, 1, 64, 8, 1, 0, false},
        {"small_stride4_d6", 3, 5, 37, 6, 4, 0, false},
        {"mid_flat_d512", 8, 4, 512, 512, 512, 0, false},
        {"flat_stream_large", 8, 8, 1024, 32, 32, 0, false},
        {"half_overlap_16_8", 64, 8, 336, 16, 8, 0, false},
        {"wide_overlap_32_16", 64, 1, 2048, 32, 16, 0, false},
        {"vred_d8_s3_unaligned_c", 5, 63, 97, 8, 3, 0, false},
        {"general_fallback_short_rows", 3, 2, 5, 10, 4, 1, false},
    };
    for (const auto& c : cases)
    {
        if (!RunValidCase(c, stream))
        {
            return false;
        }
    }
    return CheckInvalidPadModeRejected();
}

struct AclEnv
{
    int32_t dev = 0;
    aclrtStream stream = nullptr;
    bool ready = false;

    explicit AclEnv(int32_t id) : dev(id)
    {
        if (aclInit(nullptr) == ACL_SUCCESS && aclrtSetDevice(dev) == ACL_SUCCESS &&
            aclrtCreateStream(&stream) == ACL_SUCCESS)
        {
            ready = true;
        }
    }

    ~AclEnv()
    {
        if (stream != nullptr)
        {
            (void)aclrtDestroyStream(stream);
        }
        (void)aclrtResetDevice(dev);
        (void)aclFinalize();
    }
};

}  // namespace

int main(int argc, char** argv)
{
    AclEnv env(ResolveDeviceId(argc, argv));
    if (!env.ready || !RunAllCases(env.stream))
    {
        return 1;
    }
    std::cout << "PASS: all ACLNN output elements match\n";
    return 0;
}
