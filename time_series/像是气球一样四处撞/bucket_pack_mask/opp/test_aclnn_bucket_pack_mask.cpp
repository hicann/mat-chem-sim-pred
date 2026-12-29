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
#include <vector>

// clang-format off
#include "acl/acl.h"
#include "aclnn_bucket_pack_mask.h"
#include "../../../../common/inc/opp_smoke.h"
// clang-format on

namespace
{

union F32Bits
{
    float f;
    uint32_t u;
};

uint32_t F32ToBits(float v)
{
    F32Bits b{};
    b.f = v;
    return b.u;
}

uint16_t F32ToF16Bits(float v) { return static_cast<uint16_t>(aclFloatToFloat16(v)); }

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

struct RefOut
{
    int64_t groups = 0;
    int64_t cap = 0;
    std::vector<uint32_t> packedBits;
    std::vector<int8_t> mask;
    std::vector<int32_t> inverse;
    std::vector<int32_t> caps;
};

void ClassifyRefBuckets(const std::vector<int32_t>& offsets, const std::vector<int32_t>& bounds,
                        std::vector<std::vector<size_t>>* bucketSeqs, std::vector<size_t>* active, int64_t* maxCap)
{
    const size_t batch = offsets.size() - 1;
    const size_t kNum = bounds.size();
    bucketSeqs->assign(kNum, {});
    std::vector<int64_t> counts(kNum, 0);
    for (size_t b = 0; b < batch; ++b)
    {
        const int32_t len = offsets[b + 1] - offsets[b];
        for (size_t k = 0; len > 0 && k < kNum; ++k)
        {
            if (len <= bounds[k])
            {
                (*bucketSeqs)[k].push_back(b);
                counts[k] += len;
                break;
            }
        }
    }
    *maxCap = 0;
    for (size_t k = 0; k < kNum; ++k)
    {
        if (counts[k] > 0)
        {
            active->push_back(k);
            if (counts[k] > *maxCap)
            {
                *maxCap = counts[k];
            }
        }
    }
}

RefOut ComputeRef(const std::vector<uint32_t>& seqBits, const std::vector<int32_t>& offsets,
                  const std::vector<int32_t>& bounds, int64_t channels, uint32_t padBits)
{
    RefOut ref{};
    std::vector<std::vector<size_t>> bucketSeqs;
    std::vector<size_t> active;
    ClassifyRefBuckets(offsets, bounds, &bucketSeqs, &active, &ref.cap);
    ref.groups = static_cast<int64_t>(active.size());
    ref.inverse.assign(offsets.size() - 1, -1);
    ref.packedBits.assign(static_cast<size_t>(ref.groups * ref.cap * channels), padBits);
    ref.mask.assign(static_cast<size_t>(ref.groups * ref.cap), 0);
    ref.caps.resize(static_cast<size_t>(ref.groups), 0);
    for (size_t g = 0; g < active.size(); ++g)
    {
        int64_t cur = 0;
        for (size_t b : bucketSeqs[active[g]])
        {
            const int64_t s0 = offsets[b];
            const int64_t len = offsets[b + 1] - offsets[b];
            const int64_t baseRow = static_cast<int64_t>(g) * ref.cap + cur;
            ref.inverse[b] = static_cast<int32_t>(baseRow);
            for (int64_t r = 0; r < len; ++r)
            {
                ref.mask[static_cast<size_t>(baseRow + r)] = 1;
                for (int64_t c = 0; c < channels; ++c)
                {
                    ref.packedBits[static_cast<size_t>((baseRow + r) * channels + c)] =
                        seqBits[static_cast<size_t>((s0 + r) * channels + c)];
                }
            }
            cur += len;
        }
        ref.caps[g] = static_cast<int32_t>(cur);
    }
    return ref;
}

bool ExecAclnn(const aclTensor* seqs, const aclTensor* offsets, const aclTensor* bounds, float padVal,
               aclTensor* packed, aclTensor* mask, aclTensor* inverse, aclTensor* caps, aclrtStream stream)
{
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    if (aclnnBucketPackMaskGetWorkspaceSize(seqs, offsets, bounds, padVal, packed, mask, inverse, caps, &wsSize,
                                            &executor) != ACL_SUCCESS)
    {
        return false;
    }
    void* ws = nullptr;
    if (wsSize > 0 && aclrtMalloc(&ws, wsSize, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS)
    {
        return false;
    }
    const bool ok = (aclnnBucketPackMask(ws, wsSize, executor, stream) == ACL_SUCCESS) &&
                    (aclrtSynchronizeStream(stream) == ACL_SUCCESS);
    if (ws != nullptr)
    {
        (void)aclrtFree(ws);
    }
    return ok;
}

template <typename T>
bool CheckPackedBits(const char* name, const std::vector<T>& got, const std::vector<uint32_t>& expect)
{
    for (size_t i = 0; i < got.size(); ++i)
    {
        if (static_cast<uint32_t>(got[i]) != expect[i])
        {
            std::cerr << "FAIL [" << name << "]: packed mismatch at " << i << '\n';
            return false;
        }
    }
    return true;
}

template <typename T>
bool RunTypedCase(const char* name, const std::vector<T>& hostSeqs, const std::vector<int32_t>& offsets,
                  const std::vector<int32_t>& bounds, int64_t channels, aclDataType dtype, float padVal,
                  uint32_t padBits, aclrtStream stream)
{
    const int64_t batch = static_cast<int64_t>(offsets.size()) - 1;
    std::vector<uint32_t> bits(hostSeqs.size());
    for (size_t i = 0; i < hostSeqs.size(); ++i)
    {
        bits[i] = static_cast<uint32_t>(hostSeqs[i]);
    }
    const RefOut ref = ComputeRef(bits, offsets, bounds, channels, padBits);
    DevTensor<T> seqD, packD;
    DevTensor<int32_t> offD, bndD, invD, capsD;
    DevTensor<int8_t> maskD;
    bool ok = seqD.Init({offsets.back(), channels}, dtype, &hostSeqs) && offD.Init({batch + 1}, ACL_INT32, &offsets) &&
              bndD.Init({static_cast<int64_t>(bounds.size())}, ACL_INT32, &bounds) &&
              packD.Init({ref.groups, ref.cap, channels}, dtype, nullptr) &&
              maskD.Init({ref.groups, ref.cap}, ACL_INT8, nullptr) && invD.Init({batch}, ACL_INT32, nullptr) &&
              capsD.Init({ref.groups}, ACL_INT32, nullptr) &&
              ExecAclnn(seqD.tensor, offD.tensor, bndD.tensor, padVal, packD.tensor, maskD.tensor, invD.tensor,
                        capsD.tensor, stream);
    std::vector<T> gotPack(ref.packedBits.size(), 0);
    std::vector<int8_t> gotMask(ref.mask.size(), 0);
    std::vector<int32_t> gotInv(ref.inverse.size(), 0);
    std::vector<int32_t> gotCaps(ref.caps.size(), 0);
    ok = ok && packD.Download(&gotPack) && maskD.Download(&gotMask) && invD.Download(&gotInv) &&
         capsD.Download(&gotCaps);
    if (!ok || gotMask != ref.mask || gotInv != ref.inverse || gotCaps != ref.caps)
    {
        std::cerr << "FAIL [" << name << "]: metadata mismatch\n";
        return false;
    }
    return CheckPackedBits(name, gotPack, ref.packedBits);
}

bool CheckInvalidRejected(aclrtStream stream)
{
    const std::vector<uint32_t> seqs(8, 0U);
    const std::vector<int32_t> offsets = {0, 2};
    const std::vector<int32_t> badBounds(17, 4);
    DevTensor<uint32_t> seqD;
    DevTensor<int32_t> offD;
    DevTensor<int32_t> bndD;
    DevTensor<uint32_t> packD;
    DevTensor<int8_t> maskD;
    DevTensor<int32_t> invD;
    DevTensor<int32_t> capsD;
    const bool inited = seqD.Init({2, 4}, ACL_FLOAT, &seqs) && offD.Init({2}, ACL_INT32, &offsets) &&
                        bndD.Init({17}, ACL_INT32, &badBounds) && packD.Init({1, 2, 4}, ACL_FLOAT, nullptr) &&
                        maskD.Init({1, 2}, ACL_INT8, nullptr) && invD.Init({1}, ACL_INT32, nullptr) &&
                        capsD.Init({1}, ACL_INT32, nullptr);
    if (!inited)
    {
        return false;
    }
    uint64_t wsSize = 0;
    aclOpExecutor* executor = nullptr;
    const aclError ret = aclnnBucketPackMaskGetWorkspaceSize(
        seqD.tensor, offD.tensor, bndD.tensor, 0.0F, packD.tensor, maskD.tensor, invD.tensor, capsD.tensor, &wsSize,
        &executor);
    (void)stream;
    return ret != ACL_SUCCESS;
}

bool RunAllCases(aclrtStream stream)
{
    std::vector<uint32_t> s1(static_cast<size_t>(20 * 17));
    for (size_t i = 0; i < s1.size(); ++i)
    {
        s1[i] = F32ToBits(static_cast<float>(i) * 0.125F - 4.0F);
    }
    s1[3] = F32ToBits(std::numeric_limits<float>::quiet_NaN());
    if (!RunTypedCase<uint32_t>("fp32_multi_nan_unaligned", s1, {0, 2, 2, 7, 10, 20}, {4, 8}, 17, ACL_FLOAT, -1.5F,
                                F32ToBits(-1.5F), stream))
    {
        return false;
    }

    std::vector<uint16_t> s2(static_cast<size_t>(12 * 8));
    for (size_t i = 0; i < s2.size(); ++i)
    {
        s2[i] = F32ToF16Bits(static_cast<float>(i) * 0.25F - 2.0F);
    }
    if (!RunTypedCase<uint16_t>("fp16_multi_pad", s2, {0, 3, 5, 12}, {4, 8}, 8, ACL_FLOAT16, 2.5F, F32ToF16Bits(2.5F),
                                stream))
    {
        return false;
    }

    const std::vector<uint32_t> s3(static_cast<size_t>(10 * 4), F32ToBits(3.0F));
    if (!RunTypedCase<uint32_t>("empty_all_over_bound", s3, {0, 5, 5, 10}, {4}, 4, ACL_FLOAT, 0.0F, 0U, stream))
    {
        return false;
    }

    std::vector<uint32_t> s4(static_cast<size_t>(512 * 32));
    for (size_t i = 0; i < s4.size(); ++i)
    {
        s4[i] = F32ToBits(static_cast<float>((i % 97) - 48) * 0.5F);
    }
    std::vector<int32_t> off4;
    for (int32_t r = 0; r <= 512; r += 16)
    {
        off4.push_back(r);
    }
    if (!RunTypedCase<uint32_t>("dense_single_bucket", s4, off4, {32, 64}, 32, ACL_FLOAT, 0.0F, 0U, stream))
    {
        return false;
    }
    return CheckInvalidRejected(stream);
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
