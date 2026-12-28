/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>
#include "acl/acl.h"
#include "aclnn_bucket_pack_mask.h"

#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

namespace {

struct BpInt8Output {
    void* devPtr = nullptr;
    aclTensor* tensor = nullptr;
    size_t count = 0;

    explicit BpInt8Output(const std::vector<int64_t>& shape)
    {
        std::vector<int64_t> strides(shape.size());
        int64_t total = 1;
        for (size_t i = shape.size(); i > 0; --i) {
            const int64_t d = shape[i - 1];
            if (d <= 0 || total > INT64_MAX / d) {
                throw std::runtime_error("bad int8 mask shape");
            }
            strides[i - 1] = total;
            total *= d;
        }
        count = static_cast<size_t>(total);
        opp_smoke::Check(aclrtMalloc(&devPtr, count, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc mask");
        opp_smoke::Check(aclrtMemset(devPtr, count, 0x7F, count), "aclrtMemset mask");
        tensor = aclCreateTensor(
            shape.data(), shape.size(), ACL_INT8, strides.data(), 0, ACL_FORMAT_ND,
            shape.data(), shape.size(), devPtr);
        if (!tensor) {
            throw std::runtime_error("aclCreateTensor mask");
        }
    }

    ~BpInt8Output()
    {
        if (tensor) {
            aclDestroyTensor(tensor);
        }
        if (devPtr) {
            aclrtFree(devPtr);
        }
    }

    void Expect(const std::vector<int8_t>& expected) const
    {
        if (expected.size() != count) {
            throw std::runtime_error("mask expected size mismatch");
        }
        std::vector<int8_t> actual(count, 0);
        opp_smoke::Check(
            aclrtMemcpy(actual.data(), count, devPtr, count, ACL_MEMCPY_DEVICE_TO_HOST),
            "download mask");
        for (size_t i = 0; i < count; ++i) {
            if (actual[i] != expected[i]) {
                std::fprintf(stderr, "mask[%zu]: %d != %d\n", i,
                             static_cast<int>(actual[i]), static_cast<int>(expected[i]));
                throw std::runtime_error("mask mismatch");
            }
        }
    }
};

struct BpIntArrayGuard {
    aclIntArray* arr = nullptr;

    explicit BpIntArrayGuard(const std::vector<int64_t>& vals)
    {
        arr = aclCreateIntArray(vals.data(), vals.size());
        if (!arr) {
            throw std::runtime_error("aclCreateIntArray failed");
        }
    }

    ~BpIntArrayGuard()
    {
        if (arr) {
            aclDestroyIntArray(arr);
        }
    }
};

void RunSmokeUniversalCase(opp_smoke::Session& s)
{
    std::vector<float> seqVals(20);
    for (size_t i = 0; i < seqVals.size(); ++i) {
        seqVals[i] = static_cast<float>(i);
    }
    const std::vector<int32_t> offVals = {0, 3, 3, 8, 10};
    auto* seqs = s.Tensor<float>({10, 2}, seqVals);
    auto* offsets = s.Tensor<int32_t>({5}, offVals);
    auto* packed = s.Tensor<float>({1, 10, 2});
    BpInt8Output mask({1, 10});
    auto* inverse = s.Tensor<int32_t>({4});
    auto* caps = s.Tensor<int32_t>({1});
    BpIntArrayGuard bounds({8});

    uint64_t wsBytes = 0;
    aclOpExecutor* exec = nullptr;
    opp_smoke::Check(
        aclnnBucketPackMaskGetWorkspaceSize(
            seqs, offsets, bounds.arr, -1.5f, packed, mask.tensor, inverse, caps, &wsBytes, &exec),
        "aclnnBucketPackMaskGetWorkspaceSize");
    s.Execute(aclnnBucketPackMask, wsBytes, exec);

    s.Expect<float>(packed, seqVals, 1e-5);
    mask.Expect(std::vector<int8_t>(10, 1));
    s.Expect<int32_t>(inverse, {0, -1, 3, 8});
    s.Expect<int32_t>(caps, {10});
}

void RunSmokeCompactCase(opp_smoke::Session& s)
{
    std::vector<float> seqVals(32);
    for (size_t i = 0; i < seqVals.size(); ++i) {
        seqVals[i] = static_cast<float>(i) * 0.5f;
    }
    const std::vector<int32_t> offVals = {0, 2, 6, 8};
    auto* seqs = s.Tensor<float>({8, 4}, seqVals);
    auto* offsets = s.Tensor<int32_t>({4}, offVals);
    auto* packed = s.Tensor<float>({1, 8, 4});
    BpInt8Output mask({1, 8});
    auto* inverse = s.Tensor<int32_t>({3});
    auto* caps = s.Tensor<int32_t>({1});
    BpIntArrayGuard bounds({8});

    uint64_t wsBytes = 0;
    aclOpExecutor* exec = nullptr;
    opp_smoke::Check(
        aclnnBucketPackMaskGetWorkspaceSize(
            seqs, offsets, bounds.arr, 0.0f, packed, mask.tensor, inverse, caps, &wsBytes, &exec),
        "aclnnBucketPackMaskGetWorkspaceSize");
    s.Execute(aclnnBucketPackMask, wsBytes, exec);

    s.Expect<float>(packed, seqVals, 1e-5);
    mask.Expect(std::vector<int8_t>(8, 1));
    s.Expect<int32_t>(inverse, {0, 2, 6});
    s.Expect<int32_t>(caps, {8});
}

void TestBucketPackMask(opp_smoke::Session& s)
{
    RunSmokeUniversalCase(s);
    RunSmokeCompactCase(s);
}

}

int main()
{
    return opp_smoke::Run(TestBucketPackMask);
}
