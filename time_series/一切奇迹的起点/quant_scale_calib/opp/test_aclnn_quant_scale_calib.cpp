/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl.h"
#include "aclnn_quant_scale_calib.h"

#if __has_include("../../../../common/inc/opp_smoke.h")
#include "../../../../common/inc/opp_smoke.h"
#else
#include "../../../common/inc/opp_smoke.h"
#endif

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

class QsInt8Tensor {
public:
    explicit QsInt8Tensor(const std::vector<int64_t>& shape)
    {
        std::vector<int64_t> strides(shape.size(), 1);
        int64_t count = 1;
        for (size_t i = shape.size(); i > 0; --i) {
            int64_t dim = shape[i - 1];
            int64_t next = 0;
            if (dim <= 0 || __builtin_mul_overflow(count, dim, &next)) {
                throw std::runtime_error("invalid int8 tensor shape");
            }
            strides[i - 1] = count;
            count = next;
        }
        len_ = static_cast<size_t>(count);
        opp_smoke::Check(aclrtMalloc(&devPtr_, len_, ACL_MEM_MALLOC_NORMAL_ONLY), "aclrtMalloc int8");
        opp_smoke::Check(aclrtMemset(devPtr_, len_, 0x7F, len_), "aclrtMemset int8");
        tensor_ = aclCreateTensor(shape.data(), shape.size(), ACL_INT8, strides.data(), 0,
            ACL_FORMAT_ND, shape.data(), shape.size(), devPtr_);
        if (tensor_ == nullptr) {
            aclrtFree(devPtr_);
            devPtr_ = nullptr;
            throw std::runtime_error("aclCreateTensor int8 failed");
        }
    }

    QsInt8Tensor(const QsInt8Tensor&) = delete;
    QsInt8Tensor& operator=(const QsInt8Tensor&) = delete;

    ~QsInt8Tensor()
    {
        if (tensor_ != nullptr) {
            aclDestroyTensor(tensor_);
        }
        if (devPtr_ != nullptr) {
            aclrtFree(devPtr_);
        }
    }

    aclTensor* Get() const
    {
        return tensor_;
    }

    void Expect(const std::vector<int8_t>& expected) const
    {
        if (expected.size() != len_) {
            throw std::runtime_error("int8 output length mismatch");
        }
        std::vector<int8_t> host(len_, 0);
        opp_smoke::Check(aclrtMemcpy(host.data(), len_, devPtr_, len_, ACL_MEMCPY_DEVICE_TO_HOST), "download int8");
        for (size_t i = 0; i < len_; ++i) {
            if (host[i] != expected[i]) {
                std::fprintf(stderr, "q[%zu]: %d != %d\n", i, static_cast<int>(host[i]), static_cast<int>(expected[i]));
                throw std::runtime_error("int8 mismatch");
            }
        }
    }

private:
    void* devPtr_ = nullptr;
    aclTensor* tensor_ = nullptr;
    size_t len_ = 0;
};

void RunCase(
    opp_smoke::Session& session,
    const std::vector<int64_t>& shape,
    const std::vector<float>& xVals,
    int64_t mode,
    int64_t qmin,
    int64_t qmax,
    float pct,
    const std::vector<float>& expScale,
    const std::vector<int32_t>& expZp,
    const std::vector<int8_t>& expQ)
{
    int64_t cDim = shape.back();
    aclTensor* x = session.Tensor<float>(shape, xVals);
    aclTensor* scale = session.Tensor<float>({cDim});
    aclTensor* zp = session.Tensor<int32_t>({cDim});
    QsInt8Tensor qTensor(shape);
    uint64_t wsBytes = 0;
    aclOpExecutor* exec = nullptr;
    opp_smoke::Check(aclnnQuantScaleCalibGetWorkspaceSize(
        x, mode, qmin, qmax, pct, scale, zp, qTensor.Get(), &wsBytes, &exec), "GetWorkspaceSize");
    session.Execute(aclnnQuantScaleCalib, wsBytes, exec);
    session.Expect<float>(scale, expScale, 1e-5);
    session.Expect<int32_t>(zp, expZp);
    qTensor.Expect(expQ);
}

void RunQuantScaleCalibSmoke(opp_smoke::Session& session)
{
    RunCase(session, {4, 2},
        {31.75f, 0.0f, -4.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f},
        0, -128, 127, 99.99f,
        {0.25f, 1.0f}, {0, 0},
        {127, 0, -16, 0, 0, 0, 8, 0});

    RunCase(session, {4, 2},
        {0.0f, -255.0f, 64.0f, -128.0f, 128.0f, -64.0f, 255.0f, 0.0f},
        1, -128, 127, 99.99f,
        {1.0f, 1.0f}, {-128, 127},
        {-128, -128, -64, -1, 0, 63, 127, 127});

    RunCase(session, {4, 2},
        {32.0f, -200.0f, -16.0f, 100.0f, 8.0f, 0.0f, 0.0f, 50.0f},
        3, -128, 127, 99.99f,
        {0.5f, 2.0f}, {0, 0},
        {64, -100, -32, 50, 16, 0, 0, 25});
}

}

int main()
{
    return opp_smoke::Run(RunQuantScaleCalibSmoke);
}
