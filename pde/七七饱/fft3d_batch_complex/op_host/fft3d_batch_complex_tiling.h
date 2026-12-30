/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PDE_FFT3D_BATCH_COMPLEX_OP_HOST_FFT3D_BATCH_COMPLEX_TILING_H
#define PDE_FFT3D_BATCH_COMPLEX_OP_HOST_FFT3D_BATCH_COMPLEX_TILING_H

#include <cmath>
#include <cstdint>

namespace fft3d_batch_complex
{

constexpr int64_t kMaxBatch = 16;
constexpr int64_t kMaxAxisLen = 512;
constexpr int64_t kMaxVol = 512LL * 512LL * 512LL;
constexpr int64_t kMaxBytes = 4LL * 1024LL * 1024LL * 1024LL;

struct Fft3dBatchComplexTilingPlan
{
    uint32_t batch;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t inverse;
    uint32_t normMode;
    uint32_t axesMask;
    uint32_t scaleBits;
    uint32_t blockDim;
    uint32_t reserved;
};

union F32Bits
{
    float f;
    uint32_t u;
};

inline uint32_t FloatToBits(float v)
{
    F32Bits b{};
    b.f = v;
    return b.u;
}

inline bool ValidateParams(int64_t batch, int64_t nx, int64_t ny, int64_t nz, int64_t normMode, int64_t axesMask)
{
    if (batch < 1 || batch > kMaxBatch || nx < 1 || ny < 1 || nz < 1)
    {
        return false;
    }
    if (nx > kMaxAxisLen || ny > kMaxAxisLen || nz > kMaxAxisLen)
    {
        return false;
    }
    const int64_t vol = nx * ny * nz;
    if (vol > kMaxVol || batch * vol * 8LL > kMaxBytes)
    {
        return false;
    }
    if (normMode != 0 && normMode != 1)
    {
        return false;
    }
    return axesMask >= 1 && axesMask <= 7;
}

inline uint32_t ComputeScaleBits(int64_t nx, int64_t ny, int64_t nz, bool inverse, int64_t normMode, int64_t axesMask)
{
    double prod = 1.0;
    if ((axesMask & 1) != 0)
    {
        prod *= static_cast<double>(nx);
    }
    if ((axesMask & 2) != 0)
    {
        prod *= static_cast<double>(ny);
    }
    if ((axesMask & 4) != 0)
    {
        prod *= static_cast<double>(nz);
    }
    double scale = 1.0;
    if (normMode == 1)
    {
        scale = 1.0 / std::sqrt(prod);
    }
    else if (inverse)
    {
        scale = 1.0 / prod;
    }
    return FloatToBits(static_cast<float>(scale));
}

inline bool PlanFft3dBatchComplex(int64_t batch, int64_t nx, int64_t ny, int64_t nz, bool inverse, int64_t normMode,
                                  int64_t axesMask, Fft3dBatchComplexTilingPlan* outPlan, uint64_t* outWorkspaceBytes)
{
    if (outPlan == nullptr || outWorkspaceBytes == nullptr)
    {
        return false;
    }
    if (!ValidateParams(batch, nx, ny, nz, normMode, axesMask))
    {
        return false;
    }
    outPlan->batch = static_cast<uint32_t>(batch);
    outPlan->nx = static_cast<uint32_t>(nx);
    outPlan->ny = static_cast<uint32_t>(ny);
    outPlan->nz = static_cast<uint32_t>(nz);
    outPlan->inverse = inverse ? 1U : 0U;
    outPlan->normMode = static_cast<uint32_t>(normMode);
    outPlan->axesMask = static_cast<uint32_t>(axesMask);
    outPlan->scaleBits = ComputeScaleBits(nx, ny, nz, inverse, normMode, axesMask);
    outPlan->blockDim = 1U;
    outPlan->reserved = 0U;
    const uint64_t volFloats = static_cast<uint64_t>(batch) * static_cast<uint64_t>(nx) * static_cast<uint64_t>(ny) *
                               static_cast<uint64_t>(nz) * 2ULL;
    const uint64_t rawBytes = volFloats * sizeof(float);
    *outWorkspaceBytes = ((rawBytes + 255ULL) / 256ULL) * 256ULL;
    return true;
}

}  // namespace fft3d_batch_complex

#endif
