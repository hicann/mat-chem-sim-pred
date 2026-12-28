/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_SH_HOST_H
#define QIJI_SH_HOST_H

#include <cstdint>
#include "acl/acl.h"
#include "spherical_harmonics_ylm_tiling.h"

extern "C" uint32_t aclrtlaunch_spherical_harmonics_ylm_kernel(
    uint32_t blockDim,
    aclrtStream stream,
    void* direction,
    void* ylm,
    int64_t totalPoints,
    int64_t chunkPoints,
    int32_t lmax,
    int32_t pathKind);

namespace qiji_sh_host {

struct ShTensorDesc {
    int64_t b;
    int64_t n;
    int64_t k;
    int64_t c;
};

struct ShYlmOpMeta {
    const char* opType;
    const char* inputName;
    const char* outputName;
    const char* attrName;
    int32_t minLmax;
    int32_t maxLmax;
};

ShYlmOpMeta GetShYlmOpMeta();

bool InferShYlmOutputShape(const int64_t inShape[4], int32_t lmax, int64_t outShape[4]);

bool ValidateShYlmAttrs(int32_t lmax);

bool ComputeShYlmElementBytes(int64_t b, int64_t n, int64_t k, int64_t ch, uint64_t& bytesOut);

aclError LaunchSphericalHarmonicsYlm(
    const void* directionDev,
    void* ylmDev,
    int64_t b,
    int64_t n,
    int64_t k,
    int32_t lmax,
    int64_t coreNum,
    aclrtStream stream);

aclError aclnnSphericalHarmonicsYlmGetWorkspaceSize(
    const ShTensorDesc* dirDesc,
    int64_t lmax,
    const ShTensorDesc* ylmDesc,
    uint64_t* workspaceSize);

aclError aclnnSphericalHarmonicsYlm(
    void* workspace,
    uint64_t workspaceSize,
    const void* directionDev,
    const ShTensorDesc* dirDesc,
    int64_t lmax,
    void* ylmDev,
    const ShTensorDesc* ylmDesc,
    aclrtStream stream);

bool ComputeShYlmReferenceHost(
    const float* direction,
    int64_t totalPoints,
    int32_t lmax,
    float* ylmOut);

}

#endif
