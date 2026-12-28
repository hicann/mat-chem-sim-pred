/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include "kernel_operator.h"

namespace NsRadialBasis {

constexpr float kCs3_0 = 1.0f;
constexpr float kCs3_1 = -1.64490604f;
constexpr float kCs3_2 = 0.810047269f;
constexpr float kCs3_3 = -0.176531643f;
constexpr float kCq3_0 = -9.86960411f;
constexpr float kCq3_1 = 8.11659718f;
constexpr float kCq3_2 = -2.65757823f;
constexpr float kCq3_3 = 0.421136230f;

constexpr float kCsU6_0 = 1.00000026f;
constexpr float kCsU6_1 = -3.21703271e-05f;
constexpr float kCsU6_2 = -1.6441013f;
constexpr float kCsU6_3 = -0.00820287257f;
constexpr float kCsU6_4 = 0.849028499f;
constexpr float kCsU6_5 = -0.0812061304f;
constexpr float kCsU6_6 = -0.11786947f;
constexpr float kCqU6_0 = -9.86966947f;
constexpr float kCqU6_1 = 0.00180080334f;
constexpr float kCqU6_2 = 8.09886925f;
constexpr float kCqU6_3 = 0.0943155919f;
constexpr float kCqU6_4 = -2.92819829f;
constexpr float kCqU6_5 = 0.373226326f;
constexpr float kCqU6_6 = 0.23108001f;

constexpr float kCs4_0 = 1.0f;
constexpr float kCs4_1 = -1.64493108f;
constexpr float kCs4_2 = 0.811649084f;
constexpr float kCs4_3 = -0.190014228f;
constexpr float kCs4_4 = 0.0239273999f;
constexpr float kCq4_0 = -9.86960411f;
constexpr float kCq4_1 = 8.11736679f;
constexpr float kCq4_2 = -2.66970325f;
constexpr float kCq4_3 = 0.467047215f;
constexpr float kCq4_4 = -0.0453535318f;

constexpr float kR4_0 = 1.000000000f;
constexpr float kR4_1 = -0.644925117f;
constexpr float kR4_2 = 0.166724026f;
constexpr float kR4_3 = -0.023687171f;
constexpr float kR4_4 = 0.001888828f;

constexpr float kCs5_0 = 0.99999994f;
constexpr float kCs5_1 = -1.64492953f;
constexpr float kCs5_2 = 0.811689377f;
constexpr float kCs5_3 = -0.190523744f;
constexpr float kCs5_4 = 0.025701886f;
constexpr float kCs5_5 = -0.00193796295f;
constexpr float kCq5_0 = -9.86960411f;
constexpr float kCq5_1 = 8.11741734f;
constexpr float kCq5_2 = -2.6704495f;
constexpr float kCq5_3 = 0.470334381f;
constexpr float kCq5_4 = -0.050975766f;
constexpr float kCq5_5 = 0.00327744987f;

constexpr uint32_t kGenMaxSlots = 320U;
constexpr uint32_t kGenPlaneStr = 336U;
constexpr uint32_t kGenPlaneByte = 1344U;
constexpr uint32_t kGenConstStr = 320U;
constexpr uint32_t kGenOffD = 0U;
constexpr uint32_t kGenOffIdx = 1536U;
constexpr uint32_t kGenOffDHalf = 3072U;
constexpr uint32_t kGenOffPlanes = 4096U;
constexpr uint32_t kGenOffS0E = 25600U;
constexpr uint32_t kGenOffS1O = 26880U;
constexpr uint32_t kGenOffS2E = 28160U;
constexpr uint32_t kGenOffS3O = 29440U;
constexpr uint32_t kGenOffS4E = 30720U;
constexpr uint32_t kGenOffOutF32 = 32256U;
constexpr uint32_t kGenOffCmpF32 = 52736U;
constexpr uint32_t kGenOffOutH = 73216U;
constexpr uint32_t kGenOffMLt = 83456U;
constexpr uint32_t kGenOffMId = 83520U;
constexpr uint32_t kGenOffGmPat = 83584U;
constexpr uint32_t kGenOffVaD0 = 84352U;
constexpr uint32_t kGenOffVaS0 = 84384U;
constexpr uint32_t kGenOffVaD1 = 84416U;
constexpr uint32_t kGenOffVaS1 = 84448U;
constexpr uint32_t kGenOffConst = 84480U;

constexpr uint32_t kStrTile = 1536U;
constexpr uint32_t kStrOffOut = 0U;
constexpr uint32_t kStrOffP0 = 49152U;
constexpr uint32_t kStrOffE0 = 55296U;
constexpr uint32_t kStrOffE0B = 61440U;
constexpr uint32_t kStrOffP2 = 67840U;
constexpr uint32_t kStrOffO1 = 73984U;
constexpr uint32_t kStrOffO1B = 80128U;
constexpr uint32_t kStrOffD0 = 86528U;
constexpr uint32_t kStrOffE2 = 92672U;
constexpr uint32_t kStrOffP1 = 98880U;
constexpr uint32_t kStrOffP6 = 105088U;
constexpr uint32_t kStrOffP7 = 111296U;
constexpr uint32_t kStrOffIdx0 = 117504U;
constexpr uint32_t kStrOffO3 = 123648U;
constexpr uint32_t kStrOffO3B = 129792U;
constexpr uint32_t kStrOffP3 = 136000U;
constexpr uint32_t kStrOffP4 = 142208U;
constexpr uint32_t kStrOffP5 = 148416U;
constexpr uint32_t kStrOffD1 = 154624U;
constexpr uint32_t kStrOffE4 = 160768U;
constexpr uint32_t kStrOffIdx1 = 167168U;
constexpr uint32_t kStrOffO5 = 173312U;
constexpr uint32_t kStrOffVaDst = 179456U;
constexpr uint32_t kStrOffVaSrc = 179488U;

__aicore__ inline void RbfVmuls(__ubuf__ float* d, __ubuf__ float* s, float v, uint8_t reps)
{
    vmuls(d, s, v, reps, 1U, 1U, 8U, 8U);
}

__aicore__ inline void RbfVadds(__ubuf__ float* d, __ubuf__ float* s, float v, uint8_t reps)
{
    vadds(d, s, v, reps, 1U, 1U, 8U, 8U);
}

__aicore__ inline void RbfVdup(__ubuf__ float* d, float v, uint8_t reps)
{
    vector_dup(d, v, reps, 1U, 1U, 8U, 8U);
}

}  // namespace NsRadialBasis

#include "rbf_va_io.h"
#include "rbf_waves.h"
#include "rbf_waves_extra.h"
