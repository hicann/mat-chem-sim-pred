/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef PME_EWALD_MATH_H
#define PME_EWALD_MATH_H

#include <cstdint>

// --- Exponential: exp(-x) for x >= 0 ---
// exp(-x) = 2^(-x/ln2) = 2^(-n) * 2^(-r) where n = round(x/ln2), r = x/ln2 - n
// 2^(-r) = exp(-r·ln2) via Taylor
__aicore__ inline float pme_ewald_expf_neg(float x) {
    if (x <= 0.0f) return 1.0f;
    if (x > 88.0f) return 0.0f;

    const float inv_ln2 = 1.4426950408889634f;
    float nf = x * inv_ln2;
    int32_t n = (int32_t)(nf + 0.5f);
    float r = nf - (float)n;

    // 2^(-r) = exp(-r * ln2) via Taylor
    const float ln2 = 0.6931471805599453f;
    float z = -r * ln2;
    float exp2mr = 1.0f + z * (1.0f + z * (0.5f + z * (0.16666666666666666f + z * 0.041666666666666664f)));

    if (n > 127) return 0.0f;

    int32_t exp_bits = (127 - n) << 23;
    float exp_factor;
    int32_t* ep = (int32_t*)&exp_factor;
    *ep = exp_bits;

    return exp2mr * exp_factor;
}

#endif // PME_EWALD_MATH_H
