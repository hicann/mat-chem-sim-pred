/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Direct-launch C ABI for per-channel INT8 quantization calibration and encoding.
 *
 * @param x                Device pointer to flattened calibration tensor [rows, channels] (FP32, NaN-aware).
 * @param scale            Device pointer to per-channel scale output [channels] (FP32).
 * @param zp               Device pointer to per-channel zero-point output [channels] (INT32).
 * @param q                Device pointer to quantized INT8 output [rows, channels] (INT8).
 * @param rows             Product of all leading dimensions (>= 1).
 * @param channels         Channel dimension C in [1, 8192], rows * channels <= 2^26.
 * @param mode             Calibration mode: 0=absmax-sym, 1=minmax-asym, 2=percentile-sym, 3=pow2-sym.
 * @param qmin             Quantized lower bound in [-128, qmax - 1].
 * @param qmax             Quantized upper bound in [1, 127].
 * @param percentile       Clipping percentile in [50, 100) (used only when mode == 2).
 * @param availableCoreNum Available AI Core count (> 0).
 * @param stream           ACL stream handle (aclrtStream).
 * @return ACL_SUCCESS (0) on success, or ACL error code on validation/runtime failure.
 */
int32_t aclnnQuantScaleCalib(
    void* x, void* scale, void* zp, void* q,
    int64_t rows, int64_t channels,
    int64_t mode, int64_t qmin, int64_t qmax, float percentile,
    int64_t availableCoreNum, void* stream);

#ifdef __cplusplus
}
#endif
