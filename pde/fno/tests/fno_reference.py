#!/usr/bin/env python3
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np

FNO_PI = 3.14159265358979


def dft_1d(signal):
    n = len(signal)
    re = np.zeros(n)
    im = np.zeros(n)
    for k in range(n):
        for i in range(n):
            angle = -2.0 * FNO_PI * k * i / n
            re[k] += signal[i] * np.cos(angle)
            im[k] += signal[i] * np.sin(angle)
    return re, im


def idft_1d(re, im):
    n = len(re)
    sig = np.zeros(n)
    for i in range(n):
        for k in range(n):
            angle = 2.0 * FNO_PI * k * i / n
            sig[i] += (re[k] * np.cos(angle) - im[k] * np.sin(angle)) / n
    return sig


def accumulate_spectral_modes(
    output_real, output_imag, input_real, input_imag, weight_real, weight_imag, modes
):
    for k in range(modes):
        wr = weight_real[k]
        wi = weight_imag[k]
        output_real[k] += wr * input_real[k] - wi * input_imag[k]
        output_imag[k] += wr * input_imag[k] + wi * input_real[k]
