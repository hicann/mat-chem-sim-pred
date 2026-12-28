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

import time

import numpy as np

from fno_reference import accumulate_spectral_modes, dft_1d, idft_1d


FNO_PI = np.pi


def _spectral_output_channel(input_spectra, spectral_weights, c_out, grid_dim, modes):
    spec_re, spec_im = spectral_weights
    h_fft_re = np.zeros(grid_dim)
    h_fft_im = np.zeros(grid_dim)
    mode_count = min(modes, grid_dim // 2 + 1)
    for c_in, (re, im) in enumerate(input_spectra):
        accumulate_spectral_modes(
            h_fft_re, h_fft_im, re, im, spec_re[c_out, c_in], spec_im[c_out, c_in], mode_count
        )
    return idft_1d(h_fft_re, h_fft_im)


def fno_numpy(
    inputs, lift_w, lift_b, spec_re, spec_im, proj_w, proj_b, grid_dim, modes
):
    batch = inputs.shape[0]
    hidden_ch = lift_w.shape[0]
    h = inputs @ lift_w.T + lift_b
    spectral_h = np.empty_like(h)
    for b in range(batch):
        input_spectra = [dft_1d(h[b, :, c_in]) for c_in in range(hidden_ch)]
        for c_out in range(hidden_ch):
            spectral_h[b, :, c_out] = _spectral_output_channel(
                input_spectra, (spec_re, spec_im), c_out, grid_dim, modes
            )
    return spectral_h @ proj_w.T + proj_b



def run_benchmark():
    configs = [(1, 64), (2, 64), (4, 64), (8, 64), (8, 128)]
    print(f"{'Batch':>6} {'Grid':>6} {'Time(ms)':>10}")
    print("-" * 24)

    for batch, grid in configs:
        in_ch = hidden_ch = out_ch = 4
        modes = grid // 4
        np.random.seed(0)

        inputs = np.random.randn(batch, grid, in_ch).astype(np.float32)
        lift_w = np.random.randn(hidden_ch, in_ch).astype(np.float32)
        lift_b = np.random.randn(hidden_ch).astype(np.float32)
        spec_re = np.random.randn(hidden_ch, hidden_ch, modes).astype(np.float32)
        spec_im = np.random.randn(hidden_ch, hidden_ch, modes).astype(np.float32)
        proj_w = np.random.randn(out_ch, hidden_ch).astype(np.float32)
        proj_b = np.random.randn(out_ch).astype(np.float32)

        start = time.perf_counter()
        for _ in range(20):
            _ = fno_numpy(
                inputs, lift_w, lift_b, spec_re, spec_im, proj_w, proj_b, grid, modes
            )
        elapsed = (time.perf_counter() - start) / 20
        print(f"{batch:>6} {grid:>6} {elapsed * 1000:>10.3f}")


if __name__ == "__main__":
    run_benchmark()
