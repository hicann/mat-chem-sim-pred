/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * pme_kernel.cpp
 *
 * PME (Particle Mesh Ewald) 3D FFT — Ascend C Kernel Entry Point
 *
 * Entry point: pme_3d_fft(PMEArgs args)
 *
 * This kernel replaces the direct Ewald reciprocal sum for systems
 * where O(kmax³·N) becomes prohibitive. Instead, it uses:
 *   1. B-spline charge spreading (O(N))
 *   2. 3D FFT via vectorized DFT matrix multiply (O(M³·M))
 *   3. Influence function multiplication (O(M³))
 *   4. 3D IFFT (O(M³·M))
 *   5. Force interpolation via B-spline gradient (O(N))
 *
 * Total complexity: O(N + M⁴) where M=mesh_dim (~32-64)
 * vs direct Ewald O(kmax³·N) where kmax~8.
 */

#define PME_DEVICE 1
#include "kernel_operator.h"
#include "pme_types.h"
#include "pme_fft3d.h"

using namespace AscendC;

// ============================================================
// Kernel entry point — takes PMEArgs by value
// ============================================================
extern "C" __global__ __aicore__ void pme_3d_fft(PMEArgs args) {
    PMEFFT3DKernel kernel;
    kernel.Process(args.config, args.gm, args.tile_start, args.tile_end);
}
