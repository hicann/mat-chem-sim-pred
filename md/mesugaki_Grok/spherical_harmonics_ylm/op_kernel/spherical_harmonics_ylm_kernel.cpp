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
#include "kernel_operator.h"

#ifdef __DAV_C220_VEC__
#include "ylm_common.h"
#include "ylm_scalar.h"
#include "ylm_layouts_l123.h"
#include "ylm_layouts_l4.h"
#include "ylm_waves_l123.h"
#include "ylm_waves_l4.h"
#include "ylm_engines.h"
#endif  // __DAV_C220_VEC__

extern "C" __global__ __aicore__ void ylm_l0_one(GM_ADDR ylm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunL0One(ylm);
#else
    (void)ylm;
#endif
}

extern "C" __global__ __aicore__ void ylm_l0_tiny(GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunL0Tiny(ylm, rows);
#else
    (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_l0_stream(
    GM_ADDR ylm, uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunL0Stream(ylm, rows, activeBlocks, uPer, uRem);
#else
    (void)ylm; (void)rows; (void)activeBlocks; (void)uPer; (void)uRem;
#endif
}

extern "C" __global__ __aicore__ void ylm_one_l1(GM_ADDR direction, GM_ADDR ylm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunOneRowLeaf<1u>(direction, ylm);
#else
    (void)direction; (void)ylm;
#endif
}

extern "C" __global__ __aicore__ void ylm_one_l2(GM_ADDR direction, GM_ADDR ylm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunOneRowLeaf<2u>(direction, ylm);
#else
    (void)direction; (void)ylm;
#endif
}

extern "C" __global__ __aicore__ void ylm_one_l3(GM_ADDR direction, GM_ADDR ylm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunOneRowLeaf<3u>(direction, ylm);
#else
    (void)direction; (void)ylm;
#endif
}

extern "C" __global__ __aicore__ void ylm_one_l4(GM_ADDR direction, GM_ADDR ylm)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunOneRowLeaf<4u>(direction, ylm);
#else
    (void)direction; (void)ylm;
#endif
}

extern "C" __global__ __aicore__ void ylm_utiny_l1(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunUltraTinyScalar<1u>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_utiny_l2(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunUltraTinyScalar<2u>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_utiny_l3(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunUltraTinyScalar<3u>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_utiny_l4(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunUltraTinyScalar<4u>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_tiny64_l1(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan1_64, 1u, false>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_tiny64_l2(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan2_64, 1u, false>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_tiny64_l3(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan3_64, 1u, false>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_tiny64_l4(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan4_64, 1u, false>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_small64_l1_c4(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan1_64, 4u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_small64_l2_c4(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan2_64, 4u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_small64_l3_c4(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan3_64, 4u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_small64_l4_c4(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan4_64, 4u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_small64_l1(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan1_64, 0u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_small64_l2(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan2_64, 0u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_small64_l3(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan3_64, 0u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_small64_l4(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan4_64, 0u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_med_l1_c2(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan1_256, 2u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_med_l2_c2(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan2_128, 2u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_med_l3_c2(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan3_256, 2u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_med_l4_c2(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan4_128, 2u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_med_l1(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan1_256, 0u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_med_l2(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan2_128, 0u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_med_l3(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan3_256, 0u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_med_l4(GM_ADDR d, GM_ADDR y, uint32_t r, uint32_t pk)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSmall<ylm_v14::Plan4_128, 0u, true>(d, y, r, pk);
#else
    (void)d; (void)y; (void)r; (void)pk;
#endif
}

extern "C" __global__ __aicore__ void ylm_stream_l1(
    GM_ADDR direction, GM_ADDR ylm, uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunStream<ylm_v14::Plan1_1024>(direction, ylm, rows, activeBlocks, uPer, uRem);
#else
    (void)direction; (void)ylm; (void)rows; (void)activeBlocks; (void)uPer; (void)uRem;
#endif
}

extern "C" __global__ __aicore__ void ylm_stream_l2(
    GM_ADDR direction, GM_ADDR ylm, uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunStream<ylm_v14::Plan2_896>(direction, ylm, rows, activeBlocks, uPer, uRem);
#else
    (void)direction; (void)ylm; (void)rows; (void)activeBlocks; (void)uPer; (void)uRem;
#endif
}

extern "C" __global__ __aicore__ void ylm_stream_l3(
    GM_ADDR direction, GM_ADDR ylm, uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunStream<ylm_v14::Plan3_896>(direction, ylm, rows, activeBlocks, uPer, uRem);
#else
    (void)direction; (void)ylm; (void)rows; (void)activeBlocks; (void)uPer; (void)uRem;
#endif
}

extern "C" __global__ __aicore__ void ylm_stream_l4(
    GM_ADDR direction, GM_ADDR ylm, uint32_t rows, uint32_t activeBlocks, uint32_t uPer, uint32_t uRem)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunStream<ylm_v14::Plan4_576>(direction, ylm, rows, activeBlocks, uPer, uRem);
#else
    (void)direction; (void)ylm; (void)rows; (void)activeBlocks; (void)uPer; (void)uRem;
#endif
}

extern "C" __global__ __aicore__ void ylm_safe_l1(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSafeUnaligned<1u>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_safe_l2(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSafeUnaligned<2u>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_safe_l3(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSafeUnaligned<3u>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}

extern "C" __global__ __aicore__ void ylm_safe_l4(GM_ADDR direction, GM_ADDR ylm, uint32_t rows)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    ylm_v14::RunSafeUnaligned<4u>(direction, ylm, rows);
#else
    (void)direction; (void)ylm; (void)rows;
#endif
}
