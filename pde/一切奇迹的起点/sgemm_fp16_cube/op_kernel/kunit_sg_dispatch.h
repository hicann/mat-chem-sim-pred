/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef KUNIT_SG_DISPATCH_H
#define KUNIT_SG_DISPATCH_H

#include "kunit_sg_dekker_cube.h"
#include "kunit_sg_dekker_vec.h"
#include "kunit_sg_micro.h"
#include "kunit_sg_reuse.h"
#include "kunit_sg_slim.h"
#include "kunit_sg_splitk.h"
#include "kunit_sg_swizzle.h"
#include "kunit_sg_tiny.h"
#include "kunit_sg_vec_paths.h"

namespace sg_kunit {

#ifdef __DAV_C220_VEC__
__aicore__ static inline void DispatchSgemmVec(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, GM_ADDR rawWs, const SgKernelCfg& cfg)
{
    switch (cfg.route) {
        case SG_ROUTE_DEKKER:
            RunDekkerVec(rawA, rawB, rawC, rawWs, cfg);
            break;
        case SG_ROUTE_SPLITK_SINGLE:
        case SG_ROUTE_SPLITK_DUAL:
            RunSplitKZeroVec(rawC, cfg);
            break;
        case SG_ROUTE_SLIM_RHS32:
            RunSlimRhsVec(rawB, rawWs, cfg);
            break;
        case SG_ROUTE_OUTER_K1:
            RunOuterK1Vec(rawA, rawB, rawC, cfg);
            break;
        case SG_ROUTE_FALLBACK:
            RunUniversalFallbackVec(rawA, rawB, rawC, cfg);
            break;
        default:
            break;
    }
}
#endif

#ifdef __DAV_C220_CUBE__
__aicore__ static inline void DispatchSgemmCube(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, GM_ADDR rawWs, const SgKernelCfg& cfg)
{
    switch (cfg.route) {
        case SG_ROUTE_TINY:
            RunTinyScalarCube(rawA, rawB, rawC, cfg);
            break;
        case SG_ROUTE_MICRO:
            RunMicroOneshotCube(rawA, rawB, rawC, cfg);
            break;
        case SG_ROUTE_DEKKER:
            RunDekkerCube(rawC, rawWs, cfg);
            break;
        case SG_ROUTE_SPLITK_SINGLE:
            RunSplitKSingleCube(rawA, rawB, rawC, cfg);
            break;
        case SG_ROUTE_SPLITK_DUAL:
            RunSplitKDualCube(rawA, rawB, rawC, cfg);
            break;
        case SG_ROUTE_SLIM_RHS32:
            RunSlimRhsCube(rawA, rawC, rawWs, cfg);
            break;
        case SG_ROUTE_SWIZ_SINGLE:
            RunSwizSingleCube(rawA, rawB, rawC, cfg);
            break;
        case SG_ROUTE_SWIZ_DUAL:
            RunSwizDualCube(rawA, rawB, rawC, cfg);
            break;
        case SG_ROUTE_REUSE_WAVE:
            RunReuseWaveCube(rawA, rawB, rawC, cfg);
            break;
        case SG_ROUTE_GENERAL_TILED:
            RunGeneralTiledCube(rawA, rawB, rawC, cfg);
            break;
        default:
            break;
    }
}
#endif

__aicore__ static inline void ExecuteSgemm(
    GM_ADDR rawA, GM_ADDR rawB, GM_ADDR rawC, GM_ADDR rawWs, const SgKernelCfg& cfg)
{
    if ASCEND_IS_AIV {
#ifdef __DAV_C220_VEC__
        DispatchSgemmVec(rawA, rawB, rawC, rawWs, cfg);
#endif
    } else {
#ifdef __DAV_C220_CUBE__
        DispatchSgemmCube(rawA, rawB, rawC, rawWs, cfg);
#endif
    }
}

}

#endif
