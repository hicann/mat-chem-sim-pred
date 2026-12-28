/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RB_KERNEL_CPP_GUARD
#define QIJI_RB_KERNEL_CPP_GUARD

#include "kunit_rb_types.h"
#include "kunit_rb_vec_math.h"
#include "kunit_rb_cheb_xpose.h"
#include "kunit_rb_leaf_small.h"
#include "kunit_rb_leaf_wide.h"
#include "kunit_rb_stream_nb8.h"
#include "kunit_rb_general.h"

namespace qiji_rb_eval {

__aicore__ inline void RunRbBatchDevice(
    GM_ADDR d,
    GM_ADDR idx,
    GM_ADDR rbf,
    const RbKernelArgs& args)
{
#ifdef __DAV_C220_VEC__
    switch (args.dispatchMode) {
        case kRbModeLeafF32Nb1:
            ExecRbfLeafF32Nb1(d, idx, rbf, args);
            break;
        case kRbModeLeafF32Nb2:
            ExecRbfLeafF32Nb2(d, idx, rbf, args);
            break;
        case kRbModeTinyF32Nb8:
            ExecRbfTinyF32Nb8(d, idx, rbf, args);
            break;
        case kRbModeMedF32Nb8:
            ExecRbfMedF32Nb8(d, idx, rbf, args);
            break;
        case kRbModeLeafF32Nb9To16:
            ExecRbfLeafF32Nb9To16(d, idx, rbf, args);
            break;
        case kRbModeLeafF16Nb16:
            ExecRbfLeafF16Nb16(d, idx, rbf, args);
            break;
        case kRbModeStreamF32Nb8:
            ExecRbfStreamF32Nb8(d, idx, rbf, args);
            break;
        case kRbModeGeneralStrided:
            ExecRbfGeneralStrided(d, idx, rbf, args);
            break;
        default:
            break;
    }
#else
    (void)d;
    (void)idx;
    (void)rbf;
    (void)args;
#endif
}

}

#ifndef QIJI_RB_OPP_ENTRY
extern "C" __global__ __aicore__ void radial_basis_batch_kernel(
    GM_ADDR d,
    GM_ADDR idx,
    GM_ADDR rbf,
    uint32_t dispatchMode,
    uint64_t totalEdges,
    uint64_t metaWord,
    float rMin,
    float rCut,
    float scaleParam,
    float cScaleParam)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    const qiji_rb_eval::RbKernelArgs args = {
        dispatchMode, totalEdges, metaWord, rMin, rCut, scaleParam, cScaleParam
    };
    qiji_rb_eval::RunRbBatchDevice(d, idx, rbf, args);
}
#endif

#endif
