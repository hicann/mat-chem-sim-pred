/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "revin_norm_common.h"
#include "revin_norm_tiny.h"
#include "revin_norm_packed.h"
#include "revin_norm_compact.h"
#include "revin_norm_c4.h"
#include "revin_norm_triplet.h"
#include "revin_norm_pipe512.h"
#include "revin_norm_split.h"
#include "revin_norm_general.h"

namespace revin_dispatch
{

template <typename Tiling>
__aicore__ inline void RunMixGeneral(
    __gm__ const float* xP, __gm__ const float* gP, __gm__ const float* bP,
    __gm__ float* yP, __gm__ float* mP, __gm__ float* sP, const Tiling& data)
{
    AffineShapeArgs sh{
        static_cast<uint16_t>(data.batch), static_cast<uint16_t>(data.horizon),
        static_cast<uint16_t>(data.channels), static_cast<uint16_t>(data.affine)};
    revin_ls_v24::AffineAndGeneralOp op;
    const bool affSmallShape = (data.batch * data.channels <= 16U && data.channels <= 4U);
    const bool affHorizonOk = (data.horizon >= 4U && data.horizon <= 16U);
    const bool usePackedAff = (data.affine != 0U && get_block_num() == 1 && affSmallShape && affHorizonOk);
    if (usePackedAff)
    {
        if (get_subblockid() != 0)
        {
            return;
        }
        op.RunPackedAff(xP, gP, bP, yP, mP, sP, data.batch, data.horizon, data.channels, data.eps);
    }
    else
    {
        op.RunGeneral(xP, gP, bP, yP, mP, sP, sh, data.eps);
    }
}

template <typename Tiling>
__aicore__ inline void RunMix(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR stdOut,
                              const Tiling& data)
{
    if ASCEND_IS_AIC
    {
        return;
    }
    if ASCEND_IS_AIV
    {
        auto* xP = reinterpret_cast<__gm__ const float*>(x);
        auto* gP = reinterpret_cast<__gm__ const float*>(gamma);
        auto* bP = reinterpret_cast<__gm__ const float*>(beta);
        auto* yP = reinterpret_cast<__gm__ float*>(y);
        auto* mP = reinterpret_cast<__gm__ float*>(mean);
        auto* sP = reinterpret_cast<__gm__ float*>(stdOut);
        if (data.tag == 10U)
        {
            if (get_subblockid() == 0)
            {
                revin_ls_v24::TinyHorizonOp op;
                op.Run(xP, yP, mP, sP, data.batch, data.horizon, data.channels, data.eps);
            }
        }
        else if (data.tag == 11U)
        {
            if (get_subblockid() == 0)
            {
                revin_ls_v24::CompactVecOp op;
                op.Run(xP, yP, mP, sP, data.batch, data.horizon, data.channels, data.eps);
            }
        }
        else if (data.tag == 12U)
        {
            revin_ls_v24::DualBatchFmaOp op;
            op.Run(xP, yP, mP, sP, data.batch, data.horizon, data.channels, data.eps);
        }
        else
        {
            RunMixGeneral(xP, gP, bP, yP, mP, sP, data);
        }
    }
}

template <typename Tiling>
__aicore__ inline void RunAiv(GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR stdOut, const Tiling& data)
{
#ifdef __DAV_C220_VEC__
    auto* xP = reinterpret_cast<__gm__ const float*>(x);
    auto* yP = reinterpret_cast<__gm__ float*>(y);
    auto* mP = reinterpret_cast<__gm__ float*>(mean);
    auto* sP = reinterpret_cast<__gm__ float*>(stdOut);
    if (data.tag == 20U)
    {
        revin_ls_v24::BatchTripletVaOp op;
        op.Run(xP, yP, mP, sP, data.baseWork, data.remWork, data.eps);
    }
    else if (data.tag == 21U)
    {
        revin_ls_v24::BatchPipe512Op op;
        op.Run(xP, yP, mP, sP, data.baseWork, data.remWork, data.eps);
    }
    else
    {
        revin_ls_v24::SeqSplitFmaC64Op op;
        op.Run(xP, yP, mP, sP, data.batch, data.horizon, data.eps);
    }
#else
    (void)x;
    (void)y;
    (void)mean;
    (void)stdOut;
    (void)data;
#endif
}

}  // namespace revin_dispatch

#ifndef REVIN_NORM_OPP
extern "C" __global__ __aicore__ void revin_norm_mix_kernel(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR stdOut, RevINNormTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    revin_dispatch::RunMix(x, gamma, beta, y, mean, stdOut, tiling);
}

extern "C" __global__ __aicore__ void revin_norm_aiv_kernel(
    GM_ADDR x, GM_ADDR y, GM_ADDR mean, GM_ADDR stdOut, RevINNormTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    revin_dispatch::RunAiv(x, y, mean, stdOut, tiling);
}
#endif
