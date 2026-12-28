/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef MESH_MP_D64_DSTLOCAL_H
#define MESH_MP_D64_DSTLOCAL_H

#include "mesh_mp_d64_fused.h"
#include "mesh_mp_d64_dstlocal_aic.h"
#include "mesh_mp_d64_dstlocal_aiv1.h"
#include "mesh_mp_d64_dstlocal_aiv2.h"

__aicore__ inline void ls82_d64_dstlocal(
    __gm__ const float* node, __gm__ const int32_t* ei, __gm__ const float* ea,
    __gm__ const float* we, __gm__ const float* be, __gm__ const float* wn, __gm__ const float* bn,
    __gm__ float* no, __gm__ float* eo, __gm__ float* ws,
    int64_t vNodes, int64_t vEdges, int32_t act, int32_t vRes)
{
    const int32_t aicNum = static_cast<int32_t>(AscendC::GetBlockNum());
    const ls82_core::Ls82PlanLocal lay = ls82_core::ls82_plan_local_d(vNodes, aicNum);
    __gm__ int32_t* gLoc = reinterpret_cast<__gm__ int32_t*>(ws + lay.offLoc);
    __gm__ float* gEoEx = ws + lay.offEoEx;
    __gm__ float* gAnz = ws + lay.offAnz;
    __gm__ float* gmAg = ws + lay.oSum;
    __gm__ float* gmPag = ws + lay.oPsum;
    __gm__ float* gmPs = ws + lay.oPsrc;
    __gm__ float* gmPd = ws + lay.oPdst;
    __gm__ float* gPself = no;
    __gm__ float* gPea = eo;
#ifdef __DAV_C220_CUBE__
    mesh_mp_d64_dstlocal_detail::dstlocal_aic_run(
        node, ea, we, wn, gLoc, gEoEx, gAnz, gmAg, gmPag, gmPs, gmPd, gPself, gPea,
        aicNum, vNodes, vEdges);
#endif
#ifdef __DAV_C220_VEC__
    mesh_mp_d64_dstlocal_detail::dstlocal_aiv_run(
        node, ei, ea, we, be, wn, bn, no, eo, gLoc, gEoEx, gAnz, gmAg, gmPag, gmPs, gmPd,
        gPself, gPea, aicNum, vNodes, vEdges, act, vRes);
#endif
}

#endif  // MESH_MP_D64_DSTLOCAL_H
