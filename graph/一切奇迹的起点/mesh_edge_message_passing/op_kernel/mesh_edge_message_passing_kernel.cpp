/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kunit_me_aic_compact.h"
#include "kunit_me_aiv_front64.h"
#include "kunit_me_aiv_lownode32.h"
#include "kunit_me_aiv_k1pull.h"
#include "kunit_me_aiv_wide64.h"
#include "kunit_me_aiv_highedge.h"
#include "kunit_me_aiv_fastsmall.h"
#include "kunit_me_aiv_gensmall.h"
#include "kunit_me_aiv_general.h"

namespace me_mp_dev {

__aicore__ inline void MeDispatchLowNode32(const MeExecArgs& args)
{
    int32_t gAiv = args.numAic * 2;
    int32_t s0Lo = 0;
    int32_t s0Hi = 0;
    int32_t s1Lo = 0;
    int32_t s1Hi = 0;
    MeSplitBlkShift(args.numEdges, 3, args.blkId * 2, gAiv, s0Lo, s0Hi);
    MeSplitBlkShift(args.numEdges, 3, args.blkId * 2 + 1, gAiv, s1Lo, s1Hi);
    if ASCEND_IS_AIC {
#ifdef __DAV_C220_CUBE__
        MeAicD32LowNodeRun(args.gmEa, args.gmWe, args.gmEout, s0Lo, s0Hi, s1Lo, s1Hi);
#endif
        return;
    }
#ifdef __DAV_C220_VEC__
    int32_t sub = static_cast<int32_t>(get_subblockid());
    int32_t vid = args.blkId * 2 + sub;
    int32_t eLo = (sub == 0) ? s0Lo : s1Lo;
    int32_t eHi = (sub == 0) ? s0Hi : s1Hi;
    int32_t maxLen = ((s0Hi - s0Lo) > (s1Hi - s1Lo)) ? (s0Hi - s0Lo) : (s1Hi - s1Lo);
    MeLowNode32Aiv solver;
    solver.Run(args, eLo, eHi, maxLen, vid, gAiv);
#endif
}

__aicore__ inline void MeDispatchCubeStream(const MeExecArgs& args, int32_t subMode)
{
    if (subMode == kMeSubCompact64) {
        if ASCEND_IS_AIC {
#ifdef __DAV_C220_CUBE__
            MeCubeK64Compact::Execute(args);
#endif
            return;
        }
#ifdef __DAV_C220_VEC__
        MeK1TpPullAiv solver;
        solver.Run(args);
#endif
        return;
    }
    if (subMode == kMeSubLarge64) {
        if ASCEND_IS_AIC {
#ifdef __DAV_C220_CUBE__
            MeAicD64FrontRun(args);
#endif
            return;
        }
#ifdef __DAV_C220_VEC__
        MeCube64FrontAiv solver;
        solver.Run(args);
#endif
        return;
    }
    MeDispatchLowNode32(args);
}

__aicore__ inline void MeDispatchUbGraph(const MeExecArgs& args, int32_t subMode)
{
    if ASCEND_IS_AIC {
        return;
    }
#ifdef __DAV_C220_VEC__
    if (subMode == kMeSubWide64) {
        MeWide64UbAiv solver;
        solver.Run(args);
        return;
    }
    if (subMode == kMeSubHighEdge) {
        MeHighEdgeAiv solver;
        solver.Run(args);
        return;
    }
    int32_t vid = static_cast<int32_t>(get_block_idx()) * 2 + static_cast<int32_t>(get_subblockid());
    int32_t groups = static_cast<int32_t>(get_block_num()) * 2;
    if (get_block_num() == 1) {
        if (get_subblockid() != 0) {
            return;
        }
        vid = 0;
        groups = 1;
    }
    if (subMode == kMeSubFastSmall) {
        MeFastSmallPullAiv solver;
        solver.Run(args, vid, groups);
        return;
    }
    MeSmallPullAiv solver;
    solver.Run(args, vid, groups);
#endif
}

__aicore__ inline void MeDispatchAll(const MeExecArgs& args, int32_t routePath, int32_t subMode)
{
    if (routePath == kMePathCubeStream) {
        MeDispatchCubeStream(args, subMode);
        return;
    }
    if (routePath == kMePathUbGraph) {
        MeDispatchUbGraph(args, subMode);
        return;
    }
    if ASCEND_IS_AIC {
        return;
    }
#ifdef __DAV_C220_VEC__
    MeGeneralStreamAiv solver;
    solver.Run(args);
#endif
}

}

#ifndef ME_MP_OPP_ENTRY
#include "../op_host/mesh_edge_message_passing_tiling.h"

extern "C" __global__ __aicore__ void mesh_edge_message_passing_kernel(
    GM_ADDR node, GM_ADDR edgeIndex, GM_ADDR edgeAttr,
    GM_ADDR weightE, GM_ADDR biasE, GM_ADDR weightN, GM_ADDR biasN,
    GM_ADDR nodeOut, GM_ADDR edgeOut, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const auto* cfg = reinterpret_cast<__gm__ const MeshEdgeMpTiling*>(tiling);
    me_mp_dev::MeExecArgs args{};
    args.gmNode = node;
    args.gmEi = edgeIndex;
    args.gmEa = edgeAttr;
    args.gmWe = weightE;
    args.gmBe = biasE;
    args.gmWn = weightN;
    args.gmBn = biasN;
    args.gmNout = nodeOut;
    args.gmEout = edgeOut;
    args.numNodes = cfg->numNodes;
    args.numEdges = cfg->numEdges;
    args.dimN = cfg->dimN;
    args.dimE = cfg->dimE;
    args.actMode = cfg->actMode;
    args.useRes = cfg->useRes;
    args.blkId = static_cast<int32_t>(get_block_idx());
    args.numAic = static_cast<int32_t>(get_block_num());
    me_mp_dev::MeDispatchAll(args, cfg->routePath, cfg->subMode);
}
#endif
