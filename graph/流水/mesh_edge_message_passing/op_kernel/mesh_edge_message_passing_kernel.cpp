/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cmath>
#include <cstdint>
#include "kernel_operator.h"
#ifndef MESH_EDGE_MESSAGE_PASSING_OPP
#include "mesh_edge_message_passing_tiling.h"
#endif

#include "mesh_mp_aiv_utils.h"
#include "mesh_mp_micro_kernels.h"
#include "mesh_mp_d16_vcg.h"
#include "mesh_mp_gen64_aiv.h"
#include "mesh_mp_lownode_d32_cube.h"
#include "mesh_mp_vu_base.h"
#include "mesh_mp_vu_act.h"
#include "mesh_mp_vec_mm.h"
#include "mesh_mp_cube_ops.h"
#include "mesh_mp_d64_fused.h"
#include "mesh_mp_d64_stream.h"
#include "mesh_mp_d64_dstlocal.h"
#include "mesh_mp_d64_direct.h"
#include "mesh_mp_d32_local.h"
#include "mesh_mp_d16_cube.h"
#include "mesh_mp_d32_brcb.h"
#include "mesh_mp_d16_brcb.h"
#include "mesh_mp_d16_vnchw.h"
#include "mesh_mp_d16_micro.h"

namespace mesh_mp_dispatch
{
struct GmPtrs
{
    __gm__ const float* node;
    __gm__ const int32_t* ei;
    __gm__ const float* ea;
    __gm__ const float* we;
    __gm__ const float* be;
    __gm__ const float* wn;
    __gm__ const float* bn;
    __gm__ float* no;
    __gm__ float* eo;
    __gm__ float* ws;
};

template <int Mode, typename Tiling>
__aicore__ inline void RunVecOnlyLs82(const GmPtrs& p, const Tiling& data)
{
#ifdef __DAV_C220_VEC__
    const ls82_common::GmArgs gm{p.node, p.ei, p.ea, p.we, p.be, p.wn, p.bn, p.no, p.eo};
    const ls82_common::NodeRangeCfg cfg{data.n, data.e, data.act, data.residual, 0, 0, 0};
    if constexpr (Mode == 0)
    {
        ls82_d16_vnchw_detail::RunD16Vnchw(gm, cfg, data.workers);
    }
    else if constexpr (Mode == 1)
    {
        ls82_d16_brcb_detail::RunD16Brcb(gm, cfg, data.workers);
    }
    else
    {
        ls82_d32_brcb_detail::RunD32Brcb(gm, cfg, data.workers);
    }
#else
    (void)p;
    (void)data;
#endif
}

template <typename Tiling>
__aicore__ inline void RunSmall(GM_ADDR node, GM_ADDR edgeIndex, GM_ADDR edgeAttr,
                                GM_ADDR we, GM_ADDR be, GM_ADDR wn, GM_ADDR bn,
                                GM_ADDR nodeOut, GM_ADDR edgeOut, const GmPtrs& p, const Tiling& data)
{
    switch (data.kind)
    {
        case 1U:
            mesh_mp_aiv::k_mesh_micro_e1_leaf(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut,
                                              data.n, data.dn, data.residual);
            break;
        case 2U:
            mesh_mp_aiv::k_mesh_micro_aiv(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut,
                                          data.n, data.e, data.dn, data.de, data.residual);
            break;
        case 3U:
            ls82_d16_micro(p.node, p.ei, p.ea, p.we, p.be, p.wn, p.bn, p.no, p.eo, data.n, data.e, data.residual);
            break;
        case 4U:
            mesh_mp_aiv::k_mesh_d16_vcg_0bar(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut,
                                             data.n, data.e, data.residual);
            break;
        case 5U:
            RunVecOnlyLs82<0>(p, data);
            break;
        case 6U:
            RunVecOnlyLs82<1>(p, data);
            break;
        default:
            ls82_d16_cube(p.node, p.ei, p.ea, p.we, p.be, p.wn, p.bn, p.no, p.eo, p.ws,
                          static_cast<int64_t>(data.n), static_cast<int64_t>(data.e), data.act, data.residual);
            break;
    }
}

template <typename Tiling>
__aicore__ inline void RunMid(GM_ADDR node, GM_ADDR edgeIndex, GM_ADDR edgeAttr,
                              GM_ADDR we, GM_ADDR be, GM_ADDR wn, GM_ADDR bn,
                              GM_ADDR nodeOut, GM_ADDR edgeOut, const GmPtrs& p, const Tiling& data)
{
    switch (data.kind)
    {
        case 8U:
            if (data.act == 0)
            {
                mesh_mp_aiv::k_mesh_lownode_d32_cube<0>(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut,
                                                        data.n, data.e, data.residual);
            }
            else
            {
                mesh_mp_aiv::k_mesh_lownode_d32_cube<1>(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut,
                                                        data.n, data.e, data.residual);
            }
            break;
        case 9U:
            ls82_d32_local(p.node, p.ei, p.ea, p.we, p.be, p.wn, p.bn, p.no, p.eo, p.ws,
                           data.n, data.e, data.act, data.residual);
            break;
        case 10U:
            RunVecOnlyLs82<2>(p, data);
            break;
        default:
            ls82_d64_direct(p.node, p.ei, p.ea, p.we, p.be, p.wn, p.bn, p.no, p.eo,
                            data.n, data.e, data.act, data.residual);
            break;
    }
}

template <typename Tiling>
__aicore__ inline void RunLarge(GM_ADDR node, GM_ADDR edgeIndex, GM_ADDR edgeAttr,
                                GM_ADDR we, GM_ADDR be, GM_ADDR wn, GM_ADDR bn,
                                GM_ADDR nodeOut, GM_ADDR edgeOut, const GmPtrs& p, const Tiling& data)
{
    switch (data.kind)
    {
        case 12U:
            ls82_d64_dstlocal(p.node, p.ei, p.ea, p.we, p.be, p.wn, p.bn, p.no, p.eo, p.ws,
                              static_cast<int64_t>(data.n), static_cast<int64_t>(data.e), data.act, data.residual);
            break;
        case 13U:
            ls82_d64_stream(p.node, p.ei, p.ea, p.we, p.be, p.wn, p.bn, p.no, p.eo, p.ws,
                            static_cast<int64_t>(data.n), static_cast<int64_t>(data.e), data.act, data.residual);
            break;
        case 14U:
            if (data.act == 0)
            {
                mesh_mp_aiv::k_mesh_mix_aiv1bar_gen64<0>(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut,
                                                         data.n, data.e, data.dn, data.de, data.residual);
            }
            else
            {
                mesh_mp_aiv::k_mesh_mix_aiv1bar_gen64<1>(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut,
                                                         data.n, data.e, data.dn, data.de, data.residual);
            }
            break;
        default:
            mesh_mp_aiv::k_mesh_general_aiv(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut,
                                            data.n, data.e, data.dn, data.de, data.act, data.residual);
            break;
    }
}

template <typename Tiling>
__aicore__ inline void Run(GM_ADDR node, GM_ADDR edgeIndex, GM_ADDR edgeAttr,
                           GM_ADDR we, GM_ADDR be, GM_ADDR wn, GM_ADDR bn,
                           GM_ADDR nodeOut, GM_ADDR edgeOut, GM_ADDR userWs,
                           const Tiling& data)
{
    const GmPtrs p{
        reinterpret_cast<__gm__ const float*>(node),
        reinterpret_cast<__gm__ const int32_t*>(edgeIndex),
        reinterpret_cast<__gm__ const float*>(edgeAttr),
        reinterpret_cast<__gm__ const float*>(we),
        reinterpret_cast<__gm__ const float*>(be),
        reinterpret_cast<__gm__ const float*>(wn),
        reinterpret_cast<__gm__ const float*>(bn),
        reinterpret_cast<__gm__ float*>(nodeOut),
        reinterpret_cast<__gm__ float*>(edgeOut),
        reinterpret_cast<__gm__ float*>(userWs)
    };
    if (data.kind >= 1U && data.kind <= 7U)
    {
        RunSmall(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut, p, data);
        return;
    }
    if (data.kind >= 8U && data.kind <= 11U)
    {
        RunMid(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut, p, data);
        return;
    }
    RunLarge(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut, p, data);
}
}  // namespace mesh_mp_dispatch

#ifndef MESH_EDGE_MESSAGE_PASSING_OPP
extern "C" __global__ __aicore__ void mesh_edge_message_passing_kernel(
    GM_ADDR node, GM_ADDR edgeIndex, GM_ADDR edgeAttr,
    GM_ADDR we, GM_ADDR be, GM_ADDR wn, GM_ADDR bn,
    GM_ADDR nodeOut, GM_ADDR edgeOut, GM_ADDR userWs, MeshEdgeMessagePassingTiling tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    mesh_mp_dispatch::Run(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut, userWs, tiling);
}
#endif
