/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "mesh_edge_message_passing_impl.h"

namespace {

template <bool N2D32>
static __aicore__ __attribute__((always_inline)) inline void MempDispatchSmallNMix(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, GM_ADDR ws, MeshArgs args)
{
    GM_ADDR wsRing = ws + (static_cast<uint64_t>(args.csrOff512) << 9);
    GM_ADDR wsStatus = ws + (static_cast<uint64_t>(args.aggOff512) << 9);
#if defined(__DAV_C220_CUBE__)
    (void)node; (void)ei; (void)be; (void)wn; (void)bn; (void)no; (void)eo; (void)wsStatus;
    mesh_v7::RunSmallNMixAic(ea, we, wsRing, args);
#else
    (void)ea;
    if constexpr (N2D32) {
        mesh_v7::RunSmallNMixN2D32Aiv(node, ei, we, be, wn, bn, no, eo, ws, wsRing, wsStatus, args);
    } else {
        mesh_v7::RunSmallNMixAiv(node, ei, we, be, wn, bn, no, eo, ws, wsRing, wsStatus, args);
    }
#endif
}

}  // namespace

extern "C" __global__ __aicore__ void mesh_small_n_mix_n2d32_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, GM_ADDR ws, MeshArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    MempDispatchSmallNMix<true>(node, ei, ea, we, be, wn, bn, no, eo, ws, args);
}

extern "C" __global__ __aicore__ void mesh_small_n_mix_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, GM_ADDR ws, MeshArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    MempDispatchSmallNMix<false>(node, ei, ea, we, be, wn, bn, no, eo, ws, args);
}

extern "C" __global__ __aicore__ void mesh_cube_l2ring_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, GM_ADDR ws, MeshArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR pSrcGm = ws;
    GM_ADDR pDstGm = ws + (static_cast<uint64_t>(args.pDstOff512) << 9);
    GM_ADDR aggGm = ws + (static_cast<uint64_t>(args.aggOff512) << 9);
    GM_ADDR wsRingGm = ws + (static_cast<uint64_t>(args.csrOff512) << 9);
    GM_ADDR wsFlagGm = ws + (static_cast<uint64_t>(args.csrBlkNodes) << 9);
#if defined(__DAV_C220_CUBE__)
    (void)ei; (void)be; (void)bn; (void)eo; (void)wsFlagGm;
    mesh_v7::RunL2RingCubeAic(node, ea, we, wn, no, pSrcGm, pDstGm, aggGm, wsRingGm, args);
#else
    mesh_v7::RunL2RingCubeAiv(
        node, ei, ea, we, be, wn, bn, no, eo, pSrcGm, pDstGm, aggGm, wsRingGm, wsFlagGm, args);
#endif
}

extern "C" __global__ __aicore__ void mesh_mix_cube_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, GM_ADDR ws, MeshArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR pSrcGm = ((args.modeFlags & 2) != 0) ? no : ws;
    GM_ADDR pDstGm = ws + (static_cast<uint64_t>(args.pDstOff512) << 9);
    GM_ADDR aggGm = ws + (static_cast<uint64_t>(args.aggOff512) << 9);
    GM_ADDR csrWs = (args.E > 0 && ws != nullptr) ? (ws + (static_cast<uint64_t>(args.csrOff512) << 9)) : nullptr;
#if defined(__DAV_C220_CUBE__)
    (void)ei; (void)be; (void)bn; (void)csrWs;
    mesh_v7::RunMixCubeAic(node, ea, we, wn, no, eo, pSrcGm, pDstGm, aggGm, args);
#else
    mesh_v7::RunMixCubeAiv(node, ei, ea, we, be, wn, bn, no, eo, pSrcGm, pDstGm, aggGm, csrWs, args);
#endif
}
