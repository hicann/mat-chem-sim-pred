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

extern "C" __global__ __aicore__ void mesh_tiny_scalar_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, TinyArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    mesh_v7::RunTinyScalar(node, ei, ea, we, be, wn, bn, no, eo, args);
#else
    (void)node; (void)ei; (void)ea; (void)we; (void)be;
    (void)wn; (void)bn; (void)no; (void)eo; (void)args;
#endif
}

extern "C" __global__ __aicore__ void mesh_tiny16_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, SmallArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    mesh_v7::RunTiny16SingleCore(node, ei, ea, we, be, wn, bn, no, eo, args);
#else
    (void)node; (void)ei; (void)ea; (void)we; (void)be;
    (void)wn; (void)bn; (void)no; (void)eo; (void)args;
#endif
}

extern "C" __global__ __aicore__ void mesh_small16_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, SmallArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    mesh_v7::RunSmall16MultiCore(node, ei, ea, we, be, wn, bn, no, eo, args);
#else
    (void)node; (void)ei; (void)ea; (void)we; (void)be;
    (void)wn; (void)bn; (void)no; (void)eo; (void)args;
#endif
}

extern "C" __global__ __aicore__ void mesh_small32_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, SmallArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    mesh_v7::RunSmall32MultiCore(node, ei, ea, we, be, wn, bn, no, eo, args);
#else
    (void)node; (void)ei; (void)ea; (void)we; (void)be;
    (void)wn; (void)bn; (void)no; (void)eo; (void)args;
#endif
}

extern "C" __global__ __aicore__ void mesh_dest_vec_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, DestArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    mesh_v7::RunDestVec(node, ei, ea, we, be, wn, bn, no, eo, args);
#else
    (void)node; (void)ei; (void)ea; (void)we; (void)be;
    (void)wn; (void)bn; (void)no; (void)eo; (void)args;
#endif
}

extern "C" __global__ __aicore__ void mesh_small_n_vec_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, GM_ADDR wsPart, MeshArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    mesh_v7::RunSmallNVec(node, ei, ea, we, be, wn, bn, no, eo, wsPart, args);
#else
    (void)node; (void)ei; (void)ea; (void)we; (void)be;
    (void)wn; (void)bn; (void)no; (void)eo; (void)wsPart; (void)args;
#endif
}

extern "C" __global__ __aicore__ void mesh_small_n_vec16_kernel(
    GM_ADDR node, GM_ADDR ei, GM_ADDR ea, GM_ADDR we, GM_ADDR be,
    GM_ADDR wn, GM_ADDR bn, GM_ADDR no, GM_ADDR eo, GM_ADDR wsPart, MeshArgs args)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if !defined(__DAV_C220_CUBE__)
    mesh_v7::RunSmallNVec16(node, ei, ea, we, be, wn, bn, no, eo, wsPart, args);
#else
    (void)node; (void)ei; (void)ea; (void)we; (void)be;
    (void)wn; (void)bn; (void)no; (void)eo; (void)wsPart; (void)args;
#endif
}
