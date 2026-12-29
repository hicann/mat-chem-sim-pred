/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define MESH_EDGE_MESSAGE_PASSING_OPP
#include "mesh_edge_message_passing_kernel.h"

extern "C" __global__ __aicore__ void mesh_edge_message_passing(GM_ADDR node, GM_ADDR edgeIndex, GM_ADDR edgeAttr,
                                                                GM_ADDR we, GM_ADDR be, GM_ADDR wn, GM_ADDR bn,
                                                                GM_ADDR nodeOut, GM_ADDR edgeOut, GM_ADDR workspace,
                                                                GM_ADDR tiling)
{
    GM_ADDR userWs = AscendC::GetUserWorkspace(workspace);
    memp_impl::ExecuteMeshEdgeMessagePassing(node, edgeIndex, edgeAttr, we, be, wn, bn, nodeOut, edgeOut, userWs,
                                             tiling);
}
