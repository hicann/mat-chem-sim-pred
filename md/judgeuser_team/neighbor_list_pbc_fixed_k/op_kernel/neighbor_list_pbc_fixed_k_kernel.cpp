/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef NL_OPP_BUILD
#define NL_KERNEL_SIDE
#include "../op_host/nl_common_types.h"
// NeighborListPbcFixedK - Physical-regime dispatcher
#include "common_utils.h"
#include "regime_tiny.h"
#include "regime_direct.h"
#include "regime_fallback.h"
#include "regime_cell_large.h"

extern "C" void run_kernel(
    GM_ADDR pos, const TensorGroupInfo& info_pos, GM_ADDR box, const TensorGroupInfo& info_box,
    GM_ADDR idx, const TensorGroupInfo& info_idx, GM_ADDR dist, const TensorGroupInfo& info_dist,
    GM_ADDR num, const TensorGroupInfo& info_num, int64_t availableCoreNum, aclrtStream stream,
    float r_cut, int64_t K)
{
    (void)info_box;
    (void)info_idx;
    (void)info_dist;
    (void)info_num;
    if (info_pos.numTensors <= 0 || info_pos.tensors == nullptr || info_pos.tensors[0].numDims < 2) {
        return;
    }
    const int64_t B64 = info_pos.tensors[0].shape[0];
    const int64_t N64 = info_pos.tensors[0].shape[1];
    if (B64 <= 0 || N64 <= 0 || K <= 0) {
        return;
    }

    const int64_t maxAiv = NsNeighborListPbc::ResolveMaxAiv(availableCoreNum);

    if ((N64 <= 1LL || !(r_cut > 0.0f)) && N64 <= 64LL && (N64 * K) <= 4096LL) {
        NsNeighborListPbc::LaunchTinyEmptyKernel(idx, dist, num, B64, N64, K, maxAiv, stream);
    } else if (N64 <= 16LL && K <= 128LL) {
        NsNeighborListPbc::LaunchMicroKernel(pos, box, idx, dist, num, B64, N64, K, r_cut, maxAiv, stream);
    } else if (N64 <= 128LL && K <= 128LL) {
        NsNeighborListPbc::LaunchDirectKernel(pos, box, idx, dist, num, B64, N64, K, r_cut, maxAiv, stream);
    } else {
        NsNeighborListPbc::LaunchCellLargeKernel(pos, box, idx, dist, num, B64, N64, K, r_cut, maxAiv, stream);
    }
}
#else
#include "common_utils.h"
#include "regime_fallback.h"
#endif  // NL_OPP_BUILD
