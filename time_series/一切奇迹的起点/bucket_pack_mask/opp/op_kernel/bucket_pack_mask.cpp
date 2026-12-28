/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#define QIJI_BP_OPP_KERNEL
#include "bucket_pack_mask_kernel.h"

extern "C" __global__ __aicore__ void bucket_pack_mask(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    GET_TILING_DATA(t, tiling);
    qiji_bp_dev::BpLaunchCfg cfg = {};
    cfg.routeId = t.routeId;
    cfg.esz = t.esz;
    cfg.pad32 = t.pad32;
    cfg.lim = t.lim;
    cfg.rows = t.rows;
    cfg.cols = t.cols;
    cfg.batch = t.batch;
    cfg.ng = t.ng;
    cfg.cap = t.cap;
    cfg.workers = t.workers;
    cfg.sw = t.sw;
    cfg.lp = t.lp;
    cfg.gw = t.gw;
    cfg.ew = t.ew;
    cfg.tbl.count = t.boundCount;
    for (int64_t idx = 0; idx < cfg.tbl.count && idx < qiji_bp_dev::kBpMaxBuckets; ++idx) {
        cfg.tbl.upper[idx] = t.bounds[idx];
    }
    qiji_bp_dev::DispatchBucketPackMask(seqs, offsets, packed, mask, inverse, caps, cfg);
}
