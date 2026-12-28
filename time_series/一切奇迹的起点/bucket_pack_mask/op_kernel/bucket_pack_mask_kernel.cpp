/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "kunit_bp_types.h"
#include "kunit_bp_codec.h"
#include "kunit_bp_zero.h"
#include "kunit_bp_compact.h"
#include "kunit_bp_dual.h"
#include "kunit_bp_drop.h"
#include "kunit_bp_quad.h"
#include "kunit_bp_stream.h"
#include "kunit_bp_universal.h"
#include "kunit_bp_dispatch.h"

#ifndef QIJI_BP_OPP_KERNEL
#include "../op_host/bucket_pack_mask_tiling.h"

extern "C" __global__ __aicore__ void bucket_pack_mask_kernel(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, GM_ADDR tilingBuf)
{
    __gm__ const qiji_bp_host::BpDispatchTiling* src =
        reinterpret_cast<__gm__ const qiji_bp_host::BpDispatchTiling*>(tilingBuf);
    qiji_bp_dev::BpLaunchCfg cfg = {};
    cfg.routeId = src->routeId;
    cfg.esz = src->esz;
    cfg.pad32 = src->pad32;
    cfg.lim = src->lim;
    cfg.rows = src->rows;
    cfg.cols = src->cols;
    cfg.batch = src->batch;
    cfg.ng = src->ng;
    cfg.cap = src->cap;
    cfg.workers = src->workers;
    cfg.sw = src->sw;
    cfg.lp = src->lp;
    cfg.gw = src->gw;
    cfg.ew = src->ew;
    cfg.tbl.count = src->boundCount;
    int64_t k = 0;
    while (k < cfg.tbl.count && k < qiji_bp_dev::kBpMaxBuckets) {
        cfg.tbl.upper[k] = src->bounds[k];
        ++k;
    }
    qiji_bp_dev::DispatchBucketPackMask(seqs, offsets, packed, mask, inverse, caps, cfg);
}
#endif
