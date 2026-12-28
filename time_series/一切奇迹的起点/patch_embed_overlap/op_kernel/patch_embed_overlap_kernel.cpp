/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_PE_KERNEL_H
#define QIJI_PE_KERNEL_H

#include "kunit_pe_common.h"
#include "kunit_pe_mask.h"
#include "kunit_pe_sync.h"
#include "kunit_pe_copy.h"
#include "kunit_pe_gather.h"
#include "kunit_pe_ring.h"
#include "kunit_pe_bal2w.h"
#include "kunit_pe_phase.h"
#include "kunit_pe_fallback.h"

namespace qiji_pe_dev {

__aicore__ __attribute__((always_inline)) inline void DispatchPatchEmbedFast(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask, uint32_t routeId, uint64_t cfg)
{
#ifdef __DAV_C220_VEC__
    if (routeId == kPeRouteCopyTiny) {
        PeRunCopyTiny(x, z, padMask, cfg);
    } else if (routeId == kPeRoutePadTiny) {
        PeRunPadTiny(x, z, padMask, cfg);
    } else if (routeId == kPeRouteGatherMicro) {
        PeRunGatherMicro(x, z, padMask, cfg);
    } else if (routeId == kPeRouteGatherSmall) {
        PeRunGatherSmall(x, z, padMask, cfg);
    } else if (routeId == kPeRouteCopyQuad4) {
        PeRunCopyQuad4(x, z, padMask, cfg);
    }
#else
    (void)x;
    (void)z;
    (void)padMask;
    (void)routeId;
    (void)cfg;
#endif
}

__aicore__ __attribute__((always_inline)) inline void DispatchPatchEmbedOverlap(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask,
    uint32_t routeId, int64_t rows, uint64_t geom, uint64_t cfg,
    uint64_t bmLo, uint64_t bmHi, uint64_t pLd, uint64_t pCtrl, uint64_t sched)
{
#ifdef __DAV_C220_VEC__
    if (routeId <= kPeRouteCopyQuad4) {
        DispatchPatchEmbedFast(x, z, padMask, routeId, cfg);
    } else if (routeId == kPeRouteRingCyc) {
        PeRunRingCyc(x, z, padMask, geom, cfg, rows);
    } else if (routeId == kPeRouteBal2w) {
        PeRunBal2w(x, z, padMask, geom, sched, cfg);
    } else if (routeId == kPeRoutePhaseVred) {
        PeRunPhaseVred(x, z, padMask, geom, cfg, bmLo, bmHi);
    } else {
        PeRunFallback(x, z, padMask, static_cast<int64_t>(bmLo), pLd, pCtrl, sched);
    }
#else
    (void)x;
    (void)z;
    (void)padMask;
    (void)routeId;
    (void)rows;
    (void)geom;
    (void)cfg;
    (void)bmLo;
    (void)bmHi;
    (void)pLd;
    (void)pCtrl;
    (void)sched;
#endif
}

}

#ifndef QIJI_PE_OPP_KERNEL

#include "../op_host/patch_embed_overlap_tiling.h"

extern "C" __global__ __aicore__ void patch_embed_overlap_kernel(
    GM_ADDR x, GM_ADDR z, GM_ADDR padMask, GM_ADDR tilingGm)
{
#ifdef __DAV_C220_VEC__
    __gm__ const qiji_pe_host::PeDispatchTiling *t =
        reinterpret_cast<__gm__ const qiji_pe_host::PeDispatchTiling *>(tilingGm);
    qiji_pe_dev::DispatchPatchEmbedOverlap(
        x, z, padMask,
        t->routeId, t->rows, t->geom, t->cfg,
        t->bmLo, t->bmHi, t->pLd, t->pCtrl, t->sched);
#else
    (void)x;
    (void)z;
    (void)padMask;
    (void)tilingGm;
#endif
}

#endif

#endif
