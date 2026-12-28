/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef QIJI_BP_KUNIT_DISPATCH_H
#define QIJI_BP_KUNIT_DISPATCH_H

#include "kunit_bp_zero.h"
#include "kunit_bp_compact.h"
#include "kunit_bp_dual.h"
#include "kunit_bp_drop.h"
#include "kunit_bp_quad.h"
#include "kunit_bp_stream.h"
#include "kunit_bp_universal.h"

namespace qiji_bp_dev {

__aicore__ __attribute__((always_inline)) inline void DispatchBucketPackMask(
    GM_ADDR seqs, GM_ADDR offsets, GM_ADDR packed, GM_ADDR mask,
    GM_ADDR inverse, GM_ADDR caps, const BpLaunchCfg& cfg)
{
    auto* sP = reinterpret_cast<__gm__ const uint8_t*>(seqs);
    auto* oP = reinterpret_cast<__gm__ const int32_t*>(offsets);
    auto* dP = reinterpret_cast<__gm__ uint8_t*>(packed);
    auto* mP = reinterpret_cast<__gm__ uint8_t*>(mask);
    auto* iP = reinterpret_cast<__gm__ int32_t*>(inverse);
    auto* cP = reinterpret_cast<__gm__ int32_t*>(caps);

    const BpRouteKind route = static_cast<BpRouteKind>(cfg.routeId);
    switch (route) {
    case BpRouteKind::kNone:
        break;
    case BpRouteKind::kZeroTiny:
        BpRunZeroTiny(iP, static_cast<uint32_t>(cfg.batch * 4));
        break;
    case BpRouteKind::kZeroWide:
        BpRunZeroWide(iP, cfg.batch, cfg.workers);
        break;
    case BpRouteKind::kIdentCompact:
        BpRunIdentCompact(sP, oP, dP, mP, iP, cP, cfg.sw, cfg.workers);
        break;
    case BpRouteKind::kStream52K:
        BpStreamRing52K::Run(sP, oP, dP, mP, iP, cP, cfg.sw, cfg.lp, cfg.workers);
        break;
    case BpRouteKind::kDropOneMix:
        BpDropLaneEngine::Run(sP, oP, dP, mP, iP, cP, cfg.sw, cfg.lim, cfg.workers);
        break;
    case BpRouteKind::kDualU32:
        BpDualLaneEngine<false>::Run(sP, oP, dP, mP, iP, cP, cfg.sw, cfg.lp, cfg.workers);
        break;
    case BpRouteKind::kDualF16:
        BpDualLaneEngine<true>::Run(sP, oP, dP, mP, iP, cP, cfg.sw, cfg.lp, cfg.workers);
        break;
    case BpRouteKind::kQuadU32:
        BpQuadEngine::Run(sP, oP, dP, mP, iP, cP, cfg.gw, cfg.ew, cfg.workers);
        break;
    default:
        BpUniversalPacker::Run(sP, oP, dP, mP, iP, cP, cfg);
        break;
    }
}

}

#endif
