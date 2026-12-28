/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "kunit_ec_fallback.h"
#include "kunit_ec_tiny.h"
#include "kunit_ec_kp1.h"
#include "kunit_ec_unique.h"
#include "kunit_ec_local5.h"
#include "kunit_ec_mirrorzg.h"

namespace ec_coal_dev {

#ifndef __DAV_C220_CUBE__

__aicore__ inline void EcDispatchUniqueAndNoAttr(const EcKernelArgs& args)
{
    bool large = (args.largeNodes != 0);
    if (args.routeId == kEcRtUniqD8) {
        if (large) { EcUniqD8Exec<512, true>(args); } else { EcUniqD8Exec<512, false>(args); }
        return;
    }
    if (args.routeId == kEcRtUniqD4) {
        if (large) { EcUniqD4Exec<512, true>(args); } else { EcUniqD4Exec<512, false>(args); }
        return;
    }
    if (args.padN <= 512) {
        if (large) { EcNoAttr4CoreExec<512, true>(args); } else { EcNoAttr4CoreExec<512, false>(args); }
    } else if (args.padN <= 1024) {
        if (large) { EcNoAttr4CoreExec<1024, true>(args); } else { EcNoAttr4CoreExec<1024, false>(args); }
    } else {
        if (large) { EcNoAttr4CoreExec<2048, true>(args); } else { EcNoAttr4CoreExec<2048, false>(args); }
    }
}

__aicore__ inline void EcDispatchLocalAndNomir(const EcKernelArgs& args, bool large)
{
    if (args.routeId == kEcRtLocPairs) {
        if (large) { EcLocalAllPairs5CoreExec<512, true>(args); } else { EcLocalAllPairs5CoreExec<512, false>(args); }
        return;
    }
    if (args.routeId == kEcRtLocGen) {
        if (large) { EcLocalGeneral5CoreExec<512, true>(args); } else { EcLocalGeneral5CoreExec<512, false>(args); }
        return;
    }
    if (args.routeId == kEcRtNomir) {
        if (args.fixedD == 256 && !large) { EcNomirV2Exec<512, 2, 256, false>(args); }
        else if (!large) { EcNomirV2Exec<512, 2, 0, false>(args); }
        else { EcNomirV2Exec<512, 2, 0, true>(args); }
        return;
    }
    if (args.fixedD == 256 && !large) { EcSpecRGeneralExec<512, 2, 256, false>(args); }
    else if (!large) { EcSpecRGeneralExec<512, 2, 0, false>(args); }
    else { EcSpecRGeneralExec<512, 2, 0, true>(args); }
}

__aicore__ inline void EcDispatchMidAndWide(const EcKernelArgs& args)
{
    bool large = (args.largeNodes != 0);
    if (args.routeId <= kEcRtSpecR) {
        EcDispatchLocalAndNomir(args, large);
        return;
    }
    if (args.routeId == kEcRtMirrorZg) {
        if (args.fixedD == 32 && large) { EcMirrorZgExec<2048, 4, 32, true>(args); }
        else if (!large) { EcMirrorZgExec<2048, 4, 0, false>(args); }
        else { EcMirrorZgExec<2048, 4, 0, true>(args); }
        return;
    }
    if (args.padN <= 512) {
        if (large) { EcGen20CoreExec<512, true>(args); } else { EcGen20CoreExec<512, false>(args); }
    } else if (args.padN <= 1024) {
        if (large) { EcGen20CoreExec<1024, true>(args); } else { EcGen20CoreExec<1024, false>(args); }
    } else {
        if (large) { EcGen20CoreExec<2048, true>(args); } else { EcGen20CoreExec<2048, false>(args); }
    }
}

#endif

__aicore__ inline void EcDispatchAll(const EcKernelArgs& args)
{
    if (args.numEdges <= 0 || args.numUnique < 0) {
        return;
    }
#ifndef __DAV_C220_CUBE__
    if (args.routeId == kEcRtTinyFixed || args.routeId == kEcRtTinyRaw) {
        EcTinyRawExec(args);
        return;
    }
    if (args.routeId == kEcRtKp1Fast) {
        EcKp1Fast2CoreExec(args);
        return;
    }
    if (args.routeId == kEcRtKp1Gen) {
        EcKp1Gen2CoreExec(args);
        return;
    }
    if (args.routeId == kEcRtUniqD8 || args.routeId == kEcRtUniqD4 || args.routeId == kEcRtNoAttr) {
        EcDispatchUniqueAndNoAttr(args);
        return;
    }
    if (args.routeId >= kEcRtLocPairs && args.routeId <= kEcRtGen20) {
        EcDispatchMidAndWide(args);
        return;
    }
#endif
    EcFallbackExec(args);
}

}

#ifndef EC_OPP_ENTRY
#include "../op_host/edge_index_coalesce_tiling.h"

extern "C" __global__ __aicore__ void edge_index_coalesce_kernel(
    GM_ADDR src, GM_ADDR dst, GM_ADDR attr,
    GM_ADDR outSrc, GM_ADDR outDst, GM_ADDR outAttr, GM_ADDR inverse,
    GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    const auto* cfg = reinterpret_cast<__gm__ const EdgeCoalesceTiling*>(tiling);
    ec_coal_dev::EcKernelArgs args{};
    args.src = reinterpret_cast<__gm__ const int32_t*>(src);
    args.dst = reinterpret_cast<__gm__ const int32_t*>(dst);
    args.attr = reinterpret_cast<__gm__ const float*>(attr);
    args.outSrc = reinterpret_cast<__gm__ int32_t*>(outSrc);
    args.outDst = reinterpret_cast<__gm__ int32_t*>(outDst);
    args.outAttr = reinterpret_cast<__gm__ float*>(outAttr);
    args.inverse = reinterpret_cast<__gm__ int32_t*>(inverse);
    args.numEdges = cfg->numEdges;
    args.numUnique = cfg->numUnique;
    args.attrDim = cfg->attrDim;
    args.numNodes = cfg->numNodes;
    args.hasAttr = cfg->hasAttr;
    args.routeId = cfg->routeId;
    args.padN = cfg->padN;
    args.fixedD = cfg->fixedD;
    args.largeNodes = cfg->largeNodes;
    args.blocks = cfg->blockDim;
    ec_coal_dev::EcDispatchAll(args);
}
#endif
