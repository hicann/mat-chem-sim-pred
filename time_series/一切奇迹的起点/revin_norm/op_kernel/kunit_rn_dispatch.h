/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef QIJI_RN_DISPATCH_H
#define QIJI_RN_DISPATCH_H

#include "kunit_rn_len1.h"
#include "kunit_rn_tiny_s23.h"
#include "kunit_rn_small_c2.h"
#include "kunit_rn_small_pack.h"
#include "kunit_rn_short_l3c2.h"
#include "kunit_rn_batch_c4.h"
#include "kunit_rn_c1_rows512.h"
#include "kunit_rn_long_c64.h"
#include "kunit_rn_general.h"

namespace qiji_rn_dev {

#ifdef __DAV_C220_VEC__
__aicore__ inline void RnDispatchVec(
    GM_ADDR xGm, GM_ADDR gammaGm, GM_ADDR betaGm,
    GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm,
    uint32_t routeId, uint32_t batchVal, uint32_t seqLen, uint32_t chVal,
    uint32_t affineFlag, float epsVal, uint64_t packLo)
{
    switch (routeId) {
        case RN_ROUTE_LEN1:
            RnRunLen1(xGm, betaGm, yGm, meanGm, stdGm, batchVal, chVal, affineFlag);
            break;
        case RN_ROUTE_TINY_S23:
            RnRunTinyS23(xGm, yGm, meanGm, stdGm, packLo, epsVal);
            break;
        case RN_ROUTE_SMALL_C2:
            RnRunSmallC2(xGm, yGm, meanGm, stdGm, packLo, epsVal);
            break;
        case RN_ROUTE_SMALL_PACK:
            RnRunSmallPack(xGm, gammaGm, betaGm, yGm, meanGm, stdGm, packLo, epsVal);
            break;
        case RN_ROUTE_SHORT_L3C2:
            RnRunShortL3C2(xGm, yGm, meanGm, stdGm, packLo, epsVal);
            break;
        case RN_ROUTE_BATCH_C4_FUSED:
            RnRunBatchC4Fused(xGm, gammaGm, betaGm, yGm, meanGm, stdGm, packLo, epsVal);
            break;
        case RN_ROUTE_C1_ROWS512:
            RnRunC1Rows512(xGm, gammaGm, betaGm, yGm, meanGm, stdGm, packLo, epsVal);
            break;
        case RN_ROUTE_LONGL_C64:
            RnRunLongLC64(xGm, gammaGm, betaGm, yGm, meanGm, stdGm, packLo, epsVal);
            break;
        default:
            RnRunGeneral(xGm, gammaGm, betaGm, yGm, meanGm, stdGm, batchVal, seqLen, chVal, affineFlag, epsVal);
            break;
    }
}
#endif

__aicore__ inline void DispatchRevinNorm(
    GM_ADDR xGm, GM_ADDR gammaGm, GM_ADDR betaGm,
    GM_ADDR yGm, GM_ADDR meanGm, GM_ADDR stdGm,
    uint32_t routeId, uint32_t batchVal, uint32_t seqLen, uint32_t chVal,
    uint32_t affineFlag, float epsVal, uint64_t packLo, uint64_t packHi)
{
    (void)packHi;
#ifdef __DAV_C220_VEC__
    RnDispatchVec(
        xGm, gammaGm, betaGm, yGm, meanGm, stdGm,
        routeId, batchVal, seqLen, chVal, affineFlag, epsVal, packLo);
#else
    (void)xGm;
    (void)gammaGm;
    (void)betaGm;
    (void)yGm;
    (void)meanGm;
    (void)stdGm;
    (void)routeId;
    (void)batchVal;
    (void)seqLen;
    (void)chVal;
    (void)affineFlag;
    (void)epsVal;
    (void)packLo;
#endif
}

}

#endif
