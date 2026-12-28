/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sliding_window_gather_host.h"

#include <cstdint>
#include <limits>
#include "aclrtlaunch_sliding_window_gather_kernel.h"

namespace qiji_sw_host {

struct SwPlanCtx {
    int64_t lenN;
    int64_t dimC;
    int64_t win;
    int64_t stride;
    int64_t dilation;
    int64_t numWin;
    int64_t totRows;
    int64_t yBytes;
    int64_t iBytes;
    int32_t dtype;
    bool xAl;
    bool yAl;
    bool iAl;
};

static bool SwMulSafe(int64_t a, int64_t b, int64_t* out)
{
    return !__builtin_mul_overflow(a, b, out);
}

static bool SwComputeNumWin(
    int64_t lenN, int64_t win, int64_t stride, int64_t dilation, int64_t* numWin)
{
    if (lenN < 0 || win <= 0 || stride <= 0 || dilation <= 0) {
        return false;
    }
    int64_t spanM1 = 0;
    if (!SwMulSafe(win - 1, dilation, &spanM1)) {
        return false;
    }
    if (spanM1 > std::numeric_limits<int64_t>::max() - 1) {
        return false;
    }
    const int64_t span = spanM1 + 1;
    if (lenN < span) {
        *numWin = 0;
        return true;
    }
    if (stride == 0) {
        return false;
    }
    const int64_t delta = lenN - span;
    *numWin = delta / stride + 1;
    return true;
}

static void SwInitTilingBase(const SwPlanCtx& c, SwDispatchTiling* t)
{
    t->routeId = SW_ROUTE_NOOP;
    t->blockDim = 0;
    t->numWin = c.numWin;
    t->dimC = c.dimC;
    t->winSize = c.win;
    t->stride = c.stride;
    t->dilation = c.dilation;
    t->segE = 0;
    t->activeAiv = 0;
    t->qr = 0ULL;
    t->sc = 0ULL;
    t->ic = 0ULL;
    t->rcp = 0ULL;
}

static bool SwTryMixCpy(const SwPlanCtx& c, SwDispatchTiling* t)
{
    if (c.dilation >= 2 || c.stride != c.win || !c.xAl) {
        return false;
    }
    if (c.yBytes > 2048 || c.iBytes > 2048) {
        return false;
    }
    const uint64_t ym = (c.yAl && ((c.yBytes & 31LL) == 0)) ? (1ULL << 48) : 0ULL;
    const uint64_t im = (c.iAl && ((c.iBytes & 31LL) == 0)) ? (1ULL << 49) : 0ULL;
    const uint64_t np = static_cast<uint64_t>((c.totRows + 1) >> 1);
    t->routeId = SW_ROUTE_MIX_CPY;
    t->blockDim = 1;
    t->activeAiv = 2;
    t->sc = static_cast<uint64_t>(c.yBytes)
        | (static_cast<uint64_t>(c.iBytes) << 16) | (np << 32) | ym | im;
    return true;
}

static bool SwTryMixG2dW4(const SwPlanCtx& c, SwDispatchTiling* t)
{
    if (c.dimC != 2 || c.win != 4 || c.dilation >= 2) {
        return false;
    }
    if (c.numWin < 2 || c.numWin > 16 || !c.xAl || !c.yAl) {
        return false;
    }
    int64_t maxOff = 0;
    if (!SwMulSafe(15, c.stride, &maxOff) || maxOff > 2044) {
        return false;
    }
    const int64_t inB = ((c.numWin - 1) * c.stride + 4) * 8;
    const int64_t maxB = (maxOff + 4) * 8;
    if (((inB + 31) & ~31LL) > 16384 || maxB > 16384) {
        return false;
    }
    t->routeId = SW_ROUTE_MIX_G2D_W4;
    t->blockDim = 1;
    t->activeAiv = 2;
    t->sc = static_cast<uint64_t>((inB + 31) >> 5)
        | (static_cast<uint64_t>(c.numWin) << 16)
        | (static_cast<uint64_t>(c.iBytes) << 32)
        | (static_cast<uint64_t>(c.stride) << 48);
    return true;
}

static bool SwTryMixG1d(const SwPlanCtx& c, SwDispatchTiling* t)
{
    if (c.dimC >= 2 || c.totRows > 64 || !c.xAl) {
        return false;
    }
    int64_t sSpan = 0;
    int64_t dSpan = 0;
    if (!SwMulSafe(c.numWin - 1, c.stride, &sSpan) || !SwMulSafe(c.win - 1, c.dilation, &dSpan)) {
        return false;
    }
    if (sSpan > 8192 || dSpan > 8192) {
        return false;
    }
    const int64_t inB = (sSpan + dSpan + 1) * 4;
    if (((inB + 31) & ~31LL) > 32768) {
        return false;
    }
    t->routeId = SW_ROUTE_MIX_G1D;
    t->blockDim = 1;
    t->activeAiv = 2;
    t->sc = static_cast<uint64_t>((inB + 31) >> 5)
        | (static_cast<uint64_t>(c.iBytes) << 16)
        | (static_cast<uint64_t>(c.numWin) << 32)
        | (static_cast<uint64_t>(c.win) << 48);
    t->ic = static_cast<uint64_t>(static_cast<uint32_t>(c.stride))
        | (static_cast<uint64_t>(static_cast<uint32_t>(c.dilation)) << 32);
    return true;
}

static bool SwTryMixSp8(const SwPlanCtx& c, SwDispatchTiling* t)
{
    if (c.dilation >= 2 || c.dimC >= 2 || c.win != 8) {
        return false;
    }
    if (c.stride <= 8 || (c.stride & 7LL) != 0 || !c.xAl || !c.yAl || !c.iAl) {
        return false;
    }
    if (c.numWin < 2 || c.numWin > 64 || c.stride > 0xFFFFFFLL) {
        return false;
    }
    const int64_t bstep = c.stride >> 3;
    int64_t inSpan = 0;
    if (!SwMulSafe(c.numWin - 1, bstep, &inSpan)) {
        return false;
    }
    const int64_t inBk = inSpan + 1;
    if (inBk > 512 || (bstep << 3) > 255) {
        return false;
    }
    t->routeId = SW_ROUTE_MIX_SP8;
    t->blockDim = 1;
    t->activeAiv = 2;
    t->sc = static_cast<uint64_t>(c.numWin)
        | (static_cast<uint64_t>(inBk) << 16)
        | (static_cast<uint64_t>(bstep) << 32)
        | (static_cast<uint64_t>(c.stride) << 40);
    return true;
}

static bool SwTryContig2Stg(const SwPlanCtx& c, int64_t dieAiv, SwDispatchTiling* t)
{
    if (c.stride != c.win || c.dimC >= 2 || c.totRows < 8192 || (c.totRows & 127LL) != 0) {
        return false;
    }
    const int64_t u128 = c.totRows >> 7;
    const int64_t actAiv = (u128 < dieAiv) ? u128 : dieAiv;
    if (actAiv <= 0) {
        return false;
    }
    const int64_t qu = u128 / actAiv;
    const int64_t ru = u128 % actAiv;
    if (qu > 0xFFFFFFFFLL || ru > 0xFFFFFFFFLL) {
        return false;
    }
    t->routeId = SW_ROUTE_CONTIG_2STG;
    t->activeAiv = actAiv;
    t->blockDim = static_cast<int32_t>((actAiv + 1) >> 1);
    t->qr = static_cast<uint64_t>(qu) | (static_cast<uint64_t>(ru) << 32);
    return true;
}

static bool SwTryHov32k3s(
    const SwPlanCtx& c, int64_t segB, int64_t dieAic, SwDispatchTiling* t)
{
    if (c.yBytes < 1048576 || (c.win & 63LL) != 0 || c.win > 4096) {
        return false;
    }
    if (segB != 32768 || c.numWin < 2) {
        return false;
    }
    const int64_t nSeg = c.numWin + 1;
    const int64_t needC = (nSeg + 1) >> 1;
    const int64_t actAic = (needC < dieAic) ? needC : dieAic;
    const int64_t actAiv = actAic << 1;
    if (actAic < 1 || actAiv > 256 || actAiv == 0) {
        return false;
    }
    const int64_t qSeg = nSeg / actAiv;
    const int64_t rSeg = nSeg % actAiv;
    const int64_t nLit = (rSeg == 0) ? actAiv : (actAiv - rSeg);
    if (nLit <= 0) {
        return false;
    }
    const int64_t iq = c.numWin / nLit;
    const int64_t ir = c.numWin % nLit;
    if (qSeg > 0xFFFFFFFFLL || iq > 0xFFFFFFFFLL || ir > 0xFFFFFFFFLL) {
        return false;
    }
    t->routeId = SW_ROUTE_HOV32K_3S;
    t->activeAiv = actAiv;
    t->blockDim = static_cast<int32_t>(actAic);
    t->sc = static_cast<uint64_t>(qSeg)
        | (static_cast<uint64_t>(nLit) << 32) | (static_cast<uint64_t>(c.win) << 48);
    t->ic = static_cast<uint64_t>(iq) | (static_cast<uint64_t>(ir) << 32);
    const uint64_t uAiv = static_cast<uint64_t>(actAiv);
    t->rcp = (rSeg == 0) ? 0ULL : ((0x100000000ULL + uAiv - 1ULL) / uAiv);
    return true;
}

static bool SwTryMed64FourCore(
    const SwPlanCtx& c, int64_t segE, int64_t segB, int64_t dieAic, SwDispatchTiling* t)
{
    if (c.yBytes > 524288 || c.win != 64 || c.numWin < 2 || c.numWin > 2048) {
        return false;
    }
    int64_t actAiv = c.yBytes / 24576;
    if (actAiv < 1) {
        actAiv = 1;
    }
    if (actAiv > dieAic) {
        actAiv = dieAic;
    }
    if (actAiv > c.numWin) {
        actAiv = c.numWin;
    }
    if (actAiv <= 0) {
        return false;
    }
    const int64_t perC = (c.numWin + actAiv - 1) / actAiv;
    const int64_t wBlk = (segE << 1) >> 3;
    int64_t ubNeed = 0;
    if (!SwMulSafe(perC + 1, segB, &ubNeed)) {
        return false;
    }
    if (wBlk > 65535 || ubNeed > 98304 || perC * 256 > 65536) {
        return false;
    }
    t->routeId = SW_ROUTE_MED64_4C;
    t->segE = segE;
    t->activeAiv = actAiv;
    t->blockDim = static_cast<int32_t>((actAiv + 1) >> 1);
    return true;
}

static bool SwTryOv4xDbuf8(const SwPlanCtx& c, int64_t dieAic, SwDispatchTiling* t)
{
    if (c.dimC >= 2 || c.stride != 256 || c.win != 1024) {
        return false;
    }
    if (c.yBytes < 262144 || c.numWin < 2 || c.numWin > 4194304) {
        return false;
    }
    const int64_t needC = (c.numWin + 1) >> 1;
    const int64_t actAic = (needC < dieAic) ? needC : dieAic;
    if (actAic < 1 || actAic > 128) {
        return false;
    }
    t->routeId = SW_ROUTE_OV4X_DBUF8;
    t->activeAiv = actAic << 1;
    t->blockDim = static_cast<int32_t>(actAic);
    return true;
}

static bool SwTryHalfOverlap(
    const SwPlanCtx& c, int64_t dieAic, SwDispatchTiling* t)
{
    int64_t twiceStride = 0;
    int64_t segE = 0;
    int64_t segB = 0;
    if (!SwMulSafe(2, c.stride, &twiceStride) || c.win != twiceStride || (c.win & 7LL) != 0) {
        return false;
    }
    if (!SwMulSafe(c.stride, c.dimC, &segE) || !SwMulSafe(segE, 4, &segB)) {
        return false;
    }
    if ((segB & 31LL) != 0) {
        return false;
    }
    if (SwTryHov32k3s(c, segB, dieAic, t)) {
        return true;
    }
    return SwTryMed64FourCore(c, segE, segB, dieAic, t);
}

static bool SwTryFastMultiCore(
    const SwPlanCtx& c, int64_t dieAiv, int64_t dieAic, SwDispatchTiling* t)
{
    if (c.dtype == SW_DTYPE_FP16 || !c.xAl || !c.yAl || !c.iAl) {
        return false;
    }
    if (c.dilation >= 2 || dieAiv < 2 || dieAic < 1) {
        return false;
    }
    if (SwTryContig2Stg(c, dieAiv, t) || SwTryHalfOverlap(c, dieAic, t)) {
        return true;
    }
    return SwTryOv4xDbuf8(c, dieAic, t);
}

static bool SwBuildPlanCtx(
    int64_t lenN, int64_t dimC, int64_t win, int64_t stride, int64_t dilation,
    int32_t dtype, bool xAl, bool yAl, bool iAl, SwPlanCtx* ctx)
{
    if (dimC <= 0 || (dtype != SW_DTYPE_FP32 && dtype != SW_DTYPE_FP16)) {
        return false;
    }
    int64_t numWin = 0;
    if (!SwComputeNumWin(lenN, win, stride, dilation, &numWin)) {
        return false;
    }
    int64_t xElems = 0;
    int64_t totRows = 0;
    int64_t outElems = 0;
    int64_t yBytes = 0;
    int64_t iBytes = 0;
    const int64_t elemBytes = (dtype == SW_DTYPE_FP16) ? 2 : 4;
    if (!SwMulSafe(lenN, dimC, &xElems) || !SwMulSafe(numWin, win, &totRows)) {
        return false;
    }
    if (!SwMulSafe(totRows, dimC, &outElems) || !SwMulSafe(outElems, elemBytes, &yBytes)) {
        return false;
    }
    if (!SwMulSafe(totRows, 4, &iBytes)) {
        return false;
    }
    ctx->lenN = lenN;
    ctx->dimC = dimC;
    ctx->win = win;
    ctx->stride = stride;
    ctx->dilation = dilation;
    ctx->numWin = numWin;
    ctx->totRows = totRows;
    ctx->yBytes = yBytes;
    ctx->iBytes = iBytes;
    ctx->dtype = dtype;
    ctx->xAl = xAl;
    ctx->yAl = yAl;
    ctx->iAl = iAl;
    return true;
}

static bool SwTrySmallRoutes(const SwPlanCtx& c, SwDispatchTiling* t)
{
    if (c.dtype == SW_DTYPE_FP16) {
        return false;
    }
    if (SwTryMixCpy(c, t) || SwTryMixG2dW4(c, t)) {
        return true;
    }
    return SwTryMixG1d(c, t) || SwTryMixSp8(c, t);
}

static void SwAssignFallback(const SwPlanCtx& c, int64_t dieAiv, SwDispatchTiling* t)
{
    int64_t grid = dieAiv;
    const int64_t need = (c.totRows + 63) / 64;
    if (need < grid) {
        grid = need;
    }
    if (grid < 1) {
        grid = 1;
    }
    t->routeId = (c.dtype == SW_DTYPE_FP16) ? SW_ROUTE_FB_F16 : SW_ROUTE_FB_F32;
    t->activeAiv = grid;
    t->blockDim = static_cast<int32_t>((grid + 1) >> 1);
}

aclError SwPlanDispatch(
    int64_t lenN, int64_t dimC, int64_t win, int64_t stride, int64_t dilation,
    int32_t dtype, int64_t aivCoreNum, bool xAl, bool yAl, bool iAl,
    SwDispatchTiling* outTiling)
{
    if (outTiling == nullptr || aivCoreNum <= 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    SwPlanCtx c{};
    if (!SwBuildPlanCtx(lenN, dimC, win, stride, dilation, dtype, xAl, yAl, iAl, &c)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    SwInitTilingBase(c, outTiling);
    if (c.numWin == 0 || SwTrySmallRoutes(c, outTiling)) {
        return ACL_SUCCESS;
    }
    const int64_t dieAiv = (aivCoreNum >= 4) ? (aivCoreNum >> 1) : ((aivCoreNum >= 2) ? aivCoreNum : 1);
    const int64_t dieAic = (dieAiv >= 2) ? (dieAiv >> 1) : 1;
    if (SwTryFastMultiCore(c, dieAiv, dieAic, outTiling)) {
        return ACL_SUCCESS;
    }
    SwAssignFallback(c, dieAiv, outTiling);
    return ACL_SUCCESS;
}

static int64_t SwQueryAivCores()
{
    int64_t cores = 40;
#ifndef ASCENDC_CPU_DEBUG
    int32_t devId = 0;
    int64_t hwV = 0;
    if (aclrtGetDevice(&devId) == ACL_SUCCESS) {
        if (aclrtGetDeviceInfo(
                static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &hwV) == ACL_SUCCESS) {
            if (hwV > 0) {
                cores = hwV;
            }
        }
    }
#endif
    return cores;
}

static bool SwValidateViews(
    const SwTensorView* x, const SwTensorView* out, const SwTensorView* index,
    int64_t win, int64_t numWin)
{
    if (x->numDims != 2 || out->numDims != 3 || index->numDims != 2) {
        return false;
    }
    if (out->dtype != x->dtype) {
        return false;
    }
    if (out->dim0 != numWin || out->dim1 != win || out->dim2 != x->dim1) {
        return false;
    }
    if (index->dim0 != numWin || index->dim1 != win) {
        return false;
    }
    if (numWin > 0 && (x->data == nullptr || out->data == nullptr || index->data == nullptr)) {
        return false;
    }
    return true;
}

void SwDestroyExecutor(SwOpExecutor* executor)
{
    delete executor;
}

}

aclError aclnnSlidingWindowGatherGetWorkspaceSize(
    const qiji_sw_host::SwTensorView* x,
    int64_t win,
    int64_t stride,
    int64_t dilation,
    const qiji_sw_host::SwTensorView* out,
    const qiji_sw_host::SwTensorView* index,
    uint64_t* workspaceSize,
    qiji_sw_host::SwOpExecutor** executor)
{
    if (x == nullptr || out == nullptr || index == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (workspaceSize == nullptr || executor == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    *workspaceSize = 0;
    *executor = nullptr;

    const bool xAl = (reinterpret_cast<uintptr_t>(x->data) & 31u) == 0u;
    const bool yAl = (reinterpret_cast<uintptr_t>(out->data) & 31u) == 0u;
    const bool iAl = (reinterpret_cast<uintptr_t>(index->data) & 31u) == 0u;
    qiji_sw_host::SwDispatchTiling tiling{};
    const int64_t cores = qiji_sw_host::SwQueryAivCores();
    aclError status = qiji_sw_host::SwPlanDispatch(
        x->dim0, x->dim1, win, stride, dilation, x->dtype, cores, xAl, yAl, iAl, &tiling);
    if (status != ACL_SUCCESS) {
        return status;
    }
    if (!qiji_sw_host::SwValidateViews(x, out, index, win, tiling.numWin)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    qiji_sw_host::SwOpExecutor* exec = new qiji_sw_host::SwOpExecutor();
    exec->tiling = tiling;
    exec->xData = x->data;
    exec->outData = out->data;
    exec->indexData = index->data;
    *executor = exec;
    *workspaceSize = (tiling.routeId == qiji_sw_host::SW_ROUTE_NOOP)
        ? 0ULL
        : ((sizeof(qiji_sw_host::SwDispatchTiling) + 63ULL) & ~63ULL);
    return ACL_SUCCESS;
}

aclError aclnnSlidingWindowGather(
    void* workspace,
    uint64_t workspaceSize,
    qiji_sw_host::SwOpExecutor* executor,
    aclrtStream stream)
{
    if (executor == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const qiji_sw_host::SwDispatchTiling tiling = executor->tiling;
    void* xData = executor->xData;
    void* outData = executor->outData;
    void* indexData = executor->indexData;
    qiji_sw_host::SwDestroyExecutor(executor);

    if (tiling.routeId == qiji_sw_host::SW_ROUTE_NOOP || tiling.blockDim <= 0) {
        return ACL_SUCCESS;
    }
    if (workspace == nullptr || workspaceSize < sizeof(qiji_sw_host::SwDispatchTiling)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    aclError cpErr = aclrtMemcpy(
        workspace, workspaceSize, &tiling, sizeof(qiji_sw_host::SwDispatchTiling),
        ACL_MEMCPY_HOST_TO_DEVICE);
    if (cpErr != ACL_SUCCESS) {
        return cpErr;
    }
    uint32_t launchRet = aclrtlaunch_sliding_window_gather_kernel(
        static_cast<uint32_t>(tiling.blockDim), stream, xData, outData, indexData, workspace);
    return static_cast<aclError>(launchRet);
}
