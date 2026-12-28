/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_scale_calib_host.h"

#include <cmath>
#include <cstdint>

extern "C" uint32_t aclrtlaunch_quant_scale_calib_kernel(
    uint32_t blockDim, aclrtStream stream, void* x, void* scale, void* zp, void* q, void* workspace);

namespace qiji_qs_host {

namespace {

union QsHostFloatBits {
    float f;
    uint32_t u;
};

uint32_t QsFloatToU32(float v)
{
    QsHostFloatBits fb;
    fb.f = v;
    return fb.u;
}

bool QsDescValid(const QsTensorDesc* desc, int64_t minDims)
{
    return (desc != nullptr) && (desc->shape != nullptr) && (desc->numDims >= minDims);
}

bool QsValidateShapes(
    const QsTensorDesc* xDesc, const QsTensorDesc* scaleDesc,
    const QsTensorDesc* zpDesc, const QsTensorDesc* qDesc,
    int64_t& mLen, int64_t& cLen, int64_t& totalEl)
{
    if (!QsDescValid(xDesc, 1) || !QsDescValid(qDesc, 1)) {
        return false;
    }
    if (!QsDescValid(scaleDesc, 1) || !QsDescValid(zpDesc, 1)) {
        return false;
    }
    if (qDesc->numDims != xDesc->numDims || scaleDesc->numDims != 1 || zpDesc->numDims != 1) {
        return false;
    }
    int64_t n = 1;
    for (int64_t d = 0; d < xDesc->numDims; ++d) {
        int64_t dim = xDesc->shape[d];
        int64_t nextN = 0;
        if (dim <= 0 || dim != qDesc->shape[d] || __builtin_mul_overflow(n, dim, &nextN)) {
            return false;
        }
        n = nextN;
    }
    cLen = xDesc->shape[xDesc->numDims - 1];
    if (cLen == 0 || cLen < 0 || scaleDesc->shape[0] != cLen || zpDesc->shape[0] != cLen) {
        return false;
    }
    mLen = (cLen == 0) ? 0 : (n / cLen);
    totalEl = n;
    return mLen > 0;
}

bool QsValidateTypesAndAttrs(
    const QsTensorDesc* xDesc, const QsTensorDesc* scaleDesc,
    const QsTensorDesc* zpDesc, const QsTensorDesc* qDesc,
    int64_t mode, int64_t qmin, int64_t qmax, float percentile)
{
    if (xDesc->dtype != ACL_FLOAT || scaleDesc->dtype != ACL_FLOAT) {
        return false;
    }
    if (zpDesc->dtype != ACL_INT32 || qDesc->dtype != ACL_INT8) {
        return false;
    }
    if (mode < 0 || mode > 3 || qmin >= qmax) {
        return false;
    }
    if (mode != 1 && qmax <= 0) {
        return false;
    }
    if (!std::isfinite(percentile) || percentile <= 0.0f || percentile > 100.0f) {
        return false;
    }
    return true;
}

int64_t QsQueryAivCoreCount()
{
    int64_t vCores = 1;
#ifndef ASCENDC_CPU_DEBUG
    int32_t devId = 0;
    int64_t vc = 0;
    if (aclrtGetDevice(&devId) == ACL_SUCCESS) {
        aclError rc = aclrtGetDeviceInfo(static_cast<uint32_t>(devId), ACL_DEV_ATTR_VECTOR_CORE_NUM, &vc);
        if (rc == ACL_SUCCESS && vc > 0) {
            vCores = vc;
        }
    }
#endif
    return vCores;
}

void QsComputeHostPctBounds(
    int64_t mLen, float percentile, int32_t& lo0, int32_t& lo1,
    int32_t& hi0, int32_t& hi1, float& fLo, float& fHi)
{
    double p = static_cast<double>(percentile);
    double p100 = static_cast<double>(static_cast<int64_t>(p * 100.0 + ((p >= 0.0) ? 0.5 : -0.5)));
    int64_t nm1 = mLen - 1;
    double posHi = static_cast<double>(nm1) * (p / 100.0);
    double posLo = static_cast<double>(nm1) * ((100.0 - p) / 100.0);
    if (std::fabs(p100 - p * 100.0) < 1e-2) {
        int64_t p1e6 = static_cast<int64_t>(p100) * 100LL;
        posHi = static_cast<double>(nm1 * p1e6) / 1000000.0;
        posLo = static_cast<double>(nm1 * (1000000LL - p1e6)) / 1000000.0;
    } else if (p > 99.0 && p < 100.0) {
        double rem = 100.0 - p;
        double r1e4 = static_cast<double>(static_cast<int64_t>(rem * 10000.0 + 0.5));
        if (r1e4 >= 1.0 && std::fabs(r1e4 - rem * 10000.0) < 0.05) {
            int64_t p1e6 = 1000000LL - static_cast<int64_t>(r1e4);
            posHi = static_cast<double>(nm1 * p1e6) / 1000000.0;
            posLo = static_cast<double>(nm1 * (1000000LL - p1e6)) / 1000000.0;
        }
    }
    hi0 = static_cast<int32_t>(posHi);
    lo0 = static_cast<int32_t>(posLo);
    hi0 = (hi0 < 0) ? 0 : ((hi0 > nm1) ? static_cast<int32_t>(nm1) : hi0);
    lo0 = (lo0 < 0) ? 0 : ((lo0 > nm1) ? static_cast<int32_t>(nm1) : lo0);
    hi1 = (hi0 + 1 < mLen) ? (hi0 + 1) : static_cast<int32_t>(nm1);
    lo1 = (lo0 + 1 < mLen) ? (lo0 + 1) : static_cast<int32_t>(nm1);
    fHi = static_cast<float>(posHi - static_cast<double>(hi0));
    fLo = static_cast<float>(posLo - static_cast<double>(lo0));
}

bool QsIsSymTinyC(int64_t cLen)
{
    return (cLen == 2) || (cLen == 4) || (cLen == 8) || (cLen == 16);
}

bool QsTryPlanTinyRoutes(
    int64_t nLen, int64_t cLen, int32_t mode, int64_t qmin, int64_t qmax,
    uint64_t qr16, QsDispatchTiling& out)
{
    if (mode == 0 && cLen == 1 && nLen <= 32) {
        out.routeId = QS_ROUTE_TINY_1CH;
        out.blockDim = 1;
        out.p0 = (static_cast<uint64_t>(static_cast<uint32_t>(nLen)) << 32) | qr16;
        return true;
    }
    int32_t rep = static_cast<int32_t>(nLen >> 6);
    if (mode == 2 || nLen < 64 || nLen > 8192 || (nLen & 63) != 0) {
        return false;
    }
    if ((rep & (rep - 1)) != 0) {
        return false;
    }
    uint64_t cfg = (static_cast<uint64_t>(static_cast<uint16_t>(nLen)) << 48) |
        (static_cast<uint64_t>(static_cast<uint8_t>(cLen)) << 40) |
        (static_cast<uint64_t>(static_cast<uint8_t>(mode)) << 32) | qr16;
    if ((mode == 0 || mode == 3) && qmin <= -qmax && QsIsSymTinyC(cLen)) {
        out.routeId = QS_ROUTE_TINY_SYM;
        out.blockDim = 1;
        out.p0 = cfg;
        return true;
    }
    if (mode == 1 && (cLen == 4 || cLen == 8)) {
        out.routeId = QS_ROUTE_TINY_ASYM;
        out.blockDim = 1;
        out.p0 = cfg;
        return true;
    }
    return false;
}

bool QsIsPow2Int64(int64_t v)
{
    return (v > 0) && ((v & (v - 1)) == 0);
}

bool QsCheckPctEligibility(
    int64_t mLen, int64_t cLen, int64_t nLen, float pct, int64_t vCores, bool& isTop2, bool& isTopK)
{
    if (nLen > 8192 || mLen < 4 || mLen > 4096 || (nLen & 63) != 0) {
        return false;
    }
    float tailEst = (100.0f - pct) * static_cast<float>(mLen - 1);
    isTop2 = (cLen == 8) && ((nLen >> 6) >= 2) && QsIsPow2Int64(nLen >> 6) && (tailEst <= 105.0f);
    isTopK = (cLen == 4) && (mLen >= 512) && ((mLen & 63) == 0) && QsIsPow2Int64(mLen / 64);
    isTopK = isTopK && (tailEst <= 2305.0f) && (vCores >= 2);
    return isTop2 || isTopK;
}

bool QsTryPlanPctRoutes(
    int64_t mLen, int64_t cLen, int64_t nLen, float pct, uint64_t qr16,
    int64_t vCores, QsDispatchTiling& out)
{
    bool isTop2 = false;
    bool isTopK = false;
    if (!QsCheckPctEligibility(mLen, cLen, nLen, pct, vCores, isTop2, isTopK)) {
        return false;
    }
    int32_t lo0 = 0;
    int32_t lo1 = 0;
    int32_t hi0 = 0;
    int32_t hi1 = 0;
    float fLo = 0.0f;
    float fHi = 0.0f;
    QsComputeHostPctBounds(mLen, pct, lo0, lo1, hi0, hi1, fLo, fHi);
    out.p0 = (static_cast<uint64_t>(static_cast<uint16_t>(mLen)) << 48) |
        (static_cast<uint64_t>(static_cast<uint16_t>(cLen)) << 32) | qr16;
    out.p1 = (static_cast<uint64_t>(static_cast<uint16_t>(hi1)) << 48) |
        (static_cast<uint64_t>(static_cast<uint16_t>(hi0)) << 32) |
        (static_cast<uint64_t>(static_cast<uint16_t>(lo1)) << 16) |
        static_cast<uint64_t>(static_cast<uint16_t>(lo0));
    out.p2 = (static_cast<uint64_t>(QsFloatToU32(fHi)) << 32) | static_cast<uint64_t>(QsFloatToU32(fLo));
    out.p3 = static_cast<uint64_t>(QsFloatToU32(pct));
    if (isTop2 && (mLen - hi0) <= 2 && (lo1 + 1) <= 2) {
        out.routeId = QS_ROUTE_PCT_TOP2;
        out.blockDim = 1;
        return true;
    }
    if (isTopK) {
        out.routeId = QS_ROUTE_PCT_TOPK4;
        out.blockDim = 2;
        return true;
    }
    return false;
}

bool QsTryPlanWideRoute(
    int64_t mLen, int64_t cLen, int64_t nLen, uint64_t modeQR, int64_t vCores, QsDispatchTiling& out)
{
    bool rowOk = (nLen > 8192) && (mLen >= 2) && (mLen <= 64) && ((mLen & 1) == 0);
    bool colOk = (cLen >= 128) && ((cLen & 127) == 0) && (cLen * 4 <= 65535LL * 32LL);
    if (!rowOk || !colOk) {
        return false;
    }
    int64_t nWork = cLen >> 7;
    int64_t blk = (nWork < vCores) ? nWork : vCores;
    out.routeId = QS_ROUTE_WIDE_128;
    out.blockDim = static_cast<int32_t>((blk < 1) ? 1 : blk);
    out.p0 = modeQR;
    return true;
}

bool QsTryPlanLargeRoutes(
    int64_t mLen, int64_t cLen, int64_t nLen, int32_t mode,
    uint64_t modeQR, int64_t vCores, QsDispatchTiling& out)
{
    if (mode != 0 && mode != 3) {
        return false;
    }
    if (QsTryPlanWideRoute(mLen, cLen, nLen, modeQR, vCores, out)) {
        return true;
    }
    if (cLen == 2048 && vCores >= 16 && vCores <= 64) {
        if (mLen >= 4 * vCores + 8 && mLen <= 128 * vCores) {
            out.routeId = QS_ROUTE_LARGE_M_SPLIT;
            out.blockDim = static_cast<int32_t>(vCores);
            out.p0 = modeQR;
            return true;
        }
    }
    return false;
}

void QsPlanFallbackRoute(
    int64_t mLen, int64_t cLen, int64_t nLen, int32_t mode,
    int64_t qmin, int64_t qmax, float pct, int64_t vCores, QsDispatchTiling& out)
{
    int64_t blk = 1;
    if (vCores > 1 && cLen >= 64) {
        bool smallSingle = (mode != 2 && nLen <= 8192) || (mode == 2 && nLen <= 8192 && mLen <= 4096);
        if (!smallSingle) {
            int64_t nCh = cLen / 64;
            blk = (vCores < nCh) ? vCores : nCh;
            if (blk < 1) {
                blk = 1;
            }
        }
    }
    out.routeId = QS_ROUTE_FALLBACK;
    out.blockDim = static_cast<int32_t>(blk);
    out.p0 = (static_cast<uint64_t>(static_cast<uint32_t>(mode)) << 32) | static_cast<uint64_t>(QsFloatToU32(pct));
    out.p1 = (static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(qmax))) << 32) |
        static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(qmin)));
}

void QsSelectDispatch(
    int64_t mLen, int64_t cLen, int64_t nLen, int32_t mode,
    int64_t qmin, int64_t qmax, float pct, int64_t vCores, QsDispatchTiling& out)
{
    out.M = mLen;
    out.C = cLen;
    out.p0 = 0;
    out.p1 = 0;
    out.p2 = 0;
    out.p3 = 0;
    out.routeId = QS_ROUTE_FALLBACK;
    out.blockDim = 1;
    out.pad0 = 0;

    bool fitsI16 = (qmin >= -32768 && qmin <= 32767 && qmax >= -32768 && qmax <= 32767);
    uint64_t qr16 = (static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(qmax))) << 16) |
        static_cast<uint64_t>(static_cast<uint16_t>(static_cast<int16_t>(qmin)));
    uint64_t modeQR = (static_cast<uint64_t>(static_cast<uint32_t>(mode)) << 32) | qr16;

    if (fitsI16 && QsTryPlanTinyRoutes(nLen, cLen, mode, qmin, qmax, qr16, out)) {
        return;
    }
    if (fitsI16 && mode == 2 && QsTryPlanPctRoutes(mLen, cLen, nLen, pct, qr16, vCores, out)) {
        return;
    }
    if (fitsI16 && QsTryPlanLargeRoutes(mLen, cLen, nLen, mode, modeQR, vCores, out)) {
        return;
    }
    QsPlanFallbackRoute(mLen, cLen, nLen, mode, qmin, qmax, pct, vCores, out);
}

}

}

aclError aclnnQuantScaleCalibGetWorkspaceSize(
    const qiji_qs_host::QsTensorDesc* xDesc, int64_t mode, int64_t qmin, int64_t qmax, float percentile,
    const qiji_qs_host::QsTensorDesc* scaleDesc, const qiji_qs_host::QsTensorDesc* zpDesc,
    const qiji_qs_host::QsTensorDesc* qDesc, uint64_t* workspaceSize, qiji_qs_host::QsDispatchTiling* tiling)
{
    if (workspaceSize == nullptr || tiling == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t mLen = 0;
    int64_t cLen = 0;
    int64_t totalEl = 0;
    if (!qiji_qs_host::QsValidateShapes(xDesc, scaleDesc, zpDesc, qDesc, mLen, cLen, totalEl)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (!qiji_qs_host::QsValidateTypesAndAttrs(xDesc, scaleDesc, zpDesc, qDesc, mode, qmin, qmax, percentile)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    int64_t vCores = qiji_qs_host::QsQueryAivCoreCount();
    qiji_qs_host::QsSelectDispatch(
        mLen, cLen, totalEl, static_cast<int32_t>(mode), qmin, qmax, percentile, vCores, *tiling);
    *workspaceSize = sizeof(qiji_qs_host::QsDispatchTiling);
    return ACL_SUCCESS;
}

aclError aclnnQuantScaleCalib(
    void* workspace, uint64_t workspaceSize, const qiji_qs_host::QsDispatchTiling* tiling,
    const void* xDev, void* scaleDev, void* zpDev, void* qDev, aclrtStream stream)
{
    if (workspace == nullptr || tiling == nullptr || xDev == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (scaleDev == nullptr || zpDev == nullptr || qDev == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (workspaceSize < sizeof(qiji_qs_host::QsDispatchTiling) || tiling->blockDim <= 0) {
        return ACL_ERROR_INVALID_PARAM;
    }
    aclError cpErr = aclrtMemcpyAsync(workspace, sizeof(qiji_qs_host::QsDispatchTiling),
        tiling, sizeof(qiji_qs_host::QsDispatchTiling), ACL_MEMCPY_HOST_TO_DEVICE, stream);
    if (cpErr != ACL_SUCCESS) {
        return cpErr;
    }
    uint32_t ret = aclrtlaunch_quant_scale_calib_kernel(
        static_cast<uint32_t>(tiling->blockDim), stream,
        const_cast<void*>(xDev), scaleDev, zpDev, qDev, workspace);
    return static_cast<aclError>(ret);
}
